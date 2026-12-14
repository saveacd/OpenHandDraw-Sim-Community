"""M6 Motor Dynamics & Streaming Statistical Learner (Spec Section 7.4).

Implements:
- Mergeable Centroid Streaming Quantiles (t-digest-style weighted centroid compression) so multi-session
  quantiles NEVER use naive per-video quantile averaging!
- 3x3 Spatial Canvas Region Markov Transition Matrix + Semantic Slot Transition Matrix
- Arc-length velocity / taper profile statistics & Sigma-Lognormal impulse asymmetry estimation
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class MergeableCentroidDigest:
    """Compact mergeable streaming quantile sketch (t-digest centroid compression)."""

    max_centroids: int = 64
    centroids: list[tuple[float, float]] = field(default_factory=list)  # sorted (mean, weight)

    def add(self, value: float, weight: float = 1.0) -> None:
        if not math.isfinite(value) or weight <= 0:
            return
        self.centroids.append((float(value), float(weight)))
        if len(self.centroids) > self.max_centroids * 2:
            self.compress()

    def merge_from(self, other: "MergeableCentroidDigest") -> None:
        self.centroids.extend(other.centroids)
        self.compress()

    def compress(self) -> None:
        if len(self.centroids) <= 1:
            return
        pts = sorted(self.centroids, key=lambda c: c[0])
        total_w = sum(w for _, w in pts)
        if total_w <= 0:
            self.centroids = []
            return

        compressed: list[tuple[float, float]] = []
        cur_m, cur_w = pts[0]
        cum_w = 0.0
        for m, w in pts[1:]:
            q = (cum_w + 0.5 * cur_w) / total_w
            # t-digest k1 scale limit: tighter resolution near tails q -> 0 or q -> 1
            max_bucket_w = max(1.0, (4.0 * total_w * q * (1.0 - q)) / max(4, self.max_centroids) + 0.5)
            if cur_w + w <= max_bucket_w:
                new_w = cur_w + w
                cur_m = (cur_m * cur_w + m * w) / new_w
                cur_w = new_w
            else:
                compressed.append((cur_m, cur_w))
                cum_w += cur_w
                cur_m, cur_w = m, w
        compressed.append((cur_m, cur_w))
        self.centroids = compressed

    def quantile(self, q: float) -> float | None:
        self.compress()
        if not self.centroids:
            return None
        q_c = min(1.0, max(0.0, float(q)))
        total_w = sum(w for _, w in self.centroids)
        target = q_c * total_w
        acc = 0.0
        for m, w in self.centroids:
            if acc + w >= target:
                return float(m)
            acc += w
        return float(self.centroids[-1][0])

    def to_dict(self) -> dict[str, Any]:
        self.compress()
        return {
            "max_centroids": self.max_centroids,
            "centroids": [[round(m, 5), round(w, 3)] for m, w in self.centroids],
            "p25": self.quantile(0.25),
            "p50": self.quantile(0.50),
            "p90": self.quantile(0.90),
        }


def fit_sigma_lognormal_impulse_stats(points: list[dict[str, float]]) -> dict[str, float] | None:
    """Fit single-stroke lognormal velocity envelope parameters (mu, sigma, peak_loc_u) on pen logs."""
    if len(points) < 3:
        return None
    xs = np.array([float(p["x"]) for p in points], dtype=np.float64)
    ys = np.array([float(p["y"]) for p in points], dtype=np.float64)
    ts = np.array([float(p["t_ms"]) for p in points], dtype=np.float64)
    ds = np.hypot(np.diff(xs), np.diff(ys))
    dt_s = np.maximum(1e-3, np.diff(ts) * 1e-3)
    vel = ds / dt_s
    if np.max(vel) <= 1e-4:
        return None

    mid_t = 0.5 * (ts[:-1] + ts[1:]) - ts[0] + 5.0
    weights = vel / np.sum(vel)
    log_t = np.log(np.maximum(1.0, mid_t))
    mu = float(np.sum(weights * log_t))
    sigma = float(np.sqrt(max(1e-4, np.sum(weights * ((log_t - mu) ** 2)))))
    peak_u = float(np.argmax(vel) / max(1, len(vel) - 1))
    return {
        "mean_speed_px_s": round(float(np.mean(vel)), 3),
        "peak_speed_px_s": round(float(np.max(vel)), 3),
        "lognormal_mu": round(mu, 4),
        "lognormal_sigma": round(sigma, 4),
        "peak_velocity_pos_u": round(peak_u, 4),
    }


def learn_motor_and_markov_statistics(
    pen_events: list[dict[str, Any]],
    video_events: list[dict[str, Any]] | None = None,
    canvas_width: float = 180.0,
    canvas_height: float = 190.0,
) -> dict[str, Any]:
    """Learn 3x3 spatial region Markov matrix, slot order transitions, and conditional motor profiles."""
    markov_3x3 = np.zeros((9, 9), dtype=np.float64)
    slot_transitions: dict[str, dict[str, int]] = {}
    speed_digest = MergeableCentroidDigest()
    frame_delta_rate_digest = MergeableCentroidDigest()
    pressure_digest = MergeableCentroidDigest()
    by_role_pressure: dict[str, MergeableCentroidDigest] = {}
    lognormal_fits: list[dict[str, float]] = []

    prev_cell: int | None = None
    prev_slot: str | None = None

    active_stream = pen_events if pen_events else (video_events or [])
    for ev in active_stream:
        if ev.get("action") != "stroke":
            continue
        pts = ev.get("points") or []
        v_poly = ev.get("delta_polyline_xy") or []
        slot = ev.get("slot_role") or ev.get("inferred_role") or "generic"
        if pts:
            cx = float(np.mean([p["x"] for p in pts]))
            cy = float(np.mean([p["y"] for p in pts]))
            col = min(2, max(0, int(3.0 * cx / max(1.0, canvas_width))))
            row = min(2, max(0, int(3.0 * cy / max(1.0, canvas_height))))
            cell = row * 3 + col
            if prev_cell is not None:
                markov_3x3[prev_cell, cell] += 1.0
            prev_cell = cell

            ln_stat = fit_sigma_lognormal_impulse_stats(pts)
            if ln_stat is not None:
                speed_digest.add(ln_stat["mean_speed_px_s"])
                lognormal_fits.append(ln_stat)

            role_dig = by_role_pressure.setdefault(slot, MergeableCentroidDigest())
            for p in pts:
                if p.get("pressure") is not None:
                    pr = float(p["pressure"])
                    pressure_digest.add(pr)
                    role_dig.add(pr)
        elif v_poly:
            cx = float(np.mean([p[0] for p in v_poly]))
            cy = float(np.mean([p[1] for p in v_poly]))
            col = min(2, max(0, int(3.0 * cx / max(1.0, canvas_width))))
            row = min(2, max(0, int(3.0 * cy / max(1.0, canvas_height))))
            cell = row * 3 + col
            if prev_cell is not None:
                markov_3x3[prev_cell, cell] += 1.0
            prev_cell = cell
            arc = sum(
                math.hypot(v_poly[k][0] - v_poly[k - 1][0], v_poly[k][1] - v_poly[k - 1][1])
                for k in range(1, len(v_poly))
            )
            dur_s = max(0.05, (float(ev.get("end_ms", 500)) - float(ev.get("start_ms", 0))) * 1e-3)
            if arc > 1.0:
                frame_delta_rate_digest.add(arc / dur_s)

        if prev_slot is not None:
            slot_transitions.setdefault(prev_slot, {})
            slot_transitions[prev_slot][slot] = slot_transitions[prev_slot].get(slot, 0) + 1
        prev_slot = slot

    # Row-normalize 3x3 Markov matrix with Laplace smoothing
    smoothed = markov_3x3 + 0.05
    row_sums = np.sum(smoothed, axis=1, keepdims=True)
    markov_probs = (smoothed / np.maximum(1e-9, row_sums)).round(4).tolist()

    return {
        "schema_version": "1.0",
        "evidence_source": "recorded_pen_log" if pen_events else "video_observation_coarse",
        "markov_3x3_transition_probs": markov_probs,
        "slot_transition_counts": slot_transitions,
        "speed_px_s_tdigest": speed_digest.to_dict(),
        "frame_delta_extent_px_per_video_second_tdigest": frame_delta_rate_digest.to_dict(),
        "pressure_tdigest": pressure_digest.to_dict(),
        "role_conditional_pressure": {k: v.to_dict() for k, v in by_role_pressure.items()},
        "sigma_lognormal_samples": len(lognormal_fits),
    }
