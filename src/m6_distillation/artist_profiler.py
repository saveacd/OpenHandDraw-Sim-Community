"""Quantitative Real-Artist Behavioral & Motor Style Profiler (M6 / U3-U4).

Extracts interpretable, non-templated behavioral fingerprints from either:
- Real-artist video observation streams (`artist_events.jsonl`, pressure=None / tilt=None)
- Recorded pen-log streams (with real pressure & velocity)
- Simulated M3+M4 execution traces (`execution_trace.json`)

Enables objective cross-artist style differentiation (e.g., Enam Bosakah ballpoint layering vs.
Esther Griffith watercolor-over-colored-pencil) and sim-vs-real behavioral alignment measurement.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p = p / max(1e-12, float(np.sum(p)))
    q = q / max(1e-12, float(np.sum(q)))
    m = 0.5 * (p + q)
    mask_p = p > 1e-12
    mask_q = q > 1e-12
    kl_pm = float(np.sum(p[mask_p] * np.log2(p[mask_p] / np.maximum(1e-12, m[mask_p]))))
    kl_qm = float(np.sum(q[mask_q] * np.log2(q[mask_q] / np.maximum(1e-12, m[mask_q]))))
    return round(0.5 * (kl_pm + kl_qm), 5)


def _quantiles(vals: list[float]) -> dict[str, float | None]:
    if not vals:
        return {"p10": None, "p25": None, "p50": None, "p75": None, "p90": None, "mean": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "p10": round(float(np.percentile(arr, 10)), 4),
        "p25": round(float(np.percentile(arr, 25)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p75": round(float(np.percentile(arr, 75)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "mean": round(float(np.mean(arr)), 4),
    }


def _orientation_histogram(angles_deg: list[float], bins: int = 8) -> list[float]:
    """Fold stroke angles into [0, 180) degrees and build normalized orientation histogram."""
    hist = np.full(bins, 1e-4, dtype=np.float64)
    for ang in angles_deg:
        folded = float(ang) % 180.0
        idx = min(bins - 1, int(folded / (180.0 / bins)))
        hist[idx] += 1.0
    hist /= float(np.sum(hist))
    return [round(float(x), 5) for x in hist]


def _entropy(probs: np.ndarray) -> float:
    p = probs[probs > 1e-12]
    return float(-np.sum(p * np.log2(p)))


def profile_artist_events(
    events: list[dict[str, Any]],
    *,
    artist_id: str = "unknown",
    session_id: str = "unknown",
    media_origin: str = "unknown",
) -> dict[str, Any]:
    """Build a quantitative behavioral fingerprint from stroke/erase/viewport events."""
    stroke_events = [e for e in events if e.get("action") == "stroke"]
    erase_events = [e for e in events if e.get("action") == "erase_or_undo"]
    viewport_events = [e for e in events if e.get("action") == "viewport_transform"]

    widths = [float(e["mean_width_px"]) for e in stroke_events if e.get("mean_width_px") is not None]
    darkness = [float(e["mean_darkness"]) for e in stroke_events if e.get("mean_darkness") is not None]
    chroma = [float(e["chroma_spread"]) for e in stroke_events if e.get("chroma_spread") is not None]
    angles = [float(e["stroke_angle_deg"]) for e in stroke_events if e.get("stroke_angle_deg") is not None]
    enclosures = [float(e["enclosure_ratio"]) for e in stroke_events if e.get("enclosure_ratio") is not None]

    # Early vs mid vs late third behavioral progression (captures outside-in vs patch-by-patch workflow)
    n_s = len(stroke_events)
    third = max(1, n_s // 3)
    early_s = stroke_events[:third]
    mid_s = stroke_events[third : 2 * third]
    late_s = stroke_events[2 * third :]

    def _mean_field(items: list[dict[str, Any]], key: str) -> float | None:
        vs = [float(x[key]) for x in items if x.get(key) is not None]
        return round(float(np.mean(vs)), 4) if vs else None

    # Check honesty flags: are real pressure/speed observed?
    has_real_pressure = any(
        (e.get("pressure") is not None)
        or any(p.get("pressure") is not None for p in (e.get("points") or []))
        for e in stroke_events
    )
    has_pen_points = any(bool(e.get("points")) for e in stroke_events)
    orient_hist = _orientation_histogram(angles, bins=8)
    orient_arr = np.asarray(orient_hist, dtype=np.float64)
    max_orient_entropy = math.log2(len(orient_hist))
    anisotropy = round(1.0 - (_entropy(orient_arr) / max_orient_entropy), 4) if angles else 0.0

    # Spatial progression: compute normalized y-centroid slope across stroke index
    y_centroids = []
    for e in stroke_events:
        poly = e.get("delta_polyline_xy") or []
        pts = e.get("points") or []
        if pts:
            y_centroids.append(float(np.mean([p["y"] for p in pts])))
        elif poly:
            y_centroids.append(float(np.mean([p[1] for p in poly])))
    top_to_bottom_corr = 0.0
    if len(y_centroids) >= 4 and np.std(y_centroids) > 1e-6:
        idx_arr = np.arange(len(y_centroids), dtype=np.float64)
        top_to_bottom_corr = round(float(np.corrcoef(idx_arr, np.asarray(y_centroids))[0, 1]), 4)

    total_draw_ops = len(stroke_events) + len(erase_events)
    erase_ratio = round(len(erase_events) / max(1, total_draw_ops), 4)
    viewport_ratio = round(len(viewport_events) / max(1, len(events)), 4)

    return {
        "schema_version": "1.0",
        "artist_id": artist_id,
        "session_id": session_id,
        "media_origin": media_origin,
        "honesty_flags": {
            "pressure_observable": has_real_pressure,
            "pen_velocity_observable": has_pen_points,
            "edited_video_caveat": "edited" in media_origin,
        },
        "event_counts": {
            "total": len(events),
            "stroke": len(stroke_events),
            "erase_or_undo": len(erase_events),
            "viewport_transform": len(viewport_events),
        },
        "behavioral_ratios": {
            "erase_refinement_ratio": erase_ratio,
            "viewport_transform_ratio": viewport_ratio,
            "orientation_anisotropy_0_1": anisotropy,
            "top_to_bottom_progression_corr": top_to_bottom_corr,
        },
        "distributions": {
            "width_px": _quantiles(widths),
            "darkness": _quantiles(darkness),
            "chroma_spread": _quantiles(chroma),
            "enclosure_ratio": _quantiles(enclosures),
            "orientation_8bin_0_180": orient_hist,
        },
        "temporal_progression_thirds": {
            "early": {
                "mean_width_px": _mean_field(early_s, "mean_width_px"),
                "mean_darkness": _mean_field(early_s, "mean_darkness"),
                "mean_chroma": _mean_field(early_s, "chroma_spread"),
                "mean_enclosure": _mean_field(early_s, "enclosure_ratio"),
            },
            "mid": {
                "mean_width_px": _mean_field(mid_s, "mean_width_px"),
                "mean_darkness": _mean_field(mid_s, "mean_darkness"),
                "mean_chroma": _mean_field(mid_s, "chroma_spread"),
                "mean_enclosure": _mean_field(mid_s, "enclosure_ratio"),
            },
            "late": {
                "mean_width_px": _mean_field(late_s, "mean_width_px"),
                "mean_darkness": _mean_field(late_s, "mean_darkness"),
                "mean_chroma": _mean_field(late_s, "chroma_spread"),
                "mean_enclosure": _mean_field(late_s, "enclosure_ratio"),
            },
        },
    }


def compare_artist_profiles(profile_a: dict[str, Any], profile_b: dict[str, Any]) -> dict[str, Any]:
    """Compute objective behavioral distance between two artist profiles (or real vs simulated)."""
    dist_a = profile_a["distributions"]
    dist_b = profile_b["distributions"]
    orient_jsd = _js_divergence(
        np.asarray(dist_a["orientation_8bin_0_180"]),
        np.asarray(dist_b["orientation_8bin_0_180"]),
    )

    def _q_l1(qa: dict[str, float | None], qb: dict[str, float | None]) -> float | None:
        keys = ("p25", "p50", "p75", "p90")
        diffs = [abs(float(qa[k]) - float(qb[k])) for k in keys if qa.get(k) is not None and qb.get(k) is not None]
        return round(float(np.mean(diffs)), 4) if diffs else None

    width_l1 = _q_l1(dist_a["width_px"], dist_b["width_px"])
    dark_l1 = _q_l1(dist_a["darkness"], dist_b["darkness"])
    chroma_l1 = _q_l1(dist_a["chroma_spread"], dist_b["chroma_spread"])
    encl_l1 = _q_l1(dist_a["enclosure_ratio"], dist_b["enclosure_ratio"])

    erase_diff = round(
        abs(profile_a["behavioral_ratios"]["erase_refinement_ratio"] - profile_b["behavioral_ratios"]["erase_refinement_ratio"]),
        4,
    )
    aniso_diff = round(
        abs(profile_a["behavioral_ratios"]["orientation_anisotropy_0_1"] - profile_b["behavioral_ratios"]["orientation_anisotropy_0_1"]),
        4,
    )

    return {
        "artist_a": profile_a["artist_id"],
        "artist_b": profile_b["artist_id"],
        "orientation_jsd_bits": orient_jsd,
        "width_quantile_l1_px": width_l1,
        "darkness_quantile_l1": dark_l1,
        "chroma_quantile_l1": chroma_l1,
        "enclosure_quantile_l1": encl_l1,
        "erase_ratio_abs_diff": erase_diff,
        "anisotropy_abs_diff": aniso_diff,
    }


def load_events_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def drawing_plan_to_events(plan_doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert an M3 DrawingPlan (`drawing_plan.json`) into normalized events for sim-vs-real profiling."""
    events: list[dict[str, Any]] = []
    for act in plan_doc.get("actions") or []:
        op = act.get("op")
        if op not in ("DRAW_STROKE", "ERASE_STROKE"):
            continue
        pts = act.get("points") or []
        if len(pts) < 2:
            continue
        brush = str(act.get("brush_ref") or "")
        is_erase = op == "ERASE_STROKE" or "eraser" in brush.lower()
        rgb = act.get("color_srgb_u8") or [30, 30, 30]
        r, g, b = float(rgb[0]) / 255.0, float(rgb[1]) / 255.0, float(rgb[2]) / 255.0
        mean_dark = round(1.0 - (r + g + b) / 3.0, 4)
        chroma = round(max(r, g, b) - min(r, g, b), 4)
        dx = float(pts[-1]["x"]) - float(pts[0]["x"])
        dy = float(pts[-1]["y"]) - float(pts[0]["y"])
        ang = round(math.degrees(math.atan2(dy, dx)), 2) if (abs(dx) + abs(dy)) > 1e-6 else 0.0
        w_px = float(act.get("target_mean_width_px") or act.get("size_px") or 2.0)
        events.append(
            {
                "action": "erase_or_undo" if is_erase else "stroke",
                "mean_width_px": round(w_px, 3),
                "mean_darkness": mean_dark,
                "chroma_spread": chroma,
                "stroke_angle_deg": ang,
                "enclosure_ratio": None,
                "points": pts,
                "stage": act.get("stage"),
                "geometry_role": act.get("geometry_role"),
            }
        )
    return events
