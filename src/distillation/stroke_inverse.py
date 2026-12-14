"""Ch. 3.1, 3.2 & 4.3: Porter-Duff Stroke Layer Inversion & Stroke Graph (`src/distillation/stroke_inverse.py`).

Recovers newly added semi-transparent pencil strokes, over-darkening reinforcement,
and erasing/highlight-lifting events from aligned consecutive canvas frames using
Porter-Duff alpha-compositing inversion:
    C_out = alpha * C_s + (1 - alpha) * C_bg

Outputs confidence-tagged Stroke Graph entries strictly conforming to Ch. 4.3 schema
(never fabricating stylus pressure, tilt, or unobserved stroke order).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class StrokeGraphNode:
    stroke_id: str
    source_video_id: str
    start_time_ms: float | None
    end_time_ms: float | None
    trajectory: list[list[float]]
    direction: float | None
    width_profile: list[float]
    opacity_profile: list[float]
    semantic_region: str | None
    stroke_type: str  # ADD_STROKE | REINFORCE_LINE | ERASE_ERROR | LIFT_HIGHLIGHT
    visibility: str  # observed | partially_occluded | inferred
    confidence: float
    evidence_type: str  # observed | inferred
    pressure_observed: float | None = None  # Strictly None unless hardware telemetry exists

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def invert_porter_duff_delta(
    prev_bgr: np.ndarray,
    curr_bgr: np.ndarray,
    *,
    assumed_ink_darkness: float = 0.88,
    min_delta_u8: float = 10.0,
) -> dict[str, Any]:
    """Invert Porter-Duff alpha compositing between two aligned canvas frames.

    For pencil darkening on paper/ink:
      dark_out = alpha * dark_ink + (1 - alpha) * dark_bg
      => alpha = (dark_out - dark_bg) / max(eps, dark_ink - dark_bg)

    Separates:
      - add_mask: newly darkened pixels on previously clean/light background
      - reinforce_mask: over-darkened pixels on previously inked pixels
      - erase_mask: lightened pixels (erasing / undo / highlight lifting)
      - alpha_map: estimated per-pixel opacity in [0, 1]
    """
    prev_gray = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY) if prev_bgr.ndim == 3 else prev_bgr
    curr_gray = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY) if curr_bgr.ndim == 3 else curr_bgr
    d_prev = 1.0 - (prev_gray.astype(np.float32) / 255.0)
    d_curr = 1.0 - (curr_gray.astype(np.float32) / 255.0)
    delta_d = d_curr - d_prev  # > 0 means darker (added ink), < 0 means lighter (erased/undo)
    thresh = min_delta_u8 / 255.0

    darkened = delta_d > thresh
    lightened = delta_d < -thresh

    # Porter-Duff alpha estimate for darkened pixels
    denom = np.maximum(0.08, float(assumed_ink_darkness) - d_prev)
    alpha_dark = np.where(darkened, np.clip(delta_d / denom, 0.0, 1.0), 0.0).astype(np.float32)

    # Distinguish brand-new stroke vs reinforcing existing ink
    existing_ink = d_prev >= 0.14
    add_mask = darkened & (~existing_ink)
    reinforce_mask = darkened & existing_ink
    erase_mask = lightened & existing_ink

    return {
        "delta_darkness": delta_d,
        "alpha_map": alpha_dark,
        "add_mask": add_mask,
        "reinforce_mask": reinforce_mask,
        "erase_mask": erase_mask,
        "added_px": int(add_mask.sum()),
        "reinforced_px": int(reinforce_mask.sum()),
        "erased_px": int(erase_mask.sum()),
    }


def _trace_component_skeleton(mask_u8: np.ndarray) -> list[list[float]]:
    """Extract ordered centerline polyline from a binary stroke component via morphological thinning."""
    # Morphological skeleton (pure OpenCV, CPU-native)
    img = (mask_u8 > 0).astype(np.uint8) * 255
    skel = np.zeros_like(img)
    elem = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    work = img.copy()
    for _ in range(32):
        eroded = cv2.erode(work, elem)
        opened = cv2.dilate(eroded, elem)
        temp = cv2.subtract(work, opened)
        skel = cv2.bitwise_or(skel, temp)
        work = eroded
        if cv2.countNonZero(work) == 0:
            break

    ys, xs = np.nonzero(skel)
    if xs.size < 2:
        ys, xs = np.nonzero(img)
    if xs.size < 2:
        return []

    pts = np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=1)
    # Order points greedily starting from an endpoint (extreme along principal PCA axis)
    mean = pts.mean(axis=0)
    centered = pts - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    proj = centered @ vt[0]
    start_idx = int(np.argmin(proj))

    n = len(pts)
    visited = np.zeros(n, dtype=bool)
    order = [start_idx]
    visited[start_idx] = True
    cur = pts[start_idx]
    for _ in range(n - 1):
        rem_idx = np.flatnonzero(~visited)
        if rem_idx.size == 0:
            break
        dists = np.sum((pts[rem_idx] - cur) ** 2, axis=1)
        best_local = int(np.argmin(dists))
        if dists[best_local] > 100.0:  # Stop jumping across unrelated disconnected fragments (>10px)
            break
        nxt = int(rem_idx[best_local])
        visited[nxt] = True
        order.append(nxt)
        cur = pts[nxt]

    ordered = pts[order]
    # Douglas-Peucker simplification to compact smooth polyline
    if len(ordered) >= 4:
        approx = cv2.approxPolyDP(ordered.reshape(-1, 1, 2), epsilon=1.2, closed=False)
        ordered = approx.reshape(-1, 2)
    return [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in ordered]


def extract_observed_stroke_events(
    prev_bgr: np.ndarray,
    curr_bgr: np.ndarray,
    *,
    source_video_id: str,
    start_time_ms: float | None,
    end_time_ms: float | None,
    event_prefix: str = "obs",
    semantic_region: str | None = None,
    min_component_px: int = 10,
) -> list[StrokeGraphNode]:
    """Reconstruct confidence-tagged StrokeGraphNodes from an aligned frame pair."""
    inv = invert_porter_duff_delta(prev_bgr, curr_bgr)
    alpha_map = inv["alpha_map"]
    nodes: list[StrokeGraphNode] = []

    mode_masks = [
        ("ADD_STROKE", inv["add_mask"]),
        ("REINFORCE_LINE", inv["reinforce_mask"]),
        ("ERASE_ERROR", inv["erase_mask"]),
    ]

    seq = 0
    for stype, mask in mode_masks:
        if int(mask.sum()) < min_component_px:
            continue
        mask_u8 = (mask.astype(np.uint8)) * 255
        dist_tf = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_component_px:
                continue
            x, y, bw, bh = [int(stats[lbl, k]) for k in (
                cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT,
            )]
            sub_mask = (labels[y:y + bh, x:x + bw] == lbl).astype(np.uint8)
            local_poly = _trace_component_skeleton(sub_mask)
            if len(local_poly) < 2:
                continue
            traj = [[round(pt[0] + x, 2), round(pt[1] + y, 2)] for pt in local_poly]
            arc_len = sum(math.hypot(traj[i][0] - traj[i - 1][0], traj[i][1] - traj[i - 1][1]) for i in range(1, len(traj)))
            area_width = float(np.clip(area / max(1.5, arc_len), 0.8, 24.0))

            # Sample sub-pixel width (blending continuous area/arc_len with 5x5 distance transform) & opacity
            widths: list[float] = []
            opacities: list[float] = []
            h_img, w_img = alpha_map.shape[:2]
            for px, py in traj:
                ix = min(w_img - 1, max(0, int(round(px))))
                iy = min(h_img - 1, max(0, int(round(py))))
                dt_w = max(0.8, 2.0 * float(dist_tf[iy, ix]))
                widths.append(round(0.55 * area_width + 0.45 * dt_w, 3))
                if stype == "ERASE_ERROR":
                    opacities.append(round(min(1.0, abs(float(inv["delta_darkness"][iy, ix]))), 4))
                else:
                    opacities.append(round(float(alpha_map[iy, ix]), 4))

            dx = traj[-1][0] - traj[0][0]
            dy = traj[-1][1] - traj[0][1]
            direction_deg = round(math.degrees(math.atan2(dy, dx)), 2) if math.hypot(dx, dy) > 1e-3 else None
            mean_op = float(np.mean(opacities)) if opacities else 0.0
            conf = round(float(np.clip(0.55 + 0.35 * min(1.0, area / 120.0) + 0.10 * mean_op, 0.50, 0.98)), 4)

            seq += 1
            nodes.append(
                StrokeGraphNode(
                    stroke_id=f"{event_prefix}_{stype.lower()}_{seq:04d}",
                    source_video_id=source_video_id,
                    start_time_ms=start_time_ms,
                    end_time_ms=end_time_ms,
                    trajectory=traj,
                    direction=direction_deg,
                    width_profile=widths,
                    opacity_profile=opacities,
                    semantic_region=semantic_region,
                    stroke_type=stype,
                    visibility="observed",
                    confidence=conf,
                    evidence_type="observed",
                    pressure_observed=None,
                )
            )
    return nodes
