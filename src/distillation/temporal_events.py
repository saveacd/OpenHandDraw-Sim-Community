"""Ch. 3.3, 3.6, 3.7 & Ch. 5: Temporal Segmentation, 18-Action Classifier & Soft-DTW (`src/distillation/temporal_events.py`).

Implements:
  - Optimal L2 change-point detection (PELT-style pruned DP) for adaptive stage/task segmentation
  - Exact 18-class artist behavior vocabulary grounded in observable kinematic & canvas features
  - Pure-NumPy Soft-DTW for aligning and comparing multi-stroke kinematic bursts
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

ACTION_VOCABULARY_18: tuple[str, ...] = (
    "CONSTRUCT_VOLUME",
    "ESTABLISH_PROPORTION",
    "PLACE_LANDMARK",
    "CONTOUR_SEARCH",
    "DRAW_CONTOUR",
    "DIVIDE_HAIR_CLUMPS",
    "ANCHOR_FOCAL_POINT",
    "REFINE_FEATURE",
    "HATCH_SHADING",
    "REINFORCE_LINE",
    "ERASE_ERROR",
    "REDRAW_STRUCTURE",
    "LIFT_HIGHLIGHT",
    "VERIFY_STRUCTURE",
    "OBSERVE_CANVAS",
    "ROTATE_CANVAS",
    "ZOOM_CANVAS",
    "FINISH_REGION",
)


@dataclass
class TemporalActionEvent:
    event_id: str
    action_label: str
    level: str  # stage | region_task | technique_behavior | stroke_action
    start_time_ms: float
    end_time_ms: float
    semantic_region: str | None
    confidence: float
    evidence_type: str  # observed | inferred
    observable_features: dict[str, float]
    precondition_state: str
    possible_goal: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_change_points_pelt(
    signal: np.ndarray,
    *,
    penalty: float | None = None,
    min_segment_len: int = 3,
) -> list[int]:
    """Pruned exact L2 change-point detection (PELT) on 1D or 2D multivariate feature series.

    Returns sorted interior change-point indices in [min_segment_len, n - min_segment_len].
    """
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    n, d = arr.shape
    if n < 2 * min_segment_len:
        return []

    # Standardize per channel for scale-invariant L2 segment cost
    std = np.std(arr, axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    x = (arr - np.mean(arr, axis=0)) / std

    csum = np.vstack([np.zeros((1, d)), np.cumsum(x, axis=0)])
    csum2 = np.vstack([np.zeros((1, d)), np.cumsum(x * x, axis=0)])

    def seg_cost(s: int, e: int) -> float:
        m = e - s
        if m <= 0:
            return 0.0
        s1 = csum[e] - csum[s]
        s2 = csum2[e] - csum2[s]
        return float(np.sum(s2 - (s1 * s1) / m))

    pen = float(penalty) if penalty is not None else float(0.75 * d * math.log(max(2, n)))
    F = np.full(n + 1, np.inf, dtype=np.float64)
    F[0] = -pen
    prev_cp = [-1] * (n + 1)
    candidates = [0]

    for t in range(min_segment_len, n + 1):
        best_val = np.inf
        best_s = 0
        next_candidates: list[int] = []
        for s in candidates:
            if t - s < min_segment_len:
                next_candidates.append(s)
                continue
            c = seg_cost(s, t)
            val = F[s] + c + pen
            if val < best_val:
                best_val = val
                best_s = s
            # PELT pruning inequality (exact for L2 cost)
            if F[s] + c <= best_val:
                next_candidates.append(s)
        F[t] = best_val
        prev_cp[t] = best_s
        if t >= min_segment_len:
            next_candidates.append(t - min_segment_len + 1)
        # Keep unique sorted candidate indices
        candidates = sorted(set(next_candidates))

    cps: list[int] = []
    cur = prev_cp[n]
    while cur > 0:
        cps.append(cur)
        cur = prev_cp[cur]
    return sorted(cps)


def classify_drawing_behavior(
    *,
    registration_event: str,
    added_px: int,
    reinforced_px: int,
    erased_px: int,
    stroke_count: int,
    mean_opacity: float,
    mean_arc_len_px: float,
    orientation_consistency: float,
    stage_progress_01: float,
    semantic_region: str | None = None,
) -> tuple[str, float, str]:
    """Feature-grounded deterministic classifier over the 18-class artist behavior vocabulary.

    Returns (action_label, confidence, possible_goal).
    """
    if registration_event == "ZOOM_CANVAS":
        return "ZOOM_CANVAS", 0.92, "inspect_detail_or_check_global_proportion"
    if registration_event == "ROTATE_CANVAS":
        return "ROTATE_CANVAS", 0.92, "align_wrist_biomechanical_stroke_angle"
    if registration_event == "PAN_CANVAS":
        return "OBSERVE_CANVAS", 0.80, "recenter_active_working_area"

    total_change = added_px + reinforced_px + erased_px
    if total_change < 8:
        if stage_progress_01 >= 0.85:
            return "VERIFY_STRUCTURE", 0.72, "evaluate_overall_balance_before_finish"
        return "OBSERVE_CANVAS", 0.78, "pause_and_inspect_reference_and_canvas"

    if erased_px > max(added_px, reinforced_px) * 1.2:
        if mean_opacity > 0.55 and stage_progress_01 > 0.65:
            return "LIFT_HIGHLIGHT", 0.76, "carve_specular_highlight_from_shaded_area"
        return "ERASE_ERROR", 0.88, "remove_misplaced_or_overdark_stroke"

    if reinforced_px > added_px * 1.15:
        return "REINFORCE_LINE", 0.85, "strengthen_focal_or_occlusion_lineweight"

    reg = (semantic_region or "").lower()
    if stage_progress_01 < 0.25 and mean_opacity < 0.42:
        if mean_arc_len_px >= 60.0:
            return "CONSTRUCT_VOLUME", 0.82, "establish_broad_structural_envelope"
        if stroke_count >= 3:
            return "CONTOUR_SEARCH", 0.80, "exploratory_multi_pass_shape_finding"
        return "PLACE_LANDMARK", 0.76, "mark_anatomical_proportion_anchor"

    if "hair" in reg and stroke_count >= 2 and mean_arc_len_px >= 45.0:
        return "DIVIDE_HAIR_CLUMPS", 0.83, "separate_flowing_hair_locks"
    if ("eye" in reg or "glasses" in reg) and stage_progress_01 < 0.55:
        return "ANCHOR_FOCAL_POINT", 0.84, "lock_primary_facial_focal_anchor"
    if stroke_count >= 4 and orientation_consistency >= 0.65 and mean_opacity <= 0.52:
        return "HATCH_SHADING", 0.86, "build_parallel_volumetric_shading"
    if stage_progress_01 >= 0.70 and mean_arc_len_px < 40.0:
        return "REFINE_FEATURE", 0.79, "sharpen_local_detail_and_junctions"
    return "DRAW_CONTOUR", 0.84, "commit_clean_structural_contour"


def soft_dtw_distance(seq_a: np.ndarray, seq_b: np.ndarray, *, gamma: float = 0.1) -> float:
    """Exact pure-NumPy Soft-DTW discrepancy between two multivariate sequences (N, D) and (M, D)."""
    a = np.asarray(seq_a, dtype=np.float64)
    b = np.asarray(seq_b, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    if b.ndim == 1:
        b = b[:, None]
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 0.0
    g = max(1e-6, float(gamma))
    # Pairwise squared Euclidean distance matrix
    diff = a[:, None, :] - b[None, :, :]
    D = np.sum(diff * diff, axis=-1)

    R = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    R[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            r0 = -R[i - 1, j - 1] / g
            r1 = -R[i - 1, j] / g
            r2 = -R[i, j - 1] / g
            rmax = max(r0, r1, r2)
            if not math.isfinite(rmax):
                softmin = np.inf
            else:
                softmin = -g * (math.log(math.exp(r0 - rmax) + math.exp(r1 - rmax) + math.exp(r2 - rmax)) + rmax)
            R[i, j] = D[i - 1, j - 1] + softmin
    return float(R[n, m])
