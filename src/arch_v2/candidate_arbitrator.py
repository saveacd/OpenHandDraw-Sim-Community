"""S04: Local Semantic Candidate Quality Arbitrator (`src/arch_v2/candidate_arbitrator.py`).

Evaluates Candidate A (parametric semantic curves from StructureState) vs Candidate B
(high-precision reference geometry constrained by StructureState & KnowledgeRegistry)
and chooses SEMANTIC_SELECTED, HYBRID_CONSTRAINED, or REFERENCE_FALLBACK — never sacrificing
final drawing fidelity for artificial semantic ratios!
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.arch_v2.contracts import StrokePlan


def _stroke_coverage_on_target(
    strokes: list[StrokePlan],
    bbox_xywh: list[float],
    target_darkness: np.ndarray | None,
) -> float:
    if target_darkness is None or not strokes:
        return 0.0
    h, w = target_darkness.shape[:2]
    bx, by, bw, bh = [int(round(v)) for v in bbox_xywh]
    x0, y0 = max(0, bx), max(0, by)
    x1, y1 = min(w, bx + max(1, bw)), min(h, by + max(1, bh))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    patch = target_darkness[y0:y1, x0:x1]
    fg = patch > 0.12
    n_fg = int(np.sum(fg))
    if n_fg == 0:
        return 1.0
    covered = np.zeros_like(fg, dtype=bool)
    for s in strokes:
        for p in s.points:
            ix = int(round(p["x"])) - x0
            iy = int(round(p["y"])) - y0
            if 0 <= ix < (x1 - x0) and 0 <= iy < (y1 - y0):
                covered[max(0, iy - 2) : min(y1 - y0, iy + 3), max(0, ix - 2) : min(x1 - x0, ix + 3)] = True
    return round(float(np.sum(covered & fg)) / float(n_fg), 4)


def arbitrate_local_candidates(
    region_id: str,
    stage: str,
    bbox_xywh: list[float],
    semantic_candidates: list[StrokePlan],
    reference_candidates: list[StrokePlan],
    *,
    target_darkness: np.ndarray | None = None,
    semantic_accept_coverage: float = 0.72,
) -> tuple[list[StrokePlan], dict[str, Any]]:
    """Select highest-quality candidate set with full provenance & rejection logging."""
    cov_sem = _stroke_coverage_on_target(semantic_candidates, bbox_xywh, target_darkness)
    cov_ref = _stroke_coverage_on_target(reference_candidates, bbox_xywh, target_darkness)

    if semantic_candidates and (not reference_candidates or cov_sem >= semantic_accept_coverage):
        decision = "SEMANTIC_SELECTED"
        chosen = list(semantic_candidates)
        reason = f"semantic_coverage_ok:{cov_sem:.3f}"
    elif semantic_candidates and reference_candidates:
        # Hybrid: keep causal semantic structural curves + high-precision reference detail complement
        # For lineart, use subtle structural guide weight on semantic curves if reference already covers dense ink
        decision = "HYBRID_CONSTRAINED"
        chosen = list(semantic_candidates) + list(reference_candidates)
        reason = f"semantic_cov={cov_sem:.3f}<{semantic_accept_coverage};complemented_with_reference_cov={cov_ref:.3f}"
    elif reference_candidates:
        decision = "REFERENCE_FALLBACK"
        chosen = list(reference_candidates)
        reason = "no_semantic_candidate_for_region_or_stage"
    else:
        decision = "EMPTY"
        chosen = []
        reason = "no_candidates"

    record = {
        "region_id": region_id,
        "stage": stage,
        "decision": decision,
        "semantic_count": len(semantic_candidates),
        "reference_count": len(reference_candidates),
        "chosen_count": len(chosen),
        "semantic_coverage": cov_sem,
        "reference_coverage": cov_ref,
        "reason": reason,
    }
    return chosen, record


def guard_stroke_footprints(
    strokes: list[StrokePlan],
    allowed: np.ndarray,
    *,
    support: np.ndarray | None = None,
    adapt_edge_width: bool = False,
) -> list[StrokePlan]:
    """Split at forbidden pixels using calibrated physical brush clearance and optional edge-tip narrowing."""
    from dataclasses import replace

    import cv2

    if not strokes:
        return []
    height, width = allowed.shape
    padded = np.pad(allowed.astype(np.uint8), 1)
    clearance = cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]

    def _subpixel_clearance(px: float, py: float) -> float:
        if px < 0.0 or py < 0.0 or px > width - 1.0 or py > height - 1.0:
            return 0.0
        x0 = int(math.floor(px))
        y0 = int(math.floor(py))
        x1 = min(width - 1, x0 + 1)
        y1 = min(height - 1, y0 + 1)
        fx = px - x0
        fy = py - y0
        c00 = float(clearance[y0, x0])
        c10 = float(clearance[y0, x1])
        c01 = float(clearance[y1, x0])
        c11 = float(clearance[y1, x1])
        if min(c00, c10, c01, c11) <= 0.0:
            # Interpolate exact distance to nearest forbidden pixel center
            return (1.0 - fy) * ((1.0 - fx) * c00 + fx * c10) + fy * ((1.0 - fx) * c01 + fx * c11)
        return (1.0 - fy) * ((1.0 - fx) * c00 + fx * c10) + fy * ((1.0 - fx) * c01 + fx * c11)

    safe_strokes = []
    for stroke in strokes:
        if len(stroke.points) < 2:
            continue
        radius = max(0.7, stroke.size_px * .66)
        min_req = 0.92 if adapt_edge_width else (radius + .6)
        chunks: list[tuple[list[dict[str, float]], float]] = [([], float("inf"))]
        all_safe = True
        min_full_clear = float("inf")
        for idx, (p0, p1) in enumerate(zip(stroke.points, stroke.points[1:])):
            dx, dy = p1["x"] - p0["x"], p1["y"] - p0["y"]
            count = max(1, math.ceil(math.hypot(dx, dy) / .7))
            seg_run = 0
            for step in range(int(idx > 0), count + 1):
                u = step / count
                x, y = p0["x"] + u * dx, p0["y"] + u * dy
                ix, iy = round(x), round(y)
                if not (0 <= ix < width and 0 <= iy < height):
                    c_val = 0.0
                    safe = False
                elif adapt_edge_width:
                    c_val = _subpixel_clearance(x, y)
                    safe = c_val >= min_req and (support is None or bool(support[iy, ix]))
                else:
                    c_val = float(clearance[iy, ix])
                    safe = c_val >= min_req and (support is None or bool(support[iy, ix]))
                if not safe:
                    all_safe = False
                    seg_run = 0
                    if chunks[-1][0]:
                        chunks.append(([], float("inf")))
                    continue
                min_full_clear = min(min_full_clear, c_val)
                cur_pts, cur_min = chunks[-1]
                pt_new = {
                    "x": x, "y": y,
                    "pressure": (1 - u) * p0.get("pressure", .5) + u * p1.get("pressure", .5),
                    "t_ms": (1 - u) * p0.get("t_ms", 0.) + u * p1.get("t_ms", 0.),
                }
                seg_run += 1
                # Coalesce collinear interior 0.7px samples on the same straight segment while keeping exact cut endpoints
                if seg_run >= 3 and len(cur_pts) >= 2:
                    cur_pts[-1] = pt_new
                else:
                    cur_pts.append(pt_new)
                chunks[-1] = (cur_pts, min(cur_min, c_val))

        def _safe_width_for_clearance(base_sz: float, min_c: float) -> float:
            if not adapt_edge_width or min_c >= 0.55 * base_sz + 0.72:
                return base_sz
            if min_c < 1.58:
                return min(base_sz, 1.35)
            return round(min(base_sz, max(1.35, 2.0 * (min_c - 0.68))), 3)

        if all_safe:
            eff_sz = _safe_width_for_clearance(stroke.size_px, min_full_clear)
            safe_strokes.append(stroke if eff_sz == stroke.size_px else replace(stroke, size_px=eff_sz))
            continue
        for index, (points, chunk_min_c) in enumerate(chunks):
            if len(points) < 2:
                continue
            arc_len = sum(
                math.hypot(points[k]["x"] - points[k - 1]["x"], points[k]["y"] - points[k - 1]["y"])
                for k in range(1, len(points))
            )
            if arc_len < .65:
                continue
            t0 = points[0]["t_ms"]
            for point in points:
                point["t_ms"] -= t0
            eff_sz = _safe_width_for_clearance(stroke.size_px, chunk_min_c)
            base_id = stroke.provenance_params.get("footprint_clipped_from", stroke.stroke_id)
            safe_strokes.append(replace(
                stroke, stroke_id=f"{stroke.stroke_id}_clip{index}", points=points,
                size_px=eff_sz,
                planned_duration_ms=points[-1]["t_ms"],
                provenance_params={**stroke.provenance_params, "footprint_clipped_from": base_id},
            ))
    return safe_strokes


def candidate_pixel_gain(
    strokes: list[StrokePlan], target: np.ndarray, current: np.ndarray,
    bbox_xywh: list[float],
) -> dict[str, float]:
    """Estimate shape gain, unsupported footprint and excess ink without touching the canvas."""
    import cv2

    h, w = target.shape
    bx, by, bw, bh = bbox_xywh
    x0, y0 = max(0, math.floor(bx) - 4), max(0, math.floor(by) - 4)
    x1, y1 = min(w, math.ceil(bx + bw) + 4), min(h, math.ceil(by + bh) + 4)
    coverage = np.zeros((max(0, y1 - y0), max(0, x1 - x0)), dtype=np.uint8)
    if not coverage.size:
        return {"coverage_gain": 0.0, "false_positive": 1.0, "overink_ratio": 1.0, "score": -2.0,
                "valid": False, "invalid_reason": "EMPTY_ROI"}
    if not strokes:
        return {
            "coverage_gain": 0.0,
            "false_positive": 1.0,
            "overink_ratio": 0.0,
            "score": -2.0,
            "valid": False,
            "invalid_reason": "EMPTY_CANDIDATE",
        }
    for stroke in strokes:
        if len(stroke.points) >= 2:
            xy = np.array([[round(pt["x"]) - x0, round(pt["y"]) - y0] for pt in stroke.points], dtype=np.int32)
            cv2.polylines(coverage, [xy], False, 1, max(1, round(stroke.size_px)))
    mask = coverage != 0
    if not np.any(mask):
        return {
            "coverage_gain": 0.0,
            "false_positive": 1.0,
            "overink_ratio": 0.0,
            "score": -2.0,
            "valid": False,
            "invalid_reason": "EMPTY_FOOTPRINT",
        }
    target = target[y0:y1, x0:x1]
    current = current[y0:y1, x0:x1]
    needed = (target > .09) & (target - current > .05)
    total = max(1, int(mask.sum()))
    hit = float((mask & needed).sum()) / max(1, int(needed.sum()))
    fp = float((mask & (target < .07)).sum()) / total
    excess = float((mask & (current > target + .04)).sum()) / total
    return {"coverage_gain": hit, "false_positive": fp, "overink_ratio": excess,
            "score": hit - .75 * fp - .5 * excess, "valid": True}


def clip_draft_to_canvas(stroke: StrokePlan, width: int, height: int) -> list[StrokePlan]:
    """Clip draft segments to pixel centers without joining excursions outside the canvas."""
    from dataclasses import replace

    pts = stroke.points
    if not all(math.isfinite(p[k]) for p in pts for k in ("x", "y")):
        raise ValueError("Nonfinite draft coordinates")

    def inside(p):
        return 0 <= p["x"] <= width - 1 and 0 <= p["y"] <= height - 1

    if all(map(inside, pts)):
        return [stroke]
    pieces = []
    part = []
    for a, b in zip(pts, pts[1:]):
        lo, hi = 0., 1.
        for key, bound in (("x", width - 1), ("y", height - 1)):
            delta = b[key] - a[key]
            if not delta:
                if not 0 <= a[key] <= bound:
                    hi = -1.
                continue
            enter, leave = sorted((-a[key] / delta, (bound - a[key]) / delta))
            lo, hi = max(lo, enter), min(hi, leave)
        if hi <= lo:
            part = []
            continue

        def sample(u):
            p = {k: a[k] + (b[k] - a[k]) * u for k in ("x", "y", "pressure", "t_ms")}
            p["x"] = min(width - 1, max(0., p["x"]))
            p["y"] = min(height - 1, max(0., p["y"]))
            return p

        if not part or not inside(a):
            part = [sample(lo)]
            pieces.append(part)
        part.append(sample(hi))
    out = []
    for i, points in enumerate(pieces):
        start = points[0]["t_ms"]
        for point in points:
            point["t_ms"] -= start
        out.append(replace(stroke, stroke_id=f"{stroke.stroke_id}_canvas{i}", points=points,
                           planned_duration_ms=points[-1]["t_ms"],
                           provenance_params={**stroke.provenance_params, "canvas_clipped_from": stroke.stroke_id}))
    return out
