"""Infer hair boundary hypotheses from observed canvas-space polylines."""
from __future__ import annotations

from itertools import combinations

import numpy as np


def infer_hair_boundaries(curves: list[dict]) -> dict:
    """Use paired transverse sections to reject crossing and poorly overlapping curves.

    Inputs are M2 medial polylines in canvas pixels. Endpoint roles require a
    measurable taper. Confidence is a score margin, not a calibrated probability.
    Coordinates remain observations from the input curves.
    """
    result = {
        "left_boundary_id": None, "right_boundary_id": None, "root_xy": None, "tip_xy": None,
        "direction_xy": None, "internal_stroke_ids": [], "is_open_clump": True,
        "status": "INSUFFICIENT_BOUNDARY_EVIDENCE", "boundary_candidates": [],
    }
    candidates = []
    for first, second in combinations(curves, 2):
        a, b = (np.asarray(curve["points_xy"], dtype=float) for curve in (first, second))
        da, db = a[-1] - a[0], b[-1] - b[0]
        na, nb = np.linalg.norm(da), np.linalg.norm(db)
        if min(na, nb) <= 0 or abs(float(da @ db)) < 0.7 * na * nb:
            continue
        direction = da / na + np.copysign(1.0, da @ db) * db / nb
        direction /= np.linalg.norm(direction)
        transverse = np.array([direction[1], -direction[0]])
        a, b = (points if points[0] @ direction < points[-1] @ direction else points[::-1]
                for points in (a, b))
        sa, sb = a @ direction, b @ direction
        span = min(sa[-1] - sa[0], sb[-1] - sb[0])
        start, end = max(sa[0], sb[0]), min(sa[-1], sb[-1])
        overlap = (end - start) / span
        if overlap < 0.75 or any(np.maximum(0, -np.diff(s)).sum() > 0.08 * span for s in (sa, sb)):
            continue
        sections = np.linspace(start, end, 17)
        samples = []
        for points, offsets in ((a, sa), (b, sb)):
            indices = np.argsort(offsets, kind="stable")
            samples.append(np.interp(sections, offsets[indices], (points @ transverse)[indices]))
        widths = samples[1] - samples[0]
        if np.median(widths) < 0:
            widths = -widths
            a, b, sa, sb = b, a, sb, sa
            samples.reverse()
            pair = (second, first)
        else:
            pair = (first, second)
        ink_width = float(np.median([np.median(p.get("widths_px", [1.0])) for p in pair]))
        if np.min(widths) < -0.5 * ink_width or np.median(widths) < 1.5 * ink_width:
            continue
        root_width, tip_width = np.mean(widths[:3]), np.mean(widths[-3:])
        taper = abs(root_width - tip_width) / max(root_width, tip_width)
        end_misalignment = (abs(sa[0] - sb[0]) + abs(sa[-1] - sb[-1])) / span
        # A converging outer envelope spans more at its root than either
        # boundary paired with a strand inside the clump.
        aperture = min(1, max(root_width, tip_width) / (0.5 * span))
        score = float(0.30 * overlap + 0.27 * taper + 0.15 * max(0, 1 - end_misalignment) + 0.28 * aperture)
        candidates.append((score, pair, a, b, direction, transverse, sections, samples, taper, ink_width, tip_width < root_width))
    candidates.sort(key=lambda entry: (-entry[0], tuple(sorted(p["stroke_id"] for p in entry[1]))))
    result["boundary_candidates"] = [
        {"stroke_ids": sorted(p["stroke_id"] for p in item[1]), "score": round(item[0], 4)}
        for item in candidates[:5]
    ]
    if not candidates:
        return result
    score, pair, a, b, direction, transverse, sections, samples, taper, ink_width, forward = candidates[0]
    margin = score - candidates[1][0] if len(candidates) > 1 else score
    result["score_margin"] = round(margin, 4)
    if taper < 0.20 or margin < 0.035:
        result["status"] = "AMBIGUOUS_BOUNDARIES"
        return result

    boundary_ids = {p["stroke_id"] for p in pair}
    internal = []
    for curve in curves:
        if curve["stroke_id"] in boundary_ids:
            continue
        points = np.asarray(curve["points_xy"])
        s, t = points @ direction, points @ transverse
        # Only visible curves inside the inferred corridor can populate the slot.
        inside = ((sections[0] <= s) & (s <= sections[-1]) &
                  (t >= np.interp(s, sections, samples[0]) - ink_width) &
                  (t <= np.interp(s, sections, samples[1]) + ink_width))
        if inside.mean() >= 0.8:
            internal.append(curve["stroke_id"])
    if not forward:
        pair = pair[::-1]
        a, b, direction = b[::-1], a[::-1], -direction
    result.update(
        status="PAIRED", left_boundary_id=pair[0]["stroke_id"], right_boundary_id=pair[1]["stroke_id"],
        root_xy=((a[0] + b[0]) / 2).round(3).tolist(), tip_xy=((a[-1] + b[-1]) / 2).round(3).tolist(),
        direction_xy=direction.round(6).tolist(), internal_stroke_ids=internal,
        is_open_clump=bool(np.linalg.norm(a[-1] - b[-1]) > 2 * ink_width),
    )
    return result
