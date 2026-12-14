"""Human Long-Stroke Consolidation & Micro-Fragment Fusion (Kills Plotter/Printer Feel).

Transforms raw pixel-skeleton fragments (`p50 ~ 8px`) into sweeping, continuous human-like
long strokes by:
1. Dropping redundant short `restroke_ribbon` micro-strips (< 16 px) and non-focal speckle ticks (< 6.5 px).
2. Iteratively stitching smoothly connected open polylines within each (object_id, role) when
   endpoints are within `bridge_px` (default 7.5 px) and tangent continuity holds (`cos >= 0.70`).
"""

from __future__ import annotations

import copy
import math
from typing import Any


def _arc_len(pts: list[list[float]]) -> float:
    return sum(
        math.hypot(float(pts[i][0]) - float(pts[i - 1][0]), float(pts[i][1]) - float(pts[i - 1][1]))
        for i in range(1, len(pts))
    )


def _unit_tan(p0: list[float], p1: list[float]) -> tuple[float, float]:
    dx = float(p1[0]) - float(p0[0])
    dy = float(p1[1]) - float(p0[1])
    m = math.hypot(dx, dy)
    if m < 1e-6:
        return 0.0, 0.0
    return dx / m, dy / m


def _rev_prim(p: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(p)
    out["points_xy"] = list(reversed(out["points_xy"]))
    for key in ("widths_px", "darkness", "estimated_pressure_prior"):
        if key in out and isinstance(out[key], list):
            out[key] = list(reversed(out[key]))
    return out


def _stitch_pair(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(a)
    pts_a = merged["points_xy"]
    pts_b = b["points_xy"]
    skip = 1 if math.hypot(pts_a[-1][0] - pts_b[0][0], pts_a[-1][1] - pts_b[0][1]) < 1.0 else 0
    merged["points_xy"] = pts_a + pts_b[skip:]
    for key in ("widths_px", "darkness", "estimated_pressure_prior"):
        if key in merged and key in b and isinstance(merged[key], list) and isinstance(b[key], list):
            merged[key] = merged[key] + b[key][skip:]
    merged["is_occluding_bar"] = bool(a.get("is_occluding_bar") or b.get("is_occluding_bar"))
    merged["is_occluded_stem"] = bool(a.get("is_occluded_stem") and b.get("is_occluded_stem"))
    return merged


def consolidate_human_long_strokes(
    stroke_graph: dict[str, Any],
    artwork_ir: dict[str, Any],
    *,
    bridge_px: float = 7.5,
    min_cos_angle: float = 0.70,
    min_ribbon_len_px: float = 16.0,
    min_speckle_len_px: float = 6.5,
) -> dict[str, Any]:
    """Return a consolidated copy of stroke_graph with long sweeping human curves."""
    out = copy.deepcopy(stroke_graph)
    otype_by_oid = {o["object_id"]: o["object_type"] for o in artwork_ir.get("objects", [])}
    focal_types = {"eye", "iris_pupil", "eyebrow", "nose", "mouth"}

    kept: list[dict[str, Any]] = []
    dropped_ids: set[str] = set()
    for p in out.get("primitives", []):
        ptype = p.get("primitive_type", "")
        if ptype not in ("VariableWidthStroke", "CurveStroke"):
            kept.append(p)
            continue
        pts = p.get("points_xy", [])
        if len(pts) < 2:
            dropped_ids.add(p["stroke_id"])
            continue
        alen = _arc_len(pts)
        oid = p.get("object_id", "")
        otype = otype_by_oid.get(oid, "")
        rkind = p.get("ribbon_kind", "medial")
        role = p.get("role", "secondary_detail")
        if rkind == "restroke_ribbon" and alen < min_ribbon_len_px and otype not in focal_types:
            dropped_ids.add(p["stroke_id"])
            continue
        if otype not in focal_types and role in ("hatching_shade", "secondary_detail") and alen < min_speckle_len_px:
            dropped_ids.add(p["stroke_id"])
            continue
        kept.append(p)

    # Group mergeable open medial strokes by (object_id, role)
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
    passthrough: list[dict[str, Any]] = []
    for p in kept:
        ptype = p.get("primitive_type", "")
        pts = p.get("points_xy", [])
        is_closed = len(pts) >= 3 and math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) < 2.5
        if ptype in ("VariableWidthStroke", "CurveStroke") and not is_closed and p.get("ribbon_kind", "medial") == "medial":
            buckets.setdefault((p.get("object_id", ""), p.get("role", "")), []).append(p)
        else:
            passthrough.append(p)

    id_remap: dict[str, str] = {}
    fused_all: list[dict[str, Any]] = list(passthrough)

    for (_oid, _role), group in buckets.items():
        # Longest curves first so dominant structural contours absorb fragments
        active = sorted(group, key=lambda x: _arc_len(x["points_xy"]), reverse=True)
        changed = True
        while changed and len(active) > 1:
            changed = False
            i = 0
            while i < len(active):
                pa = active[i]
                pts_a = pa["points_xy"]
                tan_end_a = _unit_tan(pts_a[-2], pts_a[-1])
                tan_start_a = _unit_tan(pts_a[1], pts_a[0])
                best_j = -1
                best_mode = ""
                best_score = 1e9
                for j in range(i + 1, len(active)):
                    pb = active[j]
                    pts_b = pb["points_xy"]
                    # Check 4 endpoint pairings: (end_a->start_b), (end_a->end_b), (start_a->end_b), (start_a->start_b)
                    cands = [
                        ("a_end_b_start", pts_a[-1], pts_b[0], tan_end_a, _unit_tan(pts_b[0], pts_b[1])),
                        ("a_end_b_end", pts_a[-1], pts_b[-1], tan_end_a, _unit_tan(pts_b[-1], pts_b[-2])),
                        ("b_end_a_start", pts_b[-1], pts_a[0], _unit_tan(pts_b[-2], pts_b[-1]), _unit_tan(pts_a[0], pts_a[1])),
                        ("b_start_a_start", pts_b[0], pts_a[0], _unit_tan(pts_b[1], pts_b[0]), _unit_tan(pts_a[0], pts_a[1])),
                    ]
                    for mode, q1, q2, t1, t2 in cands:
                        d = math.hypot(float(q2[0]) - float(q1[0]), float(q2[1]) - float(q1[1]))
                        if d > bridge_px:
                            continue
                        cos_v = t1[0] * t2[0] + t1[1] * t2[1]
                        if cos_v < min_cos_angle:
                            continue
                        score = d - 2.0 * cos_v
                        if score < best_score:
                            best_score, best_j, best_mode = score, j, mode
                if best_j != -1:
                    pb = active.pop(best_j)
                    old_b_id = pb["stroke_id"]
                    if best_mode == "a_end_b_start":
                        new_p = _stitch_pair(pa, pb)
                    elif best_mode == "a_end_b_end":
                        new_p = _stitch_pair(pa, _rev_prim(pb))
                    elif best_mode == "b_end_a_start":
                        new_p = _stitch_pair(pb, pa)
                        new_p["stroke_id"] = pa["stroke_id"]
                    else:
                        new_p = _stitch_pair(_rev_prim(pb), pa)
                        new_p["stroke_id"] = pa["stroke_id"]
                    active[i] = new_p
                    id_remap[old_b_id] = pa["stroke_id"]
                    changed = True
                else:
                    i += 1
        fused_all.extend(active)

    # Resolve transitive remaps
    def _root(sid: str) -> str:
        cur = sid
        seen: set[str] = set()
        while cur in id_remap and cur not in seen:
            seen.add(cur)
            cur = id_remap[cur]
        return cur

    valid_ids = {p["stroke_id"] for p in fused_all}
    out["primitives"] = fused_all
    # Clean object_slots
    new_slots = {}
    for oid, smap in out.get("object_slots", {}).items():
        new_slots[oid] = {}
        for sname, sids in smap.items():
            dedup = []
            seen_s: set[str] = set()
            for sid in sids:
                if sid in dropped_ids:
                    continue
                rsid = _root(sid)
                if rsid in valid_ids and rsid not in seen_s:
                    seen_s.add(rsid)
                    dedup.append(rsid)
            new_slots[oid][sname] = dedup
    out["object_slots"] = new_slots
    return out
