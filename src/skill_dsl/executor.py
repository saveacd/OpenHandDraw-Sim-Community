"""Dynamic Geometric Slot Matcher & Distilled Skill Executor for M3 Choreographer.

Connects M6 distilled `ArtistSkill` programs (`slot_predicate_spec` + `learned_motor_binding`)
directly to M3's local planning & stroke trajectory synthesis:
- Matches ANY induced `$object.<slot>` step against target `Stroke Graph` primitives using
  normalized object-intrinsic geometry `(u, v, span_u, span_v, darkness, role)` — supporting
  open-vocabulary slots discovered from new artist videos without requiring M2 code changes!
- Orients target strokes along the artist's distilled `preferred_direction_uv` when geometrically
  compatible (e.g., downward root->tip hair strokes or medial->lateral eyelid arches).
- Computes LineDrawer + Spatial-Markov stroke ordering cost `SP(s_t, s_{t+1})` combining
  topological junction continuation, hand-travel economy, coarse-to-fine theory priors, and
  the artist's distilled 3x3 spatial Markov transition matrix!
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.skill_dsl.theory_prior_interface import TheoryPriorEngine


def cleanup_guard_bbox(step: dict[str, Any], bbox: list[float]) -> list[float]:
    """Project a measured cleanup region into the bound target object's coordinates."""
    if "slot_predicate_spec" not in step:
        return bbox
    spec = step["slot_predicate_spec"]
    if (not isinstance(spec, dict) or set(spec) != {"kind", "u_range", "v_range"}
            or spec["kind"] != "erase_guard" or step.get("check") != "highlight_and_margin_overshoot_guard"):
        raise ValueError("Unsupported cleanup predicate")
    for interval in (spec["u_range"], spec["v_range"]):
        if (not isinstance(interval, list) or len(interval) != 2
                or any(type(value) not in (int, float) for value in interval)
                or not 0.0 <= interval[0] < interval[1] <= 1.0):
            raise ValueError("Cleanup bounds must be ordered, nonempty normalized intervals")
    x, y, width, height = bbox
    u0, u1 = spec["u_range"]
    v0, v1 = spec["v_range"]
    return [x + width * u0, y + height * v0, width * (u1 - u0), height * (v1 - v0)]


def match_primitives_for_skill_step(
    step: dict[str, Any],
    obj: dict[str, Any],
    obj_primitives: list[dict[str, Any]],
    legacy_slots: dict[str, list[str]],
    already_emitted: set[str],
    allow_revisit: bool = False,
) -> list[dict[str, Any]]:
    """Bind a Skill DSL step (`$object.<slot>` + `slot_predicate_spec`) to concrete target primitives."""
    target_expr = step.get("target", "")
    slot_key = target_expr.split(".")[-1] if "$object." in target_expr else "all_strokes"
    pred = step.get("slot_predicate_spec") or {}
    alias = pred.get("legacy_alias")

    prim_map = {p["stroke_id"]: p for p in obj_primitives}

    # 1. Check direct slot match or legacy alias match if populated
    for key in (slot_key, alias):
        if key in legacy_slots:
            matched = [
                prim_map[sid] for sid in legacy_slots[key]
                if sid in prim_map and (allow_revisit or sid not in already_emitted)
            ]
            return orient_primitives_by_skill_step(matched, step)
    if slot_key != "all_strokes" and not (pred.keys() - {"legacy_alias"}):
        return []

    # 2. Open-vocabulary geometric predicate matching in normalized object bbox coordinates!
    bx, by, bw, bh = [float(v) for v in obj["bbox_xywh"]]
    bw = max(6.0, bw)
    bh = max(6.0, bh)
    u_lo, u_hi = pred.get("u_range", [0.0, 1.0])
    v_lo, v_hi = pred.get("v_range", [0.0, 1.0])
    allowed_roles = set(pred.get("roles", []))
    min_span_u = float(pred.get("min_span_u", 0.0))
    min_dark = float(pred.get("min_darkness", 0.0))
    aspect_vu_min = float(pred.get("aspect_v_over_u_min", 0.0))

    candidates: list[dict[str, Any]] = []
    for p in obj_primitives:
        sid = p["stroke_id"]
        if not allow_revisit and sid in already_emitted:
            continue
        if allowed_roles and p.get("role") not in allowed_roles:
            continue
        pts = p.get("points_xy", [])
        if not pts:
            continue
        xs = [pt[0] for pt in pts]
        ys = [pt[1] for pt in pts]
        uc = (float(np.mean(xs)) - bx) / bw
        vc = (float(np.mean(ys)) - by) / bh
        su = (max(xs) - min(xs)) / bw
        sv = (max(ys) - min(ys)) / bh
        md = float(np.mean(p.get("darkness", [0.35])))

        if not (u_lo - 0.08 <= uc <= u_hi + 0.08 and v_lo - 0.08 <= vc <= v_hi + 0.08):
            continue
        if su < min_span_u:
            continue
        if md < min_dark:
            continue
        if aspect_vu_min > 0.0 and sv < aspect_vu_min * max(0.05, su):
            continue
        candidates.append(p)

    return orient_primitives_by_skill_step(candidates, step)


def orient_primitives_by_skill_step(
    primitives: list[dict[str, Any]],
    step: dict[str, Any],
) -> list[dict[str, Any]]:
    """Orient open polylines to align with the artist's distilled stroke direction vector or angle."""
    kin = step.get("step_kinematics") or {}
    pref_uv = kin.get("preferred_direction_uv")
    pred = step.get("slot_predicate_spec") or {}
    flow_vec = pref_uv or pred.get("flow_vec")
    if not flow_vec:
        ang_deg = kin.get("preferred_angle_deg")
        if ang_deg is None:
            ang_deg = kin.get("hatch_angle_deg")
        if ang_deg is None:
            ang_deg = pred.get("preferred_angle_deg")
        if ang_deg is not None:
            rad = math.radians(float(ang_deg))
            flow_vec = [math.cos(rad), math.sin(rad)]
    if not flow_vec or (abs(flow_vec[0]) + abs(flow_vec[1]) < 0.08):
        return primitives

    fx, fy = float(flow_vec[0]), float(flow_vec[1])
    out: list[dict[str, Any]] = []
    for p in primitives:
        pts = p.get("points_xy", [])
        if len(pts) < 2 or p["primitive_type"] not in ("VariableWidthStroke", "CurveStroke"):
            out.append(p)
            continue
        # Do not flip closed rings
        chord = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
        if chord < 3.0:
            out.append(p)
            continue
        dx, dy = pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]
        dot = dx * fx + dy * fy
        if dot < -1e-3:
            p_rev = dict(p)
            p_rev["points_xy"] = list(reversed(pts))
            if "widths_px" in p:
                p_rev["widths_px"] = list(reversed(p["widths_px"]))
            if "darkness" in p:
                p_rev["darkness"] = list(reversed(p["darkness"]))
            if p.get("estimated_pressure_prior"):
                p_rev["estimated_pressure_prior"] = list(reversed(p["estimated_pressure_prior"]))
            out.append(p_rev)
        else:
            out.append(p)
    return out


def order_strokes_human_ergonomic(
    primitives: list[dict[str, Any]],
    obj: dict[str, Any],
    start_pen_xy: tuple[float, float],
    theory_engine: TheoryPriorEngine | None = None,
    markov_3x3: list[list[float]] | None = None,
    precedence_pairs: set[tuple[str, str]] | None = None,
    lock_direction_override: bool = False,
) -> tuple[list[dict[str, Any]], tuple[float, float]]:
    """Order strokes via LineDrawer SP(s_t, s_{t+1}) + T-junction precedence + distilled 3x3 Markov prior.

    Simultaneously chooses traversal direction (forward vs reversed, unless hair root->tip locked)
    to minimize unnecessary hand air-travel while respecting coarse-to-fine hierarchy!
    """
    if not primitives:
        return [], start_pen_xy
    if theory_engine is None:
        theory_engine = TheoryPriorEngine()

    bbox = [float(v) for v in obj["bbox_xywh"]]
    bx, by, bw, bh = bbox[0], bbox[1], max(10.0, bbox[2]), max(10.0, bbox[3])
    diag = math.hypot(bw, bh)
    otype = obj["object_type"]
    lock_direction = lock_direction_override or (otype in ("hair_clump", "hair_group", "hair_braid"))

    remaining = {p["stroke_id"]: dict(p) for p in primitives}
    per_stroke_locked: set[str] = set()
    if not lock_direction_override:
        for sid, p in list(remaining.items()):
            pts = p.get("points_xy", [])
            if len(pts) < 2 or p.get("primitive_type") not in ("VariableWidthStroke", "CurveStroke"):
                continue
            # Skip closed rings so closed contours are never unnecessarily flipped
            if math.hypot(float(pts[-1][0]) - float(pts[0][0]), float(pts[-1][1]) - float(pts[0][1])) < 2.5:
                continue
            fvec = theory_engine.stroke_directional_vector(p, otype, bbox)
            if fvec is None:
                continue
            dx = float(pts[-1][0]) - float(pts[0][0])
            dy = float(pts[-1][1]) - float(pts[0][1])
            if math.hypot(dx, dy) > 1e-4 and (dx * fvec[0] + dy * fvec[1]) < 0.0:
                p_copy = dict(p)
                p_copy["points_xy"] = list(reversed(pts))
                if "widths_px" in p_copy:
                    p_copy["widths_px"] = list(reversed(p_copy["widths_px"]))
                if "darkness" in p_copy:
                    p_copy["darkness"] = list(reversed(p_copy["darkness"]))
                remaining[sid] = p_copy
            per_stroke_locked.add(sid)

    intrinsic = {
        sid: theory_engine.stroke_Intrinsic_priority_cost(p, otype, bbox)
        for sid, p in remaining.items()
    }
    prerequisites: dict[str, set[str]] = {}
    for before, after in precedence_pairs or ():
        if before != after and before in remaining and after in remaining:
            prerequisites.setdefault(after, set()).add(before)

    def _cell_3x3(x: float, y: float) -> int:
        cx = int(np.clip(math.floor(((x - bx) / bw) * 3.0), 0, 2))
        cy = int(np.clip(math.floor(((y - by) / bh) * 3.0), 0, 2))
        return cy * 3 + cx

    ordered: list[dict[str, Any]] = []
    cur_x, cur_y = start_pen_xy
    cur_cell = _cell_3x3(cur_x, cur_y)

    while remaining:
        best_sid = None
        best_flip = False
        best_cost = float("inf")

        open_ids = remaining.keys()
        ready = [sid for sid in remaining if prerequisites.get(sid, set()).isdisjoint(open_ids)]
        for sid in ready or remaining:
            p = remaining[sid]
            # Cyclic observations carry uncertain order. Break the cycle by choosing the
            # fewest unmet predecessors, without skipping any visible stroke.
            dep_penalty = 1.25 * len(prerequisites.get(sid, set()) & open_ids)

            pts = p.get("points_xy", [])
            if not pts:
                cost = intrinsic[sid] + dep_penalty
                if cost < best_cost:
                    best_cost, best_sid, best_flip = cost, sid, False
                continue

            x0, y0 = float(pts[0][0]), float(pts[0][1])
            x1, y1 = float(pts[-1][0]), float(pts[-1][1])

            dist_fwd_px = math.hypot(x0 - cur_x, y0 - cur_y)
            d_fwd = dist_fwd_px / diag
            # Human local spatial-focus continuation: finish adjacent curve/clump before jumping away
            local_fwd = -0.45 if dist_fwd_px <= 18.0 else (-0.18 if dist_fwd_px <= 36.0 else 0.0)
            # Slight right-handed left->right, top->bottom ergonomic bias (LineDrawer Sec 3.4)
            ergo_fwd = 0.06 * ((x0 - bx) / bw) + 0.08 * ((y0 - by) / bh)

            markov_cost = 0.0
            if markov_3x3 and len(markov_3x3) == 9:
                next_c = _cell_3x3(x0, y0)
                prob = max(0.02, float(markov_3x3[cur_cell][next_c]))
                markov_cost = -0.10 * math.log(prob)

            c_fwd = intrinsic[sid] + dep_penalty + 1.65 * d_fwd + local_fwd + ergo_fwd + markov_cost
            if c_fwd < best_cost:
                best_cost, best_sid, best_flip = c_fwd, sid, False

            if not lock_direction and sid not in per_stroke_locked and len(pts) >= 2 and p["primitive_type"] in ("VariableWidthStroke", "CurveStroke"):
                dist_rev_px = math.hypot(x1 - cur_x, y1 - cur_y)
                d_rev = dist_rev_px / diag
                local_rev = -0.45 if dist_rev_px <= 18.0 else (-0.18 if dist_rev_px <= 36.0 else 0.0)
                c_rev = intrinsic[sid] + dep_penalty + 1.65 * d_rev + local_rev + ergo_fwd + markov_cost + 0.03
                if c_rev < best_cost:
                    best_cost, best_sid, best_flip = c_rev, sid, True

        chosen = remaining.pop(best_sid)
        if best_flip:
            chosen = dict(chosen)
            chosen["points_xy"] = list(reversed(chosen["points_xy"]))
            if "widths_px" in chosen:
                chosen["widths_px"] = list(reversed(chosen["widths_px"]))
            if "darkness" in chosen:
                chosen["darkness"] = list(reversed(chosen["darkness"]))
            if chosen.get("estimated_pressure_prior"):
                chosen["estimated_pressure_prior"] = list(reversed(chosen["estimated_pressure_prior"]))

        pts_c = chosen.get("points_xy", [])
        if pts_c:
            cur_x, cur_y = float(pts_c[-1][0]), float(pts_c[-1][1])
            cur_cell = _cell_3x3(cur_x, cur_y)
        ordered.append(chosen)

    return ordered, (cur_x, cur_y)
