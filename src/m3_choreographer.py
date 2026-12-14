"""M3 Hierarchical Task Network (HTN) Skill-Binding Compiler & Closed-Loop Optimizer (Spec Section 8).

Upgrades over baseline:
1. Full 11-primitive PDL execution across all 4 stages (`structure_draft`, `lineart`, `shading_wash`, `refinement`),
   including `FIT_HEAD_ELLIPSOID_25D`, `FIT_HAND_JOINT_BLOCKS`, `BUILD_HAIR_FLOW_GUIDE`, and
   `CLEAN_HIGHLIGHT_OR_OVERSHOOT`!
2. Enforces `requires`, `produces`, `conditions`, `constraints`, and cross-stage skill composition with genuine
   runtime state progression (only granting `produces` when concrete steps execute).
3. Orders strokes via LineDrawer `SP(s_t, s_{t+1})` + C++17 T-junction 2.1D occlusion precedence
   (`precedence_edges: [bar -> stem]`) + V2-compatible `TheoryPriorEngine`.
4. Scale-normalized forward rollout & normal-residual subpixel alignment in `E_full`.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.compiler.primitive_ops import (
    op_draw_curve,
    op_fill_shape,
    op_soft_wash,
    op_verify_region,
)
from src.contracts import (
    load_operation_registry,
    validate_and_partition_artist_skills,
    validate_drawing_plan_ir,
)
from src.m4_pure_pencil_renderer import render_plan_pure_pencil
from src.runtime.closed_loop import op_clean_overshoot, synthesize_closed_loop_corrections
from src.semantic_graph.structure_proxies import (
    build_hair_arch_guide,
    fit_hand_joint_proxy,
    fit_head_ellipsoid_proxy,
)
from src.skill_dsl.conditions import conditions_match
from src.skill_dsl.executor import (
    cleanup_guard_bbox,
    match_primitives_for_skill_step,
    order_strokes_human_ergonomic,
    orient_primitives_by_skill_step,
)
from src.skill_dsl.theory_prior_interface import TheoryPriorEngine


def _constant_motor_points(points_xy: list[list[float]], fixed_pressure: float = 0.48) -> list[dict[str, float]]:
    """Naive constant-speed, constant-pressure trajectory for Baseline A_raw / B_struct."""
    out: list[dict[str, float]] = []
    cum_t = 0.0
    for idx, pt in enumerate(points_xy):
        if idx > 0:
            seg = math.hypot(pt[0] - points_xy[idx - 1][0], pt[1] - points_xy[idx - 1][1])
            cum_t += (seg / 300.0) * 1000.0 + 4.0
        out.append(
            {
                "x": round(float(pt[0]), 3),
                "y": round(float(pt[1]), 3),
                "pressure": round(float(fixed_pressure), 4),
                "t_ms": round(cum_t, 2),
            }
        )
    return out


def _bound_steps(
    skill: dict,
    by_id: dict[str, dict],
    observations: dict,
    predicates: set[str],
    object_id: str,
    gaps: list[dict],
    budget: list[int],
):
    """Expand validated same-object PDL substeps and grant `produces` only when concrete steps execute."""
    executed_count = [0]

    def _mark_executed() -> None:
        executed_count[0] += 1

    for index, step in enumerate(skill["steps"]):
        if budget[0] <= 0:
            raise ValueError(f"Expanded PDL step budget exceeded for {object_id}")
        budget[0] -= 1
        if step["op"] != "CALL_SUBSKILL":
            yield skill, index, step, _mark_executed
            continue
        child = by_id.get(step.get("target", ""))
        if (
            child is None
            or child["lifecycle_state"] in ("REJECTED", "DEPRECATED")
            or not set(child.get("requires", [])).issubset(predicates)
            or not conditions_match(child, observations)
        ):
            gaps.append(
                {
                    "skill_id": skill["skill_id"],
                    "object_id": object_id,
                    "target": step.get("target", ""),
                    "reason": "SUBSKILL_GUARD_UNSATISFIED",
                }
            )
            continue
        child_before = len(predicates)
        for sub_sk, sub_idx, sub_step, sub_mark in _bound_steps(
            child, by_id, observations, predicates, object_id, gaps, budget
        ):
            def _chained_mark(_sm=sub_mark) -> None:
                _sm()
                executed_count[0] += 1

            yield sub_sk, sub_idx, sub_step, _chained_mark
        if len(predicates) > child_before:
            executed_count[0] += 1

    if executed_count[0] > 0:
        predicates.update(skill.get("produces", []))


def _find_matching_skill(
    observations: dict,
    skills: list[dict[str, Any]],
    satisfied_predicates: set[str],
    preferred_artist_id: str | None = None,
    allowed_stages: set[str] | None = None,
) -> dict[str, Any] | None:
    candidates: list[dict[str, Any]] = []
    for sk in skills:
        if sk["lifecycle_state"] in ("REJECTED", "DEPRECATED"):
            continue
        if sk["scope"]["object_type"] != observations["object_type"]:
            continue
        if allowed_stages is not None and sk["scope"].get("stage", "lineart") not in allowed_stages:
            continue
        if preferred_artist_id and sk["scope"].get("artist_id") not in (None, preferred_artist_id):
            continue
        reqs = set(sk.get("requires", []))
        if reqs.issubset(satisfied_predicates) and conditions_match(sk, observations):
            candidates.append(sk)
    if not candidates:
        return None
    if preferred_artist_id:
        for sk in candidates:
            if sk["scope"].get("artist_id") == preferred_artist_id:
                return sk
    return candidates[0]


def _record_unmatched_skill_gaps(
    observations: dict,
    oid: str,
    root_skills: list[dict[str, Any]],
    satisfied_predicates: set[str],
    preferred_artist_id: str | None,
    allowed_stages: set[str],
    binding_gaps: list[dict[str, str]],
) -> None:
    otype = observations["object_type"]
    for skill in root_skills:
        if skill["lifecycle_state"] in ("REJECTED", "DEPRECATED"):
            continue
        if skill["scope"]["object_type"] != otype:
            continue
        if skill["scope"].get("stage", "lineart") not in allowed_stages:
            continue
        if preferred_artist_id and skill["scope"].get("artist_id") != preferred_artist_id:
            continue
        missing = sorted(set(skill.get("requires", [])) - satisfied_predicates)
        reason = (
            "UNVERIFIED_PRECONDITIONS:" + ",".join(missing)
            if missing
            else ("CONDITIONS_NOT_SATISFIED" if not conditions_match(skill, observations) else None)
        )
        if reason:
            binding_gaps.append(
                {"skill_id": skill["skill_id"], "object_id": oid, "target": "$object", "reason": reason}
            )


def _apply_action_constraints(act: dict[str, Any], constraints: set[str], stage: str) -> None:
    if "light_construction_pressure" in constraints and stage == "structure_draft":
        for pt in act.get("points") or []:
            pt["pressure"] = round(min(0.36, float(pt["pressure"])), 4)
    if "bounded_brush_width" in constraints and act.get("brush_ref") != "watercolor_wash_soft":
        if act.get("size_px") is not None:
            act["size_px"] = round(min(4.8, float(act["size_px"])), 3)


def _emit_primitive_action(
    seq_idx: int,
    prim: dict[str, Any],
    layer: str,
    stage: str,
    prev_aid: str,
    use_kinematic_motor: bool,
    motor_override: str | None,
    brush_override: str | None,
    skill_ref: str | None,
    brush_profile: dict[str, Any] | None,
    pressure_gain: float = 1.0,
    size_scale: float = 1.0,
    learned_motor_binding: dict[str, Any] | None = None,
    step_kinematics: dict[str, Any] | None = None,
    geometry_role: str = "target",
    constraints: set[str] | None = None,
    theory_engine: TheoryPriorEngine | None = None,
    obj: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], int, str]:
    aid = f"S{seq_idx:06d}"
    seq_idx += 1
    ptype = prim["primitive_type"]
    oid = prim["object_id"]
    reqs = [prev_aid] if prev_aid else []
    binding = {"geometry_ref": prim["stroke_id"], "geometry_role": geometry_role}
    cset = set(constraints or set())
    eff_kinematics = dict(step_kinematics) if step_kinematics else {}
    eff_pressure_gain = float(pressure_gain)
    eff_brush_override = brush_override

    if theory_engine is not None and obj is not None:
        tmod = theory_engine.stroke_execution_modifiers(prim, obj["object_type"], obj["bbox_xywh"])
        if tmod:
            for k, v in tmod.get("kinematics", {}).items():
                eff_kinematics.setdefault(k, v)
            eff_pressure_gain *= float(tmod.get("pressure_scale", 1.0))
            if eff_brush_override is None and tmod.get("brush_override"):
                eff_brush_override = tmod["brush_override"]
            cset.update(tmod.get("constraints", set()))

    if ptype == "FilledShape":
        act = op_fill_shape(
            action_id=aid,
            object_id=oid,
            polygon_xy=prim["polygon_xy"],
            color_srgb_u8=prim.get("color_srgb_u8", [24, 22, 22]),
            opacity=min(0.96, float(np.mean(prim.get("darkness", [0.85]))) * eff_pressure_gain),
            layer=layer,
            requires=reqs,
            skill_ref=skill_ref,
        )
        act.update(binding, stage=stage)
        return act, seq_idx, aid

    if ptype == "SoftBrushStroke":
        mean_w = float(np.mean(prim.get("widths_px", [6.0]))) * size_scale
        d_vals = [min(0.85, float(v) * eff_pressure_gain) for v in prim.get("darkness", [0.35])]
        act = op_soft_wash(
            action_id=aid,
            object_id=oid,
            polyline_xy=prim["points_xy"],
            color_srgb_u8=prim.get("color_srgb_u8", [150, 130, 175]),
            size_px=mean_w,
            layer=layer,
            requires=reqs,
            skill_ref=skill_ref,
            darkness_vals=d_vals,
        )
        act.update(binding, stage=stage)
        return act, seq_idx, aid

    role = prim.get("role", "primary_contour")
    mean_d = float(np.mean(prim.get("darkness", [0.4])))
    default_brush = (
        "pencil_4b_dark"
        if mean_d > 0.50
        else ("pencil_hatch_fine" if role == "hatching_shade" else "pencil_hb_calibrated")
    )
    bref = eff_brush_override or default_brush
    mname = motor_override or ("quick_hatch" if role == "hatching_shade" else "contour_precise")
    scaled_widths = [float(w) * size_scale for w in prim.get("widths_px", [2.2])]
    mean_w = float(np.mean(scaled_widths)) if scaled_widths else 2.2

    if use_kinematic_motor:
        act = op_draw_curve(
            action_id=aid,
            object_id=oid,
            polyline_xy=prim["points_xy"],
            widths_px=scaled_widths,
            darkness=prim.get("darkness"),
            layer=layer,
            brush_ref=bref,
            motor_name=mname,
            stage=stage,
            requires=reqs,
            skill_ref=skill_ref,
            brush_profile=brush_profile,
            pressure_gain=eff_pressure_gain,
            size_px=mean_w,
            color_srgb_u8=prim.get("color_srgb_u8"),
            learned_motor_binding=learned_motor_binding,
            step_kinematics=eff_kinematics or None,
        )
    else:
        act = {
            "action_id": aid,
            "op": "DRAW_STROKE",
            "object_id": oid,
            "skill_ref": None,
            "stage": stage,
            "layer": layer,
            "brush_ref": "pencil_hb_calibrated",
            "size_px": round(max(1.2, mean_w * 1.15), 3),
            "color_srgb_u8": prim.get("color_srgb_u8", [32, 30, 30]),
            "points": _constant_motor_points(prim["points_xy"], fixed_pressure=0.45),
            "requires": reqs,
        }
    _apply_action_constraints(act, cset, stage)
    act.update(binding)
    return act, seq_idx, aid


def _topological_object_order(
    objects: list[dict[str, Any]],
    precedence_pairs: set[tuple[str, str]] | None = None,
    prim_by_id: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Compute causal anatomical & 2.1D cross-object T-junction occlusion-aware object drawing order."""
    import heapq

    obj_priority = {
        "head": 1,
        "eye": 2,
        "iris_pupil": 2,
        "eyebrow": 3,
        "nose": 3,
        "mouth": 3,
        "eyewear_glasses": 4,
        "hair_clump": 5,
        "hair_group": 6,
        "hair_ribbon": 7,
        "hand": 8,
        "hair_braid": 9,
        "attire_collar": 10,
        "character": 11,
    }
    base_rank = {
        o["object_id"]: (obj_priority.get(o["object_type"], 15), float(o["bbox_xywh"][0]), o["object_id"])
        for o in objects
    }
    if not precedence_pairs or not prim_by_id:
        return sorted(objects, key=lambda o: base_rank[o["object_id"]])

    parent_remap = {
        o["object_id"]: o["parent_id"]
        for o in objects
        if o["object_type"] == "iris_pupil" and o.get("parent_id")
    }
    valid_ids = {o["object_id"] for o in objects}
    votes: dict[tuple[str, str], int] = {}
    for b_sid, s_sid in precedence_pairs:
        bp = prim_by_id.get(b_sid)
        sp = prim_by_id.get(s_sid)
        if not bp or not sp:
            continue
        bo = parent_remap.get(bp["object_id"], bp["object_id"])
        so = parent_remap.get(sp["object_id"], sp["object_id"])
        if bo != so and bo in valid_ids and so in valid_ids:
            votes[(bo, so)] = votes.get((bo, so), 0) + 1

    candidates: list[tuple[int, int, str, str]] = []
    seen_unordered: set[tuple[str, str]] = set()
    for (u, v), fwd in votes.items():
        pair_key = (u, v) if u < v else (v, u)
        if pair_key in seen_unordered:
            continue
        seen_unordered.add(pair_key)
        rev = votes.get((v, u), 0)
        if fwd > rev:
            candidates.append((fwd - rev, fwd, u, v))
        elif rev > fwd:
            candidates.append((rev - fwd, rev, v, u))
    candidates.sort(key=lambda item: (-item[0], -item[1], base_rank[item[2]], base_rank[item[3]]))

    adj: dict[str, list[str]] = {o["object_id"]: [] for o in objects}
    indeg: dict[str, int] = {o["object_id"]: 0 for o in objects}

    def _reachable(src: str, dst: str) -> bool:
        stack = [src]
        visited: set[str] = set()
        while stack:
            cur = stack.pop()
            if cur == dst:
                return True
            if cur in visited:
                continue
            visited.add(cur)
            stack.extend(adj[cur])
        return False

    for _, _, u, v in candidates:
        if not _reachable(v, u):
            adj[u].append(v)
            indeg[v] += 1

    heap = [(*base_rank[oid], oid) for oid, deg in indeg.items() if deg == 0]
    heapq.heapify(heap)
    obj_by_id = {o["object_id"]: o for o in objects}
    ordered: list[dict[str, Any]] = []
    while heap:
        _, _, _, oid = heapq.heappop(heap)
        ordered.append(obj_by_id[oid])
        for nxt in adj[oid]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                heapq.heappush(heap, (*base_rank[nxt], nxt))
    if len(ordered) < len(objects):
        seen = {o["object_id"] for o in ordered}
        ordered.extend(sorted([o for o in objects if o["object_id"] not in seen], key=lambda o: base_rank[o["object_id"]]))
    return ordered


def _build_object_observations(
    obj: dict[str, Any],
    artwork_objects: list[dict[str, Any]],
    prims_by_obj: dict[str, list[dict[str, Any]]],
    precedence_pairs: set[tuple[str, str]],
    occlusion_ids: set[str],
    clumps: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    oid = obj["object_id"]
    otype = obj["object_type"]
    obj_prims = list(prims_by_obj.get(oid, []))
    if otype == "eye":
        for ch_obj in artwork_objects:
            if ch_obj.get("parent_id") == oid:
                obj_prims.extend(prims_by_obj.get(ch_obj["object_id"], []))

    obj_sids = {prim["stroke_id"] for prim in obj_prims}
    is_bar = any(b in obj_sids and s not in obj_sids for b, s in precedence_pairs)
    is_stem = any(s in obj_sids and b not in obj_sids for b, s in precedence_pairs)
    occ_role = "mixed" if (is_bar and is_stem) else ("occluder" if is_bar else ("occluded" if is_stem else "none"))
    mean_d_obs = (
        float(np.mean([float(np.mean(p.get("darkness", [0.0]))) for p in obj_prims])) if obj_prims else 0.0
    )
    mean_w_obs = (
        float(np.mean([float(np.mean(p.get("widths_px", [0.0]))) for p in obj_prims])) if obj_prims else 0.0
    )
    observations: dict[str, Any] = {
        "object_type": otype,
        "bbox_aspect": obj["bbox_xywh"][2] / max(obj["bbox_xywh"][3], 1),
        "stroke_count": len(obj_prims),
        "has_occlusion_edges": any(prim["stroke_id"] in occlusion_ids for prim in obj_prims),
        "mean_darkness": round(mean_d_obs, 4),
        "mean_width_px": round(mean_w_obs, 4),
        "has_chromatic_wash": any(p.get("primitive_type") == "SoftBrushStroke" for p in obj_prims),
        "has_hatching_shade": any(p.get("role") == "hatching_shade" for p in obj_prims),
        "occlusion_role": occ_role,
    }
    if oid in clumps:
        observations["boundary_status"] = clumps[oid].get("status", "UNOBSERVED")
    return obj_prims, observations


def _build_plan_with_gains(
    artwork_ir: dict[str, Any],
    stroke_graph: dict[str, Any],
    sketch_guides: dict[str, Any],
    skills: list[dict[str, Any]],
    brush_profile: dict[str, Any] | None,
    mode: str,
    object_gains: dict[str, tuple[float, float]],
    theory_engine: TheoryPriorEngine,
    preferred_artist_id: str | None = None,
    closed_loop_extra_actions: list[dict[str, Any]] | None = None,
    execution_mode: str = "legacy_reconstruct",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Deterministically compile Drawing Plan IR + runtime Drawing State IR snapshots."""
    cw = int(artwork_ir["canvas"]["width_px"])
    ch = int(artwork_ir["canvas"]["height_px"])
    paper_rgb = artwork_ir["canvas"].get("paper_rgb_u8", [248, 245, 238])
    job_id = f"{artwork_ir['job_id']}_{mode}"
    reg_postconditions = {
        op: set(meta.get("postconditions", []))
        for op, meta in load_operation_registry()["primitives"].items()
    }

    use_struct = mode in ("B_struct", "C_motor", "D_skill", "E_full")
    use_motor = mode in ("C_motor", "D_skill", "E_full")
    use_skill = mode in ("D_skill", "E_full")

    actions: list[dict[str, Any]] = []
    state_snapshots: list[dict[str, Any]] = []
    satisfied_predicates: set[str] = set()
    seq = 1

    aid_canvas = f"S{seq:06d}"
    seq += 1
    actions.append(
        {
            "action_id": aid_canvas,
            "op": "CREATE_CANVAS",
            "stage": "layout",
            "requires": [],
        }
    )
    last_aid = aid_canvas
    satisfied_predicates.add("canvas_initialized")

    all_prims = stroke_graph["primitives"]
    prim_by_id = {p["stroke_id"]: p for p in all_prims}
    clumps = {item["object_id"]: item for item in stroke_graph.get("hair_clumps", [])}
    prims_by_obj: dict[str, list[dict[str, Any]]] = {}
    for p in all_prims:
        prims_by_obj.setdefault(p["object_id"], []).append(p)

    precedence_pairs: set[tuple[str, str]] = {
        (pair[0], pair[1]) for pair in stroke_graph.get("precedence_edges", []) if len(pair) == 2
    }
    emitted_strokes: set[str] = set()
    binding_gaps: list[dict[str, str]] = []

    if not use_struct:
        aid_lyr = f"S{seq:06d}"
        seq += 1
        actions.append(
            {
                "action_id": aid_lyr,
                "op": "CREATE_LAYER",
                "layer": "raw_single_layer",
                "blend_mode": "multiply",
                "opacity": 1.0,
                "stage": "lineart",
                "requires": [last_aid],
            }
        )
        last_aid = aid_lyr

        raw_sorted = sorted(
            all_prims,
            key=lambda p: (p["points_xy"][0][1] if p.get("points_xy") else 0.0),
        )
        for prim in raw_sorted:
            act, seq, last_aid = _emit_primitive_action(
                seq,
                prim,
                layer="raw_single_layer",
                stage="lineart",
                prev_aid=last_aid,
                use_kinematic_motor=False,
                motor_override=None,
                brush_override=None,
                skill_ref=None,
                brush_profile=None,
            )
            actions.append(act)
    else:
        for lname, op_val, stg in [
            ("sketch_guides", 0.56, "structure_draft"),
            ("shading_wash", 0.96, "shading_wash"),
            ("main_lineart", 1.00, "lineart"),
        ]:
            aid_l = f"S{seq:06d}"
            seq += 1
            actions.append(
                {
                    "action_id": aid_l,
                    "op": "CREATE_LAYER",
                    "layer": lname,
                    "blend_mode": "multiply",
                    "opacity": op_val,
                    "stage": stg,
                    "requires": [last_aid],
                }
            )
            last_aid = aid_l
        satisfied_predicates.add("layer_selected")

        slots_all = stroke_graph.get("object_slots", {})
        by_skill_id = {skill["skill_id"]: skill for skill in skills}
        nested_ids = {step.get("target") for skill in skills for step in skill["steps"] if step["op"] == "CALL_SUBSKILL"}
        root_skills = [skill for skill in skills if skill["skill_id"] not in nested_ids]
        occlusion_ids = {sid for pair in precedence_pairs for sid in pair}

        head_ref_cx: float | None = None
        resolved_head_proxy: dict[str, Any] | None = None
        for obj_cand in artwork_ir["objects"]:
            if obj_cand["object_type"] == "head":
                bx_h, _, bw_h, _ = [float(v) for v in obj_cand["bbox_xywh"]]
                head_ref_cx = bx_h + 0.5 * bw_h
                if obj_cand.get("structural_proxy"):
                    resolved_head_proxy = obj_cand["structural_proxy"]
                break

        pen_xy = (0.5 * cw, 0.25 * ch)
        emitted_guide_objects: set[str] = set()
        guide_actions_by_obj: dict[str, list[dict[str, Any]]] = {}
        no_restroke_objects: set[str] = set()
        deferred_shading_prims: list[tuple[dict[str, Any], str | None, dict | None, dict, set[str]]] = []
        deferred_restrokes: list[tuple[dict[str, Any], str | None, dict[str, Any] | None, dict[str, Any] | None, set[str]]] = []
        deferred_cleanups: list[tuple[str, list[float], str | None, str]] = []
        scheduled_cleanup_keys: set[tuple[str, str, tuple[float, ...]]] = set()

        def _schedule_cleanup(
            oid_c: str, bbox_c: list[float], sref_c: str | None, check_c: str, *, step: dict[str, Any] | None = None,
        ) -> bool:
            if step is not None:
                try:
                    bbox_c = cleanup_guard_bbox(step, bbox_c)
                except ValueError:
                    binding_gaps.append({
                        "skill_id": sref_c, "object_id": oid_c, "target": step.get("target", ""),
                        "reason": "UNSUPPORTED_CLEANUP_PREDICATE",
                    })
                    return False
            key = (oid_c, check_c, tuple(bbox_c))
            if key not in scheduled_cleanup_keys:
                scheduled_cleanup_keys.add(key)
                deferred_cleanups.append((oid_c, bbox_c, sref_c, check_c))
            return True

        def _emit_guide_polylines(
            oid_g: str,
            polylines: list[list[list[float]]],
            sref_g: str | None,
            bref_g: str = "pencil_2h_guide",
            mname_g: str = "structural_light",
            motor_bind_g: dict[str, Any] | None = None,
            constraints_g: set[str] | None = None,
        ) -> int:
            nonlocal seq, last_aid, pen_xy
            emitted_cnt = 0
            cset_g = constraints_g or set()
            for pts_g in polylines:
                if len(pts_g) < 2:
                    continue
                aid_g = f"S{seq:06d}"
                seq += 1
                if use_motor:
                    g_act = op_draw_curve(
                        action_id=aid_g,
                        object_id=oid_g,
                        polyline_xy=pts_g,
                        widths_px=[1.4] * len(pts_g),
                        darkness=[0.20] * len(pts_g),
                        layer="sketch_guides",
                        brush_ref=bref_g,
                        motor_name=mname_g,
                        stage="structure_draft",
                        requires=[last_aid],
                        skill_ref=sref_g,
                        brush_profile=brush_profile,
                        size_px=1.4,
                        color_srgb_u8=[92, 96, 108],
                        learned_motor_binding=motor_bind_g,
                    )
                else:
                    g_act = {
                        "action_id": aid_g,
                        "op": "DRAW_STROKE",
                        "object_id": oid_g,
                        "skill_ref": None,
                        "stage": "structure_draft",
                        "layer": "sketch_guides",
                        "brush_ref": "pencil_2h_guide",
                        "size_px": 1.5,
                        "color_srgb_u8": [92, 96, 108],
                        "points": _constant_motor_points(pts_g, fixed_pressure=0.22),
                        "requires": [last_aid],
                    }
                _apply_action_constraints(g_act, cset_g, "structure_draft")
                g_act["geometry_role"] = "structure_guide"
                actions.append(g_act)
                guide_actions_by_obj.setdefault(oid_g, []).append(g_act)
                last_aid = aid_g
                pen_xy = (float(pts_g[-1][0]), float(pts_g[-1][1]))
                emitted_cnt += 1
            if emitted_cnt > 0:
                emitted_guide_objects.add(oid_g)
            return emitted_cnt

        def _execute_structure_primitive(
            sop: str,
            obj_s: dict[str, Any],
            sref_s: str,
            step_s: dict[str, Any],
            motor_bind_s: dict[str, Any] | None,
            constraints_s: set[str],
        ) -> bool:
            nonlocal resolved_head_proxy
            oid_s = obj_s["object_id"]
            otype_s = obj_s["object_type"]
            bref_s = step_s.get("brush_ref") or "pencil_2h_guide"
            mname_s = step_s.get("motor") or "structural_light"

            if sop == "FIT_HEAD_ELLIPSOID_25D":
                if otype_s != "head":
                    binding_gaps.append(
                        {"skill_id": sref_s, "object_id": oid_s, "target": "$object", "reason": "INCOMPATIBLE_OBJECT_FOR_HEAD_PROXY"}
                    )
                    return False
                proxy = obj_s.get("structural_proxy") or fit_head_ellipsoid_proxy(obj_s, canvas_wh=(cw, ch))["best_proxy"]
                resolved_head_proxy = proxy
                if oid_s in emitted_guide_objects:
                    for existing_g in guide_actions_by_obj.get(oid_s, []):
                        existing_g["skill_ref"] = sref_s
                else:
                    _emit_guide_polylines(
                        oid_s, proxy.get("guide_polylines", []), sref_s, bref_s, mname_s, motor_bind_s, constraints_s
                    )
                satisfied_predicates.update(reg_postconditions.get(sop, {"head_structure_ready"}))
                return True

            if sop == "FIT_HAND_JOINT_BLOCKS":
                if otype_s != "hand":
                    binding_gaps.append(
                        {"skill_id": sref_s, "object_id": oid_s, "target": "$object", "reason": "INCOMPATIBLE_OBJECT_FOR_HAND_PROXY"}
                    )
                    return False
                proxy = obj_s.get("structural_proxy") or fit_hand_joint_proxy(
                    obj_s, reference_cx=head_ref_cx, canvas_wh=(cw, ch)
                )["best_proxy"]
                if oid_s in emitted_guide_objects:
                    for existing_g in guide_actions_by_obj.get(oid_s, []):
                        existing_g["skill_ref"] = sref_s
                else:
                    _emit_guide_polylines(
                        oid_s, proxy.get("guide_polylines", []), sref_s, bref_s, mname_s, motor_bind_s, constraints_s
                    )
                satisfied_predicates.update(reg_postconditions.get(sop, {"hand_structure_ready"}))
                return True

            if sop == "BUILD_HAIR_FLOW_GUIDE":
                if otype_s not in ("hair_group", "hair_clump", "hair_braid"):
                    binding_gaps.append(
                        {"skill_id": sref_s, "object_id": oid_s, "target": "$object", "reason": "INCOMPATIBLE_OBJECT_FOR_HAIR_GUIDE"}
                    )
                    return False
                if "head_structure_ready" not in satisfied_predicates:
                    binding_gaps.append(
                        {
                            "skill_id": sref_s,
                            "object_id": oid_s,
                            "target": step_s.get("target", "$object"),
                            "reason": "UNVERIFIED_PRECONDITIONS:head_structure_ready",
                        }
                    )
                    return False
                head_ref = resolved_head_proxy or {
                    "parameters": {
                        "center_xy": [
                            float(obj_s["bbox_xywh"][0]) + 0.5 * float(obj_s["bbox_xywh"][2]),
                            float(obj_s["bbox_xywh"][1]) + 0.42 * float(obj_s["bbox_xywh"][3]),
                        ],
                        "rx_px": 0.36 * float(obj_s["bbox_xywh"][2]),
                        "ry_px": 0.34 * float(obj_s["bbox_xywh"][3]),
                    }
                }
                proxy = obj_s.get("structural_proxy") or build_hair_arch_guide(obj_s, head_ref)["best_proxy"]
                if oid_s in emitted_guide_objects:
                    for existing_g in guide_actions_by_obj.get(oid_s, []):
                        existing_g["skill_ref"] = sref_s
                else:
                    _emit_guide_polylines(
                        oid_s, proxy.get("guide_polylines", []), sref_s, bref_s, mname_s, motor_bind_s, constraints_s
                    )
                satisfied_predicates.update(reg_postconditions.get(sop, {"hair_flow_ready"}))
                return True

            return False

        # Stage 1 & 2: Progressive 2.5D structural construction draft on `sketch_guides`
        struct_stage_order = {"head": 0, "hand": 1, "hair_group": 2, "hair_clump": 3, "hair_braid": 4}
        struct_objects = sorted(
            artwork_ir["objects"],
            key=lambda o: (struct_stage_order.get(o["object_type"], 10), o["object_id"]),
        )
        guides_by_obj: dict[str, list[list[list[float]]]] = {}
        for g in sketch_guides.get("guides", []):
            pts_g = g.get("points_xy", [])
            if len(pts_g) >= 2:
                guides_by_obj.setdefault(g["object_id"], []).append(pts_g)

        for obj in struct_objects:
            oid = obj["object_id"]
            otype = obj["object_type"]
            _, obs_struct = _build_object_observations(
                obj, artwork_ir["objects"], prims_by_obj, precedence_pairs, occlusion_ids, clumps
            )
            struct_skill = (
                _find_matching_skill(
                    obs_struct,
                    root_skills,
                    satisfied_predicates,
                    preferred_artist_id=preferred_artist_id,
                    allowed_stages={"structure_draft"},
                )
                if use_skill
                else None
            )
            if struct_skill is not None:
                cset_st = set(struct_skill.get("constraints", []))
                if "single_pass_no_restroke" in cset_st:
                    no_restroke_objects.add(oid)
                if {"protect_specular_highlights", "protect_highlights"} & cset_st:
                    _schedule_cleanup(oid, obj["bbox_xywh"], struct_skill["skill_id"], "highlight_and_margin_overshoot_guard")
                for src_sk, st_idx, st_step, mark_exec in _bound_steps(
                    struct_skill, by_skill_id, obs_struct, satisfied_predicates, oid, binding_gaps, [128]
                ):
                    sop_st = st_step["op"]
                    sref_st = src_sk["skill_id"]
                    mbind_st = src_sk.get("learned_motor_binding")
                    sub_cset = set(src_sk.get("constraints", [])) | cset_st
                    if sop_st in ("FIT_HEAD_ELLIPSOID_25D", "FIT_HAND_JOINT_BLOCKS", "BUILD_HAIR_FLOW_GUIDE"):
                        if _execute_structure_primitive(sop_st, obj, sref_st, st_step, mbind_st, sub_cset):
                            mark_exec()
                    elif sop_st == "VERIFY":
                        aid_v = f"S{seq:06d}"
                        seq += 1
                        v_act = op_verify_region(
                            action_id=aid_v,
                            object_id=oid,
                            check_name=st_step.get("check", "structure_check"),
                            bbox_xywh=obj["bbox_xywh"],
                            stage="structure_draft",
                            requires=[last_aid],
                        )
                        v_act["skill_ref"] = sref_st
                        actions.append(v_act)
                        last_aid = aid_v
                        satisfied_predicates.add("region_verified")
                        mark_exec()
                    elif sop_st == "CLEAN_HIGHLIGHT_OR_OVERSHOOT":
                        if _schedule_cleanup(
                            oid, obj["bbox_xywh"], sref_st, st_step.get("check", "highlight_and_margin_overshoot_guard"),
                            step=st_step,
                        ):
                            mark_exec()
                    else:
                        binding_gaps.append(
                            {
                                "skill_id": sref_st,
                                "object_id": oid,
                                "target": st_step.get("target", ""),
                                "reason": f"UNSUPPORTED_STAGE_OPERATION:{sop_st}",
                            }
                        )
            else:
                if use_skill:
                    _record_unmatched_skill_gaps(
                        obs_struct,
                        oid,
                        root_skills,
                        satisfied_predicates,
                        preferred_artist_id,
                        {"structure_draft"},
                        binding_gaps,
                    )
                if oid in guides_by_obj and oid not in emitted_guide_objects:
                    default_sref = "head_25d_construction_v1" if (use_skill and otype == "head") else None
                    n_em = _emit_guide_polylines(oid, guides_by_obj[oid], default_sref)
                    if n_em > 0:
                        if otype == "head":
                            satisfied_predicates.add("head_structure_ready")
                        elif otype == "hand":
                            satisfied_predicates.add("hand_structure_ready")
                        elif otype == "hair_group" and "head_structure_ready" in satisfied_predicates:
                            satisfied_predicates.add("hair_flow_ready")

        # Emit any remaining orphan guides not tied to an object in struct_objects
        for g in sketch_guides.get("guides", []):
            g_oid = g["object_id"]
            pts_g = g.get("points_xy", [])
            if g_oid not in emitted_guide_objects and len(pts_g) >= 2:
                _emit_guide_polylines(g_oid, [pts_g], None)

        # Human Loomis construction draft pass (organic freehand cranium arcs, facial crosshairs,
        # overshot block-in strokes, and coarse rough silhouette sweeps on `sketch_guides`)!
        if execution_mode == "legacy_reconstruct" and use_motor and len(artwork_ir["objects"]) >= 2:
            def _freehand(pts_in: list[list[float]], seed_k: int, jitter: float = 1.35, overshoot: float = 0.05) -> list[list[float]]:
                if len(pts_in) < 2:
                    return pts_in
                pts = [list(map(float, p)) for p in pts_in]
                if overshoot > 0 and len(pts) >= 2:
                    dx0, dy0 = pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]
                    dx1, dy1 = pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1]
                    pts[0] = [pts[0][0] - dx0 * overshoot, pts[0][1] - dy0 * overshoot]
                    pts[-1] = [pts[-1][0] + dx1 * overshoot, pts[-1][1] + dy1 * overshoot]
                out_f = []
                n_p = len(pts)
                for idx_p, (px, py) in enumerate(pts):
                    u = idx_p / float(max(1, n_p - 1))
                    w_x = jitter * math.sin(2.0 * math.pi * (1.3 * u + 0.17 * seed_k))
                    w_y = jitter * math.cos(2.0 * math.pi * (1.1 * u + 0.23 * seed_k))
                    out_f.append([round(px + w_x, 2), round(py + w_y, 2)])
                return out_f

            head_objs = [o for o in artwork_ir["objects"] if o["object_type"] == "head"]
            if head_objs:
                ho = head_objs[0]
                hx, hy, hw, hh = [float(v) for v in ho["bbox_xywh"]]
                hcx = hx + 0.50 * hw
                r_cr = 0.44 * min(hw, hh)
                cr_cy = hy + 0.42 * hh
                # Two-pass organic searching cranium sweep (like a real artist finding the skull circle)
                cranium_p1 = [
                    [hcx + (r_cr * 1.02) * math.cos(2.0 * math.pi * k / 24.0),
                     cr_cy + (r_cr * 0.99) * math.sin(2.0 * math.pi * k / 24.0)]
                    for k in range(26)
                ]
                cranium_p2 = [
                    [hcx + (r_cr * 0.98) * math.cos(2.0 * math.pi * (k + 3) / 24.0),
                     cr_cy + (r_cr * 1.01) * math.sin(2.0 * math.pi * (k + 3) / 24.0)]
                    for k in range(22)
                ]
                eye_objs = [o for o in artwork_ir["objects"] if o["object_type"] == "eye"]
                eye_y = (
                    sum(float(o["bbox_xywh"][1]) + 0.5 * float(o["bbox_xywh"][3]) for o in eye_objs) / len(eye_objs)
                    if eye_objs
                    else hy + 0.52 * hh
                )
                nose_objs = [o for o in artwork_ir["objects"] if o["object_type"] == "nose"]
                nose_y = (
                    float(nose_objs[0]["bbox_xywh"][1]) + 0.5 * float(nose_objs[0]["bbox_xywh"][3])
                    if nose_objs
                    else hy + 0.68 * hh
                )
                mouth_objs = [o for o in artwork_ir["objects"] if o["object_type"] == "mouth"]
                mouth_y = (
                    float(mouth_objs[0]["bbox_xywh"][1]) + 0.5 * float(mouth_objs[0]["bbox_xywh"][3])
                    if mouth_objs
                    else hy + 0.80 * hh
                )
                brow_y = max(hy + 0.15 * hh, eye_y - 0.12 * hh)
                chin_y = hy + 0.98 * hh
                # Split jawline into left cheek->chin and right cheek->chin (Hayashi apex pivot!)
                jaw_left = [[hcx - r_cr * 0.92, cr_cy + r_cr * 0.25], [hcx - 0.32 * hw, hy + 0.82 * hh], [hcx, chin_y]]
                jaw_right = [[hcx + r_cr * 0.92, cr_cy + r_cr * 0.25], [hcx + 0.32 * hw, hy + 0.82 * hh], [hcx, chin_y]]
                loomis_lines = [
                    _freehand(cranium_p1, 1, 1.5, 0.0),
                    _freehand(cranium_p2, 2, 1.8, 0.0),
                    _freehand([[hcx, hy + 0.03 * hh], [hcx, chin_y]], 3, 1.1, 0.05),
                    _freehand([[hx + 0.12 * hw, brow_y], [hx + 0.88 * hw, brow_y]], 4, 1.0, 0.06),
                    _freehand([[hx + 0.08 * hw, eye_y], [hx + 0.92 * hw, eye_y]], 5, 1.0, 0.06),
                    _freehand([[hx + 0.30 * hw, nose_y], [hx + 0.70 * hw, nose_y]], 6, 0.8, 0.06),
                    _freehand([[hx + 0.34 * hw, mouth_y], [hx + 0.66 * hw, mouth_y]], 7, 0.8, 0.06),
                    _freehand(jaw_left, 8, 1.4, 0.04),
                    _freehand(jaw_right, 9, 1.4, 0.04),
                ]
                _emit_guide_polylines(ho["object_id"], loomis_lines, "human_loomis_construction_draft")

            # Freehand 4-stroke overshot block-in for glasses & hands (never robotic closed rectangles)
            for idx_env, obj_env in enumerate(artwork_ir["objects"]):
                et = obj_env["object_type"]
                if et in ("eyewear_glasses", "hand"):
                    ex, ey, ew, eh = [float(v) for v in obj_env["bbox_xywh"]]
                    x0, x1 = ex + 0.06 * ew, ex + 0.94 * ew
                    y0, y1 = ey + 0.06 * eh, ey + 0.94 * eh
                    block_strokes = [
                        _freehand([[x0, y0], [x1, y0]], 20 + idx_env * 4, 1.3, 0.07),
                        _freehand([[x0, y1], [x1, y1]], 21 + idx_env * 4, 1.3, 0.07),
                        _freehand([[x0, y0], [x0, y1]], 22 + idx_env * 4, 1.3, 0.07),
                        _freehand([[x1, y0], [x1, y1]], 23 + idx_env * 4, 1.3, 0.07),
                    ]
                    _emit_guide_polylines(obj_env["object_id"], block_strokes, f"human_blockin_{et}")

            # Coarse low-frequency rough silhouette draft (top 2 longest contours per major object)
            draft_roles = {"head", "hair_group", "hair_clump", "hair_braid", "hand", "eyewear_glasses", "attire_collar"}
            for idx_d, obj_d in enumerate(artwork_ir["objects"]):
                if obj_d["object_type"] not in draft_roles:
                    continue
                d_prims = [
                    p for p in prims_by_obj.get(obj_d["object_id"], [])
                    if p.get("role") == "primary_contour" and len(p.get("points_xy", [])) >= 4
                ]
                def _plen(p: dict[str, Any]) -> float:
                    pts = p.get("points_xy", [])
                    return sum(math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]) for i in range(1, len(pts)))
                d_prims.sort(key=_plen, reverse=True)
                rough_polys = []
                for j_dp, dp in enumerate(d_prims[:2]):
                    if _plen(dp) < 42.0:
                        continue
                    pts = dp["points_xy"]
                    step_k = max(1, len(pts) // 7)
                    coarse = pts[::step_k]
                    if coarse[-1] != pts[-1]:
                        coarse.append(pts[-1])
                    if len(coarse) >= 2:
                        rough_polys.append(_freehand(coarse, 50 + idx_d * 3 + j_dp, 1.2, 0.03))
                if rough_polys:
                    _emit_guide_polylines(obj_d["object_id"], rough_polys, "human_rough_silhouette_draft")

        aid_ck_struct = f"S{seq:06d}"
        seq += 1
        actions.append(
            {
                "action_id": aid_ck_struct,
                "op": "CHECKPOINT",
                "stage": "structure_draft",
                "requires": [last_aid],
            }
        )
        last_aid = aid_ck_struct
        satisfied_predicates.add("structure_draft_ready")

        # Kneaded-eraser roll: lighten the rough construction draft to 16% before clean lineart!
        aid_lighten_draft = f"S{seq:06d}"
        seq += 1
        actions.append(
            {
                "action_id": aid_lighten_draft,
                "op": "SET_LAYER_OPACITY",
                "layer": "sketch_guides",
                "opacity": 0.16,
                "stage": "lineart",
                "requires": [last_aid],
            }
        )
        last_aid = aid_lighten_draft
        state_snapshots.append(
            {
                "schema_version": "1.0",
                "job_id": job_id,
                "seq_no": len(actions),
                "runtime_state": "CHECKPOINT",
                "current_stage": "structure_draft",
                "active_layer": "sketch_guides",
                "active_brush": "pencil_2h_guide",
                "satisfied_predicates": sorted(list(satisfied_predicates)),
                "committed_action_ids": [a["action_id"] for a in actions],
                "snapshot_path": None,
                "stage_error_tolerance": 0.25,
            }
        )

        ordered_objects = _topological_object_order(
            artwork_ir["objects"], precedence_pairs=precedence_pairs, prim_by_id=prim_by_id
        )

        # Stage 3: Lineart & Multi-stage execution
        for obj in ordered_objects:
            oid = obj["object_id"]
            otype = obj["object_type"]
            p_gain, sz_scale = object_gains.get(oid, (1.0, 1.0))
            obj_slots = slots_all.get(oid, {})
            obj_prims, observations = _build_object_observations(
                obj, artwork_ir["objects"], prims_by_obj, precedence_pairs, occlusion_ids, clumps
            )
            matched_skill = (
                _find_matching_skill(
                    observations,
                    root_skills,
                    satisfied_predicates,
                    preferred_artist_id=preferred_artist_id,
                    allowed_stages={"lineart", "multi_stage", "any"},
                )
                if use_skill
                else None
            )

            if matched_skill is not None:
                root_cset = set(matched_skill.get("constraints", []))
                if "single_pass_no_restroke" in root_cset:
                    no_restroke_objects.add(oid)
                if {"protect_specular_highlights", "protect_highlights"} & root_cset:
                    _schedule_cleanup(oid, obj["bbox_xywh"], matched_skill["skill_id"], "highlight_and_margin_overshoot_guard")

                for source_skill, step_index, step, mark_exec in _bound_steps(
                    matched_skill, by_skill_id, observations, satisfied_predicates, oid, binding_gaps, [256]
                ):
                    sref = source_skill["skill_id"]
                    motor_bind = source_skill.get("learned_motor_binding")
                    markov_grid = (motor_bind or {}).get("markov_3x3_grid")
                    step_cset = root_cset | set(source_skill.get("constraints", []))
                    if "single_pass_no_restroke" in step_cset:
                        no_restroke_objects.add(oid)
                    if {"protect_specular_highlights", "protect_highlights"} & step_cset:
                        _schedule_cleanup(oid, obj["bbox_xywh"], sref, "highlight_and_margin_overshoot_guard")

                    sop = step["op"]
                    if sop in ("FIT_HEAD_ELLIPSOID_25D", "FIT_HAND_JOINT_BLOCKS", "BUILD_HAIR_FLOW_GUIDE"):
                        if _execute_structure_primitive(sop, obj, sref, step, motor_bind, step_cset):
                            mark_exec()
                    elif sop in (
                        "DRAW_CURVE",
                        "DRAW_GROUP",
                        "DRAW_HATCHING_PATCH",
                        "APPLY_SOFT_WASH",
                        "FILL_SOLID_SHAPE",
                    ):
                        step_prims = match_primitives_for_skill_step(
                            step=step,
                            obj=obj,
                            obj_primitives=obj_prims,
                            legacy_slots=obj_slots,
                            already_emitted=emitted_strokes,
                            allow_revisit=False,
                        )
                        if sop == "FILL_SOLID_SHAPE":
                            step_prims = [p for p in step_prims if p["primitive_type"] == "FilledShape"]
                        elif sop == "APPLY_SOFT_WASH":
                            step_prims = [p for p in step_prims if p["primitive_type"] == "SoftBrushStroke"]
                        elif sop == "DRAW_HATCHING_PATCH":
                            step_prims = [p for p in step_prims if p["role"] == "hatching_shade"]
                        else:
                            step_prims = [
                                p for p in step_prims if p["primitive_type"] in ("CurveStroke", "VariableWidthStroke")
                            ]
                        if not step_prims:
                            binding_gaps.append(
                                {
                                    "skill_id": sref,
                                    "object_id": oid,
                                    "target": step.get("target", ""),
                                    "reason": f"NO_GEOMETRY_FOR_STEP_{step_index}",
                                }
                            )
                            continue

                        clump = clumps.get(oid, {})
                        if "monotonic_root_to_tip" in step_cset:
                            dir_vec = clump.get("direction_xy") or [0.0, 1.0]
                            step_prims = orient_primitives_by_skill_step(
                                step_prims, {"step_kinematics": {"preferred_direction_uv": dir_vec}}
                            )
                        elif step.get("target") in ("$object.left_boundary", "$object.right_boundary"):
                            direction = clump.get("direction_xy")
                            if direction:
                                step_prims = orient_primitives_by_skill_step(
                                    step_prims, {"step_kinematics": {"preferred_direction_uv": direction}}
                                )

                        step_kin = step.get("step_kinematics") or {}
                        has_explicit_dir = any(
                            step_kin.get(k) is not None
                            for k in ("preferred_direction_uv", "preferred_angle_deg", "hatch_angle_deg")
                        )
                        if (use_motor or "respect_occlusion_precedence" in step_cset) and len(step_prims) > 1:
                            step_prims, pen_xy = order_strokes_human_ergonomic(
                                step_prims,
                                obj=obj,
                                start_pen_xy=pen_xy,
                                theory_engine=theory_engine,
                                markov_3x3=markov_grid,
                                precedence_pairs=precedence_pairs,
                                lock_direction_override=(("monotonic_root_to_tip" in step_cset) or has_explicit_dir),
                            )

                        step_did_emit = False
                        for prim in step_prims:
                            sid = prim["stroke_id"]
                            if sid in emitted_strokes:
                                continue
                            emitted_strokes.add(sid)
                            step_did_emit = True
                            if prim["role"] in ("hatching_shade", "color_wash", "solid_fill"):
                                deferred_shading_prims.append((prim, sref, motor_bind, step, step_cset))
                                continue
                            act, seq, last_aid = _emit_primitive_action(
                                seq,
                                prim,
                                layer="main_lineart",
                                stage="lineart",
                                prev_aid=last_aid,
                                use_kinematic_motor=use_motor,
                                motor_override=step.get("motor"),
                                brush_override=step.get("brush_ref"),
                                skill_ref=sref,
                                brush_profile=brush_profile,
                                pressure_gain=p_gain,
                                size_scale=sz_scale,
                                learned_motor_binding=motor_bind,
                                step_kinematics=step.get("step_kinematics"),
                                constraints=step_cset,
                                theory_engine=theory_engine,
                                obj=obj,
                            )
                            actions.append(act)
                        if step_did_emit:
                            satisfied_predicates.update(reg_postconditions.get(sop, set()))
                            mark_exec()
                    elif sop == "RESTROKE_WEIGHT_ACCENT":
                        if oid in no_restroke_objects:
                            continue
                        re_prims = match_primitives_for_skill_step(
                            step=step,
                            obj=obj,
                            obj_primitives=obj_prims,
                            legacy_slots=obj_slots,
                            already_emitted=emitted_strokes,
                            allow_revisit=True,
                        )
                        heavy = [
                            p
                            for p in re_prims
                            if p.get("primitive_type") == "VariableWidthStroke"
                            and p.get("ribbon_kind", "medial") == "medial"
                            and float(np.mean(p.get("darkness", [0.0]))) >= 0.48
                        ][:4]
                        if heavy:
                            for hp in heavy:
                                deferred_restrokes.append(
                                    (hp, sref, motor_bind, step.get("step_kinematics"), step_cset)
                                )
                            mark_exec()
                    elif sop == "VERIFY":
                        aid_v = f"S{seq:06d}"
                        seq += 1
                        v_act = op_verify_region(
                            action_id=aid_v,
                            object_id=oid,
                            check_name=step.get("check", "region_check"),
                            bbox_xywh=obj["bbox_xywh"],
                            stage="lineart",
                            requires=[last_aid],
                        )
                        v_act["skill_ref"] = sref
                        actions.append(v_act)
                        last_aid = aid_v
                        satisfied_predicates.add("region_verified")
                        mark_exec()
                    elif sop == "CLEAN_HIGHLIGHT_OR_OVERSHOOT":
                        if _schedule_cleanup(
                            oid, obj["bbox_xywh"], sref, step.get("check", "highlight_and_margin_overshoot_guard"),
                            step=step,
                        ):
                            mark_exec()
                    else:
                        binding_gaps.append(
                            {
                                "skill_id": sref,
                                "object_id": oid,
                                "target": step.get("target", ""),
                                "reason": f"UNSUPPORTED_OPERATION:{sop}",
                            }
                        )

                rem_prims = [p for p in obj_prims if p["stroke_id"] not in emitted_strokes]
                if use_motor and len(rem_prims) > 1:
                    rem_prims, pen_xy = order_strokes_human_ergonomic(
                        rem_prims,
                        obj=obj,
                        start_pen_xy=pen_xy,
                        theory_engine=theory_engine,
                        markov_3x3=None,
                        precedence_pairs=precedence_pairs,
                    )
                for prim in rem_prims:
                    sid = prim["stroke_id"]
                    emitted_strokes.add(sid)
                    if prim["role"] in ("hatching_shade", "color_wash", "solid_fill"):
                        deferred_shading_prims.append((prim, None, None, {}, root_cset))
                        continue
                    act, seq, last_aid = _emit_primitive_action(
                        seq,
                        prim,
                        layer="main_lineart",
                        stage="lineart",
                        prev_aid=last_aid,
                        use_kinematic_motor=use_motor,
                        motor_override=None,
                        brush_override=None,
                        skill_ref=None,
                        brush_profile=brush_profile,
                        pressure_gain=p_gain,
                        size_scale=sz_scale,
                        constraints=root_cset,
                        theory_engine=theory_engine,
                        obj=obj,
                    )
                    actions.append(act)
            else:
                if use_skill:
                    _record_unmatched_skill_gaps(
                        observations,
                        oid,
                        root_skills,
                        satisfied_predicates,
                        preferred_artist_id,
                        {"lineart", "multi_stage", "any"},
                        binding_gaps,
                    )
                fallback_ref = "generic_visible_contour" if use_skill else None
                rem_prims = [p for p in obj_prims if p["stroke_id"] not in emitted_strokes]
                if use_motor and len(rem_prims) > 1:
                    rem_prims, pen_xy = order_strokes_human_ergonomic(
                        rem_prims,
                        obj=obj,
                        start_pen_xy=pen_xy,
                        theory_engine=theory_engine,
                        markov_3x3=None,
                        precedence_pairs=precedence_pairs,
                    )
                for prim in rem_prims:
                    sid = prim["stroke_id"]
                    emitted_strokes.add(sid)
                    if prim["role"] in ("hatching_shade", "color_wash", "solid_fill"):
                        deferred_shading_prims.append((prim, fallback_ref, None, {}, set()))
                        continue
                    act, seq, last_aid = _emit_primitive_action(
                        seq,
                        prim,
                        layer="main_lineart",
                        stage="lineart",
                        prev_aid=last_aid,
                        use_kinematic_motor=use_motor,
                        motor_override=None,
                        brush_override=None,
                        skill_ref=fallback_ref,
                        brush_profile=brush_profile,
                        pressure_gain=p_gain,
                        size_scale=sz_scale,
                        theory_engine=theory_engine,
                        obj=obj,
                    )
                    actions.append(act)

            if any(p["stroke_id"] in emitted_strokes for p in obj_prims):
                satisfied_predicates.add("lineart_boundary_ready")

        # Catch any remaining orphan primitives
        for prim in all_prims:
            sid = prim["stroke_id"]
            if sid in emitted_strokes:
                continue
            emitted_strokes.add(sid)
            if prim["role"] in ("hatching_shade", "color_wash", "solid_fill"):
                deferred_shading_prims.append((prim, "generic_visible_contour" if use_skill else None, None, {}, set()))
            else:
                p_gain, sz_scale = object_gains.get(prim["object_id"], (1.0, 1.0))
                act, seq, last_aid = _emit_primitive_action(
                    seq,
                    prim,
                    layer="main_lineart",
                    stage="lineart",
                    prev_aid=last_aid,
                    use_kinematic_motor=use_motor,
                    motor_override=None,
                    brush_override=None,
                    skill_ref="generic_visible_contour" if use_skill else None,
                    brush_profile=brush_profile,
                    pressure_gain=p_gain,
                    size_scale=sz_scale,
                )
                actions.append(act)
                satisfied_predicates.add("lineart_boundary_ready")

        aid_ck_line = f"S{seq:06d}"
        seq += 1
        actions.append(
            {
                "action_id": aid_ck_line,
                "op": "CHECKPOINT",
                "stage": "lineart",
                "requires": [last_aid],
            }
        )
        last_aid = aid_ck_line

        # Clean lineart is now committed: hide/erase the construction draft layer before tonal shading!
        aid_hide_draft = f"S{seq:06d}"
        seq += 1
        actions.append(
            {
                "action_id": aid_hide_draft,
                "op": "SET_LAYER_OPACITY",
                "layer": "sketch_guides",
                "opacity": 0.0,
                "stage": "shading_wash",
                "requires": [last_aid],
            }
        )
        last_aid = aid_hide_draft

        # Stage 4: Cross-stage Shading / Hatching / Soft Wash skill binding + execution on `shading_wash`
        if use_skill:
            deferred_by_sid = {item[0]["stroke_id"]: idx for idx, item in enumerate(deferred_shading_prims)}
            for obj in ordered_objects:
                oid = obj["object_id"]
                obj_slots = slots_all.get(oid, {})
                obj_prims, obs_sh = _build_object_observations(
                    obj, artwork_ir["objects"], prims_by_obj, precedence_pairs, occlusion_ids, clumps
                )
                shade_skill = _find_matching_skill(
                    obs_sh,
                    root_skills,
                    satisfied_predicates,
                    preferred_artist_id=preferred_artist_id,
                    allowed_stages={"shading_wash", "shading"},
                )
                if shade_skill is None:
                    _record_unmatched_skill_gaps(
                        obs_sh,
                        oid,
                        root_skills,
                        satisfied_predicates,
                        preferred_artist_id,
                        {"shading_wash", "shading"},
                        binding_gaps,
                    )
                    continue
                cset_sh = set(shade_skill.get("constraints", []))
                if {"protect_specular_highlights", "protect_highlights"} & cset_sh:
                    _schedule_cleanup(oid, obj["bbox_xywh"], shade_skill["skill_id"], "highlight_and_margin_overshoot_guard")
                bound_sh_sids: set[str] = set()
                for src_sk, st_idx, st_step, mark_exec in _bound_steps(
                    shade_skill, by_skill_id, obs_sh, satisfied_predicates, oid, binding_gaps, [128]
                ):
                    sop_sh = st_step["op"]
                    sref_sh = src_sk["skill_id"]
                    mbind_sh = src_sk.get("learned_motor_binding")
                    step_cset_sh = cset_sh | set(src_sk.get("constraints", []))
                    if sop_sh in ("DRAW_HATCHING_PATCH", "APPLY_SOFT_WASH", "FILL_SOLID_SHAPE", "DRAW_GROUP", "DRAW_CURVE"):
                        cand_sh = match_primitives_for_skill_step(
                            step=st_step,
                            obj=obj,
                            obj_primitives=[p for p in obj_prims if p["stroke_id"] in deferred_by_sid],
                            legacy_slots=obj_slots,
                            already_emitted=bound_sh_sids,
                            allow_revisit=False,
                        )
                        if sop_sh == "FILL_SOLID_SHAPE":
                            cand_sh = [p for p in cand_sh if p["primitive_type"] == "FilledShape"]
                        elif sop_sh == "APPLY_SOFT_WASH":
                            cand_sh = [p for p in cand_sh if p["primitive_type"] == "SoftBrushStroke"]
                        elif sop_sh == "DRAW_HATCHING_PATCH":
                            cand_sh = [p for p in cand_sh if p["role"] == "hatching_shade"]
                        if not cand_sh:
                            binding_gaps.append(
                                {
                                    "skill_id": sref_sh,
                                    "object_id": oid,
                                    "target": st_step.get("target", ""),
                                    "reason": f"NO_GEOMETRY_FOR_STEP_{st_idx}",
                                }
                            )
                            continue
                        for sp_item in cand_sh:
                            sid_sh = sp_item["stroke_id"]
                            bound_sh_sids.add(sid_sh)
                            d_idx = deferred_by_sid[sid_sh]
                            deferred_shading_prims[d_idx] = (sp_item, sref_sh, mbind_sh, st_step, step_cset_sh)
                        satisfied_predicates.update(reg_postconditions.get(sop_sh, set()))
                        mark_exec()
                    elif sop_sh == "CLEAN_HIGHLIGHT_OR_OVERSHOOT":
                        if _schedule_cleanup(
                            oid, obj["bbox_xywh"], sref_sh, st_step.get("check", "highlight_and_margin_overshoot_guard"),
                            step=st_step,
                        ):
                            mark_exec()
                    elif sop_sh == "VERIFY":
                        mark_exec()
                    else:
                        binding_gaps.append(
                            {
                                "skill_id": sref_sh,
                                "object_id": oid,
                                "target": st_step.get("target", ""),
                                "reason": f"UNSUPPORTED_OPERATION:{sop_sh}",
                            }
                        )

        obj_lookup = {o["object_id"]: o for o in ordered_objects}
        for prim, sref, mbind, step, cset_sh in deferred_shading_prims:
            p_gain, sz_scale = object_gains.get(prim["object_id"], (1.0, 1.0))
            act, seq, last_aid = _emit_primitive_action(
                seq,
                prim,
                layer="shading_wash",
                stage="shading_wash",
                prev_aid=last_aid,
                use_kinematic_motor=use_motor,
                motor_override=step.get("motor"),
                brush_override=step.get("brush_ref"),
                skill_ref=sref,
                brush_profile=brush_profile,
                pressure_gain=p_gain,
                size_scale=sz_scale,
                learned_motor_binding=mbind,
                step_kinematics=step.get("step_kinematics"),
                constraints=cset_sh,
                theory_engine=theory_engine,
                obj=obj_lookup.get(prim["object_id"]),
            )
            actions.append(act)
            if prim["role"] == "hatching_shade":
                satisfied_predicates.add("shading_committed")
            elif prim["role"] == "color_wash":
                satisfied_predicates.add("wash_committed")
            elif prim["role"] == "solid_fill":
                satisfied_predicates.add("fill_committed")

        aid_ck_shade = f"S{seq:06d}"
        seq += 1
        actions.append(
            {
                "action_id": aid_ck_shade,
                "op": "CHECKPOINT",
                "stage": "shading_wash",
                "requires": [last_aid],
            }
        )
        last_aid = aid_ck_shade

        # Stage 5: Dedicated Refinement skills + deferred restroke accents + CLEAN_HIGHLIGHT_OR_OVERSHOOT
        if use_skill:
            for obj in ordered_objects:
                oid = obj["object_id"]
                obj_slots = slots_all.get(oid, {})
                obj_prims, obs_ref = _build_object_observations(
                    obj, artwork_ir["objects"], prims_by_obj, precedence_pairs, occlusion_ids, clumps
                )
                ref_skill = _find_matching_skill(
                    obs_ref,
                    root_skills,
                    satisfied_predicates,
                    preferred_artist_id=preferred_artist_id,
                    allowed_stages={"refinement"},
                )
                if ref_skill is None:
                    _record_unmatched_skill_gaps(
                        obs_ref,
                        oid,
                        root_skills,
                        satisfied_predicates,
                        preferred_artist_id,
                        {"refinement"},
                        binding_gaps,
                    )
                    continue
                cset_rf = set(ref_skill.get("constraints", []))
                if "single_pass_no_restroke" in cset_rf:
                    no_restroke_objects.add(oid)
                if {"protect_specular_highlights", "protect_highlights"} & cset_rf:
                    _schedule_cleanup(oid, obj["bbox_xywh"], ref_skill["skill_id"], "highlight_and_margin_overshoot_guard")
                for src_sk, st_idx, st_step, mark_exec in _bound_steps(
                    ref_skill, by_skill_id, obs_ref, satisfied_predicates, oid, binding_gaps, [128]
                ):
                    sop_rf = st_step["op"]
                    sref_rf = src_sk["skill_id"]
                    mbind_rf = src_sk.get("learned_motor_binding")
                    step_cset_rf = cset_rf | set(src_sk.get("constraints", []))
                    if sop_rf == "RESTROKE_WEIGHT_ACCENT":
                        if oid in no_restroke_objects:
                            continue
                        re_prims = match_primitives_for_skill_step(
                            step=st_step,
                            obj=obj,
                            obj_primitives=obj_prims,
                            legacy_slots=obj_slots,
                            already_emitted=emitted_strokes,
                            allow_revisit=True,
                        )
                        heavy = [
                            p
                            for p in re_prims
                            if p.get("primitive_type") == "VariableWidthStroke"
                            and p.get("ribbon_kind", "medial") == "medial"
                            and float(np.mean(p.get("darkness", [0.0]))) >= 0.45
                        ][:4]
                        if heavy:
                            for hp in heavy:
                                deferred_restrokes.append(
                                    (hp, sref_rf, mbind_rf, st_step.get("step_kinematics"), step_cset_rf)
                                )
                            mark_exec()
                    elif sop_rf == "CLEAN_HIGHLIGHT_OR_OVERSHOOT":
                        if _schedule_cleanup(
                            oid, obj["bbox_xywh"], sref_rf, st_step.get("check", "highlight_and_margin_overshoot_guard"),
                            step=st_step,
                        ):
                            mark_exec()
                    elif sop_rf == "VERIFY":
                        aid_vr = f"S{seq:06d}"
                        seq += 1
                        vr_act = op_verify_region(
                            action_id=aid_vr,
                            object_id=oid,
                            check_name=st_step.get("check", "refinement_check"),
                            bbox_xywh=obj["bbox_xywh"],
                            stage="refinement",
                            requires=[last_aid],
                        )
                        vr_act["skill_ref"] = sref_rf
                        actions.append(vr_act)
                        last_aid = aid_vr
                        satisfied_predicates.add("region_verified")
                        mark_exec()
                    else:
                        binding_gaps.append(
                            {
                                "skill_id": sref_rf,
                                "object_id": oid,
                                "target": st_step.get("target", ""),
                                "reason": f"UNSUPPORTED_OPERATION:{sop_rf}",
                            }
                        )

        for r_prim, sref, mbind, skin, cset_rs in deferred_restrokes:
            if r_prim["object_id"] in no_restroke_objects:
                continue
            p_gain, sz_scale = object_gains.get(r_prim["object_id"], (1.0, 1.0))
            act, seq, last_aid = _emit_primitive_action(
                seq,
                r_prim,
                layer="main_lineart",
                stage="refinement",
                prev_aid=last_aid,
                use_kinematic_motor=True,
                motor_override="contour_precise",
                brush_override="pencil_4b_dark",
                skill_ref=sref,
                brush_profile=brush_profile,
                pressure_gain=min(1.30, p_gain * 0.90),
                size_scale=max(0.75, sz_scale * 0.85),
                learned_motor_binding=mbind,
                step_kinematics=skin,
                geometry_role="restroke",
                constraints=cset_rs,
            )
            actions.append(act)
            satisfied_predicates.add("accent_reinforced")

        for cl_oid, cl_bbox, cl_sref, cl_check in deferred_cleanups:
            aid_clean = f"S{seq:06d}"
            seq += 1
            cl_act = op_clean_overshoot(
                action_id=aid_clean,
                object_id=cl_oid,
                bbox_xywh=cl_bbox,
                requires=[last_aid],
                stage="refinement",
                skill_ref=cl_sref,
                check_name=cl_check,
            )
            actions.append(cl_act)
            last_aid = aid_clean
            satisfied_predicates.add("highlight_cleaned")

        if closed_loop_extra_actions:
            for c_act_orig in closed_loop_extra_actions:
                c_act = copy.deepcopy(c_act_orig)
                aid_c = f"S{seq:06d}"
                seq += 1
                c_act["geometry_role"] = "correction"
                c_act["action_id"] = aid_c
                c_act["requires"] = [last_aid]
                actions.append(c_act)
                last_aid = aid_c

        aid_dim_guide = f"S{seq:06d}"
        seq += 1
        actions.append(
            {
                "action_id": aid_dim_guide,
                "op": "SET_LAYER_OPACITY",
                "layer": "sketch_guides",
                "opacity": 0.0,
                "stage": "refinement",
                "requires": [last_aid],
            }
        )
        last_aid = aid_dim_guide

        aid_v_final = f"S{seq:06d}"
        seq += 1
        actions.append(
            op_verify_region(
                action_id=aid_v_final,
                object_id=artwork_ir["objects"][0]["object_id"],
                check_name="final_full_canvas_audit",
                bbox_xywh=[0.0, 0.0, float(cw), float(ch)],
                stage="refinement",
                requires=[last_aid],
            )
        )
        last_aid = aid_v_final

        aid_ck_final = f"S{seq:06d}"
        seq += 1
        actions.append(
            {
                "action_id": aid_ck_final,
                "op": "CHECKPOINT",
                "stage": "refinement",
                "requires": [last_aid],
            }
        )
        state_snapshots.append(
            {
                "schema_version": "1.0",
                "job_id": job_id,
                "seq_no": len(actions),
                "runtime_state": "CHECKPOINT",
                "current_stage": "refinement",
                "active_layer": "main_lineart",
                "active_brush": "pencil_hb_calibrated",
                "satisfied_predicates": sorted(list(satisfied_predicates)),
                "committed_action_ids": [a["action_id"] for a in actions],
                "snapshot_path": None,
                "stage_error_tolerance": 0.05,
            }
        )

    drawn = set()
    for action in actions:
        if action.get("geometry_role") != "target":
            continue
        reference = prim_by_id[action["geometry_ref"]]
        if reference["object_id"] != action.get("object_id"):
            raise ValueError(f"Stroke {reference['stroke_id']} bound to the wrong artwork object")
        drawn.add(reference["stroke_id"])
    missing = sorted(prim_by_id.keys() - drawn)
    if missing:
        raise ValueError(f"Drawing plan omitted {len(missing)} visible strokes: {', '.join(missing[:10])}")

    plan = {
        "schema_version": "1.0",
        "execution_mode": execution_mode,
        "draft_capability_status": "LEGACY_DECORATIVE" if execution_mode == "legacy_reconstruct" else "NOT_READY_PENDING_R03",
        "job_id": job_id,
        "source_sha256": artwork_ir["source_sha256"],
        "coordinate_space": "canvas_px",
        "seed": 42,
        "compiler_mode": mode,
        "theory_prior_pack": theory_engine.doc["prior_pack_id"],
        "theory_provenance": theory_engine.summary_metadata(),
        "canvas": {
            "width_px": cw,
            "height_px": ch,
            "paper_rgb_u8": paper_rgb,
        },
        "actions": actions,
        "geometry_binding": {
            "target_stroke_count": len(drawn),
            "satisfied_predicates": sorted(list(satisfied_predicates)),
            "skill_step_gaps": binding_gaps,
        },
    }
    validate_drawing_plan_ir(plan)
    return plan, state_snapshots


def compile_drawing_plan(
    analysis_dir: str | Path,
    out_dir: str | Path,
    skills_path: str | Path | None = None,
    brush_profile_path: str | Path | None = None,
    mode: str = "E_full",
    preferred_artist_id: str | None = None,
    theory_prior_path: str | Path | list[str | Path] | None = None,
    knowledge_store: str | Path | None = None,
    knowledge_version: str | None = None,
    human_long_stroke_fusion: bool = False,
    execution_mode: str = "legacy_reconstruct",
) -> dict[str, Any]:
    """Compile Drawing Plan IR; in `E_full`, run virtual physical rollout + closed-loop residual correction."""
    if execution_mode == "knowledge_guided":
        from src.arch_v2.production_runner import run_knowledge_guided_production
        return run_knowledge_guided_production(
            analysis_dir=analysis_dir,
            out_dir=out_dir,
            theory_prior_paths=theory_prior_path,
            skills_path=skills_path,
        )
    in_p = Path(analysis_dir)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    artwork_ir = json.loads((in_p / "artwork_ir.json").read_text(encoding="utf-8"))
    stroke_graph = json.loads((in_p / "stroke_graph.json").read_text(encoding="utf-8"))
    sketch_guides = json.loads((in_p / "sketch_guides.json").read_text(encoding="utf-8"))
    if any(artwork_ir[key] != stroke_graph[key] for key in ("job_id", "source_sha256")):
        raise ValueError("Artwork IR and Stroke Graph describe different reference images")
    if human_long_stroke_fusion:
        from src.stroke_graph.human_fusion import consolidate_human_long_strokes
        stroke_graph = consolidate_human_long_strokes(stroke_graph, artwork_ir)

    knowledge_selection = None
    skills: list[dict[str, Any]] = []
    imported_gaps: list[dict] = []
    if knowledge_store is not None:
        if skills_path or theory_prior_path:
            raise ValueError("An explicit knowledge version cannot be mixed with loose skill or theory files")
        from src.m6_distillation.library import load_version

        version, ids, theory_engine, sdoc = load_version(Path(knowledge_store), knowledge_version)
        knowledge_selection = {"version": version, "snapshot_ids": ids}
        skills = sdoc["skills"]
        imported_gaps = sdoc["capability_gaps"]
    else:
        if knowledge_version is not None:
            raise ValueError("A knowledge version requires a local knowledge store")
        theory_engine = TheoryPriorEngine()
        if theory_prior_path:
            for path in (theory_prior_path if isinstance(theory_prior_path, list) else [theory_prior_path]):
                theory_engine.mount_textbook_corpus(path)
        if skills_path:
            sdoc = validate_and_partition_artist_skills(
                json.loads(Path(skills_path).read_text(encoding="utf-8"))
            )
            skills = sdoc["skills"]
            imported_gaps = sdoc["capability_gaps"]

    brush_profile: dict[str, Any] | None = None
    if brush_profile_path and Path(brush_profile_path).exists():
        brush_profile = json.loads(Path(brush_profile_path).read_text(encoding="utf-8"))

    object_gains: dict[str, tuple[float, float]] = {
        o["object_id"]: (1.0, 1.0) for o in artwork_ir["objects"]
    }
    pareto_candidates: list[dict[str, Any]] = []
    closed_loop_actions: list[dict[str, Any]] = []
    closed_loop_diag: dict[str, Any] = {}

    plan, state_snaps = _build_plan_with_gains(
        artwork_ir,
        stroke_graph,
        sketch_guides,
        skills,
        brush_profile,
        mode,
        object_gains,
        theory_engine=theory_engine,
        preferred_artist_id=preferred_artist_id,
        closed_loop_extra_actions=None,
        execution_mode=execution_mode,
    )

    if mode == "E_full":
        paper_bgr = cv2.imread(str(in_p / "paper.png"), cv2.IMREAD_COLOR)
        line_bgr = cv2.imread(str(in_p / "lineart_mul.png"), cv2.IMREAD_COLOR)
        shade_bgr = cv2.imread(str(in_p / "shading_mul.png"), cv2.IMREAD_COLOR)
        guard_path = in_p / "highlight_guard_mask.png"
        highlight_guard = cv2.imread(str(guard_path), cv2.IMREAD_GRAYSCALE) if guard_path.exists() else None
        stroke_scale = float(stroke_graph.get("stats", {}).get("stroke_scale_factor", 1.0))

        if paper_bgr is not None and line_bgr is not None and shade_bgr is not None:
            p_rgb_u8 = artwork_ir["canvas"].get("paper_rgb_u8", [248, 245, 238])
            p_safe = np.maximum(40.0, np.array(p_rgb_u8, dtype=np.float32))[None, None, :]
            t_comp_rgb = (
                (cv2.cvtColor(paper_bgr, cv2.COLOR_BGR2RGB).astype(np.float32))
                * (cv2.cvtColor(line_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)
                * (cv2.cvtColor(shade_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)
            )
            t_trans = np.clip(t_comp_rgb / p_safe, 0.0, 1.0)
            t_dark = np.clip(
                1.0 - (0.299 * t_trans[:, :, 0] + 0.587 * t_trans[:, :, 1] + 0.114 * t_trans[:, :, 2]),
                0.0,
                1.0,
            ).astype(np.float32)
            t_fg_strict = t_dark > 0.075
            t_fg = cv2.dilate(t_fg_strict.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            dt_t_width = cv2.distanceTransform(t_fg_strict.astype(np.uint8), cv2.DIST_L2, 5) * 2.0

            best_fg_mae = float("inf")
            best_plan = plan
            rollout_tmp = out_p / "_virtual_rollout_tmp"
            max_cl_restrokes = max(16, min(140, len(stroke_graph["primitives"]) // 6))

            cand_plan, cand_snaps = _build_plan_with_gains(
                artwork_ir,
                stroke_graph,
                sketch_guides,
                skills,
                brush_profile,
                mode,
                copy.deepcopy(object_gains),
                theory_engine=theory_engine,
                preferred_artist_id=preferred_artist_id,
                closed_loop_extra_actions=None,
                execution_mode=execution_mode,
            )

            anchor_xy_by_aid: dict[str, list[tuple[float, float]]] = {
                act["action_id"]: [(float(pt["x"]), float(pt["y"])) for pt in act.get("points") or []]
                for act in cand_plan["actions"]
                if act["op"] == "DRAW_STROKE"
            }

            def _bilerp(arr: np.ndarray, xf: float, yf: float) -> float:
                hh, ww = arr.shape
                xc = min(ww - 1.001, max(0.0, xf))
                yc = min(hh - 1.001, max(0.0, yf))
                x0, y0 = int(xc), int(yc)
                fx, fy = xc - x0, yc - y0
                return float(
                    (1.0 - fx) * (1.0 - fy) * arr[y0, x0]
                    + fx * (1.0 - fy) * arr[y0, x0 + 1]
                    + (1.0 - fx) * fy * arr[y0 + 1, x0]
                    + fx * fy * arr[y0 + 1, x0 + 1]
                )

            probe_step_px = 0.85 * stroke_scale
            end_drift_lim = 0.75 * stroke_scale
            mid_drift_lim = 1.05 * stroke_scale
            step_delta_cap = 0.32 * stroke_scale
            sz_scale_ceil = max(1.0, stroke_scale)

            for opt_iter in range(13):
                roll_res = render_plan_pure_pencil(cand_plan, rollout_tmp, save_snapshots=False)
                r_bgr = cv2.imread(roll_res["rendered_png"], cv2.IMREAD_COLOR)
                r_rgb = cv2.cvtColor(r_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
                r_trans = np.clip(r_rgb / p_safe, 0.0, 1.0)
                r_dark = np.clip(
                    1.0 - (0.299 * r_trans[:, :, 0] + 0.587 * r_trans[:, :, 1] + 0.114 * r_trans[:, :, 2]),
                    0.0,
                    1.0,
                )
                res_map = (t_dark - r_dark).astype(np.float32)
                r_fg_strict = r_dark > 0.075
                dt_r_width = cv2.distanceTransform(r_fg_strict.astype(np.uint8), cv2.DIST_L2, 5) * 2.0
                union_eval = t_fg | cv2.dilate(r_fg_strict.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

                fg_mae = float(np.mean(np.abs(res_map[union_eval]))) if np.any(union_eval) else 0.0
                pareto_candidates.append(
                    {
                        "iteration": opt_iter,
                        "foreground_mae": round(fg_mae, 5),
                        "action_count": len(cand_plan["actions"]),
                        "closed_loop_actions": len(closed_loop_actions),
                    }
                )
                if fg_mae < best_fg_mae:
                    best_fg_mae = fg_mae
                    best_plan = copy.deepcopy(cand_plan)
                    state_snaps = cand_snaps

                if opt_iter >= 12:
                    break

                h_im, w_im = t_dark.shape
                iter_decay = 0.88 ** opt_iter
                pos_gain = 0.42 * iter_decay * stroke_scale
                for act in cand_plan["actions"]:
                    if act["op"] != "DRAW_STROKE" or act.get("stage") == "structure_draft":
                        continue
                    pts = act.get("points") or []
                    n_p = len(pts)
                    if n_p < 2:
                        continue
                    bref = act.get("brush_ref", "pencil_hb_calibrated")
                    is_wash = bref == "watercolor_wash_soft"
                    p_lo, p_hi = (
                        (0.14, 0.78)
                        if is_wash
                        else ((0.02, 0.90) if bref == "pencil_hatch_fine" else (0.05, 0.96))
                    )
                    step_gain = (
                        0.36 if bref == "pencil_4b_dark" else (0.58 if bref == "pencil_hatch_fine" else 0.46)
                    ) * iter_decay
                    anchors = anchor_xy_by_aid.get(act["action_id"])

                    if not is_wash and n_p >= 2 and anchors and len(anchors) == n_p:
                        old_xy = [(float(pt["x"]), float(pt["y"])) for pt in pts]
                        for k in range(n_p):
                            if k == 0:
                                tx, ty = old_xy[1][0] - old_xy[0][0], old_xy[1][1] - old_xy[0][1]
                            elif k == n_p - 1:
                                tx, ty = old_xy[-1][0] - old_xy[-2][0], old_xy[-1][1] - old_xy[-2][1]
                            else:
                                tx, ty = old_xy[k + 1][0] - old_xy[k - 1][0], old_xy[k + 1][1] - old_xy[k - 1][1]
                            tn = math.hypot(tx, ty)
                            if tn < 1e-4:
                                continue
                            nx_u, ny_u = -ty / tn, tx / tn
                            x_k, y_k = old_xy[k]
                            r_plus = _bilerp(res_map, x_k + probe_step_px * nx_u, y_k + probe_step_px * ny_u)
                            r_minus = _bilerp(res_map, x_k - probe_step_px * nx_u, y_k - probe_step_px * ny_u)
                            max_drift = end_drift_lim if (k == 0 or k == n_p - 1) else mid_drift_lim
                            delta = float(np.clip(pos_gain * (r_plus - r_minus), -step_delta_cap, step_delta_cap))
                            cx_n = float(np.clip(x_k + delta * nx_u, 0.0, w_im - 1.0))
                            cy_n = float(np.clip(y_k + delta * ny_u, 0.0, h_im - 1.0))
                            ax0, ay0 = anchors[k]
                            if math.hypot(cx_n - ax0, cy_n - ay0) <= max_drift:
                                pts[k]["x"] = round(cx_n, 3)
                                pts[k]["y"] = round(cy_n, 3)

                    t_ws_loc: list[float] = []
                    r_ws_loc: list[float] = []
                    errs_loc: list[float] = []
                    for pt in pts:
                        xf, yf = float(pt["x"]), float(pt["y"])
                        err_d = _bilerp(res_map, xf, yf)
                        errs_loc.append(err_d)
                        pt["pressure"] = round(float(np.clip(pt["pressure"] + step_gain * err_d, p_lo, p_hi)), 4)
                        ix = min(w_im - 1, max(0, int(round(xf))))
                        iy = min(h_im - 1, max(0, int(round(yf))))
                        if t_fg_strict[iy, ix]:
                            t_ws_loc.append(float(dt_t_width[iy, ix]))
                        if r_fg_strict[iy, ix]:
                            r_ws_loc.append(float(dt_r_width[iy, ix]))

                    if not is_wash and errs_loc and act.get("color_srgb_u8"):
                        p90_now = float(np.percentile([pt["pressure"] for pt in pts], 90))
                        mean_err_now = float(np.mean(errs_loc))
                        if p90_now >= 0.68 and mean_err_now > 0.03:
                            act["color_srgb_u8"] = [max(10, int(round(c * 0.84))) for c in act["color_srgb_u8"]]

                    if not is_wash and t_ws_loc and r_ws_loc and act.get("size_px"):
                        mw_t = max(1.0, float(np.mean(t_ws_loc)))
                        mw_r = max(0.8, float(np.mean(r_ws_loc)))
                        w_ratio = float(np.clip((mw_t / mw_r) ** (0.28 * iter_decay), 0.86, 1.14))
                        max_sz = (5.15 if bref == "pencil_4b_dark" else 5.05) * sz_scale_ceil
                        act["size_px"] = round(float(np.clip(float(act["size_px"]) * w_ratio, 0.85, max_sz)), 3)

                if opt_iter in (1, 4, 8):
                    roi_guard_acts: list[dict[str, Any]] = []
                    if opt_iter == 1:
                        for act_chk in cand_plan["actions"]:
                            if (
                                act_chk["op"] == "VERIFY_REGION"
                                and act_chk.get("check_name") != "final_full_canvas_audit"
                                and act_chk.get("bbox_xywh")
                            ):
                                rg_acts, _, _, _ = synthesize_closed_loop_corrections(
                                    current_canvas_rgb_u8=r_rgb.astype(np.uint8),
                                    target_darkness=t_dark,
                                    highlight_guard_mask=highlight_guard,
                                    primitives=stroke_graph["primitives"],
                                    paper_rgb_u8=p_rgb_u8,
                                    base_action_idx=790001 + len(roi_guard_acts) * 10,
                                    prev_action_id="",
                                    roi_bbox_xywh=act_chk["bbox_xywh"],
                                    brush_profile=brush_profile,
                                    max_erase_strokes=3,
                                    max_restroke_actions=0,
                                )
                                for rg in rg_acts:
                                    if act_chk.get("skill_ref"):
                                        rg["skill_ref"] = act_chk["skill_ref"]
                                roi_guard_acts.extend(rg_acts)

                    pass_restrokes = (
                        max_cl_restrokes
                        if opt_iter == 1
                        else (max(10, max_cl_restrokes // 2) if opt_iter == 4 else max(8, max_cl_restrokes // 3))
                    )
                    pass_erases = 10 if opt_iter == 1 else 6
                    cl_acts, _, _, cl_diag = synthesize_closed_loop_corrections(
                        current_canvas_rgb_u8=r_rgb.astype(np.uint8),
                        target_darkness=t_dark,
                        highlight_guard_mask=highlight_guard,
                        primitives=stroke_graph["primitives"],
                        paper_rgb_u8=p_rgb_u8,
                        base_action_idx=800001 + opt_iter * 1000,
                        prev_action_id="",
                        brush_profile=brush_profile,
                        max_erase_strokes=pass_erases,
                        max_restroke_actions=pass_restrokes,
                    )
                    batch_acts = roi_guard_acts + cl_acts
                    closed_loop_actions = closed_loop_actions + batch_acts
                    closed_loop_diag = cl_diag
                    if batch_acts:
                        insert_pos = max(1, len(cand_plan["actions"]) - 3)
                        prefix = cand_plan["actions"][:insert_pos]
                        suffix = cand_plan["actions"][insert_pos:]
                        prev_id = prefix[-1]["action_id"]
                        next_num = (
                            max(int(a["action_id"][1:]) for a in cand_plan["actions"] if a["action_id"][1:].isdigit())
                            + 1
                        )
                        for ca in batch_acts:
                            ca_cp = copy.deepcopy(ca)
                            ca_cp["action_id"] = f"S{next_num:06d}"
                            next_num += 1
                            ca_cp["requires"] = [prev_id]
                            if ca_cp["op"] == "DRAW_STROKE":
                                anchor_xy_by_aid[ca_cp["action_id"]] = [
                                    (float(pt["x"]), float(pt["y"])) for pt in ca_cp.get("points") or []
                                ]
                            prefix.append(ca_cp)
                            prev_id = ca_cp["action_id"]
                        if suffix:
                            suffix[0]["requires"] = [prev_id]
                        cand_plan["actions"] = prefix + suffix
                        validate_drawing_plan_ir(cand_plan)

            plan = best_plan

    if knowledge_selection is not None:
        plan["knowledge_version"] = knowledge_selection
    if imported_gaps:
        plan["geometry_binding"]["imported_skill_capability_gaps"] = imported_gaps
    plan_path = out_p / "drawing_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")

    if state_snaps:
        (out_p / "drawing_states.json").write_text(
            json.dumps(state_snaps, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    pareto_doc = {
        "schema_version": "1.0",
        "job_id": plan["job_id"],
        "mode": mode,
        "candidates": pareto_candidates,
        "closed_loop_diagnostics": closed_loop_diag,
        "selected_object_gains": {k: [round(v[0], 3), round(v[1], 3)] for k, v in object_gains.items()},
    }
    (out_p / "pareto_report.json").write_text(
        json.dumps(pareto_doc, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return {
        "drawing_plan": plan,
        "plan_path": str(plan_path),
        "pareto_report": pareto_doc,
    }
