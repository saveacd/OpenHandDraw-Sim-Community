"""R04 + S03 + S04 + S06: Unified Semantic Task DAG, Coverage Conservation, Candidate Arbitration & Rolling Planner."""
from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from graphlib import CycleError, TopologicalSorter
from typing import Any

import cv2
import numpy as np

from src.arch_v2.candidate_arbitrator import arbitrate_local_candidates, candidate_pixel_gain, clip_draft_to_canvas, guard_stroke_footprints
from src.arch_v2.canvas_adapter import CpuPurePencilAdapter
from src.arch_v2.contracts import CanvasObservation, DecisionTrace, DrawingTask, SceneGraph, StrokePlan, StructureState
from src.arch_v2.contracts import feedback_patch_violation
from src.arch_v2.coverage_conserver import conserve_reference_geometry
from src.arch_v2.knowledge_registry import KnowledgeRegistry
from src.arch_v2.m5_v2_evaluator import measure_local_canvas
from src.arch_v2.structure_solver import (
    generate_full_canvas_construction_draft,
    generate_semantic_curves,
    reconstruct_topology_safe_curves,
)


def _tone_retry_key(task_id: str, stroke: StrokePlan) -> tuple:
    """A retry belongs to its reference path, never to the whole task."""
    params = stroke.provenance_params
    parent = params.get("reference_geometry_id")
    if not parent:
        # Synthesized IDs often include the attempt number.
        xy = tuple((p["x"], p["y"]) for p in stroke.points)
        parent = min(xy, xy[::-1])
    return task_id, parent, bool(params.get("accent_parent_id"))


def _retained_accent_count(actions: list[dict], task_id: str) -> int:
    """Count original accents once across dispatch splits, excluding restored actions."""
    bands = set()
    for action in actions:
        if action.get("task_id") != task_id:
            continue
        params = action.get("provenance_params") or {}
        if params.get("accent_parent_id"):
            bands.add((params["synthesis_step"], params["accent_parent_id"]))
    return len(bands)


def extract_ir_task_hints(ir: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Index the compiler's skill parameters by exact PDL task identity."""
    hints = {}
    for task in ir["tasks"]:
        skills = {skill["id"]: skill.get("params", {}) for skill in task["skills"]}
        motor = {**skills.get("DRAW_CURVE", {}), **skills.get("MOTOR_BIOMECHANICS", {})}
        expression = {**skills.get("DRAW_CURVE", {}), **skills.get("EXPRESSIVE_STROKE", {})}
        shading = {**skills.get("DRAW_HATCHING_PATCH", {}), **skills.get("VOLUMETRIC_HATCHING", {})}
        authority = task.get("authority", "PREFERRED")
        hints[task["id"]] = {
            "authority": authority, "skills": skills,
            "focal_weight": 1.0 if authority == "REQUIRED" else 0.78,
            "kc_refs": task.get("strategy", {}).get("knowledge_refs", []),
            "apex_slowdown": float(motor.get("apex_slowdown", 1.15)),
            "corner_split_deg": float(motor.get("corner_split_deg", 72.0)),
            "entry_taper": float(expression.get("entry_taper", 0.10)),
            "exit_taper": float(expression.get("exit_taper", 0.20)),
            "accent_passes": int(skills.get("CONTOUR_REFINEMENT", {}).get("accent_passes", 0)),
            "burst_size": int(shading.get("burst_size", shading.get("hatch_burst_count", 4))),
            "hatch_angle_deg": shading.get("hatch_angle_deg"),
            "spacing_px": float(shading.get("spacing_px", 5.5)),
            "burst_pause_ms": float(skills.get("RHYTHMIC_SEQUENCE", {}).get("burst_pause_ms", 110.0)),
        }
    return hints


def _priority_bias(mp, bbox, binding):
    """Convert the signed dimensionless book weight to local travel pixels."""
    rule = binding["rule"]
    if mp.get("role", "primary_contour") not in rule["roles"]:
        return None
    pts = mp["points_xy"]
    if rule["op"] in ("tonal_hierarchy", "taper_profile"):
        from src.skill_dsl.theory_prior_interface import TheoryPriorEngine
        ident = binding["ke"]["id"]
        mods = TheoryPriorEngine.modifiers_for_axioms(
            mp, bbox, [{"axiom_id": ident, "formal_rule": rule, "planner_weight": binding["weight"]}], set())
        if not mods:
            return None
        return {"ke_id": ident, "kinematics": mods["kinematics"], "brush": mods["brush_override"],
                "constraints": sorted(mods["constraints"])}
    if rule["op"] == "occlusion_priority":
        bar, stem = (mp.get(k) is True for k in ("is_occluding_bar", "is_occluded_stem"))
        if bar == stem:
            return None
        delta = -rule.get("bar_boost", 0.) if bar else rule.get("stem_defer", 0.)
        gain = 1. + (rule.get("bar_accent_gain", 1.) - 1.) * binding["weight"] if bar else 1.
        if not delta and gain == 1.:
            return None
        return {"ke_id": binding["ke"]["id"], "junction_role": "bar" if bar else "stem",
                "travel_bias_px": delta * binding["weight"] * max(10., math.hypot(*bbox[2:4])),
                "pressure_gain": gain}
    if rule["op"] == "directional_flow":
        from src.skill_dsl.theory_prior_interface import directional_unit_vector
        if len(pts) < 2 or math.dist(pts[0][:2], pts[-1][:2]) < 2.5:
            return None
        return {"ke_id": binding["ke"]["id"], "flow_unit": directional_unit_vector(rule, pts, bbox)}
    length = math.fsum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))
    diag = max(10., math.hypot(bbox[2], bbox[3]))
    fraction = min(1.5, length / diag)
    if fraction < rule.get("min_arc_fraction", 0.):
        return None
    sign = -1 if rule["direction"] == "earlier" else 1
    return {"ke_id": binding["ke"]["id"], "arc_fraction": fraction,
            "travel_bias_px": sign * diag * binding["weight"]}


def _apply_book_ink(stroke, match):
    """Apply ink adjustments before footprint checks, never to canvas pixels."""
    kin = match.get("kinematics", {})
    gradient = kin.get("top_dark_gradient", 0.)
    gain = match.get("pressure_gain", 1.)
    points = stroke.points
    if gradient or gain != 1.:
        points = []
        for pt in stroke.points:
            factor = gain
            if gradient:
                y = min(1., max(0., (pt["y"] - kin["bbox_y_min"]) / kin["bbox_y_span"]))
                factor *= 1. + gradient * (.5 - y)
            points.append({**pt, "pressure": min(.98, pt["pressure"] * factor)})
    return replace(stroke, points=points, brush_ref=match.get("brush") or stroke.brush_ref,
                   provenance_params={**stroke.provenance_params, "priority_match": match})


def _order_strokes_nearest_neighbor(
    strokes: list[StrokePlan],
    start_pen_xy: tuple[float, float] | None,
    max_take: int | None = None,
) -> tuple[list[StrokePlan], tuple[float, float] | None]:
    """Vectorized O(K*N) nearest-endpoint ordering (fast even for 2000+ strokes)."""
    if max_take is not None and max_take <= 0:
        return [], start_pen_xy
    n = len(strokes)
    if not n or (n == 1 and not strokes[0].provenance_params.get("priority_match", {}).get("flow_unit")):
        if strokes and strokes[0].points:
            p = strokes[0].points[-1]
            return strokes, (p["x"], p["y"])
        return strokes, start_pen_xy
    k_limit = n if max_take is None else min(n, max_take)
    p0 = np.array([[s.points[0]["x"], s.points[0]["y"]] if s.points else [0.0, 0.0] for s in strokes], dtype=np.float32)
    p1 = np.array([[s.points[-1]["x"], s.points[-1]["y"]] if s.points else [0.0, 0.0] for s in strokes], dtype=np.float32)
    used = np.zeros(n, dtype=bool)
    cur = np.array(start_pen_xy if start_pen_xy is not None else p0[0], dtype=np.float32)
    # Respect local medial -> ribbon precedence without globally sorting
    # unrelated paths or forcing an absent, filtered or cross-region parent.
    indices = {sid: i for i, s in enumerate(strokes)
               for sid in s.provenance_params.get("merged_reference_ids", ())
               if not s.provenance_params.get("ribbon_parent_id")}
    parents = np.array([indices.get(s.provenance_params.get("ribbon_parent_id"), n)
                        for s in strokes], dtype=np.intp)
    blocked = parents < n
    bias = None
    if any("travel_bias_px" in s.provenance_params.get("priority_match", {}) for s in strokes):
        bias = np.array([s.provenance_params.get("priority_match", {}).get("travel_bias_px", 0.)
                         for s in strokes], dtype=float)
    # Recompute the sign on each clipped fragment. Direction changes endpoint
    # selection only, never the path, ribbon prerequisites or action budget.
    projection = None
    if any("flow_unit" in s.provenance_params.get("priority_match", {}) for s in strokes):
        flow = np.array([s.provenance_params.get("priority_match", {}).get("flow_unit", (0., 0.))
                         for s in strokes])
        projection = np.sum((p1 - p0) * flow, axis=1)
        projection[np.linalg.norm(p1 - p0, axis=1) < 2.5] = 0.
    ordered: list[StrokePlan] = []
    for _ in range(k_limit):
        d0 = np.sum((p0 - cur) ** 2, axis=1)
        d1 = np.sum((p1 - cur) ** 2, axis=1)
        if bias is not None:
            d0 = np.sqrt(d0) + bias
            d1 = np.sqrt(d1) + bias
        if projection is not None:
            d0[projection < -1e-6] = np.inf
            d1[projection > 1e-6] = np.inf
        unavailable = used | blocked
        d0[unavailable] = np.inf
        d1[unavailable] = np.inf
        i0 = int(np.argmin(d0))
        i1 = int(np.argmin(d1))
        if d0[i0] <= d1[i1]:
            best_i, best_rev = i0, False
        else:
            best_i, best_rev = i1, True
        used[best_i] = True
        blocked[parents == best_i] = False
        chosen = strokes[best_i]
        if best_rev and len(chosen.points) >= 2:
            t_max = chosen.points[-1].get("t_ms", 0.0)
            chosen = replace(chosen, points=[
                {**pt, "t_ms": round(max(0.0, t_max - pt.get("t_ms", 0.0)), 2)}
                for pt in reversed(chosen.points)
            ])
        ordered.append(chosen)
        if chosen.points:
            cur = np.array([chosen.points[-1]["x"], chosen.points[-1]["y"]], dtype=np.float32)
    return ordered, (float(cur[0]), float(cur[1]))


def _scoring_prefix(candidates: list[StrokePlan], pen_xy, cap: int) -> list[StrokePlan]:
    """Only credit geometry within this step's pre-synthesis parent budget."""
    if len(candidates) <= cap:
        return candidates
    return _order_strokes_nearest_neighbor(candidates, pen_xy, max_take=cap)[0]


def build_task_dag(
    scene: SceneGraph,
    state: StructureState,
    registry: KnowledgeRegistry | None = None,
    *,
    residual_cluster_ids: list[str] | None = None,
    include_draft: bool = True,
    include_shading: bool = True,
    max_batch_strokes: int = 64,
    max_retries: int = 3,
) -> list[DrawingTask]:
    """Build explicit structural & occlusion-aware DrawingTask DAG + unassigned residual tasks."""
    tasks: list[DrawingTask] = []
    obj_by_id = {o.object_id: o for o in scene.objects}
    head_ids = [o.object_id for o in scene.objects if o.object_type == "head"]
    head_draft_tid = f"draft_{head_ids[0]}" if (include_draft and head_ids) else None
    head_line_tid = f"lineart_{head_ids[0]}" if head_ids else None

    if include_draft:
        for obj in scene.objects:
            if obj.object_type not in ("head", "hair_clump", "hand"):
                continue
            deps = [head_draft_tid] if (head_draft_tid and obj.object_id != head_ids[0]) else []
            tasks.append(
                DrawingTask(
                    task_id=f"draft_{obj.object_id}",
                    goal=f"Construct structural draft for {obj.object_id}",
                    region_id=obj.object_id,
                    object_type=obj.object_type,
                    stage="structure_draft",
                    dependencies=deps,
                    preconditions=["scene_parsed"],
                    completion_predicate={"min_coverage": 0.0, "max_residual_mae": 1.0},
                    max_retries=max_retries,
                    max_batch_strokes=max_batch_strokes,
                    state_revision=state.revision,
                )
            )

    for obj in scene.objects:
        deps: list[str] = []
        if include_draft and f"draft_{obj.object_id}" in {t.task_id for t in tasks}:
            deps.append(f"draft_{obj.object_id}")
        elif head_draft_tid:
            deps.append(head_draft_tid)
        if obj.object_type in ("eye", "nose", "mouth", "hair_clump", "eyewear_glasses") and head_line_tid and obj.object_id != head_ids[0]:
            deps.append(head_line_tid)
        for occ_id in obj.occluded_by:
            if occ_id in obj_by_id and occ_id != obj.object_id and obj.object_id != (head_ids[0] if head_ids else None):
                cand_dep = f"lineart_{occ_id}"
                if cand_dep not in deps:
                    deps.append(cand_dep)

        tasks.append(
            DrawingTask(
                task_id=f"lineart_{obj.object_id}",
                goal=f"Draw semantic/hybrid lineart for {obj.object_id}",
                region_id=obj.object_id,
                object_type=obj.object_type,
                stage="lineart",
                dependencies=deps,
                preconditions=["structure_state_ready"],
                completion_predicate={"min_coverage": 0.05, "max_residual_mae": 0.45},
                max_retries=max_retries,
                max_batch_strokes=max_batch_strokes,
                state_revision=state.revision,
            )
        )

    # S03: Residual cluster lineart tasks (100% reference geometry conservation!)
    for cid in (residual_cluster_ids or []):
        deps = [head_line_tid] if head_line_tid else []
        tasks.append(
            DrawingTask(
                task_id=f"lineart_{cid}",
                goal=f"Draw conserved reference geometry for {cid}",
                region_id=cid,
                object_type="unassigned_residual",
                stage="lineart",
                dependencies=deps,
                preconditions=["coverage_conserved"],
                completion_predicate={"min_coverage": 0.05, "max_residual_mae": 0.45},
                max_retries=max_retries,
                max_batch_strokes=max_batch_strokes,
                state_revision=state.revision,
            )
        )

    if include_shading:
        for obj in scene.objects:
            if obj.object_type not in ("head", "hair_clump", "hand", "eye", "eyewear_glasses", "attire_collar"):
                continue
            tasks.append(
                DrawingTask(
                    task_id=f"shading_{obj.object_id}",
                    goal=f"Apply directional shading for {obj.object_id}",
                    region_id=obj.object_id,
                    object_type=obj.object_type,
                    stage="shading_wash",
                    dependencies=[f"lineart_{obj.object_id}"],
                    preconditions=["lineart_region_ready"],
                    completion_predicate={"min_coverage": 0.05, "max_residual_mae": 0.45},
                    max_retries=max_retries,
                    max_batch_strokes=max_batch_strokes,
                    state_revision=state.revision,
                )
            )
        for cid in (residual_cluster_ids or []):
            tasks.append(
                DrawingTask(
                    task_id=f"shading_{cid}",
                    goal=f"Apply conserved shading for {cid}",
                    region_id=cid,
                    object_type="unassigned_residual",
                    stage="shading_wash",
                    dependencies=[f"lineart_{cid}"],
                    preconditions=["lineart_region_ready"],
                    completion_predicate={"min_coverage": 0.05, "max_residual_mae": 0.45},
                    max_retries=max_retries,
                    max_batch_strokes=max_batch_strokes,
                    state_revision=state.revision,
                )
            )

    return tasks


def _score_task_priority(
    task: DrawingTask,
    obs: CanvasObservation,
    registry: KnowledgeRegistry | None,
    last_region_id: str | None,
    pen_xy: tuple[float, float] | None,
    regions_map: dict[str, list[float]],
) -> tuple[float, dict[str, float]]:
    """Interpretable multi-factor priority including spatial proximity to reduce cross-canvas jumps."""
    stage_base = {"structure_draft": 7.0, "repair": 6.2, "lineart": 4.2, "shading_wash": 1.4, "refinement": 0.5}.get(task.stage, 1.0)
    focus = {"head": 1.0, "eye": 0.96, "eyewear_glasses": 0.92, "hair_clump": 0.76, "nose": 0.72, "mouth": 0.72, "hand": 0.64, "attire_collar": 0.50, "unassigned_residual": 0.40}.get(task.object_type, 0.40)
    rm = obs.region_metrics.get(task.region_id, {})
    incompleteness = max(0.0, 1.0 - float(rm.get("coverage", 0.0)))
    switch_cost = 0.0 if (last_region_id is None or last_region_id == task.region_id) else 0.15
    dist_pen = 0.0
    if pen_xy is not None and task.region_id in regions_map:
        bx, by, bw, bh = regions_map[task.region_id]
        dist_pen = min(0.6, math.hypot((bx + 0.5 * bw) - pen_xy[0], (by + 0.5 * bh) - pen_xy[1]) / 800.0)
    k_bonus = 0.0
    if registry is not None:
        resolved = registry.resolve_for_task(object_type=task.object_type, stage=task.stage)
        k_bonus = min(0.8, float(resolved.get("priority_bonus", 0.0)) * 0.2)
    total = round(stage_base + 0.8 * focus + 0.5 * incompleteness + k_bonus - switch_cost - dist_pen, 4)
    return total, {
        "stage_base": stage_base,
        "visual_focus": focus,
        "incompleteness": round(incompleteness, 3),
        "knowledge_bonus": round(k_bonus, 3),
        "switch_cost": switch_cost,
        "dist_penalty": round(dist_pen, 3),
        "total": total,
    }


def _m2_prim_to_stroke_plan(
    mp: dict[str, Any],
    *,
    task_id: str,
    region_id: str,
    stage: str,
    state_revision: int,
    target_dark_default: float,
    knowledge_refs: list[str],
    apex_slowdown: float = 1.0,
    current_darkness: np.ndarray | None = None,
    target_darkness: np.ndarray | None = None,
) -> StrokePlan | None:
    pts_raw = mp.get("points_xy") or []
    if len(pts_raw) < 2:
        return None
    d_arr = mp.get("darkness") or [target_dark_default]
    w_arr = mp.get("widths_px") or [2.0]
    is_shade = stage == "shading_wash"
    h_cd, w_cd = current_darkness.shape[:2] if current_darkness is not None else (0, 0)
    rem_vals: list[float] = []
    raw_deficits: list[float] = []
    if is_shade and current_darkness is not None and target_darkness is not None:
        for i, pt in enumerate(pts_raw):
            ix = min(w_cd - 1, max(0, int(round(float(pt[0])))))
            iy = min(h_cd - 1, max(0, int(round(float(pt[1])))))
            di = float(d_arr[i]) if i < len(d_arr) else float(d_arr[-1])
            tgt_i = max(di, float(target_darkness[iy, ix]))
            cur_i = float(current_darkness[iy, ix])
            raw_deficits.append(tgt_i - cur_i)
            # Multiply-layer residual transmittance needed above existing canvas ink
            rem_i = max(0.0, 1.0 - (1.0 - min(0.95, tgt_i)) / max(0.10, 1.0 - min(0.90, cur_i)))
            rem_vals.append(rem_i)
        if max(rem_vals, default=0.0) < 0.025 and float(np.mean(raw_deficits)) < 0.02:
            return None

    pr_val = max(0.18, min(0.98, float(np.mean(rem_vals if rem_vals else d_arr)) * (0.95 if rem_vals else 1.15)))
    role = str(mp.get("role") or "primary_contour")
    t_acc = 0.0
    pts_m = []
    for i, pt in enumerate(pts_raw):
        if i > 0:
            ds = math.hypot(float(pt[0]) - float(pts_raw[i - 1][0]), float(pt[1]) - float(pts_raw[i - 1][1]))
            t_acc += (ds / 0.22) * (apex_slowdown if (0.35 <= i / max(1, len(pts_raw) - 1) <= 0.65) else 1.0)
        di = float(d_arr[i]) if i < len(d_arr) else float(d_arr[-1])
        if rem_vals:
            if role == "color_wash":
                # color_wash uses pastel color_srgb_u8 directly, so pressure controls wash coverage rather than black graphite darkness.
                pi = max(0.48, min(0.90, rem_vals[i] * 2.4))
            else:
                pi = max(0.16, min(0.78, rem_vals[i] * 0.90))
        else:
            pi = max(0.36 if di >= 0.14 else 0.24, min(0.98, di * 1.38))
        pts_m.append({"x": round(float(pt[0]), 3), "y": round(float(pt[1]), 3), "pressure": round(pi, 4), "t_ms": round(t_acc, 2)})
    bref = "pencil_hatch_fine" if role == "hatching_shade" else ("watercolor_wash_soft" if role == "color_wash" else ("pencil_4b_dark" if pr_val >= 0.72 else "pencil_hb_calibrated"))
    # M2 samples already-composited pixels. Use those colors for chromatic washes;
    # for gray pencil, use the measured darkness to drive pressure with a calibrated ink color.
    color = list(mp.get("color_srgb_u8") or [24, 24, 24]) if role == "color_wash" else [24, 24, 24]
    merged_ids = list(mp.get("merged_stroke_ids") or [str(mp["stroke_id"])])
    return StrokePlan(
        stroke_id=f"{task_id}_m2_{mp['stroke_id']}",
        task_id=task_id,
        object_id=region_id,
        stage=stage,
        layer=("shading_wash" if stage == "shading_wash" else "main_lineart"),
        geometry_source="m2_reference_fallback",
        structure_revision=state_revision,
        points=pts_m,
        brush_ref=bref,
        size_px=round(max(1.25, min(5.0, float(np.mean(w_arr)))), 3),
        color_srgb_u8=color,
        planned_duration_ms=round(t_acc, 2),
        knowledge_refs=list(knowledge_refs),
        fallback_reason="conserved_reference_geometry_detail",
        provenance_params={
            "reference_geometry_id": str(mp["stroke_id"]),
            "merged_reference_ids": merged_ids,
            **({"ribbon_parent_id": mp["ribbon_parent_id"]} if mp.get("ribbon_parent_id") else {}),
        },
    )


def _canvas_roi(shape: tuple[int, int], bbox: list[float], margin: float = 0.) -> tuple[slice, slice]:
    """Intersect a continuous half-open rectangle with the canvas, never wrap."""
    h, w = shape
    x, y, bw, bh = bbox
    if bw <= 0 or bh <= 0:
        return np.s_[:0, :0]
    return np.s_[max(0, math.floor(y - margin)):max(0, min(h, math.ceil(y + bh + margin))),
                 max(0, math.floor(x - margin)):max(0, min(w, math.ceil(x + bw + margin)))]


def _protected_ink_mask(chosen: DrawingTask, highlights: np.ndarray) -> np.ndarray:
    protected = highlights.copy()
    h, w = protected.shape
    for hard in chosen.pdl.get("constraints", {}).get("hard", []):
        if hard.get("op") == "protect_mask" and hard.get("authority", "REQUIRED") == "REQUIRED" and "bbox_xywh" in hard:
            protected[_canvas_roi((h, w), hard["bbox_xywh"])] = True
    return protected


def _task_drawing_masks(
    chosen: DrawingTask, scene: SceneGraph, regions: dict[str, list[float]],
    evidence: dict[str, np.ndarray], current: np.ndarray, target: np.ndarray,
    *, measured_geometry: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    h, w = current.shape
    allowed = ~_protected_ink_mask(chosen, evidence["highlights"])
    obj = next((obj for obj in scene.objects if obj.object_id == chosen.region_id), None)
    is_draft = chosen.stage == "structure_draft"
    if obj is not None:
        margin = 4.5 if measured_geometry else 1.5
        bound = np.zeros_like(allowed)
        bound[_canvas_roi((h, w), regions[chosen.region_id], margin)] = True
        allowed &= bound
        for occluder in obj.occluded_by:
            if not measured_geometry and occluder in regions:
                allowed[_canvas_roi((h, w), regions[occluder])] = False
    hard_constraints = chosen.pdl.get("constraints", {}).get("hard", [])
    cap_dark_support = np.ones_like(allowed)
    for hard in hard_constraints:
        if hard.get("authority") == "FORBIDDEN":
            # These are safety/fidelity guards; a task cannot authorize removing them.
            return np.zeros_like(allowed), None
        if hard.get("op") == "cap_relative_darkness":
            if measured_geometry:
                cap_dark_support &= current <= target + .10
            else:
                allowed &= current < target + .02
        if hard.get("op") == "clip_by_verified_occluders" and hard.get("authority", "REQUIRED") == "REQUIRED" and obj is not None and not measured_geometry:
            for occluder in obj.occluded_by:
                if occluder in regions:
                    allowed[_canvas_roi((h, w), regions[occluder])] = False
    if is_draft:
        return allowed, None
    if chosen.stage == "shading_wash":
        shadow = evidence["shade"] >= .065
        if measured_geometry:
            shade_base = cv2.dilate(
                ((evidence["shade"] >= .04) | (target >= .085)).astype(np.uint8),
                np.ones((3, 3), np.uint8),
            ).astype(bool)
            shade_support = shade_base & (current <= target + .08) & ((target - current > .02) | (evidence["shade"] >= .045)) & cap_dark_support
            return allowed, shade_support
        allowed &= shadow & (current <= target + .04)
        return allowed, shadow & (target - current > .035)
    lines = ((target >= .065) | (evidence["line"] >= .065)) if measured_geometry else (evidence["line"] >= .07)
    line_support = cv2.dilate(lines.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & cap_dark_support
    return allowed, line_support


def _production_quality(
    task: DrawingTask, bbox: list[float], current: np.ndarray,
    target: np.ndarray, evidence: dict[str, np.ndarray],
    ownership: np.ndarray | None = None,
    max_overink_ratio: float = .35,
) -> tuple[bool, dict[str, float | None]]:
    roi = _canvas_roi(current.shape, bbox)
    expected = evidence["line"] if task.stage in {"lineart", "repair"} else target
    if task.stage == "shading_wash":
        shade_support = evidence["shade"][roi] >= .065
        expected_patch = np.where(shade_support, expected[roi], 0.)
        observed_patch = np.where(shade_support, current[roi], 0.)
    else:
        expected_patch, observed_patch = expected[roi], current[roi]
        if ownership is not None and task.stage in {"lineart", "repair"}:
            owner_patch = ownership[roi]
            expected_patch = np.where(owner_patch, np.maximum(expected_patch, target[roi]), 0.)
            observed_patch = np.where(owner_patch, observed_patch, 0.)
    scores = measure_local_canvas(
        expected_patch, observed_patch, evidence["highlights"][roi], highlight_observation=current[roi],
    )
    specs = task.pdl.get("calibrated_metrics") or [
        {"metric": "coverage_ratio", "min_threshold": task.completion_predicate.get("min_coverage", .35)},
        {"metric": "foreground_mae", "max_threshold": task.completion_predicate.get("max_residual_mae", .28)},
    ]
    passes = []
    for spec in specs:
        key = spec["metric"]
        value = scores.get(key)
        if value is None and key == "highlight_spill" and not evidence["highlights"][roi].any():
            passes.append(True)
        else:
            passes.append(value is not None and spec.get("min_threshold", 0.) <= value <= spec.get("max_threshold", 1.))
    return (
        bool(expected_patch.size) and all(passes) and scores["false_positive_ratio"] <= .25 and scores["overink_ratio"] <= max_overink_ratio,
        scores,
    )


def _eraser_improves_canvas(
    before_erase: np.ndarray, after_erase: np.ndarray, before_batch: np.ndarray,
    target: np.ndarray, bbox: list[float], allowed: np.ndarray,
    before_quality: dict[str, float | None], after_quality: dict[str, float | None],
) -> bool:
    """Only accept observed ink removal that preserves the reference and neighboring work."""
    roi = _canvas_roi(target.shape, bbox)
    if not target[roi].size:
        return False
    # Readback is quantized. Allow two 8-bit levels when comparing individual pixels.
    removed = before_erase - after_erase
    changed_outside = np.abs(removed) > 2 / 255
    changed_outside[roi] = False
    if changed_outside.any() or np.any(removed < -2 / 255) or np.any((removed > 2 / 255) & ~allowed):
        return False
    protected = np.minimum(before_batch[roi], target[roi])
    if np.any(after_erase[roi] < protected - 2 / 255):
        return False
    if after_quality["overink_ratio"] >= before_quality["overink_ratio"]:
        return False
    for metric in ("coverage_ratio", "contour_f1", "foreground_mae", "false_positive_ratio", "highlight_spill"):
        previous, actual = before_quality[metric], after_quality[metric]
        if previous is None and actual is None:
            continue
        if actual is None or previous is None:
            return False
        if metric in {"coverage_ratio", "contour_f1"}:
            if actual < previous:
                return False
        elif actual > previous:
            return False
    return True


def _stage_guard(objective, bbox, evidence, target, before, after):
    """Observe the same support on both frames; never relax a quality gate."""
    roi = _canvas_roi(target.shape, bbox)
    old, new = before[roi], after[roi]
    if objective == "preserve_separation":
        # Label the whole reference once per comparison: a curve leaving and
        # re-entering the ROI must not be mistaken for two different lines.
        labels = evidence.get("line_components")
        if labels is None:
            _, labels = cv2.connectedComponents((evidence["line"] > .09).astype(np.uint8))
        reference = labels[roi]

        def merged_pairs(canvas):
            _, observed = cv2.connectedComponents((canvas > .085).astype(np.uint8))
            mask = (observed != 0) & (reference != 0)
            pairs = np.unique(np.column_stack((observed[mask], reference[mask])), axis=0)
            groups = {}
            for group, ref in pairs:
                groups.setdefault(group, set()).add(ref)
            return [group for group in groups.values() if len(group) > 1]

        previous = merged_pairs(old)
        merged = merged_pairs(new)
        # Compare identities, not just counts. Replacing a bad join with
        # another bad join is still a conflict.
        introduced = sum(not any(group <= prior for prior in previous) for group in merged)
        return {"objective": objective, "previous_joins": len(previous), "current_joins": len(merged),
                "new_joins": introduced, "veto": bool(introduced)}
    if objective == "balance_tone":
        support = evidence["shade"][roi] >= .065
        wanted = target[roi][support]
        a, b = old[support], new[support]
        old_error = float(np.abs(a - wanted).sum(dtype=np.float64))
        new_error = float(np.abs(b - wanted).sum(dtype=np.float64))
        excess = int(((b - wanted > .20) & (b > a + 2 / 255)).sum())
        return {"objective": objective, "support_px": int(wanted.size), "new_excess_px": excess,
                "absolute_error_before": old_error, "absolute_error_after": new_error,
                "veto": bool(excess and new_error > old_error)}
    raise ValueError("Unsupported stage objective")


def _contour_quality_advances(
    before: dict[str, float | None], after: dict[str, float | None],
) -> bool:
    coverage_before, coverage_after = before["coverage_ratio"], after["coverage_ratio"]
    if coverage_before is None or coverage_after is None or coverage_after <= coverage_before:
        return False
    f1_before, f1_after = before["contour_f1"], after["contour_f1"]
    if f1_before is None or f1_after is None or f1_after < f1_before:
        return False
    for metric in ("foreground_mae", "false_positive_ratio", "highlight_spill"):
        a, b = before[metric], after[metric]
        if (a is None) != (b is None) or (a is not None and b > a):
            return False
    return True


def _final_overink_limit(object_type: str) -> float:
    return 0.22 if object_type == "eye" else 0.30


def _relative_ink_density(before: np.ndarray, darkness: np.ndarray) -> float:
    # New ink multiplies the transmittance remaining on the observed canvas.
    transmittance = np.maximum(1. - before, 1. / 255.)
    new_ink = np.clip((darkness - before) / transmittance, 0., .98)
    return float(np.median(-np.log1p(-new_ink)))


def _reference_pixel_samples(points: list[list[float]], shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    xy = np.asarray(points, dtype=np.float64)
    samples = []
    for start, end in zip(xy, xy[1:]):
        count = math.ceil(float(np.linalg.norm(end - start))) + 1
        samples.extend(np.linspace(start, end, max(2, count)))
    unique = np.unique(np.rint(samples).astype(np.int32), axis=0)
    h, w = shape
    x, y = unique.T
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    return y[valid], x[valid]


def _separate_ink_passes(strokes: list[StrokePlan]) -> tuple[list[StrokePlan], list[StrokePlan]]:
    """Require fresh canvas feedback between overlapping M2 passes.

    Keep independent families in parallel and fragments of the same path
    together. Only reference geometry can be continued by the planner.
    """
    bases = {sid for s in strokes if not s.provenance_params.get("accent_parent_id")
             for sid in s.provenance_params.get("merged_reference_ids", ())}
    present = bases | {s.provenance_params.get("reference_geometry_id") for s in strokes}
    ready, later = [], []
    selected = {}
    for stroke in strokes:
        params = stroke.provenance_params
        sid = params.get("reference_geometry_id")
        parent = params.get("ribbon_parent_id")
        wait = False
        if sid:
            if params.get("accent_parent_id") and sid in bases:
                wait = True
            elif parent:
                wait = parent in present or selected.setdefault(parent, sid) != sid
        (later if wait else ready).append(stroke)
    if later and not ready:
        raise ValueError("Cyclic ink pass dependencies")
    return ready, later


def _accent_headroom(points: list[dict], target: np.ndarray, current: np.ndarray) -> float:
    """Fraction of original ink still needed on the sampled centreline.

    For a black overlay, d_after = d_before + (1 - d_before) * alpha.
    Sum required alpha over unique pixels so motor sample density cannot
    inflate the budget. This is a cap on the plan, not a brush calibration.
    """
    if len(points) < 2:
        return 1.
    ys, xs = _reference_pixel_samples([[p["x"], p["y"]] for p in points], target.shape)
    wanted = target[ys, xs]
    observed = current[ys, xs]
    budget = float(wanted.sum())
    if not budget:
        return 0.
    required = np.maximum(wanted - observed, 0.) / np.maximum(1. - observed, 1. / 255.)
    return min(1., float(required.sum()) / budget)


def _short_residual_observation(
    points: list[list[float]], target: np.ndarray, current: np.ndarray,
) -> str:
    """Use real target pixels before treating a very short, light primitive as noise."""
    ys, xs = _reference_pixel_samples(points, target.shape)
    desired = target[ys, xs]
    observed = current[ys, xs]
    on_reference = desired >= .065
    if int(np.count_nonzero(on_reference)) < 2:
        return "RESIDUAL_NOISE_FILTER"
    if int(np.count_nonzero(on_reference & (desired - observed > .035))) < 2:
        return "RESIDUAL_NO_MEASURED_DEFICIT"
    return "RESIDUAL_HAS_MEASURED_DEFICIT"


def _missing_committed_reference_ids(
    primitives: list[dict[str, Any]], committed: set[str], rejected: set[str],
    target: np.ndarray, current: np.ndarray, allowed: np.ndarray,
) -> set[str]:
    """Reopen only a complete, previously acknowledged contour whose ink is now absent."""
    missing: set[str] = set()
    for primitive in primitives:
        sid = str(primitive["stroke_id"])
        ids = set(primitive.get("merged_stroke_ids") or [sid])
        if (not ids.issubset(committed) or (ids | {sid}) & rejected
                or primitive.get("role", "primary_contour") not in {"primary_contour", "secondary_detail"}):
            continue
        points = primitive.get("points_xy") or []
        if len(points) < 2 or any(not (0 <= x < target.shape[1] and 0 <= y < target.shape[0]) for x, y in points):
            continue
        ys, xs = _reference_pixel_samples(points, target.shape)
        supported = target[ys, xs] >= .065
        if not len(xs) or supported.mean() < .8 or np.count_nonzero(supported) < 2 or not allowed[ys, xs].all():
            continue
        if np.all(current[ys, xs] < .05):
            missing.update(ids | {sid})
    return missing


def _feedback_metrics_violation(task: DrawingTask, revised: dict[str, Any]) -> str | None:
    if task.pdl.get("priority_binding") != revised.get("priority_binding"):
        return "CHANGED_PRIORITY_EVIDENCE"
    if task.pdl.get("stage_objective") != revised.get("stage_objective"):
        return "CHANGED_STAGE_OBJECTIVE"
    if task.pdl.get("stage_objective") and (
            revised.get("stage") != task.stage or revised.get("strategy") != task.pdl.get("strategy")):
        return "CHANGED_OBJECTIVE_EVIDENCE"
    violation = feedback_patch_violation(task.pdl, revised)
    if violation:
        return violation
    metrics = revised.get("calibrated_metrics", [])
    if not isinstance(metrics, list) or any(metric not in metrics for metric in task.pdl.get("calibrated_metrics", [])):
        return "REMOVED_CALIBRATED_METRIC"
    return None


def _intent_evidence(contract, attempt, release, frame, measured, quality, retries):
    """Distinguish this batch's observed effect from current local sufficiency."""
    before, after = attempt.get("frame_before"), attempt.get("frame_after_dispatch")
    ids = attempt.get("acknowledged_ids", [])
    pdl = contract["pdl"]
    return {
        "decision_ref": attempt["decision_ref"], "goal": contract["goal"], "stage": contract["stage"],
        "knowledge_release_id": release, "knowledge_refs": (pdl.get("strategy") or {}).get("knowledge_refs", []),
        "stage_objective": pdl.get("stage_objective"), "dispatch_guard": attempt.get("stage_guard"),
        "acknowledged_count": len(ids),
        "acknowledged_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        "dispatch_changed_canvas": ("UNKNOWN" if not before or not after else "TRUE" if before != after else "FALSE"),
        "restored_frame": attempt.get("frame_after_restore"), "retries_used": retries,
        "current_frame": frame, "local_quality": quality,
        "local_gate": "UNKNOWN" if measured is None else "TRUE" if measured else "FALSE",
        "causal_contribution": "UNVERIFIED",
    }


def run_rolling_drawing_loop(
    scene: SceneGraph,
    state: StructureState,
    adapter: CpuPurePencilAdapter,
    *,
    registry: KnowledgeRegistry | None = None,
    reference_m2_primitives: list[dict[str, Any]] | None = None,
    reference_coverage: dict[str, Any] | None = None,
    reference_evidence: dict[str, np.ndarray] | None = None,
    target_darkness: np.ndarray | None = None,
    include_draft: bool = True,
    include_shading: bool = True,
    max_batch_strokes: int = 64,
    global_action_budget: int = 6000,
    max_retries_per_task: int = 3,
    min_gain_threshold: float = 0.002,
    mid_run_hook: Any | None = None,
    stroke_synthesizer: Any | None = None,
    ir_task_hints: dict[str, dict[str, Any]] | None = None,
    authoritative_tasks: list[DrawingTask] | None = None,
    replan_callback: Any | None = None,
    phase_review_callback: Any | None = None,
    stage_aware_rollback: bool = False,
    separate_ink_passes: bool = False,
    coordination: dict | None = None,
    knowledge_release_id: str | None = None,
    profile_batches: bool = False,
) -> dict[str, Any]:
    """Execute bounded-batch closed-loop rolling planning with 100% reference coverage conservation & local arbitration."""
    t_start = time.monotonic()
    regions_map = {o.object_id: o.bbox_xywh for o in scene.objects}

    # S03: Reference Geometry Coverage Conservation (ZERO silent dropping!)
    coverage_report: dict[str, Any] | None = None
    m2_by_region: dict[str, list[dict[str, Any]]] = {}
    residual_ids: list[str] = []
    if reference_coverage is not None or reference_m2_primitives:
        coverage_report = (reference_coverage if reference_coverage is not None
                           else conserve_reference_geometry(scene, reference_m2_primitives or []))
        occ_by_obj = {
            o.object_id: [regions_map[oid] for oid in o.occluded_by if oid in regions_map]
            for o in scene.objects
        }
        for rid, plist in coverage_report["by_region"].items():
            if plist:
                m2_by_region[rid] = reconstruct_topology_safe_curves(plist, occluder_bboxes_by_obj={rid: occ_by_obj.get(rid, [])}, max_gap_px=6.0)
        for cid, plist in coverage_report["residual_clusters"].items():
            residual_ids.append(cid)
            regions_map[cid] = coverage_report["residual_bboxes"][cid]
            m2_by_region[cid] = plist  # Unresolved geometry has no evidence for inferred connectors.

    ownership_masks: dict[str, np.ndarray] = {}
    if reference_evidence is not None:
        for region, primitives in m2_by_region.items():
            owned = np.zeros((adapter.height_px, adapter.width_px), np.uint8)
            for primitive in primitives:
                if primitive.get("role", "primary_contour") in {"primary_contour", "secondary_detail"}:
                    xy = np.rint(primitive["points_xy"]).astype(np.int32)
                    widths = primitive.get("widths_px") or [1.]
                    cv2.polylines(owned, [xy], False, 1, max(2, round(float(np.mean(widths)) + 2)))
            if owned.any():
                ownership_masks[region] = owned.astype(bool)

    if authoritative_tasks is not None:
        tasks = list(authoritative_tasks)
        auth_order = {t.task_id: idx for idx, t in enumerate(tasks)}
    else:
        tasks = build_task_dag(
            scene,
            state,
            registry,
            residual_cluster_ids=residual_ids,
            include_draft=include_draft,
            include_shading=include_shading,
            max_batch_strokes=max_batch_strokes,
            max_retries=max_retries_per_task,
        )
        auth_order = None

    emitted_m2_sids: set[str] = set()
    rejected_m2_sids: set[str] = set()
    filtered_noise_m2_sids: set[str] = set()
    committed_m2_by_task: dict[str, set[str]] = {}
    reopened_reference_tasks: set[str] = set()
    skipped_canvas_evidence: dict[str, tuple[str, bool]] = {}
    completed_contour_transitions: dict[str, dict[str, Any]] = {}
    phase_review_attempted = False
    accepted_actions_by_task: dict[str, int] = {}
    retry_opacity: dict[tuple, float] = {}
    committed_tone: dict[str, float] = {}
    retry_width: dict[tuple[str, str], float] = {}
    task_initial_overink: dict[str, float] = {}
    wash_by_region = {t.region_id: t for t in tasks if t.stage == "shading_wash"}
    deferred_reference_strokes: dict[str, list[StrokePlan]] = {}
    emitted_semantic_tasks: set[str] = set()
    full_canvas_draft_emitted = False
    draft_dimmed_for_lineart = False
    decision_traces: list[dict[str, Any]] = []
    feedback_events: list[dict[str, Any]] = []
    arbitration_log: list[dict[str, Any]] = []
    eraser_correction_events: list[dict[str, Any]] = []
    batch_generation_log: list[dict[str, Any]] = []
    decision_contracts: dict[str, dict] = {}
    candidate_cache: dict[str, tuple[int, list[StrokePlan]]] = {}
    cache_invalidations = 0
    step_seq = 0
    total_executed_strokes = 0
    unconfirmed_eraser_actions = 0
    last_region_id: str | None = None
    pen_xy: tuple[float, float] | None = None
    best_checkpoint_id: str | None = None
    anchor_ids = (coordination or {}).get("anchor_task_ids", [])
    by_id = {t.task_id: t for t in tasks}
    anchor_rank = {by_id[tid].region_id: i for i, tid in enumerate(anchor_ids)}
    if len(anchor_rank) != len(anchor_ids):
        raise ValueError("Coordination lost a distinct execution region")
    best_global_mae = float("inf")
    production = reference_evidence is not None and target_darkness is not None
    terminal_status = "COMPLETED"

    if production and any(t.pdl.get("stage_objective") == "preserve_separation" for t in tasks):
        _, labels = cv2.connectedComponents((reference_evidence["line"] > .09).astype(np.uint8))
        reference_evidence = {**reference_evidence, "line_components": labels}

    def overink_limit(task: DrawingTask) -> float:
        if stage_aware_rollback and task.stage in {"lineart", "repair"}:
            return _final_overink_limit(task.object_type)
        return max(.35, task_initial_overink[task.task_id] + .03)

    while True:
        if total_executed_strokes + unconfirmed_eraser_actions >= global_action_budget:
            terminal_status = "BUDGET_EXHAUSTED"
            break

        obs = adapter.observe(regions_map, target_darkness=target_darkness)
        if not obs.valid:
            feedback_events.append({"step": step_seq, "obs_valid": False, "error": obs.error_reason, "replan_triggered": False})
            terminal_status = "OBSERVATION_FAILED"
            break

        if obs.revision > state.revision:
            state.revision = obs.revision
        stale_keys = [k for k, (rev_k, _) in candidate_cache.items() if rev_k != state.revision]
        for sk in stale_keys:
            del candidate_cache[sk]
            cache_invalidations += 1

        if mid_run_hook is not None:
            hook_fired = mid_run_hook(step_seq, adapter, state, tasks, obs)
            if hook_fired:
                adapter.refresh_canvas()
                obs = adapter.observe(regions_map, target_darkness=target_darkness)
                if not obs.valid:
                    terminal_status = "OBSERVATION_FAILED"
                    break
                state.revision = max(state.revision + 1, obs.revision)
                cache_invalidations += len(candidate_cache)
                candidate_cache.clear()
                for t in list(tasks):
                    if t.status == "COMPLETED" and t.stage == "lineart":
                        rm_now = obs.region_metrics.get(t.region_id, {})
                        if rm_now.get("coverage", 1.0) < 0.12 and target_darkness is not None:
                            rep_id = f"repair_{t.region_id}_r{state.revision}"
                            if not any(x.task_id == rep_id for x in tasks):
                                tasks.append(
                                    DrawingTask(
                                        task_id=rep_id,
                                        goal=f"Repair externally damaged region {t.region_id}",
                                        region_id=t.region_id,
                                        object_type=t.object_type,
                                        stage="repair",
                                        dependencies=[],
                                        preconditions=["obs_valid"],
                                        completion_predicate={"min_coverage": 0.20, "max_residual_mae": 0.28},
                                        max_retries=max_retries_per_task,
                                        max_batch_strokes=max_batch_strokes,
                                        state_revision=state.revision,
                                    )
                                )
                                feedback_events.append({
                                    "step": step_seq, "obs_valid": True, "region_id": t.region_id,
                                    "replan_triggered": True, "reason": "EXTERNAL_DAMAGE_REPAIR_SCHEDULED",
                                    "residual_reduction": 0.0,
                                })

        done_ids = {t.task_id for t in tasks if t.status == "COMPLETED" or (not production and t.status == "SKIPPED")}
        if skipped_canvas_evidence:
            pending_dependencies = {
                dependency for task in tasks if task.status in {"PENDING", "READY", "IN_PROGRESS"}
                for dependency in task.dependencies
            }
            for task in tasks:
                proof = skipped_canvas_evidence.get(task.task_id)
                if proof is None or task.task_id not in pending_dependencies or task.status != "SKIPPED":
                    continue
                frame_hash, verified = proof
                if frame_hash != obs.frame_hash:
                    passes, scores = _production_quality(
                        task, regions_map[task.region_id], adapter.current_darkness(), target_darkness,
                        reference_evidence, ownership_masks.get(task.region_id), max_overink_ratio=_final_overink_limit(task.object_type),
                    )
                    verified = passes and (scores.get("coverage_ratio") or 0.) > 0.
                    skipped_canvas_evidence[task.task_id] = (obs.frame_hash, verified)
                if verified:
                    done_ids.add(task.task_id)
        ready = [
            t for t in tasks
            if t.status in ("PENDING", "READY", "IN_PROGRESS")
            and t.pdl.get("authority") != "FORBIDDEN"
            and all(d in done_ids for d in t.dependencies)
        ]
        if not ready:
            if production:
                unfinished = [t for t in tasks if t.status in {"PENDING", "READY", "IN_PROGRESS"}]
                status_by_id = {t.task_id: t.status for t in tasks}
                for task in unfinished:
                    task.status = "CANCELLED" if task.pdl.get("authority") == "FORBIDDEN" else "BLOCKED"
                    if task.status == "BLOCKED":
                        blockers = {d: status_by_id.get(d, "MISSING") for d in task.dependencies if d not in done_ids}
                        unverified_skips = [d for d, status in blockers.items() if status == "SKIPPED"]
                        feedback_events.append({
                            "step": step_seq, "task_id": task.task_id, "region_id": task.region_id,
                            "reason": "TASK_BLOCKED_BY_DEPENDENCIES", "obs_valid": True,
                            "frame_hash": obs.frame_hash,
                            "dependencies": blockers,
                            **({"unverified_skips": unverified_skips} if unverified_skips else {}),
                        })
                if any(task.status == "BLOCKED" for task in tasks):
                    terminal_status = "BLOCKED_DEPENDENCIES"
                elif any(task.status == "FAILED" for task in tasks):
                    terminal_status = "PARTIAL_WITH_FAILURES"
                else:
                    terminal_status = "QUALITY_PASS"
            elif any(t.status == "FAILED" for t in tasks):
                terminal_status = "PARTIAL_WITH_FAILURES"
            break

        scored = []
        for t in ready:
            sc, bd = _score_task_priority(t, obs, registry, last_region_id, pen_xy, regions_map)
            if auth_order is not None and t.task_id in auth_order:
                rank_boost = 100.0 / (1.0 + float(auth_order[t.task_id]))
                sc = sc + rank_boost
                bd["pdl_authoritative_rank"] = auth_order[t.task_id]
            t.priority_breakdown = bd
            scored.append((sc, t))
        scored.sort(key=lambda x: (
            x[1].stage != "structure_draft",
            x[1].pdl.get("authority") != "REQUIRED",
            x[1].pdl["priority_rank"] if x[1].pdl.get("priority_rank") is not None else float("inf"),
            -x[0], x[1].task_id,
        ))
        local_choice = scored[0][1]
        schedule = None
        if coordination and local_choice.stage not in {"structure_draft", "repair"}:
            # Existing hard dependencies, draft, repair and authority gates
            # precede the soft focal ordering. Unrelated tasks remain eligible.
            def rank(item):
                task = item[1]
                index = anchor_rank.get(task.region_id, len(anchor_ids))
                detail = int(task.task_id not in anchor_ids)
                return (detail, index) if coordination["mode"] == "anchors_first" else (index, detail)
            slots = [i for i, (_, t) in enumerate(scored)
                     if t.region_id in anchor_rank and t.stage in {"lineart", "shading_wash"}
                     and (t.pdl.get("authority") == "REQUIRED") == (local_choice.pdl.get("authority") == "REQUIRED")]
            ranked = sorted((scored[i] for i in slots), key=rank)
            for i, item in zip(slots, ranked):
                scored[i] = item
            schedule = {**coordination, "local_choice": local_choice.task_id,
                        "selected": scored[0][1].task_id, "ready": [t.task_id for _, t in scored],
                        "confirmed": [i for i in anchor_ids if i in done_ids]}
        chosen = scored[0][1]
        rechecked_anchors = {}
        if production and coordination and chosen.stage == "shading_wash" and chosen.region_id in anchor_rank:
            # Recheck the selected task's anchors against this frame, never a
            # stale completion bit. A damaged prerequisite blocks only its DAG.
            lost = []
            for tid in anchor_ids:
                if tid not in chosen.dependencies:
                    continue
                anchor = by_id[tid]
                valid, metrics = _production_quality(
                    anchor, regions_map[anchor.region_id], adapter.current_darkness(), target_darkness,
                    reference_evidence, ownership_masks.get(anchor.region_id),
                    max_overink_ratio=_final_overink_limit(anchor.object_type))
                if not valid or not (metrics.get("coverage_ratio") or 0.):
                    lost.append(tid)
                else:
                    rechecked_anchors[tid] = metrics
            if lost:
                chosen.status = "BLOCKED"
                feedback_events.append({"reason": "ANCHOR_EVIDENCE_LOST", "step": step_seq,
                                        "task_id": chosen.task_id, "anchor_ids": lost, "frame_hash": obs.frame_hash})
                continue
        if (phase_review_callback is not None and not phase_review_attempted and production
                and chosen.status in {"PENDING", "READY"} and chosen.stage == "shading_wash"
                and chosen.pdl.get("region_refs") and chosen.region_id in completed_contour_transitions):
            transition = completed_contour_transitions[chosen.region_id]
            if (transition["task_id"] in chosen.dependencies and (transition["frame_after"] == obs.frame_hash
                    or transition["task_id"] in rechecked_anchors)):
                if transition["frame_after"] != obs.frame_hash:
                    transition = {**transition, "revalidated_frame": obs.frame_hash,
                                  "original_quality": transition["quality"],
                                  "quality": rechecked_anchors[transition["task_id"]]}
                if "revalidated_frame" in transition:
                    transition["intent"] = {**transition["intent"], "current_frame": obs.frame_hash,
                                            "local_quality": transition["quality"], "local_gate": "TRUE"}
                x, y, w, h = (round(v) for v in regions_map[chosen.region_id])
                roi = np.s_[max(0, y):max(0, y + h), max(0, x):max(0, x + w)]
                shade = reference_evidence["shade"][roi] >= .065
                current_patch = adapter.current_darkness()[roi]
                target_patch = target_darkness[roi]
                shade_deficit = shade & ~reference_evidence["highlights"][roi] & (target_patch - current_patch > .035)
                deficit_count = int(np.count_nonzero(shade_deficit))
                if deficit_count >= 4 and np.any(shade & (current_patch >= .065)):
                    phase_review_attempted = True
                    summary = {
                        "phase_transition": transition,
                        "previous_frame_hash": transition["frame_before"],
                        "canvas_frame_hash": obs.frame_hash,
                        "canvas_revision": obs.revision,
                        "region_id": chosen.region_id,
                        "current_region_metrics": obs.region_metrics.get(chosen.region_id, {}),
                        "shade_deficit_px": deficit_count,
                        "existing_tasks": [{"id": t.task_id, "depends_on": list(t.dependencies)} for t in tasks],
                    }
                    response = phase_review_callback(deepcopy(chosen), summary, adapter)
                    revision_changed = adapter.revision != obs.revision
                    try:
                        adapter.refresh_canvas()
                        refreshed = adapter.observe(regions_map, target_darkness=target_darkness)
                    except (OSError, RuntimeError):
                        refreshed = None
                    if refreshed is None or not refreshed.valid:
                        terminal_status = "OBSERVATION_FAILED"
                        break
                    state.revision = max(state.revision, refreshed.revision)
                    verdict = response.get("decision") if response.get("ok") else response.get("code", "REVIEW_FAILED")
                    if revision_changed or refreshed.frame_hash != obs.frame_hash:
                        verdict = "STALE_CANVAS"
                        anchor = next(task for task in tasks if task.task_id == transition["task_id"])
                        valid_anchor, _ = _production_quality(
                            anchor, regions_map[anchor.region_id], adapter.current_darkness(), target_darkness,
                            reference_evidence, ownership_masks.get(anchor.region_id),
                            max_overink_ratio=overink_limit(anchor),
                        )
                        if not valid_anchor:
                            anchor.status = "FAILED"
                            verdict = "STALE_CANVAS_PREREQUISITE_LOST"
                    elif verdict == "PATCH":
                        proposed = response.get("revised_task")
                        if (not isinstance(proposed, dict) or proposed.get("id") != chosen.task_id
                                or proposed.get("stage") != chosen.stage or proposed.get("depends_on") != chosen.dependencies):
                            verdict = "CHANGED_TRANSITION_BINDING"
                        else:
                            violation = _feedback_metrics_violation(chosen, proposed)
                            if violation:
                                verdict = violation
                            else:
                                updates = {key: proposed[key] for key in ("skills", "strategy") if key in proposed}
                                updates["constraints"] = {
                                    **chosen.pdl.get("constraints", {}),
                                    "soft": proposed.get("constraints", {}).get("soft", []),
                                }
                                if any(chosen.pdl.get(key) != value for key, value in updates.items()):
                                    chosen.pdl = {**chosen.pdl, **updates, "_phase_reviewed": True}
                                else:
                                    verdict = "UNCHANGED_PATCH"
                    feedback_events.append({
                        "step": step_seq, "task_id": chosen.task_id, "region_id": chosen.region_id,
                        "obs_valid": True, "reason": "L1_PHASE_REVIEW", "decision": verdict,
                        "frame_hash": obs.frame_hash, "phase_transition": transition,
                    })
                    continue
        chosen.status = "IN_PROGRESS"
        chosen.state_revision = state.revision

        rm_pre = obs.region_metrics.get(chosen.region_id, {})
        if (
            not production
            and chosen.stage in ("lineart", "shading_wash")
            and target_darkness is not None
            and rm_pre.get("coverage", 0.0) >= 0.85
            and rm_pre.get("residual_mae", 1.0) <= 0.12
            and chosen.task_id not in emitted_semantic_tasks
        ):
            chosen.status = "SKIPPED"
            feedback_events.append({
                "step": step_seq, "obs_valid": True, "region_id": chosen.region_id,
                "replan_triggered": True, "reason": "ALREADY_COMPLETED_ON_CANVAS_SKIPPED",
                "residual_reduction": 0.0,
            })
            step_seq += 1
            continue

        target_dark_region = 0.0 if reference_evidence is not None else 0.55
        if target_darkness is not None and chosen.region_id in regions_map:
            bx, by, bw, bh = [int(round(v)) for v in regions_map[chosen.region_id]]
            patch_t = target_darkness[max(0, by) : min(adapter.height_px, by + max(1, bh)), max(0, bx) : min(adapter.width_px, bx + max(1, bw))]
            if reference_evidence is not None and chosen.stage == "shading_wash":
                patch_t = reference_evidence["shade"][max(0, by):min(adapter.height_px, by + max(1, bh)),
                                                      max(0, bx):min(adapter.width_px, bx + max(1, bw))]
            if patch_t.size > 0:
                if reference_evidence is not None:
                    target_dark_region = float(np.mean(patch_t))
                elif np.any(patch_t > 0.08):
                    target_dark_region = float(np.mean(patch_t[patch_t > 0.08]))

        # OHD-016: Scope object-bound predicates strictly to completed tasks that are bound to
        # `chosen` via transitive dependency ancestry, same region_id, or scene parent_id.
        task_by_id = {t.task_id: t for t in tasks}
        bound_ancestors: set[str] = set()
        stack = list(chosen.dependencies)
        while stack:
            dep_id = stack.pop()
            if dep_id not in bound_ancestors:
                bound_ancestors.add(dep_id)
                dep_task = task_by_id.get(dep_id)
                if dep_task is not None:
                    stack.extend(dep_task.dependencies)
        chosen_scene_obj = next((o for o in scene.objects if o.object_id == chosen.region_id), None)
        bound_region_ids = {chosen.region_id}
        if chosen_scene_obj is not None and chosen_scene_obj.parent_id:
            bound_region_ids.add(chosen_scene_obj.parent_id)

        sat_pre = {"canvas_initialized", "layer_selected", "pdl_compiled"}
        for t in tasks:
            if t.status != "COMPLETED":
                continue
            if t.task_id not in bound_ancestors and t.region_id not in bound_region_ids:
                continue
            sat_pre.add(f"{t.stage}_completed")
            sat_pre.add(f"{t.object_type}_{t.stage}_completed")
            if t.stage == "structure_draft":
                sat_pre.add("structure_draft_ready")
                sat_pre.add(f"{t.object_type}_structure_ready")
                if t.object_type in {"hair_group", "hair_clump"}:
                    sat_pre.add("hair_flow_ready")
            elif t.stage == "lineart":
                sat_pre.add("lineart_boundary_ready")
                sat_pre.add(f"{t.object_type}_lineart_ready")
                if t.object_type == "eye":
                    sat_pre.add("eye_contours_committed")
            elif t.stage == "shading_wash":
                sat_pre.add("shading_committed")
                sat_pre.add(f"{t.object_type}_shading_ready")
        k_params = (
            registry.resolve_for_task(
                object_type=chosen.object_type,
                stage=("lineart" if chosen.stage == "repair" else chosen.stage),
                target_mean_darkness=target_dark_region,
                medium="pencil",
                satisfied_preconditions=sat_pre,
            )
            if registry is not None
            else {"occlusion_clip": True, "hatch_angle_deg": None, "hatch_burst_count": 3, "mean_darkness": target_dark_region, "entry_taper": 0.25, "exit_taper": 0.25, "apex_slowdown": 1.0, "applied_rule_ids": []}
        )

        for _rid in (k_params.get("applied_rule_ids") or []):
            if _rid not in chosen.knowledge_refs:
                chosen.knowledge_refs.append(_rid)

        hint = (ir_task_hints or {}).get(chosen.task_id, {})
        if ((chosen.pdl.get("_l1_replanned") or chosen.pdl.get("_phase_reviewed"))
                and isinstance(chosen.pdl.get("skills"), list)):
            revised = {**chosen.pdl, "id": chosen.task_id}
            hint = extract_ir_task_hints({"tasks": [revised]})[chosen.task_id]
        skills = hint.get("skills", {})
        if skills:
            # Specialized operators override generic curve/patch parameters
            # independent of contract list order, as in extract_ir_task_hints.
            for name in sorted(skills, key=lambda op: op not in ("DRAW_CURVE", "DRAW_HATCHING_PATCH")):
                skill = skills[name]
                for parameter in ("mean_darkness", "hatch_angle_deg", "apex_slowdown", "entry_taper", "exit_taper"):
                    if parameter in skill:
                        k_params[parameter] = skill[parameter]
                if "burst_size" in skill or "hatch_burst_count" in skill:
                    k_params["hatch_burst_count"] = skill.get("burst_size", skill.get("hatch_burst_count"))
        current = adapter.current_darkness() if reference_evidence is not None else None
        allowed, support = (None, None) if current is None else _task_drawing_masks(
            chosen, scene, regions_map, reference_evidence, current, target_darkness,
        )
        shade_allowed = reference_evidence is None or chosen.stage != "shading_wash" or (
            bool({"VOLUMETRIC_HATCHING", "DRAW_HATCHING_PATCH"} & skills.keys())
            and support is not None and np.any(support & allowed)
        )

        shadow_box = None
        if shade_allowed and chosen.stage == "shading_wash" and support is not None:
            shadow_points = cv2.findNonZero((support & allowed).astype(np.uint8))
            if shadow_points is not None:
                shadow_box = list(cv2.boundingRect(shadow_points))
        deferred = deferred_reference_strokes.get(chosen.task_id, [])

        if chosen.stage == "lineart" and include_draft and state.draft_layer_visible and not draft_dimmed_for_lineart:
            adapter.set_layer_opacity("sketch_guides", 0.14)
            draft_dimmed_for_lineart = True
            obs = adapter.observe(regions_map, target_darkness=target_darkness)
            if not obs.valid:
                terminal_status = "OBSERVATION_FAILED"
                break
            rm_pre = obs.region_metrics.get(chosen.region_id, {})
            if current is not None:
                current = adapter.current_darkness()
                allowed, support = _task_drawing_masks(
                    chosen, scene, regions_map, reference_evidence, current, target_darkness,
                )

        # Candidate A: Semantic structural curves (emit once per task unless repair)
        sem_strokes: list[StrokePlan] = []
        sem_err: str | None = None
        if (not deferred and shade_allowed and chosen.region_id in state.models and chosen.pdl.get("origin") != "reference_preservation"
                and (chosen.task_id not in emitted_semantic_tasks or chosen.stage == "repair")):
            gen_stage = "lineart" if chosen.stage == "repair" else chosen.stage
            if gen_stage == "structure_draft" and m2_by_region:
                adapter.set_layer_opacity("sketch_guides", 0.55)
                if not full_canvas_draft_emitted:
                    sem_strokes = generate_full_canvas_construction_draft(
                        scene,
                        state,
                        m2_by_region,
                        task_id=f"{chosen.task_id}_r{chosen.retries_used}_s{step_seq}",
                        knowledge_refs=list(k_params.get("applied_rule_ids", [])),
                        max_total_strokes=128,
                    )
                    full_canvas_draft_emitted = True
                else:
                    sem_strokes = generate_full_canvas_construction_draft(
                        scene,
                        state,
                        m2_by_region,
                        task_id=f"{chosen.task_id}_r{chosen.retries_used}_s{step_seq}",
                        knowledge_refs=list(k_params.get("applied_rule_ids", [])),
                        max_total_strokes=24,
                        target_region_id=chosen.region_id,
                    )
            if not sem_strokes:
                sem_strokes, sem_err = generate_semantic_curves(
                    state,
                    chosen.region_id,
                    task_id=f"{chosen.task_id}_r{chosen.retries_used}_s{step_seq}",
                    stage=gen_stage,
                    occlusion_clip=bool(k_params.get("occlusion_clip", True)),
                    hatch_angle_deg=k_params.get("hatch_angle_deg"),
                    hatch_burst_count=int(k_params.get("hatch_burst_count", 3)),
                    hatch_bbox_xywh=shadow_box,
                    hatch_spacing_px=hint.get("spacing_px") if shadow_box else None,
                    mean_darkness=float(k_params.get("mean_darkness", target_dark_region)),
                    entry_taper=float(k_params.get("entry_taper", 0.25)),
                    exit_taper=float(k_params.get("exit_taper", 0.25)),
                    apex_slowdown=float(k_params.get("apex_slowdown", 1.0)),
                    knowledge_refs=list(k_params.get("applied_rule_ids", [])),
                )
            emitted_semantic_tasks.add(chosen.task_id)

        # Candidate B: Conserved M2 reference geometry for this region & stage (ordered nearest-neighbor!)
        ref_candidates: list[StrokePlan] = []
        newly_satisfied_m2: set[str] = set()
        reference_filtered: Counter[str] = Counter()
        repair_reference = production and chosen.stage == "repair"
        if (not deferred and (chosen.stage in ("lineart", "shading_wash") or repair_reference)
                and chosen.region_id in m2_by_region):
            want_roles = {"hatching_shade", "color_wash", "solid_fill"} if chosen.stage == "shading_wash" else {"primary_contour", "secondary_detail"}
            for mp in m2_by_region[chosen.region_id]:
                sid = str(mp["stroke_id"])
                merged_ids = set(mp.get("merged_stroke_ids") or [sid])
                if mp.get("role", "primary_contour") not in want_roles:
                    reference_filtered["ROLE_MISMATCH"] += 1
                    continue
                if sid in rejected_m2_sids:
                    reference_filtered["PREVIOUSLY_REJECTED"] += 1
                    continue
                if not repair_reference and (sid in emitted_m2_sids or merged_ids <= emitted_m2_sids):
                    reference_filtered["EMITTED_OR_SATISFIED"] += 1
                    continue
                if not repair_reference and sid in filtered_noise_m2_sids:
                    reference_filtered["RESIDUAL_NOISE_FILTER"] += 1
                    continue
                if chosen.object_type == "residual_cluster" and not repair_reference:
                    pts_raw = mp.get("points_xy") or []
                    if 2 <= len(pts_raw) <= 3:
                        arc_len = sum(
                            math.hypot(float(pts_raw[k][0]) - float(pts_raw[k - 1][0]), float(pts_raw[k][1]) - float(pts_raw[k - 1][1]))
                            for k in range(1, len(pts_raw))
                        )
                        d_prof = mp.get("darkness") or mp.get("darkness_profile") or []
                        mean_d = float(sum(d_prof) / len(d_prof)) if d_prof else float(target_dark_region)
                        if arc_len < 4.0 and mean_d < 0.16:
                            observed = (_short_residual_observation(pts_raw, target_darkness, current)
                                        if production else "RESIDUAL_NO_MEASURED_DEFICIT")
                            if observed == "RESIDUAL_NOISE_FILTER":
                                reference_filtered[observed] += 1
                                filtered_noise_m2_sids.update(merged_ids | {sid})
                                continue
                            if observed == "RESIDUAL_NO_MEASURED_DEFICIT":
                                reference_filtered[observed] += 1
                                newly_satisfied_m2.update(merged_ids)
                                continue
                if repair_reference:
                    xy = np.rint(mp["points_xy"]).astype(np.int32)
                    xs = xy[:, 0].clip(0, adapter.width_px - 1)
                    ys = xy[:, 1].clip(0, adapter.height_px - 1)
                    if float(np.mean(target_darkness[ys, xs] - current[ys, xs])) < .06:
                        reference_filtered["MEASURED_REPAIR_DEFICIT_TOO_SMALL"] += 1
                        continue
                sp = _m2_prim_to_stroke_plan(
                    mp,
                    task_id=f"{chosen.task_id}_s{step_seq}",
                    region_id=chosen.region_id,
                    stage=chosen.stage,
                    state_revision=state.revision,
                    target_dark_default=target_dark_region,
                    knowledge_refs=list(k_params.get("applied_rule_ids", [])),
                    apex_slowdown=float(k_params.get("apex_slowdown", 1.0)),
                    current_darkness=current,
                    target_darkness=target_darkness,
                )
                if sp is not None:
                    binding = chosen.pdl.get("priority_binding")
                    if binding:
                        match = _priority_bias(mp, regions_map[chosen.region_id], binding)
                        if match:
                            sp = _apply_book_ink(sp, match)
                    ref_candidates.append(sp)
                else:
                    reference_filtered["NO_STROKE_PLAN"] += 1
                    if chosen.stage == "shading_wash" and len(mp.get("points_xy") or []) >= 2:
                        newly_satisfied_m2.update(merged_ids)
            if newly_satisfied_m2:
                emitted_m2_sids.update(newly_satisfied_m2)

        reference_mask, reference_support = (None, None) if current is None else _task_drawing_masks(
            chosen, scene, regions_map, reference_evidence, current, target_darkness, measured_geometry=True,
        )
        if deferred:
            # Already selected and synthesized in a previous step. There are
            # no fresh candidate sets to arbitrate on a continuation.
            arbitrated = deferred
        elif current is not None and allowed is not None:
            semantic_before = len(sem_strokes)
            # Cropping M2 to a tighter mask does not generate semantic geometry.
            # Neither a rule ID nor entry taper justifies changing global opacity.
            constrained = (not sem_strokes and bool(ref_candidates)
                           and chosen.stage in ("lineart", "shading_wash"))
            alternatives = sem_strokes
            if constrained:
                alternatives = [
                    replace(rc, stroke_id=f"{rc.stroke_id}_constrained", geometry_source="reference_constrained_m2")
                    for rc in ref_candidates
                ]
            if chosen.stage == "structure_draft":
                # Keep full loose construction draft unbroken on temporary sketch_guides layer (dimmed to 14% then hidden to 0%)
                arbitrated = sem_strokes
            else:
                parents = alternatives
                alternatives = guard_stroke_footprints(parents, allowed, support=support)
                cap = min(chosen.max_batch_strokes,
                          global_action_budget - total_executed_strokes - unconfirmed_eraser_actions)
                if constrained:
                    # Dispatch selects whole parents, not nearest clipped fragments.
                    eligible = {s.provenance_params["reference_geometry_id"] for s in alternatives}
                    parents = [s for s in parents if s.provenance_params["reference_geometry_id"] in eligible]
                    # If all parents fit, compare the complete masked geometry
                    # (including subsequent continuation), as in the original
                    # single-parent protection decision. Otherwise compare only
                    # the schedulable prefix and check whole-region consistency.
                    scored_alt = alternatives
                    if len(ref_candidates) > cap:
                        ordered, _ = _order_strokes_nearest_neighbor(parents, pen_xy, max_take=cap)
                        scored_alt = guard_stroke_footprints(ordered, allowed, support=support)[:cap]
                else:
                    scored_alt = _scoring_prefix(alternatives, pen_xy, cap)
                scored_ref = _scoring_prefix(ref_candidates, pen_xy, cap)
                scores = [candidate_pixel_gain(group, target_darkness, current, regions_map[chosen.region_id])
                          for group in (scored_alt, scored_ref)]
                alt_valid = bool(alternatives) and bool(scores[0].get("valid", True))
                ref_valid = bool(ref_candidates) and bool(scores[1].get("valid", True))
                use_alt = alt_valid and (not ref_valid or scores[0]["score"] > max(0.0, scores[1]["score"] + 0.02))
                regional_scores = None
                if constrained and use_alt and len(ref_candidates) > cap:
                    regional_scores = [candidate_pixel_gain(group, target_darkness, current, regions_map[chosen.region_id])
                                       for group in (alternatives, ref_candidates)]
                    use_alt = regional_scores[0]["score"] > max(0., regional_scores[1]["score"] + .02)
                if use_alt:
                    arb_reason = "REFERENCE_CONSTRAINED" if constrained else "SEMANTIC_SELECTED"
                elif constrained:
                    arb_reason = ("EMPTY_CONSTRAINED_REFERENCE" if not alt_valid
                                  else "NO_CONSTRAINED_REFERENCE_GAIN")
                elif semantic_before == 0:
                    arb_reason = "EMPTY_SEMANTIC_BEFORE_GUARD"
                elif not alternatives:
                    arb_reason = "EMPTY_SEMANTIC_AFTER_GUARD"
                elif not alt_valid:
                    arb_reason = str(scores[0].get("invalid_reason") or "INVALID_SEMANTIC_CANDIDATE")
                else:
                    arb_reason = "LOW_SEMANTIC_SCORE_VS_REFERENCE"
                arbitrated = alternatives if use_alt else ref_candidates
                if use_alt and constrained:
                    arbitrated = parents
                arbitration_log.append({
                    "step_seq": step_seq,
                    "region_id": chosen.region_id, "task_id": chosen.task_id,
                    "stage": chosen.stage, "object_type": chosen.object_type,
                    "decision": arb_reason if use_alt else ("REFERENCE_FALLBACK" if ref_candidates else "EMPTY_NO_CANDIDATES"),
                    "fallback_reason": arb_reason,
                    "semantic_candidates_before_guard": semantic_before,
                    "parent_budget": cap,
                    "score_scope": ("full_parent_set" if max(len(ref_candidates), len(parents)) <= cap
                                    and (constrained or len(alternatives) <= cap) else "budget_prefix"),
                    "regional_guard_scores": regional_scores,
                    "scored_alternative_footprints": len(scored_alt),
                    "scored_reference_footprints": len(scored_ref),
                    "semantic_candidates": 0 if constrained else len(alternatives),
                    "reference_candidates": len(ref_candidates),
                    "constrained_reference_candidates": len(alternatives) if constrained else 0,
                    "constrained_reference_score": scores[0] if constrained else None,
                    "semantic_score": None if constrained else scores[0], "reference_score": scores[1],
                })
        else:
            # S04: Local Candidate Quality Arbitration!
            if chosen.stage in ("lineart", "shading_wash") and sem_strokes and ref_candidates:
                # Keep causal semantic strokes as subtle structural under-guides when dense M2 reference geometry is present
                for ss in sem_strokes:
                    if chosen.stage == "shading_wash":
                        ss.layer = "sketch_guides"
                    for pt in ss.points:
                        pt["pressure"] = round(min(float(pt.get("pressure", 0.25)), 0.14), 4)
            if chosen.stage in ("lineart", "shading_wash") and (sem_strokes or ref_candidates):
                arbitrated, arb_rec = arbitrate_local_candidates(
                    chosen.region_id,
                    chosen.stage,
                    regions_map.get(chosen.region_id, [0.0, 0.0, float(adapter.width_px), float(adapter.height_px)]),
                    sem_strokes,
                    ref_candidates,
                    target_darkness=target_darkness,
                )
                arbitration_log.append(arb_rec)
            else:
                arbitrated = sem_strokes + ref_candidates

            # S06: Ergonomic nearest-neighbor ordering BEFORE bounded batch slicing (slashes air_jump_p90!)
        remaining_action_budget = global_action_budget - total_executed_strokes - unconfirmed_eraser_actions
        batch_cap = (
            max(chosen.max_batch_strokes, len(arbitrated))
            if chosen.stage == "structure_draft"
            else min(chosen.max_batch_strokes, remaining_action_budget)
        )
        prev_deferred = list(deferred)
        if deferred:
            batch_strokes = list(deferred)
        else:
            batch_strokes, _ = _order_strokes_nearest_neighbor(arbitrated, pen_xy, max_take=batch_cap)

        merged_by_ref_id: dict[str, list[str]] = {}
        for bs in batch_strokes:
            if "reference_geometry_id" in bs.provenance_params:
                rid_key = bs.provenance_params["reference_geometry_id"]
                merged_by_ref_id[rid_key] = list(bs.provenance_params.get("merged_reference_ids") or [rid_key])

        reference_selection = set(merged_by_ref_id.keys())

        candidate_cache[chosen.task_id] = (state.revision, batch_strokes)

        ckpt_id = f"ckpt_step_{step_seq:04d}"
        pending_ids = [t.task_id for t in tasks if t.status not in ("COMPLETED", "SKIPPED", "FAILED", "CANCELLED")]
        adapter.checkpoint(ckpt_id, state_revision=state.revision, pending_task_ids=pending_ids)

        # Bind the exact decision in force before synthesis. Replanning may
        # subsequently replace chosen.pdl, even within the same loop step.
        contract = dict(task_id=chosen.task_id, region_id=chosen.region_id, stage=chosen.stage,
                        goal=chosen.pdl.get("goal_id", chosen.goal), dependencies=chosen.dependencies,
                        completion_predicate=chosen.completion_predicate, pdl=chosen.pdl)
        if coordination:
            contract["coordination"] = coordination
        decision_ref = hashlib.sha256(json.dumps(contract, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if decision_ref not in decision_contracts:
            decision_contracts[decision_ref] = deepcopy(contract)
        attempt = {"decision_ref": decision_ref, "frame_before": obs.frame_hash,
                   "candidate_ids": [s.stroke_id for s in batch_strokes]}
        if chosen.pdl.get("priority_binding"):
            attempt["retained_priority_matches"] = []
        if chosen.pdl.get("priority_binding") and not deferred:
            selected = [s.stroke_id for s in batch_strokes]
            neutral = [replace(s, provenance_params={k: v for k, v in s.provenance_params.items()
                                                      if k != "priority_match"}) for s in arbitrated]
            baseline, _ = _order_strokes_nearest_neighbor(neutral, pen_xy, max_take=batch_cap)
            def endpoints(group):
                return {s.stroke_id: (s.points[0]["x"], s.points[0]["y"]) for s in group if s.points}
            starts, controls = endpoints(batch_strokes), endpoints(baseline)
            attempt["priority_order"] = {
                "direction_changes": sorted(k for k in starts.keys() & controls.keys() if starts[k] != controls[k]),
                "matched": sum("priority_match" in s.provenance_params for s in arbitrated),
                "selected": selected, "neutral": [s.stroke_id for s in baseline],
                "changed": selected != [s.stroke_id for s in baseline],
                "scope": "SAME_CANDIDATES_PRE_SYNTHESIS",
            }
        if schedule is not None:
            attempt["coordination"] = schedule
        if not deferred and stroke_synthesizer is not None and batch_strokes:
            synthesis_hint = {**hint, "_attempt": attempt} if hint else hint
            # Count only retained parents. Deferred fragments are already
            # synthesized, and a verified rollback removes their reservation.
            if hint and chosen.stage == "lineart":
                synthesis_hint["_retained_accents"] = _retained_accent_count(
                    adapter.executed_actions_log, chosen.task_id)
            batch_strokes = stroke_synthesizer(batch_strokes, chosen, k_params, synthesis_hint)
        if not deferred:
            batch_strokes = [replace(s, provenance_params={**s.provenance_params,
                             "decision_ref": decision_ref, "synthesis_step": step_seq}) for s in batch_strokes]
        attempt["accent_candidates"] = [s.stroke_id for s in batch_strokes
                                         if s.provenance_params.get("accent_parent_id")]
        if allowed is not None:
            expected_layer = {"structure_draft": "sketch_guides", "shading_wash": "shading_wash"}.get(chosen.stage, "main_lineart")
            if chosen.stage == "structure_draft":
                batch_strokes = [s for s in batch_strokes if s.layer == expected_layer]
            else:
                measured = [s for s in batch_strokes if s.layer == expected_layer and s.geometry_source == "m2_reference_fallback"]
                semantic = [s for s in batch_strokes if s.layer == expected_layer and s.geometry_source != "m2_reference_fallback"]
                batch_strokes = (
                    guard_stroke_footprints(measured, reference_mask, support=reference_support, adapt_edge_width=True)
                    + guard_stroke_footprints(semantic, allowed, support=support)
                )
        selected_after_guard = {
            s.provenance_params["reference_geometry_id"] for s in batch_strokes
            if "reference_geometry_id" in s.provenance_params
        }
        draft_budget_truncated = 0
        if chosen.stage == "structure_draft":
            batch_strokes = [piece for stroke in batch_strokes
                             for piece in clip_draft_to_canvas(stroke, adapter.width_px, adapter.height_px)]
            # Draft guides are one construction pass. Motor splitting can increase
            # its size after ordering and there is no parent ID for deferral.
            batch_cap = len(batch_strokes)
            draft_budget_truncated = max(0, batch_cap - remaining_action_budget)
        batch_cap = min(batch_cap, remaining_action_budget)
        delayed = []
        if separate_ink_passes and production and chosen.stage == "lineart":
            batch_strokes, delayed = _separate_ink_passes(batch_strokes)
            attempt["waiting_for_ink_feedback"] = [s.stroke_id for s in delayed]
        remaining = [stroke for stroke in batch_strokes[batch_cap:]
                     if "reference_geometry_id" in stroke.provenance_params] + delayed
        pending_parents = {stroke.provenance_params["reference_geometry_id"] for stroke in remaining}
        batch_strokes = batch_strokes[:batch_cap]
        settled_parents = set()
        if production and chosen.stage == "lineart":
            adjusted = []
            for stroke in batch_strokes:
                params = stroke.provenance_params
                parent = params.get("ribbon_parent_id")
                if parent and parent in emitted_m2_sids and not (deferred and params.get("accent_parent_id")):
                    scale = _accent_headroom(stroke.points, target_darkness, current)
                    attempt.setdefault("ribbon_headroom", {})[stroke.stroke_id] = scale
                    if scale == 0.:
                        settled_parents.add(params["reference_geometry_id"])
                        continue
                    stroke = replace(stroke, opacity=stroke.opacity * scale,
                                     provenance_params={**params, "ribbon_headroom": scale})
                adjusted.append(stroke)
            batch_strokes = adjusted
        if production and deferred and chosen.stage == "lineart" and attempt["accent_candidates"]:
            # Only a retained base proves this is a second pass. Never credit
            # a skipped accent as an action or consume an unobserved parent.
            bases = {(a["action_id"], a["provenance_params"].get("synthesis_step"))
                     for a in adapter.executed_actions_log if a.get("task_id") == chosen.task_id
                     and a.get("provenance_params")}
            adjusted = []
            for stroke in batch_strokes:
                params = stroke.provenance_params
                parent = params.get("accent_parent_id")
                if parent and (parent, params.get("synthesis_step")) in bases:
                    scale = _accent_headroom(stroke.points, target_darkness, current)
                    attempt.setdefault("accent_headroom", {})[stroke.stroke_id] = scale
                    if scale == 0.:
                        settled_parents.add(params["reference_geometry_id"])
                        continue
                    stroke = replace(stroke, opacity=stroke.opacity * scale,
                                     provenance_params={**params, "accent_headroom": scale})
                adjusted.append(stroke)
            batch_strokes = adjusted
        if batch_strokes and batch_strokes[-1].points:
            pen_xy = (batch_strokes[-1].points[-1]["x"], batch_strokes[-1].points[-1]["y"])
        batch_strokes = [
            replace(stroke, task_id=chosen.task_id, structure_revision=state.revision,
                    provenance_params={**stroke.provenance_params, "dispatch_step": step_seq},
                    size_px=stroke.size_px * retry_width.get(
                        (chosen.task_id, stroke.provenance_params.get("reference_geometry_id")), 1.),
                    opacity=stroke.opacity * committed_tone.get(chosen.task_id, 1.)
                    * retry_opacity.get(_tone_retry_key(chosen.task_id, stroke), 1.))
            for stroke in batch_strokes
        ]
        protected = _protected_ink_mask(chosen, reference_evidence["highlights"]) if production else None
        if protected is not None and protected.any() and batch_strokes:
            receipt = adapter.execute_protected_batch(batch_strokes, protected)
        else:
            receipt = adapter.execute_bounded_batch(batch_strokes)
        ke_dispatched = Counter(
            name for stroke in batch_strokes
            for name in stroke.provenance_params.get("ke_parameter_sources", {})
        )
        executed = set(receipt["executed_ids"])
        source_by_id = {stroke.stroke_id: stroke.geometry_source for stroke in reversed(batch_strokes)}
        acknowledged_geometry = Counter(source_by_id.get(aid, "unknown") for aid in executed)
        committed_erasers: list[str] = []
        accepted_reference = {
            bs.provenance_params["reference_geometry_id"] for bs in batch_strokes
            if bs.stroke_id in executed and "reference_geometry_id" in bs.provenance_params
        }
        deferred_reference_strokes[chosen.task_id] = remaining
        completed_parents = (accepted_reference | settled_parents) - pending_parents
        completed_reference = {
            mid for pid in completed_parents for mid in merged_by_ref_id.get(pid, [pid])
        }
        rejected_parents = reference_selection - selected_after_guard
        rejected_expanded = {
            mid for pid in rejected_parents for mid in merged_by_ref_id.get(pid, [pid])
        }
        emitted_m2_sids.update(completed_reference)
        rejected_m2_sids.update(rejected_expanded)
        total_executed_strokes += int(receipt["executed_count"])
        state.revision = max(state.revision + 1, int(receipt["canvas_revision"]))
        empty_diagnostic = None
        if production and not batch_strokes:
            empty_diagnostic = {
                "frame_hash": obs.frame_hash,
                "reference_bound": len(m2_by_region.get(chosen.region_id, ())),
                "reference_filtered": dict(reference_filtered),
                "reference_guard_rejected_ids": sorted(rejected_expanded),
                "reference_candidates_before_guard": len(ref_candidates),
                "semantic_attempt_error": sem_err,
                "deferred_reference_count": len(prev_deferred),
            }
        batch_generation_log.append({
            "step_seq": step_seq,
            "task_id": chosen.task_id,
            "state_revision_in": chosen.state_revision,
            "batch_size": len(batch_strokes),
            "deferred_reference_input_count": len(prev_deferred),
            "executed_count": receipt["executed_count"],
            "acknowledged_geometry": dict(acknowledged_geometry),
            "decision_evidence": attempt,
            "generated_at_monotonic_s": round(time.monotonic() - t_start, 5),
            **({"draft_strokes_limited_by_budget": draft_budget_truncated} if draft_budget_truncated else {}),
            **({"backend_batch_duration_ms": float(receipt["actual_duration_ms"])} if profile_batches else {}),
            **({"ke_dispatched_strokes": dict(ke_dispatched)} if ke_dispatched else {}),
            **({"empty_candidate_diagnostic": empty_diagnostic} if empty_diagnostic is not None else {}),
        })

        attempt["acknowledged_ids"] = list(receipt["executed_ids"])
        obs_post = adapter.observe(regions_map, target_darkness=target_darkness)
        if obs_post.valid:
            attempt["frame_after_dispatch"] = obs_post.frame_hash
            if "batch_id" in obs_post.receipt:
                attempt["native_receipt"] = {key: obs_post.receipt[key] for key in (
                    "session_id", "batch_id", "canvas_revision", "canvas_png_sha256") if key in obs_post.receipt}
            attempt["region_before"] = dict(rm_pre)
            attempt["region_after_dispatch"] = dict(obs_post.region_metrics.get(chosen.region_id, {}))
        if not obs_post.valid:
            terminal_status = "OBSERVATION_FAILED"
            break

        rm_post = obs_post.region_metrics.get(chosen.region_id, {})
        res_before = float(rm_pre.get("residual_mae", 0.0))
        res_after = float(rm_post.get("residual_mae", 0.0))
        gain = res_before - res_after

        global_mae = float(np.mean([m["residual_mae"] for m in obs_post.region_metrics.values()])) if obs_post.region_metrics else 0.0
        if not production and global_mae <= best_global_mae:
            best_global_mae = global_mae
            best_checkpoint_id = f"best_{ckpt_id}"
            adapter.checkpoint(best_checkpoint_id, state_revision=state.revision, pending_task_ids=pending_ids)

        if not production and chosen.stage in ("lineart", "repair") and rm_post.get("overdark_ratio", 0.0) > 0.35 and target_darkness is not None:
            bx, by, bw, bh = regions_map[chosen.region_id]
            erase_act = {
                "action_id": f"erase_{chosen.task_id}_{step_seq}",
                "op": "ERASE_STROKE",
                "layer": "main_lineart",
                "stage": "refinement",
                "size_px": max(4.0, min(14.0, 0.15 * min(bw, bh))),
                "evidence_obs_revision": obs_post.revision,
                "points": [
                    {"x": bx + 0.25 * bw, "y": by + 0.5 * bh, "pressure": 0.4, "t_ms": 0.0},
                    {"x": bx + 0.75 * bw, "y": by + 0.5 * bh, "pressure": 0.4, "t_ms": 40.0},
                ],
            }
            adapter.execute_bounded_batch([erase_act])
            feedback_events.append({
                "step": step_seq, "obs_valid": True, "region_id": chosen.region_id,
                "replan_triggered": True, "reason": "OVERDARK_EVIDENCE_ERASE",
                "residual_reduction": max(0.0, gain),
            })

        if production:
            now = adapter.current_darkness()
            # Compare the same wash support across stages, including attempted
            # strokes subsequently restored. This does not change acceptance.
            wash = wash_by_region.get(chosen.region_id)
            if wash is not None and chosen.stage in {"lineart", "repair", "shading_wash"}:
                attempt["wash_observation"] = {"task_id": wash.task_id}
                for phase, canvas in (("before", current), ("after_dispatch", now)):
                    _, wash_scores = _production_quality(
                        wash, regions_map[chosen.region_id], canvas, target_darkness, reference_evidence,
                    )
                    attempt["wash_observation"][phase] = {
                        key: wash_scores[key] for key in ("overink_ratio", "foreground_mae", "coverage_ratio")
                    }
            if chosen.task_id not in task_initial_overink:
                _, pre_q = _production_quality(
                    chosen, regions_map[chosen.region_id], current, target_darkness, reference_evidence,
                    ownership_masks.get(chosen.region_id),
                )
                task_initial_overink[chosen.task_id] = float(pre_q.get("overink_ratio") or 0.0)
            overink_cap = overink_limit(chosen)
            stage_tradeoff_enabled = stage_aware_rollback and chosen.stage in {"lineart", "repair"}
            cov_ok, quality = _production_quality(
                chosen, regions_map[chosen.region_id], now, target_darkness, reference_evidence,
                ownership_masks.get(chosen.region_id), max_overink_ratio=overink_cap,
            )
            rolled_back = False
            triggers = chosen.pdl.get("correction_triggers", [])
            blur = cv2.dilate(reference_evidence["line"], np.ones((3, 3), np.uint8))
            supported = (blur > .07) | (reference_evidence["shade"] > .065)
            protected_spill_count = int(np.count_nonzero(protected & (now > .085) & (now - current > 2 / 255)))
            new_damage = (
                ((now - current) > .07) & (~supported | protected)
            )
            damaged = int(new_damage.sum())
            ink_excess = float(quality.get("overink_ratio") or 0.) > overink_cap
            measured_regression = gain < -min_gain_threshold or (
                ink_excess and rm_post.get("overdark_ratio", 0.0) > rm_pre.get("overdark_ratio", 0.0) + .02
            )
            objective = chosen.pdl.get("stage_objective")
            stage_veto = False
            if objective and executed:
                guard = _stage_guard(objective, regions_map[chosen.region_id], reference_evidence,
                                     target_darkness, current, now)
                attempt["stage_guard"] = guard
                stage_veto = guard["veto"]
                if stage_veto:
                    measured_regression = True
                    feedback_events.append({
                        "step": step_seq, "task_id": chosen.task_id, "region_id": chosen.region_id,
                        "reason": "STAGE_OBJECTIVE_CONFLICT", "raw_gain": gain, "guard": guard,
                        "frame_before": obs.frame_hash, "frame_after": obs_post.frame_hash,
                    })
            if (stage_tradeoff_enabled and not stage_veto and executed and cov_ok and not damaged and not protected_spill_count
                    and -1 / 255 <= gain < -min_gain_threshold):
                _, before_quality = _production_quality(
                    chosen, regions_map[chosen.region_id], current, target_darkness, reference_evidence,
                    ownership_masks.get(chosen.region_id), max_overink_ratio=overink_cap,
                )
                if _contour_quality_advances(before_quality, quality):
                    # Allow at most one 8-bit level of whole-ROI MAE loss when the
                    # locally measured contour improves and all stage gates pass.
                    measured_regression = False
                    feedback_events.append({
                        "step": step_seq, "task_id": chosen.task_id, "region_id": chosen.region_id,
                        "reason": "CONTOUR_ADVANCE_WITHIN_ROI_TOLERANCE", "obs_valid": True,
                        "residual_reduction": round(gain, 5), "quality_before": before_quality,
                        "quality_after": quality, "overink_cap": overink_cap,
                        "frame_before": obs.frame_hash, "frame_after": obs_post.frame_hash,
                    })
            tone_trigger = next((t for t in triggers
                                 if t["predicate"] == "excess_darkness" and t["action"] == "LOCAL_TONE_CORRECTION"), None)
            if tone_trigger is not None:
                effective_tone_limit = int(tone_trigger["max_retries"])
            else:
                effective_tone_limit = 3 if chosen.stage in {"lineart", "shading_wash"} else 0
            can_recalibrate_tone = ink_excess and chosen.retries_used < min(effective_tone_limit, chosen.max_retries)
            opacity_adjustment = None
            width_adjustments = {}
            affected_ink = ((now - current) > .085) & supported & ~reference_evidence["highlights"]
            if (executed and chosen.stage != "structure_draft" and ink_excess and not measured_regression
                    and not protected_spill_count):
                erase_plans, erase_meta = synthesize_local_eraser_correction(
                    chosen, regions_map[chosen.region_id], now, target_darkness,
                    highlights_mask=reference_evidence.get("highlights"),
                    step_seq=step_seq, backend=("krita" if hasattr(adapter, "session") else "cpu"),
                )
                if erase_plans:
                    event = {"task_id": chosen.task_id, "step": step_seq, **erase_meta,
                             "frame_before": obs_post.frame_hash, "quality_before": quality}
                    eraser_correction_events.append(event)
                    if total_executed_strokes + unconfirmed_eraser_actions + len(erase_plans) > global_action_budget:
                        event["status"] = "ERASER_BUDGET_EXHAUSTED"
                    else:
                        erase_checkpoint = f"{ckpt_id}_before_erase"
                        adapter.checkpoint(erase_checkpoint, state_revision=state.revision, pending_task_ids=pending_ids)
                        event["decision_ref"] = decision_ref
                        plans = [replace(plan, structure_revision=state.revision,
                                         provenance_params={**plan.provenance_params,
                                                            "dispatch_step": step_seq, "decision_ref": decision_ref})
                                 for plan in erase_plans]
                        unconfirmed_eraser_actions += len(plans)
                        try:
                            erased = adapter.execute_bounded_batch(plans)
                            event["executed_ids"] = erased["executed_ids"]
                            expected_ids = {plan.stroke_id for plan in plans}
                            confirmed_ids = expected_ids.intersection(erased["executed_ids"])
                            total_executed_strokes += len(confirmed_ids)
                            unconfirmed_eraser_actions -= len(confirmed_ids)
                            post_erase = adapter.observe(regions_map, target_darkness=target_darkness)
                            if post_erase.valid and "batch_id" in post_erase.receipt:
                                event["native_receipt"] = {key: post_erase.receipt[key] for key in (
                                    "session_id", "batch_id", "canvas_revision", "canvas_png_sha256")
                                    if key in post_erase.receipt}
                            if (post_erase.valid and post_erase.frame_hash != obs_post.frame_hash
                                    and post_erase.revision > obs_post.revision
                                    and post_erase.revision == erased["canvas_revision"]
                                    and set(erased["executed_ids"]) == expected_ids):
                                after = adapter.current_darkness()
                                after_ok, after_quality = _production_quality(
                                    chosen, regions_map[chosen.region_id], after, target_darkness, reference_evidence,
                                    ownership_masks.get(chosen.region_id), max_overink_ratio=overink_cap,
                                )
                                event.update(frame_after=post_erase.frame_hash, quality_after=after_quality)
                                if objective:
                                    event["stage_guard"] = _stage_guard(
                                        objective, regions_map[chosen.region_id], reference_evidence,
                                        target_darkness, current, after)
                                if not event.get("stage_guard", {}).get("veto") and _eraser_improves_canvas(
                                    now, after, current, target_darkness, regions_map[chosen.region_id],
                                    allowed, quality, after_quality,
                                ):
                                    committed_erasers = erased["executed_ids"]
                                    obs_post, now, quality, cov_ok = post_erase, after, after_quality, after_ok
                                    rm_post = obs_post.region_metrics[chosen.region_id]
                                    res_after = float(rm_post["residual_mae"])
                                    gain = res_before - res_after
                                    ink_excess = float(quality["overink_ratio"]) > overink_cap
                                    measured_regression = gain < -min_gain_threshold or (
                                        ink_excess and rm_post["overdark_ratio"] > rm_pre["overdark_ratio"] + .02
                                    )
                                    can_recalibrate_tone = ink_excess and can_recalibrate_tone
                                    affected_ink = ((now - current) > .085) & supported & ~reference_evidence["highlights"]
                                    event["status"] = "ERASER_VERIFIED"
                        except (OSError, RuntimeError, ValueError) as exc:
                            event["execution_error"] = type(exc).__name__
                        if not committed_erasers:
                            try:
                                restored = adapter.restore(erase_checkpoint)
                                check = adapter.observe(regions_map, target_darkness=target_darkness)
                            except (OSError, RuntimeError, ValueError) as exc:
                                event["restore_error"] = type(exc).__name__
                                restored, check = {}, None
                            if not restored.get("restored") or not check or not check.valid or check.frame_hash != obs_post.frame_hash:
                                event["status"] = terminal_status = "ROLLBACK_UNVERIFIED"
                                break
                            event.update(status="ERASER_RESTORED", frame_restored=check.frame_hash)
                        state.revision = max(state.revision + 1, adapter.revision)
            if executed and (protected_spill_count or (
                chosen.stage != "structure_draft" and (
                    measured_regression or can_recalibrate_tone or damaged > max(12, int(np.count_nonzero(now - current > .07) * .35))
                )
            )):
                restore_error = None
                try:
                    restored = adapter.restore(ckpt_id)
                    check = adapter.observe(regions_map, target_darkness=target_darkness)
                except (OSError, RuntimeError, ValueError) as exc:
                    restored, check = {}, None
                    restore_error = type(exc).__name__
                if not restored.get("restored") or check is None or not check.valid or check.frame_hash != obs.frame_hash:
                    feedback_events.append({
                        "step": step_seq, "task_id": chosen.task_id, "obs_valid": False,
                        "reason": "REGRESSING_BATCH_RESTORE_UNVERIFIED",
                        "protected_spill_pixels": protected_spill_count,
                        "restore_error": restore_error,
                    })
                    terminal_status = "ROLLBACK_UNVERIFIED"
                    break
                if committed_erasers:
                    eraser_correction_events[-1].update(status="ERASER_BATCH_RESTORED", frame_restored=check.frame_hash)
                emitted_m2_sids.difference_update(completed_reference | newly_satisfied_m2)
                # A batch can be too dark for a light target before crossing the global
                # overink cap. Require verified local quality and no new off-target damage
                # before retrying that geometry with a smaller measured ink contribution.
                supported_tone_regression = measured_regression and cov_ok and not damaged
                if (not protected_spill_count and (ink_excess or supported_tone_regression)
                        and chosen.retries_used < min(effective_tone_limit, chosen.max_retries)
                        and bool(affected_ink.any())):
                    before_ink = current[affected_ink]
                    intended = _relative_ink_density(before_ink, target_darkness[affected_ink])
                    landed = _relative_ink_density(before_ink, now[affected_ink])
                    if ink_excess or landed > intended:
                        # Use the measured optical-density ratio without changing the path.
                        ratio = intended / landed
                        # Apply once per executed path even when clipping split
                        # it into several fragments. Unseen paths keep their tone.
                        factor = float(np.clip(ratio, .24, .85))
                        affected = {stroke.stroke_id: _tone_retry_key(chosen.task_id, stroke)
                                    for stroke in batch_strokes if stroke.stroke_id in executed}
                        for key in set(affected.values()):
                            retry_opacity[key] = retry_opacity.get(key, 1.) * factor
                        if affected:
                            attempt["retry_scales"] = {aid: retry_opacity[key] for aid, key in affected.items()}
                            opacity_adjustment = min(attempt["retry_scales"].values())
                        # At high recall, excessive line area can survive opacity damping.
                        # Only recalibrate measured paths from the restored batch.
                        area = float(quality.get("ink_to_target_area_ratio") or 0.)
                        if (chosen.stage == "lineart" and gain > 0 and ink_excess and area > 1.25
                                and (quality.get("coverage_ratio") or 0.) >= .9
                                and (quality.get("false_positive_ratio") or 0.) <= .12):
                            for stroke in batch_strokes:
                                rid = stroke.provenance_params.get("reference_geometry_id")
                                if not rid or rid in width_adjustments or stroke.stroke_id not in executed:
                                    continue
                                key = (chosen.task_id, rid)
                                scale = max(.4, retry_width.get(key, 1.) / math.sqrt(area))
                                retry_width[key] = width_adjustments[rid] = scale
                        deferred_reference_strokes[chosen.task_id] = prev_deferred
                if opacity_adjustment is None:
                    deferred_reference_strokes[chosen.task_id] = []
                    rejected_m2_sids.update(
                        mid for pid in (accepted_reference | pending_parents)
                        for mid in merged_by_ref_id.get(pid, [pid])
                    )
                attempt["frame_after_restore"] = check.frame_hash
                rolled_back = True
                cov_ok = False
                feedback_events.append({
                    "step": step_seq, "obs_valid": True, "region_id": chosen.region_id,
                    "reason": "REGRESSING_BATCH_RESTORED", "replan_triggered": True,
                    "rolled_back_actions": sorted(executed.union(committed_erasers)), "raw_gain": round(gain, 5),
                    "restore_gain": round(res_after - float(check.region_metrics[chosen.region_id]["residual_mae"]), 5),
                    "next_opacity_scale": opacity_adjustment,
                    **({"next_width_scales": width_adjustments} if width_adjustments else {}),
                    **({"protected_spill_pixels": protected_spill_count, "protected_spill_frame": obs_post.frame_hash}
                       if protected_spill_count else {}),
                })
            elif executed and chosen.stage in {"lineart", "shading_wash"} and ink_excess and bool(affected_ink.any()):
                # Proactive optical-density damping for subsequent batches when a committed batch
                # already shows excess ink on a light-pencil region.
                before_ink = current[affected_ink]
                intended = _relative_ink_density(before_ink, target_darkness[affected_ink])
                landed = _relative_ink_density(before_ink, now[affected_ink])
                ratio = intended / landed
                committed_tone[chosen.task_id] = max(0.28, committed_tone.get(chosen.task_id, 1.) * float(np.clip(ratio, .45, .85)))
            has_remaining_m2 = bool(deferred_reference_strokes.get(chosen.task_id)) or (
                chosen.stage in ("lineart", "shading_wash")
                and chosen.region_id in m2_by_region
                and any(
                    str(mp["stroke_id"]) not in emitted_m2_sids | rejected_m2_sids | filtered_noise_m2_sids
                    and mp.get("role", "primary_contour") in ({"hatching_shade", "color_wash", "solid_fill"} if chosen.stage == "shading_wash" else {"primary_contour", "secondary_detail"})
                    for mp in m2_by_region[chosen.region_id]
                )
            )
            if not rolled_back and completed_reference and chosen.stage == "lineart":
                committed_m2_by_task.setdefault(chosen.task_id, set()).update(completed_reference)
            if (not rolled_back and not cov_ok and not has_remaining_m2 and chosen.stage == "lineart"
                    and chosen.pdl.get("authority") == "REQUIRED"
                    and chosen.task_id not in reopened_reference_tasks and chosen.retries_used < chosen.max_retries
                    and total_executed_strokes + unconfirmed_eraser_actions < global_action_budget
                    and committed_m2_by_task.get(chosen.task_id)):
                missing_ids = _missing_committed_reference_ids(
                    m2_by_region.get(chosen.region_id, []), committed_m2_by_task[chosen.task_id],
                    rejected_m2_sids, target_darkness, now, reference_mask,
                )
                if missing_ids:
                    emitted_m2_sids.difference_update(missing_ids)
                    reopened_reference_tasks.add(chosen.task_id)
                    chosen.retries_used += 1
                    has_remaining_m2 = True
                    feedback_events.append({
                        "step": step_seq, "task_id": chosen.task_id, "region_id": chosen.region_id,
                        "obs_valid": True, "reason": "MISSING_COMMITTED_REFERENCE_REOPENED",
                        "frame_hash": obs_post.frame_hash, "reference_ids": sorted(missing_ids),
                    })
            accepted_actions_by_task[chosen.task_id] = accepted_actions_by_task.get(chosen.task_id, 0) + (
                0 if rolled_back else len(executed)
            )
            has_observed_actions = accepted_actions_by_task[chosen.task_id] > 0 or bool(newly_satisfied_m2)
            # If a regressing tail batch was safely rolled back & rejected (no remaining M2),
            # re-measure the actual restored canvas: if earlier committed batches already satisfy
            # _production_quality, do not falsely fail the task and deadlock downstream DAG tasks.
            restored_pass = False
            if rolled_back and not has_remaining_m2 and opacity_adjustment is None and accepted_actions_by_task[chosen.task_id] > 0:
                restored_dark = adapter.current_darkness()
                restored_cov_ok, restored_quality = _production_quality(
                    chosen, regions_map[chosen.region_id], restored_dark, target_darkness, reference_evidence,
                    ownership_masks.get(chosen.region_id), max_overink_ratio=overink_cap,
                )
                if restored_cov_ok:
                    restored_pass = True
                    cov_ok = True
                    quality = restored_quality
            req = chosen.pdl.get("authority") == "REQUIRED"
            no_shadow = chosen.stage == "shading_wash" and quality.get("coverage_ratio") is None
            stage_roles = {"hatching_shade", "color_wash", "solid_fill"} if chosen.stage == "shading_wash" else {"primary_contour", "secondary_detail"}
            region_has_stage_prims = (
                chosen.region_id in m2_by_region
                and any(mp.get("role", "primary_contour") in stage_roles for mp in m2_by_region[chosen.region_id])
            )
            fg_mae = quality.get("foreground_mae")
            h_spill = quality.get("highlight_spill")
            fp_ratio = float(quality.get("false_positive_ratio", 1.0) or 0.0)
            oi_ratio = float(quality.get("overink_ratio", 1.0) or 0.0)
            ink_area = float(quality.get("ink_to_target_area_ratio", 1.0) or 0.0)
            # A retry allowance relative to the starting canvas is not a
            # certificate that an untouched region already meets the final gate.
            unverified_excess = not has_observed_actions and oi_ratio > _final_overink_limit(chosen.object_type)
            if unverified_excess:
                cov_ok = False
            nearly_blank_wash = (
                chosen.stage == "shading_wash"
                and rm_post.get("residual_mae", 1.0) <= 0.05
                and ink_area <= 0.05
                and oi_ratio <= 0.05
            )
            light_region_accurate = (
                not req
                and chosen.stage in ("shading_wash", "lineart")
                and not has_remaining_m2
                and not rolled_back
                and has_observed_actions
                and gain >= 0.0
                and rm_post.get("residual_mae", 1.0) <= 0.10
                and fg_mae is not None
                and fg_mae <= 0.20
                and (fp_ratio <= 0.12 or nearly_blank_wash)
                and oi_ratio <= 0.25
                and (h_spill is None or h_spill <= 0.02)
            )
            if chosen.stage == "shading_wash":
                # Thresholded shape agreement cannot tell whether a wash has
                # the correct darkness. Require the measured tonal evidence.
                close_to_target = (
                    rm_post.get("residual_mae", 1.0) <= 0.06
                    and fg_mae is not None and fg_mae <= 0.20
                    and (h_spill is None or h_spill <= 0.02)
                )
            else:
                close_to_target = (
                    (quality.get("contour_f1") or 0.0) >= 0.90
                    and (quality.get("coverage_ratio") or 0.0) >= 0.85 and fp_ratio <= 0.12
                )
            already_covered_non_req = not req and not damaged and not unverified_excess and close_to_target
            if draft_budget_truncated:
                chosen.status = "IN_PROGRESS"
            elif no_shadow and not executed and not req:
                chosen.status = "SKIPPED"
                chosen.pdl["skip_reason"] = "NO_SHADOW_EVIDENCE"
            elif (chosen.stage == "structure_draft" and not has_remaining_m2 and executed and not rolled_back
                  and obs_post.frame_hash != obs.frame_hash):
                chosen.status = "COMPLETED"
            elif not has_remaining_m2 and (cov_ok or light_region_accurate) and (not rolled_back or restored_pass):
                if has_observed_actions:
                    chosen.status = "COMPLETED"
                else:
                    chosen.status = "FAILED" if req else "SKIPPED"
                    if not req and cov_ok and not rolled_back and (quality.get("coverage_ratio") or 0.) > 0.:
                        chosen.pdl["skip_reason"] = "VERIFIED_COVERED_ON_CANVAS"
                        skipped_canvas_evidence[chosen.task_id] = (obs_post.frame_hash, True)
            elif not executed and not rolled_back and not has_remaining_m2:
                if unverified_excess:
                    chosen.pdl["coverage_rejection"] = "UNEXECUTED_OVERINK_LIMIT_EXCEEDED"
                is_core_facial = chosen.object_type in {"eye", "nose", "mouth"}
                facial_verified_covered = (
                    already_covered_non_req
                    and (quality.get("contour_f1") or 0.0) >= 0.85
                    and (quality.get("coverage_ratio") or 0.0) >= 0.80
                )
                if (
                    not req
                    and chosen.stage in ("lineart", "shading_wash")
                    and not damaged and not unverified_excess
                    and (
                        (facial_verified_covered if is_core_facial else already_covered_non_req)
                        or (chosen.stage == "lineart" and not is_core_facial
                            and chosen.region_id in m2_by_region and not region_has_stage_prims)
                    )
                ):
                    chosen.status = "SKIPPED"
                    chosen.pdl["skip_reason"] = (
                        "CLOSE_TO_TARGET_BUT_GATE_FAILED" if already_covered_non_req else "NO_STAGE_PRIMITIVES_IN_REGION"
                    )
                else:
                    chosen.status = "FAILED"
                    chosen.pdl["skip_reason"] = "CORE_FACIAL_UNCOVERED_BLOCK_SILENT_SKIP" if is_core_facial else "UNEXECUTED_TASK_FAILED"
            elif not has_remaining_m2 or rolled_back:
                if rolled_back and has_remaining_m2 and opacity_adjustment is None:
                    rej_batches = int(chosen.pdl.get("_rejected_batches", 0)) + 1
                    chosen.pdl["_rejected_batches"] = rej_batches
                    if rej_batches <= max(chosen.max_retries + 2, 5):
                        chosen.status = "IN_PROGRESS"
                        feedback_events.append({
                            "step": step_seq, "region_id": chosen.region_id, "obs_valid": True,
                            "replan_triggered": True, "reason": "BAD_SUBBATCH_REJECTED_CONTINUE",
                            "rejected_batches": rej_batches, "residual_reduction": round(gain, 5),
                        })
                        # Skip failing the whole task; continue with remaining fresh M2 strokes.
                        continue_next_batch = True
                    else:
                        continue_next_batch = False
                else:
                    continue_next_batch = False
                if not continue_next_batch:
                    reasons = {
                        "excess_darkness": measured_regression or ink_excess,
                        "highlight_overflow": bool(damaged),
                        "occlusion_bleed": bool(damaged),
                        "low_contour_f1": not cov_ok,
                        "low_stroke_continuity": not cov_ok,
                    }
                    applicable = [trigger for trigger in triggers if reasons.get(trigger["predicate"], False)]
                    if opacity_adjustment is not None and not any(t.get("action") == "LOCAL_TONE_CORRECTION" for t in applicable):
                        applicable.append({"predicate": "excess_darkness", "action": "LOCAL_TONE_CORRECTION", "max_retries": effective_tone_limit})
                    retry_limit = min(chosen.max_retries, max((t["max_retries"] for t in applicable), default=0))
                    if opacity_adjustment is not None:
                        retry_limit = max(retry_limit, min(effective_tone_limit, chosen.max_retries))
                    if chosen.retries_used < retry_limit and (rolled_back or gain >= min_gain_threshold):
                        chosen.retries_used += 1
                        emitted_semantic_tasks.discard(chosen.task_id)
                        feedback_events.append({
                            "step": step_seq, "region_id": chosen.region_id, "obs_valid": True,
                            "replan_triggered": True, "reason": "PDL_CORRECTION_TRIGGER",
                            "triggers": applicable, "residual_reduction": round(gain, 5),
                        })
                    else:
                        chosen.status = "FAILED"
        else:
            has_remaining_m2 = bool(deferred_reference_strokes.get(chosen.task_id)) or (
                chosen.stage in ("lineart", "shading_wash")
                and chosen.region_id in m2_by_region
                and any(
                    str(mp["stroke_id"]) not in emitted_m2_sids | rejected_m2_sids | filtered_noise_m2_sids
                    and mp.get("role", "primary_contour") in ({"hatching_shade", "color_wash", "solid_fill"} if chosen.stage == "shading_wash" else {"primary_contour", "secondary_detail"})
                    for mp in m2_by_region[chosen.region_id]
                )
            )
            cov_ok = (chosen.stage == "structure_draft") or (rm_post.get("coverage", 0.0) >= chosen.completion_predicate.get("min_coverage", 0.0)) or (receipt["executed_count"] > 0 and rm_post.get("mean_darkness", 0.0) > rm_pre.get("mean_darkness", 0.0))
            if draft_budget_truncated:
                chosen.status = "IN_PROGRESS"
            elif not has_remaining_m2 and (cov_ok or sem_err is not None or chosen.retries_used >= chosen.max_retries or receipt["executed_count"] == 0):
                if chosen.stage == "repair" and gain < min_gain_threshold and chosen.retries_used >= chosen.max_retries:
                    chosen.status = "FAILED"
                    if best_checkpoint_id:
                        adapter.restore(best_checkpoint_id)
                else:
                    chosen.status = "COMPLETED"
            elif not has_remaining_m2:
                chosen.retries_used += 1
                if chosen.retries_used >= chosen.max_retries:
                    chosen.status = "COMPLETED" if cov_ok else "FAILED"

        if (
            chosen.status == "FAILED"
            and replan_callback is not None
            and isinstance(chosen.pdl, dict)
            and not chosen.pdl.get("_l1_replanned")
        ):
            replan_observation = adapter.observe(regions_map, target_darkness=target_darkness)
            if not replan_observation.valid:
                terminal_status = "OBSERVATION_FAILED"
                break
            measured, current_quality = None, {}
            if production:
                measured, current_quality = _production_quality(
                    chosen, regions_map[chosen.region_id], adapter.current_darkness(), target_darkness,
                    reference_evidence, ownership_masks.get(chosen.region_id), max_overink_ratio=overink_cap)
            fb_summary = {
                "intent": _intent_evidence(decision_contracts[decision_ref], attempt, knowledge_release_id,
                                           replan_observation.frame_hash, measured, current_quality, chosen.retries_used),
                "step": step_seq,
                "task_id": chosen.task_id,
                "region_id": chosen.region_id,
                "stage": chosen.stage,
                "executed_actions": len(receipt.get("executed_ids") or []),
                "quality": quality if production else {},
                "rolled_back": rolled_back if production else False,
                "existing_tasks": [{"id": t.task_id, "depends_on": list(t.dependencies)} for t in tasks],
                "canvas_frame_hash": replan_observation.frame_hash,
                "canvas_revision": replan_observation.revision,
                "current_region_metrics": replan_observation.region_metrics.get(chosen.region_id, {}),
                "decision_ref": decision_ref,
                **({"accent_attempt": deepcopy(attempt["accent"])} if "accent" in attempt else {}),
                **({"empty_candidate_diagnostic": empty_diagnostic} if empty_diagnostic is not None else {}),
            }
            replan_res = replan_callback(deepcopy(chosen), fb_summary, adapter)
            if isinstance(replan_res, dict) and replan_res.get("ok") and isinstance(replan_res.get("revised_task"), dict):
                rev_pdl = dict(replan_res["revised_task"])
                known_ids = {t.task_id for t in tasks}
                rev_deps_val = rev_pdl.get("depends_on")
                rev_id_val = rev_pdl.get("id")
                deps_valid = (
                    (rev_id_val is None or str(rev_id_val) == chosen.task_id)
                    and (rev_deps_val is None or isinstance(rev_deps_val, list))
                )
                if deps_valid and isinstance(rev_deps_val, list):
                    cand_deps = [str(d) for d in rev_deps_val]
                    if (chosen.task_id in cand_deps or any(d not in known_ids for d in cand_deps)
                            or not set(chosen.dependencies).issubset(cand_deps)):
                        deps_valid = False
                    else:
                        dependencies = {t.task_id: t.dependencies for t in tasks}
                        dependencies[chosen.task_id] = cand_deps
                        try:
                            TopologicalSorter(dependencies).prepare()
                        except CycleError:
                            deps_valid = False
                violation = _feedback_metrics_violation(chosen, rev_pdl) if deps_valid else None
                if (coordination and chosen.region_id in anchor_rank
                        and rev_pdl.get("stage", chosen.stage) != chosen.stage):
                    violation = "CHANGED_COORDINATED_STAGE"
                if deps_valid and not violation:
                    revision_changed = adapter.revision != replan_observation.revision
                    try:
                        adapter.refresh_canvas()
                        refreshed = adapter.observe(regions_map, target_darkness=target_darkness)
                    except (OSError, RuntimeError):
                        refreshed = None
                    if refreshed is None or not refreshed.valid:
                        feedback_events.append({"step": step_seq, "task_id": chosen.task_id, "obs_valid": False,
                                                "reason": "L1_REPLAN_OBSERVATION_FAILED"})
                        terminal_status = "OBSERVATION_FAILED"
                        break
                    state.revision = max(state.revision, refreshed.revision)
                    if revision_changed or refreshed.frame_hash != replan_observation.frame_hash:
                        violation = "STALE_CANVAS"
                if deps_valid and not violation:
                    rev_pdl["binding_region_id"] = chosen.pdl.get("binding_region_id")
                    rev_pdl["binding_revision"] = chosen.pdl.get("binding_revision")
                    rev_pdl["priority_rank"] = chosen.pdl.get("priority_rank")
                    rev_pdl["_l1_replanned"] = True
                    chosen.pdl = rev_pdl
                    if isinstance(rev_pdl.get("stage"), str) and rev_pdl["stage"]:
                        chosen.stage = rev_pdl["stage"]
                    if isinstance(rev_pdl.get("depends_on"), list):
                        chosen.dependencies = [str(d) for d in rev_pdl["depends_on"]]
                    if isinstance(rev_pdl.get("max_retries"), int) and rev_pdl["max_retries"] >= 0:
                        chosen.max_retries = min(chosen.max_retries, rev_pdl["max_retries"])
                    chosen.status = "PENDING"
                    chosen.retries_used = 0
                    emitted_semantic_tasks.discard(chosen.task_id)
                    if chosen.region_id in m2_by_region:
                        stage_roles = {"hatching_shade", "color_wash", "solid_fill"} if chosen.stage == "shading_wash" else {"primary_contour", "secondary_detail"}
                        for mp in m2_by_region[chosen.region_id]:
                            if mp.get("role", "primary_contour") in stage_roles:
                                rejected_m2_sids.discard(str(mp["stroke_id"]))
                    feedback_events.append({
                        "step": step_seq,
                        "task_id": chosen.task_id,
                        "region_id": chosen.region_id,
                        "obs_valid": True,
                        "replan_triggered": True,
                        "reason": "L1_CANVAS_FEEDBACK_REPLAN",
                        "replan_source": replan_res.get("source"),
                        "rationale": replan_res.get("rationale", ""),
                        "frame_hash": replan_observation.frame_hash,
                        "residual_reduction": round(gain, 5),
                    })
                else:
                    feedback_events.append({
                        "step": step_seq, "task_id": chosen.task_id, "region_id": chosen.region_id,
                        "reason": "L1_REPLAN_UNSAFE_PATCH_REJECTED" if violation else "L1_REPLAN_DEPENDENCIES_REJECTED",
                        "detail": violation, "obs_valid": True,
                        "frame_hash": replan_observation.frame_hash,
                    })

        if (phase_review_callback is not None and production and chosen.status == "COMPLETED" and chosen.stage == "lineart"
                and executed and not rolled_back and cov_ok and obs.frame_hash != obs_post.frame_hash):
            completed_contour_transitions[chosen.region_id] = {
                "task_id": chosen.task_id, "stage": chosen.stage,
                "frame_before": obs.frame_hash, "frame_after": obs_post.frame_hash, "quality": quality,
                "intent": _intent_evidence(decision_contracts[decision_ref], attempt, knowledge_release_id,
                                           obs_post.frame_hash, cov_ok, quality, chosen.retries_used),
            }
        feedback_events.append({
            "step": step_seq, "obs_valid": True, "region_id": chosen.region_id,
            "replan_triggered": (chosen.stage == "repair" or not cov_ok),
            "residual_reduction": round(gain, 5),
        })
        decision_traces.append(
            DecisionTrace(
                step_seq=step_seq,
                state_revision=chosen.state_revision,
                task_id=chosen.task_id,
                candidate_ids=[t.task_id for _, t in scored],
                selected_id=chosen.task_id,
                rejection_reasons={},
                params_before={"residual_mae": res_before, "coverage": rm_pre.get("coverage", 0.0)},
                params_after={"residual_mae": res_after, "coverage": rm_post.get("coverage", 0.0)},
                action_ids=list(receipt["executed_ids"]) + committed_erasers,
                feedback_outcome={"status": chosen.status, "gain": round(gain, 5),
                                  **({"quality": quality, "rolled_back": rolled_back} if production else {})},
            ).to_dict()
        )
        last_region_id = chosen.region_id
        step_seq += 1

    if include_draft and state.draft_layer_visible:
        adapter.set_layer_opacity("sketch_guides", 0.0)

    # Action IDs can recur after rollback. Join on the actual dispatch
    # attempt and the restored adapter log, never on task or stroke ID alone.
    retained_by_step: dict[int, Counter] = {}
    evidence_by_step = {b["step_seq"]: b["decision_evidence"] for b in batch_generation_log}
    for attempt in evidence_by_step.values():
        attempt.update(retained_ids=[], retained_accents=[])
    for action in adapter.executed_actions_log:
        step = (action.get("provenance_params") or {}).get("dispatch_step")
        if step is not None:
            retained_by_step.setdefault(step, Counter())[action.get("geometry_source", "unknown")] += 1
            attempt = evidence_by_step.get(step)
            params = action["provenance_params"]
            if attempt is not None and action["action_id"] in attempt["acknowledged_ids"]:
                attempt["retained_ids"].append(action["action_id"])
                if params.get("decision_ref") != attempt["decision_ref"]:
                    attempt.setdefault("stale_decision_ids", []).append(action["action_id"])
                elif params.get("priority_match"):
                    attempt.setdefault("retained_priority_matches", []).append({
                        "action_id": action["action_id"], **params["priority_match"],
                    })
                if params.get("accent_parent_id"):
                    attempt["retained_accents"].append({
                        "action_id": action["action_id"], "parent_id": params["accent_parent_id"],
                        "synthesis_step": params["synthesis_step"],
                    })
    for batch in batch_generation_log:
        batch["retained_geometry"] = dict(retained_by_step.get(batch["step_seq"], {}))
        ev = batch["decision_evidence"]
        # Batch changes do not prove the isolated contribution of one skill.
        if terminal_status == "ROLLBACK_UNVERIFIED" or not ev.get("frame_after_dispatch"):
            outcome = "UNVERIFIED"
        elif ev.get("frame_after_restore"):
            outcome = "RESTORED"
        elif not ev["acknowledged_ids"]:
            outcome = "NO_ACTION"
        elif not ev["retained_ids"]:
            outcome = "NOT_RETAINED"
        elif ev.get("stale_decision_ids"):
            outcome = "DECISION_MISMATCH"
        elif ev["frame_before"] == ev["frame_after_dispatch"]:
            outcome = "NO_PIXEL_CHANGE"
        else:
            outcome = "BATCH_CHANGED_CANVAS"
        ev["observation"] = outcome
    final_task_quality = {}
    if production and terminal_status not in {"OBSERVATION_FAILED", "ROLLBACK_UNVERIFIED"}:
        final_darkness = adapter.current_darkness()
        for task in tasks:
            if task.stage == "structure_draft" or task.region_id not in regions_map:
                continue
            is_req = task.pdl.get("authority") == "REQUIRED"
            oi_limit = _final_overink_limit(task.object_type)
            quality_ok, scores = _production_quality(
                task, regions_map[task.region_id], final_darkness, target_darkness, reference_evidence,
                ownership_masks.get(task.region_id), max_overink_ratio=oi_limit,
            )
            final_task_quality[task.task_id] = {"pass": quality_ok, "required": is_req, **scores}
        for task_id in skipped_canvas_evidence:
            final = final_task_quality.get(task_id)
            if final is not None:
                final["skip_proof_valid"] = final["pass"] and (final.get("coverage_ratio") or 0.) > 0.
        if terminal_status == "QUALITY_PASS" and any(
            (q["required"] and not q["pass"]) or q.get("skip_proof_valid") is False
            for q in final_task_quality.values()
        ):
            terminal_status = "FINAL_TASK_QUALITY_FAILED"

    return {
        "terminal_status": terminal_status,
        "final_task_quality": final_task_quality,
        "actions_pregenerated_before_stroke_1": 0,
        "pregenerated_all_before_stroke_1": False,
        "incremental_batches": len(batch_generation_log),
        "cache_invalidations": cache_invalidations,
        "total_executed_strokes": total_executed_strokes,
        "unconfirmed_eraser_actions": unconfirmed_eraser_actions,
        "final_state_revision": state.revision,
        "coverage_conservation": coverage_report["counts"] if coverage_report else None,
        "reference_drawn_count": len(emitted_m2_sids),
        "rejected_reference_ids": sorted(rejected_m2_sids),
        "filtered_reference_noise_ids": sorted(filtered_noise_m2_sids),
        "arbitration_log": arbitration_log,
        "tasks": [t.to_dict() for t in tasks],
        "decision_contracts": decision_contracts,
        "batch_generation_log": batch_generation_log,
        "decision_traces": decision_traces,
        "feedback_events": feedback_events,
        "executed_actions": adapter.executed_actions_log,
        "eraser_correction_events": eraser_correction_events,
        "wall_time_s": round(time.monotonic() - t_start, 4),
    }
def synthesize_local_eraser_correction(
    task: DrawingTask,
    region_bbox: list[float],
    current_darkness: np.ndarray,
    target_darkness: np.ndarray,
    highlights_mask: np.ndarray | None = None,
    *,
    step_seq: int = 0,
    backend: str = "krita",
    overink_threshold: float = 0.22,
    highlight_spill_threshold: float = 0.025,
) -> tuple[list[StrokePlan], dict[str, Any]]:
    """S05.3 / DRAW-05: Synthesize bounded local ERASE_STROKE actions ONLY when real canvas error exists."""
    from src.arch_v2.knowledge_registry import check_primitive_capability

    h, w = target_darkness.shape[:2]
    bx, by, bw, bh = region_bbox
    x0, y0 = max(0, int(math.floor(bx))), max(0, int(math.floor(by)))
    x1, y1 = min(w, int(math.ceil(bx + bw))), min(h, int(math.ceil(by + bh)))
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return [], {"triggered": False, "status": "EMPTY_REGION", "erase_actions": 0}

    cur_p = current_darkness[y0:y1, x0:x1]
    tgt_p = target_darkness[y0:y1, x0:x1]
    over_mask = (cur_p - tgt_p) > 0.14
    spill_mask = np.zeros_like(over_mask, dtype=bool)
    if highlights_mask is not None:
        hl_p = highlights_mask[y0:y1, x0:x1].astype(bool)
        spill_mask = hl_p & (cur_p > 0.10)
    fg_cnt = max(1, int(np.sum((tgt_p > 0.08) | (cur_p > 0.08))))
    oi_ratio = float(np.sum(over_mask)) / fg_cnt
    hl_cnt = int(np.sum(highlights_mask[y0:y1, x0:x1])) if highlights_mask is not None else 0
    h_spill = (float(np.sum(spill_mask)) / float(hl_cnt)) if hl_cnt > 0 else 0.0

    has_err = (h_spill > highlight_spill_threshold) or (oi_ratio > overink_threshold)
    cap = check_primitive_capability("ERASER_CORRECT", backend=backend, has_error_precondition=has_err)
    if not cap["ok"]:
        return [], {
            "triggered": False,
            "status": cap["status"],
            "reason": cap["reason"],
            "overink_ratio": round(oi_ratio, 4),
            "highlight_spill": round(h_spill, 4),
            "erase_actions": 0,
        }

    err_mask = spill_mask if h_spill > highlight_spill_threshold else over_mask
    ys, xs = np.where(err_mask)
    if len(xs) < 4:
        return [], {"triggered": False, "status": "NO_ERROR_PIXELS", "erase_actions": 0}

    ex0, ex1 = float(x0 + int(xs.min())), float(x0 + int(xs.max()))
    ey0, ey1 = float(y0 + int(ys.min())), float(y0 + int(ys.max()))
    ymid = 0.5 * (ey0 + ey1)
    if abs(ex1 - ex0) < 2.0:
        ex1 = min(float(w - 1), ex0 + 3.0)
    erase_plan = StrokePlan(
        stroke_id=f"{task.task_id}_s{step_seq}_erase_0",
        task_id=task.task_id,
        object_id=task.region_id,
        stage="repair",
        layer="shading_wash" if task.stage == "shading_wash" else "main_lineart",
        geometry_source="closed_loop_eraser_correction",
        structure_revision=task.state_revision,
        points=[
            {"x": round(ex0, 2), "y": round(ymid, 2), "pressure": 0.65, "t_ms": 0.0},
            {"x": round(0.5 * (ex0 + ex1), 2), "y": round(ymid, 2), "pressure": 0.72, "t_ms": 18.0},
            {"x": round(ex1, 2), "y": round(ymid, 2), "pressure": 0.60, "t_ms": 36.0},
        ],
        brush_ref="kneaded_eraser",
        size_px=round(max(2.0, min(8.0, (ey1 - ey0) * 0.6 + 2.0)), 2),
        color_srgb_u8=(255, 255, 255),
        planned_duration_ms=36.0,
        knowledge_refs=["PRIMITIVE_ERASER_CORRECT"],
        opacity=0.65,
        op="ERASE_STROKE",
    )
    return [erase_plan], {
        "triggered": True,
        "status": "ERASER_SYNTHESIZED",
        "trigger_kind": "HIGHLIGHT_SPILL" if h_spill > highlight_spill_threshold else "OVERINK",
        "overink_ratio": round(oi_ratio, 4),
        "highlight_spill": round(h_spill, 4),
        "erase_actions": 1,
    }
