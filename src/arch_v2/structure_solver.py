"""R03: CPU StructureState Solver, Procedural Semantic Curve Generator & Topology-Safe Long-Curve Fusion.

Guarantees:
- Genuine parametric geometry synthesis for head, eye, hair_clump, hand, and form-following hatching.
- True StructureState revision causality: both draft & clean lineart read the exact same StructureState.
- Counterfactual anchor interventions deterministically move dependent curves while keeping unrelated regions invariant.
- Topology-safe long-curve fusion never merges across object/occlusion/role boundaries.
"""
from __future__ import annotations

import copy
import math
from typing import Any

import cv2
import numpy as np

from src.arch_v2.contracts import ObjectStructureModel, SceneGraph, SceneObject, StrokePlan, StructureState


def _quad_bezier(p0: tuple[float, float], p1: tuple[float, float], p2: tuple[float, float], n: int = 16) -> list[list[float]]:
    pts = []
    for i in range(n):
        t = i / float(max(1, n - 1))
        mt = 1.0 - t
        x = mt * mt * p0[0] + 2.0 * mt * t * p1[0] + t * t * p2[0]
        y = mt * mt * p0[1] + 2.0 * mt * t * p1[1] + t * t * p2[1]
        pts.append([round(x, 3), round(y, 3)])
    return pts


def _cubic_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    n: int = 20,
) -> list[list[float]]:
    pts = []
    for i in range(n):
        t = i / float(max(1, n - 1))
        mt = 1.0 - t
        x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
        y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
        pts.append([round(x, 3), round(y, 3)])
    return pts


def _rotate_pt(px: float, py: float, cx: float, cy: float, deg: float) -> tuple[float, float]:
    if abs(deg) < 1e-6:
        return (px, py)
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    dx, dy = px - cx, py - cy
    return (cx + dx * c - dy * s, cy + dx * s + dy * c)


def _point_in_bbox(px: float, py: float, bbox: list[float], margin: float = 0.0) -> bool:
    x, y, w, h = bbox
    return (x + margin) <= px <= (x + w - margin) and (y + margin) <= py <= (y + h - margin)


def _clip_segment_outside_box(
    p0: list[float],
    p1: list[float],
    bbox: list[float],
) -> list[tuple[list[float], list[float]]]:
    """Return the sub-segment(s) of p0->p1 strictly outside axis-aligned bbox [x, y, w, h] via Liang-Barsky."""
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    bx, by, bw, bh = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    xmin, xmax = bx, bx + bw
    ymin, ymax = by, by + bh
    dx, dy = x1 - x0, y1 - y0

    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x0 - xmin), (dx, xmax - x0), (-dy, y0 - ymin), (dy, ymax - y0)):
        if abs(p) < 1e-12:
            if q < 0.0:
                return [(p0, p1)]
        else:
            t = q / p
            if p < 0.0:
                if t > t1:
                    return [(p0, p1)]
                if t > t0:
                    t0 = t
            else:
                if t < t0:
                    return [(p0, p1)]
                if t < t1:
                    t1 = t

    if t0 > t1:
        return [(p0, p1)]

    out: list[tuple[list[float], list[float]]] = []
    eps = 1e-6
    if t0 > eps:
        out.append((p0, [round(x0 + t0 * dx, 3), round(y0 + t0 * dy, 3)]))
    if t1 < 1.0 - eps:
        out.append(([round(x0 + t1 * dx, 3), round(y0 + t1 * dy, 3)], p1))
    return out


def _clip_polyline_by_occluders(
    pts: list[list[float]],
    occluder_bboxes: list[list[float]],
) -> list[list[list[float]]]:
    """Split & trim polyline segments that cross or fall inside occluding foreground regions."""
    if not occluder_bboxes or len(pts) < 2:
        return [pts] if len(pts) >= 2 else []

    # Start with individual segments of the polyline and clip each against every occluder box
    visible_segments: list[tuple[list[float], list[float]]] = [
        (pts[i], pts[i + 1]) for i in range(len(pts) - 1)
    ]
    for ob in occluder_bboxes:
        next_segs: list[tuple[list[float], list[float]]] = []
        for s0, s1 in visible_segments:
            next_segs.extend(_clip_segment_outside_box(s0, s1, ob))
        visible_segments = next_segs
        if not visible_segments:
            return []

    # Re-stitch contiguous visible segments into polylines
    polylines: list[list[list[float]]] = []
    cur: list[list[float]] = []
    for s0, s1 in visible_segments:
        if math.hypot(s1[0] - s0[0], s1[1] - s0[1]) < 1e-6:
            continue
        if not cur:
            cur = [list(s0), list(s1)]
        elif math.hypot(cur[-1][0] - s0[0], cur[-1][1] - s0[1]) <= 1e-3:
            cur.append(list(s1))
        else:
            polylines.append(cur)
            cur = [list(s0), list(s1)]
    if len(cur) >= 2:
        polylines.append(cur)
    return polylines


def _snap_point_to_ridge(
    pt: tuple[float, float],
    ref_dark: np.ndarray | None,
    search_r: int = 4,
) -> tuple[float, float, float]:
    """Locally align a structural control point to nearby reference ink ridge (bounded soft constraint)."""
    if ref_dark is None:
        return pt[0], pt[1], 0.0
    h, w = ref_dark.shape[:2]
    ix, iy = int(round(pt[0])), int(round(pt[1]))
    x0, x1 = max(0, ix - search_r), min(w, ix + search_r + 1)
    y0, y1 = max(0, iy - search_r), min(h, iy + search_r + 1)
    if x1 <= x0 or y1 <= y0:
        return pt[0], pt[1], 0.0
    patch = ref_dark[y0:y1, x0:x1]
    mv = float(np.max(patch))
    if mv < 0.15:
        return pt[0], pt[1], 0.0
    py, px = np.unravel_index(int(np.argmax(patch)), patch.shape)
    nx, ny = float(x0 + px), float(y0 + py)
    # Soft damped pull (0.45) so structural constraint stays dominant
    fx = 0.55 * pt[0] + 0.45 * nx
    fy = 0.55 * pt[1] + 0.45 * ny
    return fx, fy, math.hypot(fx - pt[0], fy - pt[1])


def initialize_structure_state(
    scene: SceneGraph,
    *,
    ref_darkness: np.ndarray | None = None,
    revision: int = 1,
    draft_layer_visible: bool = True,
) -> StructureState:
    """Solve parametric ObjectStructureModel for every supported object in SceneGraph."""
    models: dict[str, ObjectStructureModel] = {}
    obj_by_id = {o.object_id: o for o in scene.objects}
    ref_ver = scene.source_sha256[:12]

    for obj in scene.objects:
        bx, by, bw, bh = obj.bbox_xywh
        cx, cy = bx + 0.5 * bw, by + 0.5 * bh
        occ_bboxes = [obj_by_id[oid].bbox_xywh for oid in obj.occluded_by if oid in obj_by_id]

        if obj.object_type == "head":
            hc = obj.keypoints.get("head_center") or [cx, cy]
            chin = obj.keypoints.get("chin") or [hc[0], by + bh]
            el = obj.keypoints.get("eye_line_left") or [bx, by + 0.5 * bh]
            er = obj.keypoints.get("eye_line_right") or [bx + bw, by + 0.5 * bh]
            axis_deg = math.degrees(math.atan2(er[1] - el[1], max(1e-3, er[0] - el[0])))
            ch_x, ch_y, res_ch = _snap_point_to_ridge((chin[0], chin[1]), ref_darkness, 5)
            models[obj.object_id] = ObjectStructureModel(
                object_id=obj.object_id,
                object_type="head",
                model_kind="head_ellipsoid",
                local_origin_xy=[round(hc[0], 3), round(hc[1], 3)],
                local_scale_xy=[round(max(10.0, bw), 3), round(max(10.0, bh), 3)],
                local_axis_deg=round(axis_deg, 3),
                anchors={
                    "head_center": [round(hc[0], 3), round(hc[1], 3)],
                    "chin": [round(ch_x, 3), round(ch_y, 3)],
                    "eye_line_y": round(0.5 * (el[1] + er[1]), 3),
                },
                params={
                    "rx_px": round(0.45 * bw, 3),
                    "ry_px": round(0.42 * bh, 3),
                    "jaw_width_ratio": 0.78,
                },
                constraints={"occluder_bboxes": occ_bboxes, "bbox_xywh": obj.bbox_xywh},
                residual_px=round(res_ch, 3),
                confidence=obj.confidence,
                reference_version=ref_ver,
            )

        elif obj.object_type == "eye":
            ec = obj.keypoints.get("eye_center") or [cx, cy]
            ew = max(8.0, bw)
            eh = max(6.0, bh)
            inner = obj.keypoints.get("inner_corner")
            outer = obj.keypoints.get("outer_corner")
            supplied = all(
                point is not None and len(point) == 2
                and all(math.isfinite(v) for v in point)
                and 0 <= point[0] < scene.coord_frame.width_px
                and 0 <= point[1] < scene.coord_frame.height_px
                and bx <= point[0] <= bx + bw and by <= point[1] <= by + bh
                for point in (inner, outer)
            ) and math.dist(inner, outer) >= 1.
            if not supplied:
                inner = [ec[0] - .48 * ew, ec[1]]
                outer = [ec[0] + .48 * ew, ec[1]]
            left, right = sorted((tuple(inner), tuple(outer)))
            axis = math.degrees(math.atan2(right[1] - left[1], right[0] - left[0]))
            models[obj.object_id] = ObjectStructureModel(
                object_id=obj.object_id,
                object_type="eye",
                model_kind="eye_arch",
                local_origin_xy=[round(ec[0], 3), round(ec[1], 3)],
                local_scale_xy=[round(ew, 3), round(eh, 3)],
                local_axis_deg=round(axis, 3),
                anchors={
                    "eye_center": [round(ec[0], 3), round(ec[1], 3)],
                    "inner_corner": list(inner),
                    "outer_corner": list(outer),
                },
                params={
                    "corner_source": "scene_pair" if supplied else "center_width_prior",
                    "eye_width": round(ew, 3),
                    "eye_height": round(eh, 3),
                    "upper_arch_lift": round(0.55 * eh, 3),
                    "lower_arch_drop": round(0.38 * eh, 3),
                    "iris_radius": round(0.28 * min(ew, eh * 1.4), 3),
                },
                constraints={"occluder_bboxes": occ_bboxes, "bbox_xywh": obj.bbox_xywh},
                residual_px=0.5,
                confidence=obj.confidence,
                reference_version=ref_ver,
            )

        elif obj.object_type == "hair_clump":
            root = obj.keypoints.get("root_xy") or [cx, by + 0.08 * bh]
            tip = obj.keypoints.get("tip_xy") or [cx, by + 0.94 * bh]
            mid_bend = [0.5 * (root[0] + tip[0]) + 0.12 * (tip[0] - root[0]), 0.5 * (root[1] + tip[1])]
            models[obj.object_id] = ObjectStructureModel(
                object_id=obj.object_id,
                object_type="hair_clump",
                model_kind="hair_clump_ribbon",
                local_origin_xy=[round(root[0], 3), round(root[1], 3)],
                local_scale_xy=[round(max(8.0, bw), 3), round(max(12.0, bh), 3)],
                local_axis_deg=round(math.degrees(math.atan2(tip[1] - root[1], tip[0] - root[0])), 3),
                anchors={
                    "root_xy": [round(root[0], 3), round(root[1], 3)],
                    "mid_bend_xy": [round(mid_bend[0], 3), round(mid_bend[1], 3)],
                    "tip_xy": [round(tip[0], 3), round(tip[1], 3)],
                },
                params={"max_half_width_px": round(max(4.0, 0.34 * bw), 3)},
                constraints={"occluder_bboxes": occ_bboxes, "bbox_xywh": obj.bbox_xywh},
                residual_px=0.6,
                confidence=obj.confidence,
                reference_version=ref_ver,
            )

        elif obj.object_type == "hand":
            palm = obj.keypoints.get("palm_center") or [cx, by + 0.65 * bh]
            apex = obj.keypoints.get("fingertip_apex") or [cx, by + 0.10 * bh]
            palm_w = max(14.0, 0.72 * bw)
            palm_h = max(16.0, 0.44 * bh)
            # 4 main finger chains + 1 thumb chain anchored to palm top/side
            chains = []
            for fi, u in enumerate((-0.36, -0.12, 0.12, 0.36)):
                fx0 = palm[0] + u * palm_w
                fy0 = palm[1] - 0.5 * palm_h
                flen = (0.85 if fi in (0, 3) else 1.0) * max(14.0, palm[1] - 0.5 * palm_h - apex[1])
                chains.append({
                    "finger_id": f"f{fi}",
                    "base_xy": [round(fx0, 2), round(fy0, 2)],
                    "mid_xy": [round(fx0 + u * 4.0, 2), round(fy0 - 0.52 * flen, 2)],
                    "tip_xy": [round(fx0 + u * 6.0, 2), round(fy0 - flen, 2)],
                })
            models[obj.object_id] = ObjectStructureModel(
                object_id=obj.object_id,
                object_type="hand",
                model_kind="hand_palm_fingers",
                local_origin_xy=[round(palm[0], 3), round(palm[1], 3)],
                local_scale_xy=[round(palm_w, 3), round(palm_h, 3)],
                local_axis_deg=0.0,
                anchors={"palm_center": [round(palm[0], 3), round(palm[1], 3)], "fingertip_apex": [round(apex[0], 3), round(apex[1], 3)]},
                params={"palm_w": round(palm_w, 3), "palm_h": round(palm_h, 3), "finger_chains": chains},
                constraints={"occluder_bboxes": occ_bboxes, "bbox_xywh": obj.bbox_xywh},
                residual_px=0.8,
                confidence=obj.confidence,
                reference_version=ref_ver,
            )

        else:
            models[obj.object_id] = ObjectStructureModel(
                object_id=obj.object_id,
                object_type=obj.object_type,
                model_kind="proxy_contour",
                local_origin_xy=[round(cx, 3), round(cy, 3)],
                local_scale_xy=[round(max(4.0, bw), 3), round(max(4.0, bh), 3)],
                local_axis_deg=0.0,
                anchors={"center": [round(cx, 3), round(cy, 3)]},
                params={},
                constraints={"occluder_bboxes": occ_bboxes, "bbox_xywh": obj.bbox_xywh},
                residual_px=1.0,
                confidence=obj.confidence,
                reference_version=ref_ver,
            )

    return StructureState(
        revision=revision,
        reference_version=ref_ver,
        canvas_wh=(scene.coord_frame.width_px, scene.coord_frame.height_px),
        models=models,
        draft_layer_visible=draft_layer_visible,
    )


def _polyline_to_stroke_plan(
    stroke_id: str,
    task_id: str,
    object_id: str,
    stage: str,
    layer: str,
    pts_xy: list[list[float]],
    *,
    structure_revision: int,
    brush_ref: str = "pencil_hb_calibrated",
    size_px: float = 2.4,
    pressure_base: float = 0.55,
    entry_taper: float = 0.25,
    exit_taper: float = 0.25,
    apex_slowdown: float = 1.0,
    color_srgb_u8: list[int] | None = None,
    knowledge_refs: list[str] | None = None,
    provenance_params: dict[str, Any] | None = None,
) -> StrokePlan:
    n = len(pts_xy)
    pts_out = []
    t_acc = 0.0
    for i, (x, y) in enumerate(pts_xy):
        u = i / float(max(1, n - 1))
        if i > 0:
            ds = math.hypot(x - pts_xy[i - 1][0], y - pts_xy[i - 1][1])
            # Slow down near curvature apex / endpoints when apex_slowdown > 1
            mid_factor = apex_slowdown if (0.35 <= u <= 0.65) else 1.0
            t_acc += (ds / 0.22) * mid_factor
        # Taper profile
        taper = 1.0
        if u < 0.20 and entry_taper > 0:
            taper *= max(0.25, 1.0 - entry_taper * (1.0 - u / 0.20))
        if u > 0.80 and exit_taper > 0:
            taper *= max(0.25, 1.0 - exit_taper * ((u - 0.80) / 0.20))
        pr = max(0.08, min(0.98, pressure_base * taper))
        pts_out.append({"x": round(float(x), 3), "y": round(float(y), 3), "pressure": round(pr, 4), "t_ms": round(t_acc, 2)})
    return StrokePlan(
        stroke_id=stroke_id,
        task_id=task_id,
        object_id=object_id,
        stage=stage,
        layer=layer,
        geometry_source="semantic_structure_solver",
        structure_revision=structure_revision,
        points=pts_out,
        brush_ref=brush_ref,
        size_px=round(size_px, 3),
        color_srgb_u8=color_srgb_u8 or [32, 32, 32],
        planned_duration_ms=round(t_acc, 2),
        knowledge_refs=list(knowledge_refs or []),
        fallback_reason=None,
        provenance_params=dict(provenance_params or {}),
    )


def generate_semantic_curves(
    state: StructureState | None,
    object_id: str,
    *,
    task_id: str,
    stage: str = "lineart",
    occlusion_clip: bool = True,
    hatch_angle_deg: float | None = None,
    hatch_burst_count: int = 3,
    hatch_bbox_xywh: list[float] | None = None,
    hatch_spacing_px: float | None = None,
    mean_darkness: float = 0.55,
    entry_taper: float = 0.25,
    exit_taper: float = 0.25,
    apex_slowdown: float = 1.0,
    knowledge_refs: list[str] | None = None,
) -> tuple[list[StrokePlan], str | None]:
    """Generate parametric semantic curves strictly from StructureState (never blind M2 copying).

    Returns (strokes, error_or_fallback_reason).
    If StructureState is missing, explicitly returns ([], 'DEPENDENCY_MISSING_STRUCTURE_STATE').
    """
    if state is None or object_id not in state.models:
        return [], "DEPENDENCY_MISSING_STRUCTURE_STATE"

    m = state.models[object_id]
    occ = m.constraints.get("occluder_bboxes", []) if occlusion_clip else []
    rev = state.revision

    if stage == "structure_draft":
        if not state.draft_layer_visible:
            return [], "DRAFT_LAYER_HIDDEN_STATE_PRESERVED"
        layer = "sketch_guides"
        bref = "pencil_2h_guide"
        pr_base = max(0.14, min(0.45, mean_darkness * 0.65))
        sz = 1.6
    elif stage == "shading_wash":
        layer = "shading_wash"
        bref = "pencil_hatch_fine"
        pr_base = max(0.18, min(0.88, mean_darkness))
        sz = 1.8
    else:
        layer = "main_lineart"
        bref = "pencil_hb_calibrated" if mean_darkness < 0.68 else "pencil_4b_dark"
        pr_base = max(0.28, min(0.95, mean_darkness))
        sz = 2.4

    raw_polylines: list[tuple[str, list[list[float]]]] = []

    if stage == "shading_wash":
        # Generate form-following hatching grouped by hatch_burst_count
        bx, by, bw, bh = hatch_bbox_xywh or m.constraints["bbox_xywh"]
        ang = hatch_angle_deg if hatch_angle_deg is not None else (m.local_axis_deg + 45.0)
        rad = math.radians(ang)
        dx, dy = math.cos(rad), math.sin(rad)
        nx, ny = -dy, dx
        cx, cy = bx + 0.5 * bw, by + 0.5 * bh
        span = 0.42 * min(bw, bh)
        n_lines = max(2, min(18, int(hatch_burst_count) * 2))
        for k in range(n_lines):
            # Group into bursts with subtle burst spacing
            burst_idx = k // max(1, int(hatch_burst_count))
            spacing = hatch_spacing_px if hatch_spacing_px is not None else span * 1.4 / max(1, n_lines)
            offset = (k - 0.5 * (n_lines - 1)) * spacing + burst_idx * 2.5
            p0 = [cx + offset * nx - span * 0.5 * dx, cy + offset * ny - span * 0.5 * dy]
            p1 = [cx + offset * nx + span * 0.5 * dx, cy + offset * ny + span * 0.5 * dy]
            raw_polylines.append((f"hatch_b{burst_idx}_{k}", [p0, p1]))

    elif m.model_kind == "head_ellipsoid":
        hc = m.anchors["head_center"]
        chin = m.anchors["chin"]
        rx = float(m.params["rx_px"])
        ry = float(m.params["ry_px"])
        deg = m.local_axis_deg
        if stage == "structure_draft":
            # True Loomis ellipse & facial cross derived from StructureState anchors
            ring = [
                list(_rotate_pt(hc[0] + rx * math.cos(2 * math.pi * k / 24), hc[1] + ry * math.sin(2 * math.pi * k / 24), hc[0], hc[1], deg))
                for k in range(25)
            ]
            mid_axis = [list(_rotate_pt(hc[0], hc[1] - ry, hc[0], hc[1], deg)), [chin[0], chin[1]]]
            eye_y = float(m.anchors["eye_line_y"])
            eye_axis = [list(_rotate_pt(hc[0] - rx, eye_y, hc[0], hc[1], deg)), list(_rotate_pt(hc[0] + rx, eye_y, hc[0], hc[1], deg))]
            raw_polylines.extend([("cranium_draft", ring), ("midline_draft", mid_axis), ("eyeline_draft", eye_axis)])
        else:
            # Left & right jaw curves + upper cranium arc from StructureState
            l_cheek = _rotate_pt(hc[0] - rx * 0.92, hc[1] + ry * 0.20, hc[0], hc[1], deg)
            l_jaw = _rotate_pt(hc[0] - rx * 0.72, hc[1] + ry * 0.86, hc[0], hc[1], deg)
            r_cheek = _rotate_pt(hc[0] + rx * 0.92, hc[1] + ry * 0.20, hc[0], hc[1], deg)
            r_jaw = _rotate_pt(hc[0] + rx * 0.72, hc[1] + ry * 0.86, hc[0], hc[1], deg)
            ch_pt = (float(chin[0]), float(chin[1]))
            raw_polylines.append(("jaw_left", _quad_bezier(l_cheek, l_jaw, ch_pt, 18)))
            raw_polylines.append(("jaw_right", _quad_bezier(r_cheek, r_jaw, ch_pt, 18)))
            crown = [
                list(_rotate_pt(hc[0] + rx * math.cos(math.pi + math.pi * k / 16), hc[1] + ry * math.sin(math.pi + math.pi * k / 16), hc[0], hc[1], deg))
                for k in range(17)
            ]
            raw_polylines.append(("crown_arc", crown))

    elif m.model_kind == "eye_arch":
        ec = m.anchors["eye_center"]
        ew = float(m.params["eye_width"])
        lift = float(m.params["upper_arch_lift"])
        drop = float(m.params["lower_arch_drop"])
        ir = float(m.params["iris_radius"])
        p_in = tuple(m.anchors.get("inner_corner") or (ec[0] - .48 * ew, ec[1]))
        p_out = tuple(m.anchors.get("outer_corner") or (ec[0] + .48 * ew, ec[1]))
        # Keep anatomical traversal but orient the normal in screen coordinates
        # so reversing the two endpoints never swaps upper and lower eyelids.
        left, right = sorted((p_in, p_out))
        span = math.dist(left, right)
        if span < 1e-6:
            return [], "DEGENERATE_EYE_CORNERS"
        nx, ny = (left[1] - right[1]) / span, (right[0] - left[0]) / span
        mx, my = (left[0] + right[0]) / 2., (left[1] + right[1]) / 2.
        raw_polylines.append(("upper_lid", _quad_bezier(p_in, (mx - nx * lift, my - ny * lift), p_out, 16)))
        raw_polylines.append(("lower_lid", _quad_bezier(p_in, (mx + nx * drop, my + ny * drop), p_out, 14)))
        if stage != "structure_draft":
            iris = [[ec[0] + ir * math.cos(2 * math.pi * k / 18), ec[1] + ir * math.sin(2 * math.pi * k / 18)] for k in range(19)]
            raw_polylines.append(("iris_ring", iris))

    elif m.model_kind == "hair_clump_ribbon":
        r = tuple(m.anchors["root_xy"])
        mb = tuple(m.anchors["mid_bend_xy"])
        t = tuple(m.anchors["tip_xy"])
        hw = float(m.params["max_half_width_px"])
        spine = _quad_bezier(r, mb, t, 18)
        if stage == "structure_draft":
            raw_polylines.append(("hair_spine_draft", spine))
        else:
            # Left & right tapered boundaries derived from spine + width envelope
            left_b, right_b = [], []
            for i, p in enumerate(spine):
                u = i / float(max(1, len(spine) - 1))
                w_env = hw * math.sin(math.pi * min(1.0, max(0.0, u)))
                if i < len(spine) - 1:
                    tx, ty = spine[i + 1][0] - p[0], spine[i + 1][1] - p[1]
                else:
                    tx, ty = p[0] - spine[i - 1][0], p[1] - spine[i - 1][1]
                tn = max(1e-4, math.hypot(tx, ty))
                nx, ny = -ty / tn, tx / tn
                left_b.append([round(p[0] + w_env * nx, 3), round(p[1] + w_env * ny, 3)])
                right_b.append([round(p[0] - w_env * nx, 3), round(p[1] - w_env * ny, 3)])
            raw_polylines.append(("hair_left_boundary", left_b))
            raw_polylines.append(("hair_right_boundary", right_b))

    elif m.model_kind == "hand_palm_fingers":
        pc = m.anchors["palm_center"]
        pw = float(m.params["palm_w"])
        ph = float(m.params["palm_h"])
        palm_poly = [
            [pc[0] - 0.5 * pw, pc[1] - 0.5 * ph],
            [pc[0] + 0.5 * pw, pc[1] - 0.5 * ph],
            [pc[0] + 0.45 * pw, pc[1] + 0.5 * ph],
            [pc[0] - 0.45 * pw, pc[1] + 0.5 * ph],
            [pc[0] - 0.5 * pw, pc[1] - 0.5 * ph],
        ]
        raw_polylines.append(("palm_block", palm_poly))
        if stage != "structure_draft":
            for ch in m.params.get("finger_chains", []):
                fc = _quad_bezier(tuple(ch["base_xy"]), tuple(ch["mid_xy"]), tuple(ch["tip_xy"]), 12)
                raw_polylines.append((f"finger_{ch['finger_id']}", fc))

    else:
        return [], "UNSUPPORTED_MODEL_FALLBACK_TO_M2"

    out_plans: list[StrokePlan] = []
    idx = 0
    for tag, poly in raw_polylines:
        clipped_list = _clip_polyline_by_occluders(poly, occ) if occ else [poly]
        for sub_poly in clipped_list:
            if len(sub_poly) < 2:
                continue
            sp = _polyline_to_stroke_plan(
                stroke_id=f"{task_id}_{tag}_{idx}",
                task_id=task_id,
                object_id=object_id,
                stage=stage,
                layer=layer,
                pts_xy=sub_poly,
                structure_revision=rev,
                brush_ref=bref,
                size_px=sz,
                pressure_base=pr_base,
                entry_taper=entry_taper,
                exit_taper=exit_taper,
                apex_slowdown=apex_slowdown,
                knowledge_refs=knowledge_refs,
                provenance_params={"model_kind": m.model_kind, "tag": tag, "anchors": copy.deepcopy(m.anchors), "hatch_burst_count": hatch_burst_count if stage == "shading_wash" else None},
            )
            out_plans.append(sp)
            idx += 1

    return out_plans, None


def _segment_intersects_bbox(p0: list[float], p1: list[float], bbox: list[float]) -> bool:
    """DRAW-04: Exact Liang-Barsky segment-vs-AABB intersection."""
    bx, by, bw, bh = bbox
    x_min, y_min, x_max, y_max = float(bx), float(by), float(bx + bw), float(by + bh)
    dx = float(p1[0]) - float(p0[0])
    dy = float(p1[1]) - float(p0[1])
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, float(p0[0]) - x_min),
        (dx, x_max - float(p0[0])),
        (-dy, float(p0[1]) - y_min),
        (dy, y_max - float(p0[1])),
    ):
        if abs(p) < 1e-9:
            if q < 0.0:
                return False
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1


def _sanitize_hairpin_reversals_with_indices(
    pts: list[list[float]], min_hairpin_deg: float = 155.0
) -> tuple[list[list[float]], list[int]]:
    """S02.2 / DRAW-04: Remove 155-180 deg hairpin spikes AND return kept vertex indices."""
    if len(pts) < 3:
        return list(pts), list(range(len(pts)))
    out = [pts[0]]
    kept_idx = [0]
    for k in range(1, len(pts) - 1):
        p0 = out[-1]
        p1 = pts[k]
        p2 = pts[k + 1]
        v1x, v1y = p1[0] - p0[0], p1[1] - p0[1]
        v2x, v2y = p2[0] - p1[0], p2[1] - p1[1]
        n1, n2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
        if n1 < 1e-4:
            continue
        if n2 < 1e-4:
            out.append(p1)
            kept_idx.append(k)
            continue
        cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
        ang = math.degrees(math.acos(cos_a))
        if ang >= min_hairpin_deg and min(n1, n2) <= 6.0:
            continue
        out.append(p1)
        kept_idx.append(k)
    out.append(pts[-1])
    kept_idx.append(len(pts) - 1)
    return out, kept_idx


def _sanitize_hairpin_reversals(pts: list[list[float]], min_hairpin_deg: float = 155.0) -> list[list[float]]:
    """S02.2: Remove degenerate 155-180 deg hairpin backtrack spikes."""
    cleaned, _ = _sanitize_hairpin_reversals_with_indices(pts, min_hairpin_deg=min_hairpin_deg)
    return cleaned if len(cleaned) >= 2 else pts


def reconstruct_topology_safe_curves(
    primitives: list[dict[str, Any]],
    *,
    occluder_bboxes_by_obj: dict[str, list[list[float]]] | None = None,
    max_gap_px: float = 11.5,
    max_turn_deg: float = 40.0,
) -> list[dict[str, Any]]:
    """Fuse fragmented reference polylines without crossing object, role, brush, or occlusion boundaries."""
    occ_map = occluder_bboxes_by_obj or {}
    profiles = ("widths_px", "width_profile_px", "darkness", "darkness_profile", "estimated_pressure_prior")
    groups: dict[tuple, list[dict[str, Any]]] = {}
    passthrough: list[dict[str, Any]] = []
    for p in primitives:
        pts = p.get("points_xy") or []
        if (len(pts) < 2 or p.get("ribbon_parent_id")
                or p.get("primitive_type") not in ("CurveStroke", "VariableWidthStroke")):
            passthrough.append(copy.deepcopy(p))
            continue
        segment = copy.deepcopy(p)
        fields = tuple(k for k in profiles if segment.get(k) not in (None, []))
        for field in fields:
            values = segment[field]
            if not isinstance(values, list) or len(values) not in (1, len(pts)):
                raise ValueError(f"Misaligned {field} on curve {p.get('stroke_id')}")
            if len(values) == 1:
                segment[field] = values * len(pts)
        # Never extrapolate one path's per-vertex samples onto a different
        # path with no corresponding observation.
        key = (str(p.get("object_id", "")), str(p.get("role", "")), str(p.get("brush_ref", "")),
               str(p.get("layer", "")), fields)
        groups.setdefault(key, []).append(segment)

    fused: list[dict[str, Any]] = []
    for (oid, role, _bref, _lyr, fields), segs in groups.items():
        occs = occ_map.get(oid, [])
        used = [False] * len(segs)
        # Longest segments seed chains first
        order = sorted(
            range(len(segs)),
            key=lambda i: sum(math.hypot(segs[i]["points_xy"][k][0] - segs[i]["points_xy"][k - 1][0], segs[i]["points_xy"][k][1] - segs[i]["points_xy"][k - 1][1]) for k in range(1, len(segs[i]["points_xy"]))),
            reverse=True,
        )
        for i in order:
            if used[i]:
                continue
            used[i] = True
            chain = copy.deepcopy(segs[i])
            chain["merged_stroke_ids"] = [str(chain.get("stroke_id", ""))]
            changed = True
            while changed:
                changed = False
                cpts = chain["points_xy"]
                # Try extending at both tail (end) and head (start) endpoints (AUD-08)
                best_j = -1
                best_rev = False
                best_at_head = False
                best_d = max_gap_px + 1.0
                for at_head in (False, True):
                    end_p = cpts[0] if at_head else cpts[-1]
                    prev_p = cpts[1] if at_head else cpts[-2]
                    t_end = (end_p[0] - prev_p[0], end_p[1] - prev_p[1])
                    tn_e = max(1e-4, math.hypot(t_end[0], t_end[1]))
                    for j in order:
                        if used[j]:
                            continue
                        jpts = segs[j]["points_xy"]
                        for rev_flag, cand_s, cand_n in ((False, jpts[0], jpts[1]), (True, jpts[-1], jpts[-2])):
                            d = math.hypot(cand_s[0] - end_p[0], cand_s[1] - end_p[1])
                            if d > max_gap_px or d >= best_d:
                                continue
                            # DRAW-04: Full segment-vs-bbox occlusion intersection check
                            if any(_segment_intersects_bbox(end_p, cand_s, ob) for ob in occs):
                                continue
                            t_j = (cand_n[0] - cand_s[0], cand_n[1] - cand_s[1])
                            tn_j = max(1e-4, math.hypot(t_j[0], t_j[1]))
                            cos_a = max(-1.0, min(1.0, (t_end[0] * t_j[0] + t_end[1] * t_j[1]) / (tn_e * tn_j)))
                            ang = math.degrees(math.acos(cos_a))
                            if ang <= max_turn_deg:
                                best_d = d
                                best_j = j
                                best_rev = rev_flag
                                best_at_head = at_head
                if best_j >= 0:
                    used[best_j] = True
                    chain["merged_stroke_ids"].append(str(segs[best_j].get("stroke_id", "")))
                    # A single long path may be the bar at one T and the stem
                    # at another. Keep both observations regardless of seed.
                    for flag in ("is_occluding_bar", "is_occluded_stem"):
                        if segs[best_j].get(flag) is True:
                            chain[flag] = True
                    add_pts = list(reversed(segs[best_j]["points_xy"])) if best_rev else list(segs[best_j]["points_xy"])
                    if best_at_head:
                        chain["points_xy"] = list(reversed(add_pts)) + chain["points_xy"]
                    else:
                        chain["points_xy"].extend(add_pts)
                    for arr_key in fields:
                        add_a = list(segs[best_j][arr_key])
                        if best_rev:
                            add_a.reverse()
                        if best_at_head:
                            chain[arr_key] = add_a[::-1] + chain[arr_key]
                        else:
                            chain[arr_key].extend(add_a)
                    changed = True
            cleaned_pts, kept_indices = _sanitize_hairpin_reversals_with_indices(chain["points_xy"])
            if len(cleaned_pts) >= 2 and len(cleaned_pts) != len(chain["points_xy"]):
                chain["points_xy"] = cleaned_pts
                for arr_key in fields:
                    chain[arr_key] = [chain[arr_key][i] for i in kept_indices]
            fused.append(chain)
    for p in passthrough:
        p.setdefault("merged_stroke_ids", [str(p.get("stroke_id", ""))])
    for c_f in fused:
        c_f.setdefault("merged_stroke_ids", [str(c_f.get("stroke_id", ""))])

    return passthrough + fused


_DRAFT_OBJECT_ORDER = {
    "head": 0,
    "eye": 1,
    "nose": 2,
    "mouth": 3,
    "hair_clump": 4,
    "eyewear_glasses": 5,
    "hand": 6,
    "attire_collar": 7,
    "garment": 8,
    "prop": 9,
}


def _polyline_arc_len(pts: list[list[float]]) -> float:
    total = 0.0
    for i in range(1, len(pts)):
        total += math.hypot(float(pts[i][0]) - float(pts[i - 1][0]), float(pts[i][1]) - float(pts[i - 1][1]))
    return total


def _smooth_loose_draft_curve(pts: list[list[float]], epsilon: float = 5.5) -> list[list[float]]:
    """Simplify a reference contour into a loose, gestural human construction curve via Douglas-Peucker + Chaikin smoothing."""
    if len(pts) < 3:
        return pts
    arr = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
    approx = cv2.approxPolyDP(arr, epsilon=float(epsilon), closed=False).reshape(-1, 2)
    if len(approx) < 2:
        return [pts[0], pts[-1]]
    # One Chaikin subdivision pass for natural smooth sweeping pencil arc
    cur = [[float(p[0]), float(p[1])] for p in approx]
    if len(cur) >= 3:
        nxt = [cur[0]]
        for i in range(len(cur) - 1):
            p0, p1 = cur[i], cur[i + 1]
            nxt.append([0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1]])
            nxt.append([0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1]])
        nxt.append(cur[-1])
        cur = nxt
    return cur


def generate_full_canvas_construction_draft(
    scene: SceneGraph,
    state: StructureState,
    m2_by_region: dict[str, list[dict[str, Any]]],
    *,
    task_id: str,
    knowledge_refs: list[str] | None = None,
    max_total_strokes: int = 128,
    target_region_id: str | None = None,
) -> list[StrokePlan]:
    """Generate a visible, loose, human construction sketch on `sketch_guides`:
    1) Loomis head envelope + facial centerline + eye-line crosshairs (when head is included).
    2) Major simplified structural flow/envelope sweeps across primary semantic objects
       ordered like a human artist (head -> facial landmarks -> hair masses -> glasses/hands -> attire/props).
    """
    if not state.draft_layer_visible:
        return []
    rev = state.revision
    krefs = list(knowledge_refs or [])
    strokes: list[StrokePlan] = []
    idx = 0

    ordered_objs = sorted(
        scene.objects,
        key=lambda o: (_DRAFT_OBJECT_ORDER.get(o.object_type, 20), o.object_id),
    )
    if target_region_id is not None:
        ordered_objs = [o for o in ordered_objs if o.object_id == target_region_id]

    # 1. Loomis head construction (cranium + midline + eyeline) with clearly visible 2H construction graphite
    for obj in ordered_objs:
        if obj.object_type == "head" and obj.object_id in state.models:
            m = state.models[obj.object_id]
            hc = m.anchors.get("head_center")
            chin = m.anchors.get("chin")
            if hc and chin:
                rx = float(m.params.get("rx_px", 0.42 * obj.bbox_xywh[2]))
                ry = float(m.params.get("ry_px", 0.40 * obj.bbox_xywh[3]))
                deg = m.local_axis_deg
                ring = [
                    list(_rotate_pt(hc[0] + rx * math.cos(2 * math.pi * k / 28), hc[1] + ry * math.sin(2 * math.pi * k / 28), hc[0], hc[1], deg))
                    for k in range(29)
                ]
                mid_axis = [list(_rotate_pt(hc[0], hc[1] - ry, hc[0], hc[1], deg)), [chin[0], chin[1]]]
                eye_y = float(m.anchors.get("eye_line_y", hc[1]))
                eye_axis = [list(_rotate_pt(hc[0] - rx, eye_y, hc[0], hc[1], deg)), list(_rotate_pt(hc[0] + rx, eye_y, hc[0], hc[1], deg))]
                for tag, pts in (("cranium", ring), ("midline", mid_axis), ("eyeline", eye_axis)):
                    strokes.append(
                        _polyline_to_stroke_plan(
                            stroke_id=f"{task_id}_draft_{tag}_{idx}",
                            task_id=task_id,
                            object_id=obj.object_id,
                            stage="structure_draft",
                            layer="sketch_guides",
                            pts_xy=pts,
                            structure_revision=rev,
                            brush_ref="pencil_hb_calibrated",
                            size_px=2.5,
                            pressure_base=0.45,
                            entry_taper=0.25,
                            exit_taper=0.28,
                            color_srgb_u8=[65, 65, 65],
                            knowledge_refs=krefs,
                            provenance_params={"draft_kind": f"loomis_{tag}"},
                        )
                    )
                    idx += 1

    # 2. Loose gestural structural mass sweeps across major semantic regions (human blocking-in order)
    per_region_cap = max(8, min(18, (max_total_strokes - len(strokes)) // max(1, len(ordered_objs))))
    for obj in ordered_objs:
        if len(strokes) >= max_total_strokes:
            break
        plist = m2_by_region.get(obj.object_id) or []
        cands: list[tuple[float, dict[str, Any]]] = []
        min_len = 14.0 if obj.object_type in {"eye", "nose", "mouth"} else 24.0
        for mp in plist:
            if mp.get("role", "primary_contour") not in {"primary_contour", "secondary_detail"}:
                continue
            pts_raw = mp.get("points_xy") or []
            if len(pts_raw) < 3:
                continue
            alen = _polyline_arc_len(pts_raw)
            if alen >= min_len:
                cands.append((alen, mp))
        cands.sort(key=lambda x: -x[0])
        take = per_region_cap if obj.object_type not in {"nose", "mouth"} else 5
        eps = 2.8 if obj.object_type in {"eye", "nose", "mouth"} else 5.0
        for _, mp in cands[:take]:
            if len(strokes) >= max_total_strokes:
                break
            loose_pts = _smooth_loose_draft_curve(mp["points_xy"], epsilon=eps)
            if len(loose_pts) < 2:
                continue
            strokes.append(
                _polyline_to_stroke_plan(
                    stroke_id=f"{task_id}_draft_{obj.object_id}_{idx}",
                    task_id=task_id,
                    object_id=obj.object_id,
                    stage="structure_draft",
                    layer="sketch_guides",
                    pts_xy=loose_pts,
                    structure_revision=rev,
                    brush_ref="pencil_hb_calibrated",
                    size_px=2.3,
                    pressure_base=0.40,
                    entry_taper=0.28,
                    exit_taper=0.32,
                    color_srgb_u8=[72, 72, 72],
                    knowledge_refs=krefs,
                    provenance_params={"draft_kind": "loose_mass_envelope", "source_region": obj.object_id},
                )
            )
            idx += 1

    return strokes
