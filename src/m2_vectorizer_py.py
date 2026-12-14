"""M2 Topological Long-Curve, 2.1D T/X/Y-Junction & Hybrid Primitive Vectorizer (Spec Section 6).

Upgrades over baseline:
1. C++17 `_m2_vectorizer_cpp` T/X/Y-junction classification & 2.1D occlusion precedence (`bar -> stem`).
2. Zero-shrinkage Taubin (lambda/mu) curve fairing + subpixel normal ridge-crest centering (< 0.25 px).
3. Multi-ribbon tapered restroke (`复笔`) decomposition for broad variable-width contours (`w > 3.5 px`,
   e.g. thick upper eyelashes, glasses frames, shadow creases) so real physical brushes cover the true width!
4. Structure-Tensor streamline hatching (`排线`) & tonal wash synthesis from `shading_mul.png`
   (recovering grayscale & chromatic shading while respecting `highlight_guard_mask.png`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from skimage.morphology import skeletonize

import src._m2_vectorizer_cpp as m2_cpp
from src.contracts import validate_stroke_graph_ir
from src.stroke_graph.hair import infer_hair_boundaries
from src.stroke_graph.topology import (
    OWNERSHIP_MODEL_VERSION,
    RIDGE_MODEL_VERSION,
    RIBBON_MODEL_VERSION,
    expand_wide_stroke_ribbons,
    suppress_junction_width_spikes,
    synthesize_structure_tensor_hatching,
    synthesize_chromatic_wash,
    taubin_ridge_refine_polyline,
)


def _assign_object_id(points: list, objects: list[dict[str, Any]]) -> str:
    """Prefer a region containing the whole primitive, not just its centroid."""
    xs, ys = zip(*points)
    left, top, right, bottom = min(xs), min(ys), max(xs), max(ys)
    # Artwork IR requires an owner. Use the root for cross-region paths;
    # the production coverage pass independently checks spatial containment.
    root = next((obj for obj in objects if obj.get("parent_id") is None), objects[0])
    best_id = root["object_id"]
    best_area = float("inf")
    for obj in objects:
        bx, by, bw, bh = obj["bbox_xywh"]
        if bx - 1 <= left and right <= bx + bw + 1 and by - 1 <= top and bottom <= by + bh + 1:
            area = max(1.0, bw * bh)
            if obj["object_type"] == "character":
                area *= 4.0
            elif obj["object_type"] in ("head", "hair_group"):
                area *= 1.8
            if area < best_area:
                best_area = area
                best_id = obj["object_id"]
    return best_id


def _build_structured_slots(
    artwork_ir: dict[str, Any],
    primitives: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, list[str]]], list[dict[str, Any]]]:
    """Organize strokes inside each object into semantic slots + open-vocabulary slot aliases."""
    by_obj: dict[str, list[dict[str, Any]]] = {}
    for p in primitives:
        by_obj.setdefault(p["object_id"], []).append(p)

    object_slots: dict[str, dict[str, list[str]]] = {}
    hair_clumps_meta: list[dict[str, Any]] = []

    for obj in artwork_ir["objects"]:
        oid = obj["object_id"]
        otype = obj["object_type"]
        prims = by_obj.get(oid, [])
        if not prims:
            continue
        bx, by, bw, bh = obj["bbox_xywh"]

        if otype == "hair_clump":
            curves = [
                p
                for p in prims
                if p["primitive_type"] in ("VariableWidthStroke", "CurveStroke")
                and p["role"] != "hatching_shade"
                and len(p.get("points_xy", [])) >= 2
            ]
            hatches = [
                p["stroke_id"]
                for p in prims
                if p["role"] in ("hatching_shade", "color_wash", "solid_fill")
            ]
            min_extent = 0.18 * max(bw, bh)
            boundary = infer_hair_boundaries([
                p for p in curves if p.get("ribbon_kind", "medial") == "medial"
                and math.dist(p["points_xy"][0], p["points_xy"][-1]) >= min_extent
            ])
            hair_clumps_meta.append({"object_id": oid, **boundary})
            object_slots[oid] = {
                "left_boundary": [boundary["left_boundary_id"]] if boundary["left_boundary_id"] else [],
                "right_boundary": [boundary["right_boundary_id"]] if boundary["right_boundary_id"] else [],
                "internal_strokes": boundary["internal_stroke_ids"],
                "directional_shading_hatch": hatches,
                "shading": hatches,
                "all_strokes": [p["stroke_id"] for p in prims],
            }

        elif otype in ("eye", "iris_pupil"):
            child_ids = [
                c["object_id"] for c in artwork_ir["objects"] if c.get("parent_id") == oid
            ]
            combined = list(prims)
            for cid in child_ids:
                combined.extend(by_obj.get(cid, []))

            upper_lid: list[str] = []
            lower_and_crease: list[str] = []
            iris_contours: list[str] = []
            hatches: list[str] = []
            fills_and_washes: list[str] = []

            mid_y = by + 0.50 * bh
            for p in combined:
                sid = p["stroke_id"]
                ptype = p["primitive_type"]
                role = p["role"]
                if ptype in ("FilledShape", "SoftBrushStroke") or role in ("color_wash", "solid_fill"):
                    fills_and_washes.append(sid)
                    continue
                if role == "hatching_shade":
                    hatches.append(sid)
                    continue
                pts = p.get("points_xy", [])
                if not pts:
                    continue
                xs_p = [pt[0] for pt in pts]
                ys_p = [pt[1] for pt in pts]
                span_x = max(xs_p) - min(xs_p)
                span_y = max(ys_p) - min(ys_p)
                mean_y = sum(ys_p) / len(ys_p)
                mean_d = sum(p.get("darkness", [0.4])) / max(1, len(p.get("darkness", [0.4])))

                if span_x >= 0.28 * bw and mean_y <= mid_y + 0.08 * bh and mean_d >= 0.28:
                    upper_lid.append(sid)
                elif span_y > span_x * 0.72 and (bx + 0.16 * bw <= np.mean(xs_p) <= bx + 0.84 * bw):
                    iris_contours.append(sid)
                else:
                    lower_and_crease.append(sid)

            object_slots[oid] = {
                "upper_lid": upper_lid,
                "upper_arch_contour": upper_lid,
                "iris_ring": iris_contours,
                "enclosed_core_ring": iris_contours,
                "lower_lid_and_details": lower_and_crease,
                "lower_contour_and_details": lower_and_crease,
                "directional_shading_hatch": hatches,
                "shading": hatches,
                "fills_and_washes": fills_and_washes,
                "all_strokes": [p["stroke_id"] for p in combined],
            }

        else:
            contours = [
                p["stroke_id"]
                for p in prims
                if p["primitive_type"] in ("VariableWidthStroke", "CurveStroke") and p["role"] != "hatching_shade"
            ]
            shading = [
                p["stroke_id"]
                for p in prims
                if p["role"] in ("hatching_shade", "color_wash", "solid_fill")
                or p["primitive_type"] in ("HatchingGroup", "FilledShape", "SoftBrushStroke")
            ]
            object_slots[oid] = {
                "contours": contours,
                "primary_contours": contours,
                "shading": shading,
                "directional_shading_hatch": [
                    p["stroke_id"] for p in prims if p["role"] == "hatching_shade"
                ],
                "fills_and_washes": [
                    p["stroke_id"] for p in prims if p["role"] in ("color_wash", "solid_fill")
                ],
                "all_strokes": [p["stroke_id"] for p in prims],
            }

    return object_slots, hair_clumps_meta


def extract_stroke_graph(
    m1_dir: str | Path,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run M2 C++17 topological junction analysis, Taubin subpixel fairing, ribbon restrokes & shading synthesis."""
    in_p = Path(m1_dir)
    out_p = Path(out_dir) if out_dir is not None else in_p
    out_p.mkdir(parents=True, exist_ok=True)

    artwork_ir = json.loads((in_p / "artwork_ir.json").read_text(encoding="utf-8"))
    paper_bgr = cv2.imread(str(in_p / "paper.png"), cv2.IMREAD_COLOR)
    line_bgr = cv2.imread(str(in_p / "lineart_mul.png"), cv2.IMREAD_COLOR)
    shade_bgr = cv2.imread(str(in_p / "shading_mul.png"), cv2.IMREAD_COLOR)
    if paper_bgr is None or line_bgr is None or shade_bgr is None:
        raise FileNotFoundError(f"Missing M1 PNG outputs in {in_p}")

    guard_path = in_p / "highlight_guard_mask.png"
    highlight_guard = (
        cv2.imread(str(guard_path), cv2.IMREAD_GRAYSCALE)
        if guard_path.exists()
        else np.zeros(line_bgr.shape[:2], dtype=np.uint8)
    )
    if highlight_guard is None:
        highlight_guard = np.zeros(line_bgr.shape[:2], dtype=np.uint8)

    h, w = line_bgr.shape[:2]
    diag_norm = math.hypot(w, h) / 1000.0

    line_rgb = cv2.cvtColor(line_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    shade_rgb = cv2.cvtColor(shade_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    paper_rgb = cv2.cvtColor(paper_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    total_trans = line_rgb * shade_rgb
    total_lum = 0.299 * total_trans[:, :, 0] + 0.587 * total_trans[:, :, 1] + 0.114 * total_trans[:, :, 2]
    total_darkness = np.clip(1.0 - total_lum, 0.0, 1.0).astype(np.float32)

    line_lum = 0.299 * line_rgb[:, :, 0] + 0.587 * line_rgb[:, :, 1] + 0.114 * line_rgb[:, :, 2]
    line_darkness = np.clip(1.0 - line_lum, 0.0, 1.0).astype(np.float32)

    shade_lum = 0.299 * shade_rgb[:, :, 0] + 0.587 * shade_rgb[:, :, 1] + 0.114 * shade_rgb[:, :, 2]
    shade_darkness = np.clip(1.0 - shade_lum, 0.0, 1.0).astype(np.float32)

    # 1. Hysteresis foreground lineart segmentation + Steger Hessian valley cutter for parallel strands!
    # Recover delicate 0.08..0.15 neutral pencil strokes (e.g. cheek blush ticks, fine hair wisps) without merging color washes
    from src.stroke_graph.topology import split_parallel_line_valleys

    chroma_png = in_p / "chroma_wash_mask.png"
    cmask_u8 = (
        cv2.imread(str(chroma_png), cv2.IMREAD_GRAYSCALE)
        if chroma_png.exists()
        else np.zeros((h, w), dtype=np.uint8)
    )
    if cmask_u8 is None:
        cmask_u8 = np.zeros((h, w), dtype=np.uint8)
    is_soft_chroma = (cmask_u8 > 0) & (line_darkness < 0.22)
    eff_line_signal = np.where(is_soft_chroma, line_darkness, np.maximum(line_darkness, total_darkness * 0.94))

    strong_ink = eff_line_signal > 0.082
    weak_ink = eff_line_signal > 0.052
    num_w, lbl_w, stats_w, _ = cv2.connectedComponentsWithStats(weak_ink.astype(np.uint8), connectivity=8)
    raw_ink_mask = np.zeros((h, w), dtype=np.uint8)
    for lid in range(1, num_w):
        area = stats_w[lid, cv2.CC_STAT_AREA]
        if area < 3:
            continue
        comp = lbl_w == lid
        if np.any(strong_ink & comp) or area >= 7:
            raw_ink_mask[comp] = 1

    ink_mask = split_parallel_line_valleys(eff_line_signal, raw_ink_mask)
    dist_map = cv2.distanceTransform(ink_mask, cv2.DIST_L2, 5).astype(np.float32)
    median_rad = float(np.median(dist_map[ink_mask > 0])) if np.any(ink_mask > 0) else 1.1
    nominal_diag_px = 1172.0  # Resolution-independent nominal canvas diagonal (~1K standard)
    ref_diag_ratio = math.hypot(w, h) / nominal_diag_px
    raw_w_scale = (2.0 * median_rad) / 2.30
    if 0.88 <= ref_diag_ratio <= 1.12 and 0.78 <= raw_w_scale <= 1.25:
        stroke_scale = 1.0
    elif max(w, h) <= 320 and raw_w_scale >= 0.82:
        stroke_scale = 1.0 if 0.85 <= raw_w_scale <= 1.22 else float(np.clip(raw_w_scale, 0.75, 1.45))
    else:
        blended_sc = 0.55 * raw_w_scale + 0.45 * ref_diag_ratio
        stroke_scale = 1.0 if 0.90 <= blended_sc <= 1.10 else float(np.clip(blended_sc, 0.48, 2.20))

    # 2. Separate compact ultra-wide solid fills (e.g. pupil blobs, NOT elongated eyelashes which use ribbon restrokes!)
    primitives: list[dict[str, Any]] = []
    stroke_counter = 0
    solid_thresh_rad = max(3.8 * stroke_scale, median_rad * 3.4)
    solid_core = ((dist_map >= solid_thresh_rad) & (line_darkness >= 0.58)).astype(np.uint8)
    solid_mask = np.zeros((h, w), dtype=np.uint8)
    if np.any(solid_core > 0):
        dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        solid_cand = cv2.dilate(solid_core, dil_k, iterations=1) & (line_darkness >= 0.42).astype(np.uint8)
        contours, _ = cv2.findContours(solid_cand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            perim = max(1.0, cv2.arcLength(cnt, True))
            circularity = 4.0 * math.pi * area / (perim * perim)
            # Only treat compact blobs (circularity > 0.25) as FilledShape; elongated thick arches stay in skeleton + ribbons!
            if area < 24.0 * (stroke_scale ** 2) or circularity < 0.25:
                continue
            cv2.drawContours(solid_mask, [cnt], -1, 1, thickness=cv2.FILLED)
            eps = max(0.7, 0.012 * perim)
            approx = cv2.approxPolyDP(cnt, eps, True)
            poly_xy = [[round(float(pt[0][0]), 2), round(float(pt[0][1]), 2)] for pt in approx]
            if len(poly_xy) < 3:
                continue
            oid = _assign_object_id(poly_xy, artwork_ir["objects"])
            mask_single = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(mask_single, [cnt], -1, 1, thickness=cv2.FILLED)
            mean_dark = float(np.mean(total_darkness[mask_single > 0]))
            mean_rgb_val = np.mean((paper_rgb * total_trans)[mask_single > 0], axis=0) * 255.0
            c_u8 = [int(round(float(np.clip(v, 10.0, 240.0)))) for v in mean_rgb_val]

            sid = f"STK_{stroke_counter:05d}"
            stroke_counter += 1
            primitives.append(
                {
                    "stroke_id": sid,
                    "primitive_type": "FilledShape",
                    "object_id": oid,
                    "role": "solid_fill",
                    "polygon_xy": poly_xy,
                    "points_xy": poly_xy + [poly_xy[0]],
                    "widths_px": [round(2.0 * stroke_scale, 3)] * (len(poly_xy) + 1),
                    "darkness": [round(mean_dark, 4)] * (len(poly_xy) + 1),
                    "estimated_pressure_prior": [round(min(0.95, mean_dark), 4)],
                    "color_srgb_u8": c_u8,
                    "confidence": 0.93,
                }
            )

    # 3. Skeletonize lineart & run C++17 `_m2_vectorizer_cpp` T/X/Y-junction + stroke continuation optimizer
    line_for_skel = (ink_mask > 0) & (solid_mask == 0)
    skel_u8 = skeletonize(line_for_skel).astype(np.uint8)

    junc_rad = max(1.8, 3.2 * diag_norm) if stroke_scale < 0.85 else max(2.2, 3.2 * diag_norm)
    lookback = max(3 if stroke_scale < 0.85 else 4, int(round(6.0 * max(0.5, diag_norm))))
    bridge_gap = max(2.5 if stroke_scale < 0.85 else 3.5, 7.0 * diag_norm)

    cpp_res = m2_cpp.extract_and_merge_strokes(
        skel_u8,
        dist_map,
        total_darkness,
        junction_cluster_radius=junc_rad,
        tangent_lookback=lookback,
        cos_angle_threshold=0.66,
        max_bridge_gap_px=bridge_gap,
        width_diff_weight=0.35,
        darkness_diff_weight=0.25,
        median_width_radius=max(1.0, 1.8 * diag_norm),
    )

    t_prec_raw = cpp_res.get("t_junction_precedence", [])
    bar_merged_set = {int(tp["occluding_bar_merged_idx"]) for tp in t_prec_raw}
    stem_merged_set = {int(tp["occluded_stem_merged_idx"]) for tp in t_prec_raw}
    merged_idx_to_medial_sid: dict[int, str] = {}
    junc_coords = [
        [float(nd["x"]), float(nd["y"])]
        for nd in cpp_res.get("nodes", [])
        if nd.get("is_junction")
    ]
    junction_xy = np.asarray(junc_coords, dtype=np.float64) if junc_coords else None

    for s in cpp_res["strokes"]:
        m_idx = int(s.get("merged_index", -1))
        xs = s["xs"]
        ys = s["ys"]
        n_pts = len(xs)
        if n_pts < 2:
            continue
        arc_len = sum(math.hypot(xs[k] - xs[k - 1], ys[k] - ys[k - 1]) for k in range(1, n_pts))
        if arc_len < max(1.2, 1.8 * min(1.0, stroke_scale)) and max(s["darkness"]) < 0.14:
            continue

        pts_fair, w_fair, d_fair = taubin_ridge_refine_polyline(
            xs, ys, s["widths"], s["darkness"], total_darkness
        )
        w_fair = suppress_junction_width_spikes(
            pts_fair,
            w_fair,
            junction_xy,
            mask_radius_px=max(2.2 * stroke_scale, 3.8 * diag_norm),
            stroke_scale=stroke_scale,
        )
        sample_rgbs = []
        for px, py in pts_fair[:: max(1, len(pts_fair) // 6)]:
            ix = min(w - 1, max(0, int(round(px))))
            iy = min(h - 1, max(0, int(round(py))))
            sample_rgbs.append((paper_rgb[iy, ix] * total_trans[iy, ix]) * 255.0)
        med_rgb = np.median(np.array(sample_rgbs), axis=0)
        # Preserve authentic graphite/colored-pencil pigment reflectance
        pigment_u8 = [int(round(float(np.clip(c * 0.42, 14.0, 155.0)))) for c in med_rgb]

        # Expand wide variable-width strokes (> 3.5 * stroke_scale px) into medial spine + smooth tapered restroke ribbons!
        ribbons = expand_wide_stroke_ribbons(
            pts_fair, w_fair, d_fair, max_single_tip_px=3.5, darkness_map=total_darkness, stroke_scale=stroke_scale
        )
        medial_id = f"STK_{stroke_counter:05d}"
        for sub_pts, sub_w, sub_d, r_tag in ribbons:
            oid = _assign_object_id(sub_pts, artwork_ir["objects"])
            mean_d = float(np.mean(sub_d))
            mean_w = float(np.mean(sub_w))
            if r_tag == "medial":
                if mean_d >= 0.23 or mean_w >= 2.0 * stroke_scale:
                    role = "primary_contour"
                elif arc_len >= 15.0 * stroke_scale and mean_d < 0.17:
                    role = "hatching_shade"
                else:
                    role = "secondary_detail"
            else:
                role = "primary_contour" if mean_d >= 0.42 else "secondary_detail"

            sid = f"STK_{stroke_counter:05d}"
            stroke_counter += 1
            if r_tag == "medial" and m_idx >= 0:
                merged_idx_to_medial_sid[m_idx] = sid

            max_prim_w = 5.2 * max(1.0, stroke_scale)
            primitives.append(
                {
                    "stroke_id": sid,
                    "primitive_type": "VariableWidthStroke",
                    "object_id": oid,
                    "role": role,
                    "ribbon_kind": r_tag,
                    **({"ribbon_parent_id": medial_id} if r_tag == "restroke_ribbon" else {}),
                    "is_occluding_bar": bool(r_tag == "medial" and m_idx in bar_merged_set),
                    "is_occluded_stem": bool(r_tag == "medial" and m_idx in stem_merged_set),
                    "points_xy": sub_pts,
                    "widths_px": [max(0.65, min(max_prim_w, round(v, 3))) for v in sub_w],
                    "darkness": [min(1.0, max(0.02, round(v, 4))) for v in sub_d],
                    "estimated_pressure_prior": [min(0.98, max(0.06, round(v * 0.94, 4))) for v in sub_d],
                    "color_srgb_u8": pigment_u8,
                    "confidence": round(float(s["confidence"]), 4),
                }
            )

    # Map C++17 T-junction precedence to concrete Stroke Graph `stroke_id` pairs!
    precedence_edges: list[list[str]] = []
    for tp in t_prec_raw:
        b_sid = merged_idx_to_medial_sid.get(int(tp["occluding_bar_merged_idx"]))
        s_sid = merged_idx_to_medial_sid.get(int(tp["occluded_stem_merged_idx"]))
        if b_sid and s_sid and b_sid != s_sid:
            precedence_edges.append([b_sid, s_sid])

    # 4. Synthesize Structure-Tensor streamline hatching & soft chromatic/tonal washes from `shading_mul.png`!
    shading_prims = synthesize_structure_tensor_hatching(
        shading_darkness=shade_darkness,
        total_trans=total_trans,
        paper_rgb=paper_rgb,
        highlight_guard=highlight_guard,
        line_mask=(line_darkness >= 0.24) | (solid_mask > 0),
        min_shade_darkness=0.050,
        stroke_scale=stroke_scale,
    )
    chromatic_wash = synthesize_chromatic_wash(shade_rgb, cmask_u8, highlight_guard)
    shading_prims.extend(chromatic_wash)
    for sp in shading_prims:
        oid = _assign_object_id(sp["points_xy"], artwork_ir["objects"])
        sid = f"STK_{stroke_counter:05d}"
        stroke_counter += 1
        primitives.append(
            {
                "stroke_id": sid,
                "primitive_type": sp["primitive_type"],
                "object_id": oid,
                "role": sp["role"],
                "points_xy": sp["points_xy"],
                "widths_px": sp["widths_px"],
                "darkness": sp["darkness"],
                "estimated_pressure_prior": [
                    round(min(0.88, max(0.10, v * 0.85)), 4) for v in sp["darkness"]
                ],
                "color_srgb_u8": sp["color_srgb_u8"],
                "confidence": sp["confidence"],
            }
        )

    # 5. Build semantic `$object.<slot>` bindings and update Artwork IR `stroke_ids`
    object_slots, hair_clumps_meta = _build_structured_slots(artwork_ir, primitives)
    for clump in hair_clumps_meta:
        bound_ids = set(object_slots[clump["object_id"]]["all_strokes"])
        clump["occlusion_candidates"] = [
            {"front_stroke_id": front, "rear_stroke_id": rear}
            for front, rear in precedence_edges if front in bound_ids or rear in bound_ids
        ]
    for obj in artwork_ir["objects"]:
        oid = obj["object_id"]
        obj["stroke_ids"] = object_slots.get(oid, {}).get("all_strokes", [])

    (out_p / "artwork_ir.json").write_text(json.dumps(artwork_ir, indent=2, ensure_ascii=False), encoding="utf-8")

    junc_counts: dict[str, int] = {}
    for nd in cpp_res["nodes"]:
        if nd.get("is_junction"):
            jt = nd.get("junction_type", "MULTI_JUNCTION")
            junc_counts[jt] = junc_counts.get(jt, 0) + 1

    stroke_graph = {
        "schema_version": "1.0",
        "job_id": artwork_ir["job_id"],
        "source_sha256": artwork_ir["source_sha256"],
        "coordinate_space": "canvas_px",
        "stats": {
            "ribbon_model_version": RIBBON_MODEL_VERSION,
            "ownership_model_version": OWNERSHIP_MODEL_VERSION,
            "ridge_model_version": RIDGE_MODEL_VERSION,
            "stroke_scale_factor": round(stroke_scale, 4),
            "median_stroke_width_px": round(2.0 * median_rad, 4),
            "raw_skeleton_chains": int(cpp_res["raw_chain_count"]),
            "merged_long_strokes": int(cpp_res["merged_stroke_count"]),
            "total_primitives": len(primitives),
            "long_line_continuation_gain_ratio": round(
                float(cpp_res["raw_chain_count"]) / max(1, int(cpp_res["merged_stroke_count"])), 3
            ),
            "junction_type_counts": junc_counts,
            "t_junction_precedence_count": len(precedence_edges),
            "shading_and_wash_primitives": len(shading_prims),
            "dedicated_chromatic_wash_primitives": len(chromatic_wash),
        },
        "nodes": cpp_res["nodes"],
        "primitives": primitives,
        "precedence_edges": precedence_edges,
        "object_slots": object_slots,
        "hair_clumps": hair_clumps_meta,
        "ambiguous_alternatives": cpp_res["ambiguous_alternatives"][:60],
    }
    validate_stroke_graph_ir(stroke_graph, artwork_ir=artwork_ir)

    (out_p / "stroke_graph.json").write_text(json.dumps(stroke_graph, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_p / "strokes_m2.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "job_id": artwork_ir["job_id"],
                "stroke_count": len(primitives),
                "strokes": primitives,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return stroke_graph
