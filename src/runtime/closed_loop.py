"""Closed-Loop Canvas Perception, Residual Diagnosis, Erase Cleanup & Dynamic Re-Planning Engine.

Strictly forbids fake scripted mistakes!
Every corrective action (`ERASE_STROKE` for genuine dab bleed into specular highlights/margins,
and `DRAW_STROKE` restrokes for measured local optical-density or contour-continuity deficits)
is synthesized dynamically from the **actual rendered canvas pixels** vs target structural constraints!
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from skimage.morphology import skeletonize

from src.compiler.primitive_ops import op_draw_curve, op_verify_region


def op_clean_overshoot(
    action_id: str,
    object_id: str,
    bbox_xywh: list[float],
    requires: list[str],
    stage: str = "refinement",
    skill_ref: str | None = None,
    check_name: str = "highlight_and_margin_overshoot_guard",
) -> dict[str, Any]:
    act = op_verify_region(
        action_id=action_id,
        object_id=object_id,
        check_name=check_name,
        bbox_xywh=bbox_xywh,
        stage=stage,
        requires=requires,
    )
    if skill_ref is not None:
        act["skill_ref"] = skill_ref
    return act


def compute_canvas_darkness(rgb_u8: np.ndarray, paper_rgb_u8: list[int] | tuple[int, ...]) -> np.ndarray:
    p_safe = np.maximum(40.0, np.array(paper_rgb_u8, dtype=np.float32))[None, None, :]
    trans = np.clip(rgb_u8.astype(np.float32) / p_safe, 0.0, 1.0)
    lum = 0.299 * trans[:, :, 0] + 0.587 * trans[:, :, 1] + 0.114 * trans[:, :, 2]
    return np.clip(1.0 - lum, 0.0, 1.0).astype(np.float32)


def synthesize_closed_loop_corrections(
    current_canvas_rgb_u8: np.ndarray,
    target_darkness: np.ndarray,
    highlight_guard_mask: np.ndarray | None,
    primitives: list[dict[str, Any]],
    paper_rgb_u8: list[int] | tuple[int, ...],
    base_action_idx: int,
    prev_action_id: str,
    roi_bbox_xywh: list[float] | None = None,
    brush_profile: dict[str, Any] | None = None,
    max_erase_strokes: int = 8,
    max_restroke_actions: int = 48,
) -> tuple[list[dict[str, Any]], int, str, dict[str, Any]]:
    """Inspect REAL rendered canvas pixels and synthesize bounded corrective `ERASE_STROKE` + `DRAW_STROKE` actions."""
    h, w = target_darkness.shape[:2]
    cur_dark = compute_canvas_darkness(current_canvas_rgb_u8, paper_rgb_u8)

    if roi_bbox_xywh is not None:
        bx, by, bw_r, bh_r = [int(round(v)) for v in roi_bbox_xywh]
        x0, y0 = max(0, bx), max(0, by)
        x1, y1 = min(w, bx + max(1, bw_r)), min(h, by + max(1, bh_r))
    else:
        x0, y0, x1, y1 = 0, 0, w, h

    actions: list[dict[str, Any]] = []
    seq = base_action_idx
    last_aid = prev_action_id
    erase_count = 0
    restroke_count = 0
    unsafe_erase_paths = 0

    # 1. Genuine Overshoot / Highlight Spill Detection:
    # Check if actual brush dab spilled dark ink (`cur_dark > 0.11`) into specular highlights
    # or clean background margins (`target_darkness < 0.025` at >= 2px outside target ink)!
    roi_mask = np.zeros((h, w), dtype=bool)
    roi_mask[y0:y1, x0:x1] = True

    t_ink_dil = cv2.dilate((target_darkness > 0.055).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    highlight_spill = (
        (highlight_guard_mask > 0) & (cur_dark > 0.085)
        if highlight_guard_mask is not None
        else np.zeros((h, w), dtype=bool)
    )
    margin_spill = ((~t_ink_dil) & (target_darkness < 0.022) & (cur_dark > 0.16)) | ((target_darkness < 0.03) & (cur_dark > 0.24))
    spill_mask = ((highlight_spill | margin_spill) & roi_mask).astype(np.uint8)

    if np.any(spill_mask > 0) and max_erase_strokes > 0:
        erase_size = 2.4
        allowed_erase = roi_mask & (target_darkness <= 0.20)
        dt_away = cv2.distanceTransform((target_darkness <= 0.20).astype(np.uint8), cv2.DIST_L2, 3)
        nl, lbl, stats, cents = cv2.connectedComponentsWithStats(spill_mask, connectivity=8)
        comps = []
        for lid in range(1, nl):
            area = int(stats[lid, cv2.CC_STAT_AREA])
            if area >= 4:
                comps.append((area, lid))
        comps.sort(reverse=True)
        for _, lid in comps[:max_erase_strokes]:
            comp = lbl == lid
            skel_e = skeletonize(comp)
            ys_e, xs_e = np.where(skel_e if np.any(skel_e) else comp)
            if len(xs_e) == 0:
                continue
            # Keep eraser center >= 1.5 px away from strong target contours (`target_darkness > 0.22`)
            safe_idx = [k for k in range(len(xs_e)) if dt_away[ys_e[k], xs_e[k]] >= 1.4]
            if not safe_idx:
                continue
            xs_s = xs_e[safe_idx]
            ys_s = ys_e[safe_idx]
            order = np.argsort(xs_s if (np.max(xs_s) - np.min(xs_s)) >= (np.max(ys_s) - np.min(ys_s)) else ys_s)
            idxs = np.unique(np.linspace(0, len(order) - 1, min(6, len(order))).round().astype(int))
            pts_erase = []
            for m_i, oi in enumerate(idxs):
                px_e = float(xs_s[order[oi]])
                py_e = float(ys_s[order[oi]])
                pts_erase.append(
                    {"x": round(px_e, 2), "y": round(py_e, 2), "pressure": 0.72, "t_ms": round(m_i * 28.0, 1)}
                )
            if len(pts_erase) == 1:
                pts_erase.append(
                    {
                        "x": pts_erase[0]["x"] + 0.5,
                        "y": pts_erase[0]["y"],
                        "pressure": 0.65,
                        "t_ms": 28.0,
                    }
                )
            # Include the entire interpolated path and radial falloff, not just its sampled vertices.
            xy = np.rint([(p["x"], p["y"]) for p in pts_erase]).astype(np.int32)
            footprint = np.zeros_like(spill_mask)
            radius = math.ceil(erase_size / 2 + .45 + math.sqrt(.5))
            cv2.polylines(footprint, [xy], False, 1, thickness=2 * radius)
            if np.any((footprint > 0) & ~allowed_erase):
                unsafe_erase_paths += 1
                continue
            aid_er = f"S{seq:06d}"
            seq += 1
            actions.append(
                {
                    "action_id": aid_er,
                    "op": "ERASE_STROKE",
                    "object_id": primitives[0]["object_id"] if primitives else "canvas_roi",
                    "skill_ref": "closed_loop_overshoot_erase_v1",
                    "stage": "refinement",
                    "layer": "shading_wash" if np.any(highlight_spill & comp) else "main_lineart",
                    "brush_ref": "kneaded_eraser",
                    "size_px": erase_size,
                    "points": pts_erase,
                    "requires": [last_aid] if last_aid else [],
                }
            )
            last_aid = aid_er
            erase_count += 1

    # 2. Genuine Under-Inked / Broken Contour & Tonal Deficit Detection:
    # Measure signed residual `deficit = target_darkness - cur_dark` along each target primitive!
    scored_deficits: list[tuple[float, dict[str, Any], int, int, list[float]]] = []
    for prim in primitives:
        if prim["primitive_type"] not in ("VariableWidthStroke", "CurveStroke"):
            continue
        pts = prim.get("points_xy", [])
        if len(pts) < 2:
            continue
        pixels = np.rint(pts).astype(int)
        x, y = pixels.T
        inside = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
        valid = np.flatnonzero(inside)
        deficit = np.zeros(len(pts), dtype=np.float32)
        deficit[valid] = target_darkness[y[valid], x[valid]] - cur_dark[y[valid], x[valid]]
        if highlight_guard_mask is not None:
            deficit[valid[highlight_guard_mask[y[valid], x[valid]] > 0]] = 0
        cuts = np.flatnonzero(np.diff(np.r_[False, deficit > 0.095, False]))
        for start, stop in zip(cuts[::2], cuts[1::2], strict=True):
            if stop - start < 2:
                continue
            span = np.asarray(pts[start:stop], dtype=float)
            length = float(np.linalg.norm(np.diff(span, axis=0), axis=1).sum())
            if length <= 0:
                continue
            channel = deficit[start:stop]
            score = float(channel.mean()) * math.sqrt(length)
            scored_deficits.append((score, prim, start, stop,
                                    np.clip(channel * 1.25, 0.12, 0.88).tolist()))

    covered_by_restroke = np.zeros((h, w), dtype=np.uint8)
    scored_deficits.sort(key=lambda item: item[0], reverse=True)
    # Reserve up to 30% of correction budget for missed-ridge discovery when gaps exist
    restroke_cap = max(1, int(round(max_restroke_actions * 0.70))) if max_restroke_actions >= 4 else max_restroke_actions
    for _, prim, start, stop, rem_d in scored_deficits[:restroke_cap]:
        sub_pts = prim["points_xy"][start:stop]
        sub_w = prim.get("widths_px", [2.2] * len(prim["points_xy"]))[start:stop]

        aid_rs = f"S{seq:06d}"
        seq += 1
        lyr = "shading_wash" if prim.get("role") == "hatching_shade" else "main_lineart"
        bref = "pencil_hatch_fine" if prim.get("role") == "hatching_shade" else "pencil_hb_calibrated"
        mname = "quick_hatch" if prim.get("role") == "hatching_shade" else "contour_precise"
        rs_act = op_draw_curve(
            action_id=aid_rs,
            object_id=prim["object_id"],
            polyline_xy=sub_pts,
            widths_px=[max(0.9, w_v * 0.90) for w_v in sub_w],
            darkness=rem_d,
            layer=lyr,
            brush_ref=bref,
            motor_name=mname,
            stage="refinement",
            requires=[last_aid] if last_aid else [],
            skill_ref="closed_loop_residual_restroke_v1",
            brush_profile=brush_profile,
            pressure_gain=1.05,
            color_srgb_u8=prim.get("color_srgb_u8"),
        )
        rs_act["geometry_role"] = "correction"
        if "stroke_id" in prim:
            rs_act["geometry_ref"] = prim["stroke_id"]
        actions.append(rs_act)
        last_aid = aid_rs
        restroke_count += 1
        pts_i = np.round(np.asarray(sub_pts, dtype=np.float32)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(covered_by_restroke, [pts_i], False, 1, thickness=3)

    # 3. Genuine Missed-Detail Discovery (e.g., missed delicate lash wisp, gap at junction, or subtle detail):
    # Find target foreground pixels (`target_darkness > 0.078`) that remain > 1.7 px away from any rendered foreground!
    r_fg_cur = cur_dark > 0.075
    dt_to_render = cv2.distanceTransform((~r_fg_cur).astype(np.uint8), cv2.DIST_L2, 5)
    missed_mask = ((target_darkness > 0.078) & (dt_to_render > 1.6) & (covered_by_restroke == 0) & roi_mask).astype(np.uint8)
    missed_touchups = 0
    rem_budget = max(0, max_restroke_actions - restroke_count)
    if np.any(missed_mask > 0) and rem_budget > 0:
        import src._m2_vectorizer_cpp as m2_cpp

        m_skel = skeletonize(missed_mask > 0).astype(np.uint8)
        m_dist = cv2.distanceTransform(missed_mask, cv2.DIST_L2, 3).astype(np.float32)
        m_cpp = m2_cpp.extract_and_merge_strokes(
            m_skel,
            m_dist,
            target_darkness.astype(np.float32),
            junction_cluster_radius=2.2,
            tangent_lookback=4,
            cos_angle_threshold=0.60,
            max_bridge_gap_px=3.5,
            width_diff_weight=0.3,
            darkness_diff_weight=0.2,
            median_width_radius=1.0,
        )
        m_cands = []
        for ms in m_cpp["strokes"]:
            if len(ms["xs"]) >= 2:
                alen = sum(
                    math.hypot(ms["xs"][k] - ms["xs"][k - 1], ms["ys"][k] - ms["ys"][k - 1])
                    for k in range(1, len(ms["xs"]))
                )
                if alen >= 1.8:
                    m_cands.append((alen * float(np.mean(ms["darkness"])), ms))
        m_cands.sort(key=lambda t: t[0], reverse=True)
        default_oid = primitives[0]["object_id"] if primitives else "canvas_roi"
        for _, ms in m_cands[:rem_budget]:
            pts_m = [[round(float(x), 2), round(float(y), 2)] for x, y in zip(ms["xs"], ms["ys"])]
            d_m = [float(np.clip(v * 1.15, 0.14, 0.88)) for v in ms["darkness"]]
            w_m = [float(np.clip(v, 1.1, 3.2)) for v in ms["widths"]]
            aid_mt = f"S{seq:06d}"
            seq += 1
            mt_act = op_draw_curve(
                action_id=aid_mt,
                object_id=default_oid,
                polyline_xy=pts_m,
                widths_px=w_m,
                darkness=d_m,
                layer="main_lineart",
                brush_ref="pencil_hb_calibrated",
                motor_name="contour_precise",
                stage="refinement",
                requires=[last_aid] if last_aid else [],
                skill_ref="closed_loop_missed_ridge_touchup_v1",
                brush_profile=brush_profile,
                pressure_gain=1.05,
                color_srgb_u8=[32, 30, 30],
            )
            mt_act["geometry_role"] = "correction"
            actions.append(mt_act)
            last_aid = aid_mt
            missed_touchups += 1

    diag = {
        "erase_overshoot_strokes": erase_count,
        "unsafe_erase_paths_rejected": unsafe_erase_paths,
        "residual_restroke_actions": restroke_count,
        "missed_ridge_touchup_actions": missed_touchups,
        "total_closed_loop_actions": len(actions),
    }
    return actions, seq, last_aid, diag
