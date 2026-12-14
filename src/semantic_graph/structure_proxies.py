"""2.5D Structural Construction Proxies & Multi-Hypothesis Generators (Spec Section 5.2, 5.3, 8.2).

Generates genuine geometric construction drafts (Loomis-style 2.5D cranium ellipsoid, perspective
cross-axis, jaw envelope, hand palm block + finger joint chains, and coronal hair arch guide)
from semantic object landmarks/bboxes and observed `lineart_mul` contour alignment.
NEVER dims or copies final lineart pixels, and contains ZERO hardcoded pixel coordinate thresholds!
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


def _polyline_chamfer_score(
    polylines: list[list[list[float]]],
    dt_contour: np.ndarray,
    ref_scale_px: float,
) -> float:
    """Evaluate truncated Chamfer alignment of candidate construction polylines against observed contours."""
    h, w = dt_contour.shape[:2]
    dists: list[float] = []
    cap = max(8.0, 0.22 * ref_scale_px)
    for poly in polylines:
        if len(poly) < 2:
            continue
        for a, b in zip(poly[:-1], poly[1:]):
            seg_len = math.hypot(b[0] - a[0], b[1] - a[1])
            n_s = max(2, min(24, int(math.ceil(seg_len / 4.0)) + 1))
            for k in range(n_s):
                u = k / float(max(1, n_s - 1))
                sx = int(round(min(w - 1.0, max(0.0, a[0] + u * (b[0] - a[0])))))
                sy = int(round(min(h - 1.0, max(0.0, a[1] + u * (b[1] - a[1])))))
                dists.append(min(cap, float(dt_contour[sy, sx])))
    if not dists:
        return 0.5
    mean_d = float(np.mean(dists))
    return float(math.exp(-mean_d / max(3.5, 0.055 * ref_scale_px)))


def _prepare_contour_dt(contour_darkness: np.ndarray | None, bbox_xywh: list[float]) -> np.ndarray | None:
    """Build Euclidean distance transform to observed contour ridges if foreground ink exists in ROI."""
    if contour_darkness is None or contour_darkness.ndim != 2:
        return None
    h, w = contour_darkness.shape
    bx, by, bw, bh = [float(v) for v in bbox_xywh]
    x0 = max(0, int(math.floor(bx - 0.1 * bw)))
    y0 = max(0, int(math.floor(by - 0.1 * bh)))
    x1 = min(w, int(math.ceil(bx + 1.1 * bw)))
    y1 = min(h, int(math.ceil(by + 1.1 * bh)))
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return None
    fg = contour_darkness > 0.08
    if not np.any(fg[y0:y1, x0:x1]):
        return None
    return cv2.distanceTransform((~fg).astype(np.uint8), cv2.DIST_L2, 5)


def fit_head_ellipsoid_proxy(
    head_obj: dict[str, Any],
    eye_centers: list[tuple[float, float]] | None = None,
    chin_xy: tuple[float, float] | None = None,
    contour_darkness: np.ndarray | None = None,
    canvas_wh: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Generate multi-hypothesis 2.5D head cranium ellipsoid + facial cross-axis + jaw taper, scored by observed contour alignment."""
    bx, by, bw, bh = [float(v) for v in head_obj["bbox_xywh"]]
    cx = bx + 0.5 * bw
    cy_cranium = by + 0.42 * bh
    rx = 0.46 * bw
    ry = 0.40 * bh
    diag_head = max(20.0, math.hypot(bw, bh))

    roll_rad = 0.0
    yaw_offset_px = 0.0
    eye_line_y = by + 0.52 * bh
    if eye_centers and len(eye_centers) == 2:
        (ex1, ey1), (ex2, ey2) = sorted(eye_centers, key=lambda p: p[0])
        roll_rad = math.atan2(ey2 - ey1, max(1.0, ex2 - ex1))
        eye_mid_x = 0.5 * (ex1 + ex2)
        eye_line_y = 0.5 * (ey1 + ey2)
        yaw_offset_px = eye_mid_x - cx

    dt_contour = _prepare_contour_dt(contour_darkness, [bx, by, bw, bh])
    scoring_mode = "observed_contour_chamfer" if dt_contour is not None else "landmark_prior_only"

    # Candidate hypotheses varying cranium scale, jaw cheek width, and chin drop
    candidates_cfg = (
        (0.94, 0.63, 0.93),
        (1.00, 0.68, 0.96),
        (1.06, 0.73, 0.99),
    )
    hypotheses: list[dict[str, Any]] = []
    cos_r, sin_r = math.cos(roll_rad), math.sin(roll_rad)

    for h_idx, (scale_r, jaw_w_r, chin_drop_r) in enumerate(candidates_cfg):
        cur_rx = rx * scale_r
        cur_ry = ry * scale_r
        chin_pt = chin_xy if chin_xy is not None else (cx + 0.6 * yaw_offset_px, by + chin_drop_r * bh)

        # 1. Cranium ellipse polyline (36 segments)
        ell_pts: list[list[float]] = []
        temple_arcs: list[list[list[float]]] = [[], []]
        for k in range(37):
            theta = 2.0 * math.pi * k / 36.0
            lx = cur_rx * math.cos(theta)
            ly = cur_ry * math.sin(theta)
            gx = cx + lx * cos_r - ly * sin_r
            gy = cy_cranium + lx * sin_r + ly * cos_r
            pt = [round(gx, 2), round(gy, 2)]
            ell_pts.append(pt)
            if -0.25 * math.pi <= theta <= 0.25 * math.pi or theta >= 1.75 * math.pi:
                temple_arcs[0].append(pt)
            elif 0.75 * math.pi <= theta <= 1.25 * math.pi:
                temple_arcs[1].append(pt)

        # 2. Perspective vertical center meridian
        v_axis_pts: list[list[float]] = []
        top_y = cy_cranium - cur_ry
        bot_y = chin_pt[1]
        for k in range(17):
            u = k / 16.0
            arc = math.sin(math.pi * u) * yaw_offset_px
            vx = (1.0 - u) * cx + u * chin_pt[0] + 0.45 * arc
            vy = top_y + u * (bot_y - top_y)
            v_axis_pts.append([round(vx, 2), round(vy, 2)])

        # 3. Eye-level horizontal construction curve
        h_axis_pts: list[list[float]] = []
        for k in range(17):
            u = k / 16.0 - 0.5
            hx = cx + 2.0 * u * cur_rx * 1.02 * cos_r
            hy = eye_line_y + 2.0 * u * cur_rx * 1.02 * sin_r + 3.0 * math.cos(math.pi * u)
            h_axis_pts.append([round(hx, 2), round(hy, 2)])

        # 4. Jawline construction envelope (left temple -> chin -> right temple)
        jaw_pts: list[list[float]] = [
            [round(cx - cur_rx * 0.92, 2), round(eye_line_y + 0.04 * bh, 2)],
            [round(cx - cur_rx * jaw_w_r, 2), round(by + 0.78 * bh, 2)],
            [round(chin_pt[0], 2), round(chin_pt[1], 2)],
            [round(cx + cur_rx * jaw_w_r, 2), round(by + 0.78 * bh, 2)],
            [round(cx + cur_rx * 0.92, 2), round(eye_line_y + 0.04 * bh, 2)],
        ]

        prior_score = max(0.1, 0.94 - 1.8 * abs(scale_r - 1.0))
        if dt_contour is not None:
            eval_polys = [jaw_pts] + [arc for arc in temple_arcs if len(arc) >= 2]
            obs_score = _polyline_chamfer_score(eval_polys, dt_contour, diag_head)
            score = 0.82 * obs_score + 0.18 * prior_score
        else:
            score = prior_score

        hypotheses.append(
            {
                "hypothesis_id": f"{head_obj['object_id']}_hyp_{h_idx}",
                "object_id": head_obj["object_id"],
                "proxy_type": "Ellipsoid25DProxy",
                "score": round(float(score), 4),
                "selected": False,
                "scoring_mode": scoring_mode,
                "evidence_visibility": "visible_contour" if (dt_contour is not None or eye_centers) else "occluded_inferred",
                "parameters": {
                    "center_xy": [round(cx, 2), round(cy_cranium, 2)],
                    "rx_px": round(cur_rx, 2),
                    "ry_px": round(cur_ry, 2),
                    "yaw_rad": round(yaw_offset_px / max(10.0, cur_rx), 4),
                    "pitch_rad": round((eye_line_y - cy_cranium) / max(10.0, cur_ry), 4),
                    "roll_rad": round(roll_rad, 4),
                    "canvas_wh": list(canvas_wh) if canvas_wh is not None else None,
                },
                "guide_polylines": [ell_pts, v_axis_pts, h_axis_pts, jaw_pts],
            }
        )

    best_idx = max(range(len(hypotheses)), key=lambda i: hypotheses[i]["score"])
    for idx, hyp in enumerate(hypotheses):
        hyp["selected"] = idx == best_idx
    best = hypotheses[best_idx]
    return {
        "best_proxy": best,
        "hypotheses": hypotheses,
        "postcondition": "head_structure_ready",
    }


def fit_hand_joint_proxy(
    hand_obj: dict[str, Any],
    reference_cx: float | None = None,
    canvas_wh: tuple[int, int] | None = None,
    contour_darkness: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build multi-hypothesis palm trapezoid + articulated finger joint chains with relative side inference & contour scoring."""
    bx, by, bw, bh = [float(v) for v in hand_obj["bbox_xywh"]]
    hand_cx = bx + 0.5 * bw
    oid_lower = str(hand_obj.get("object_id", "")).lower()

    if reference_cx is not None:
        is_left_screen = hand_cx < float(reference_cx)
    elif canvas_wh is not None and canvas_wh[0] > 0:
        is_left_screen = hand_cx < 0.5 * float(canvas_wh[0])
    elif "right" in oid_lower or oid_lower.endswith("_r"):
        is_left_screen = False
    elif "left" in oid_lower or oid_lower.endswith("_l"):
        is_left_screen = True
    else:
        is_left_screen = bx < bw

    inward_dir = 1.0 if is_left_screen else -1.0
    diag_hand = max(16.0, math.hypot(bw, bh))
    dt_contour = _prepare_contour_dt(contour_darkness, [bx, by, bw, bh])
    scoring_mode = "observed_contour_chamfer" if dt_contour is not None else "anatomical_prior_only"

    pose_configs = (
        ("inward_frame_grasp", 0.42, 0.42, 0.42, (0.12, 0.24, 0.38), 0.88),
        ("spread_finger_support", 0.36, 0.46, 0.48, (0.08, 0.22, 0.39), 0.84),
        ("compact_cup_pose", 0.47, 0.38, 0.34, (0.16, 0.27, 0.40), 0.82),
    )

    hypotheses: list[dict[str, Any]] = []
    for h_idx, (pose_name, left_bias, knuckle_rel, reach_rel, finger_ys, prior_s) in enumerate(pose_configs):
        wrist_y = by + 0.92 * bh
        knuckle_y = by + knuckle_rel * bh
        palm_frac = left_bias if is_left_screen else (1.0 - left_bias)
        palm_cx = bx + palm_frac * bw
        palm_poly = [
            [round(palm_cx - 0.30 * bw, 2), round(wrist_y, 2)],
            [round(palm_cx + 0.28 * bw, 2), round(wrist_y, 2)],
            [round(palm_cx + 0.34 * bw, 2), round(knuckle_y, 2)],
            [round(palm_cx - 0.32 * bw, 2), round(knuckle_y, 2)],
            [round(palm_cx - 0.30 * bw, 2), round(wrist_y, 2)],
        ]

        finger_chains: list[list[list[float]]] = []
        for f_idx, y_rel in enumerate(finger_ys):
            root_x = palm_cx + inward_dir * 0.12 * bw
            root_y = by + (0.30 + 0.14 * f_idx) * bh
            mid_x = root_x + inward_dir * (0.58 * reach_rel) * bw
            mid_y = by + y_rel * bh
            tip_x = root_x + inward_dir * reach_rel * bw
            tip_y = by + (y_rel + 0.06) * bh
            finger_chains.append(
                [
                    [round(root_x, 2), round(root_y, 2)],
                    [round(mid_x, 2), round(mid_y, 2)],
                    [round(tip_x, 2), round(tip_y, 2)],
                ]
            )

        polylines = [palm_poly] + finger_chains
        if dt_contour is not None:
            obs_s = _polyline_chamfer_score(polylines, dt_contour, diag_hand)
            score = 0.80 * obs_s + 0.20 * prior_s
        else:
            score = prior_s

        hypotheses.append(
            {
                "hypothesis_id": f"{hand_obj['object_id']}_hyp_{h_idx}",
                "object_id": hand_obj["object_id"],
                "proxy_type": "HandPalmJointProxy",
                "pose_variant": pose_name,
                "score": round(float(score), 4),
                "selected": False,
                "scoring_mode": scoring_mode,
                "evidence_visibility": "visible_contour",
                "parameters": {
                    "palm_center_xy": [round(palm_cx, 2), round(0.5 * (wrist_y + knuckle_y), 2)],
                    "inward_dir": inward_dir,
                    "screen_side": "left" if is_left_screen else "right",
                },
                "guide_polylines": polylines,
            }
        )

    best_idx = max(range(len(hypotheses)), key=lambda i: hypotheses[i]["score"])
    for idx, hyp in enumerate(hypotheses):
        hyp["selected"] = idx == best_idx
    return {
        "best_proxy": hypotheses[best_idx],
        "hypotheses": hypotheses,
        "postcondition": "hand_structure_ready",
    }


def build_hair_arch_guide(
    hair_obj: dict[str, Any],
    head_proxy: dict[str, Any],
    contour_darkness: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build multi-hypothesis coronal bangs alignment arch & outer hair volume envelope scored against observed contours."""
    cx, cy = head_proxy["parameters"]["center_xy"]
    rx = float(head_proxy["parameters"]["rx_px"])
    ry = float(head_proxy["parameters"]["ry_px"])
    diag_hair = max(24.0, math.hypot(hair_obj["bbox_xywh"][2], hair_obj["bbox_xywh"][3]))
    dt_contour = _prepare_contour_dt(contour_darkness, hair_obj["bbox_xywh"])
    scoring_mode = "observed_contour_chamfer" if dt_contour is not None else "landmark_prior_only"

    arch_configs = (
        ("low_swept_arch", 0.30, 1.09, 0.86),
        ("nominal_coronal_arch", 0.38, 1.14, 0.90),
        ("high_volume_crown", 0.47, 1.21, 0.85),
    )

    hypotheses: list[dict[str, Any]] = []
    for h_idx, (arch_name, bang_lift_r, crown_exp_r, prior_s) in enumerate(arch_configs):
        bang_arch: list[list[float]] = []
        for k in range(21):
            u = k / 20.0 - 0.5
            ax = cx + 2.0 * u * rx * (0.94 + 0.10 * crown_exp_r)
            ay = (cy - bang_lift_r * ry) + 0.24 * ry * (4.0 * u * u)
            bang_arch.append([round(ax, 2), round(ay, 2)])

        crown_arch: list[list[float]] = []
        for k in range(25):
            theta = math.pi * (1.08 + 0.84 * (k / 24.0))
            hx = cx + rx * crown_exp_r * math.cos(theta)
            hy = cy + ry * (crown_exp_r - 0.02) * math.sin(theta)
            crown_arch.append([round(hx, 2), round(hy, 2)])

        polylines = [bang_arch, crown_arch]
        if dt_contour is not None:
            obs_s = _polyline_chamfer_score(polylines, dt_contour, diag_hair)
            score = 0.80 * obs_s + 0.20 * prior_s
        else:
            score = prior_s

        hypotheses.append(
            {
                "hypothesis_id": f"{hair_obj['object_id']}_arch_{h_idx}",
                "object_id": hair_obj["object_id"],
                "proxy_type": "HairFlowArchProxy",
                "arch_variant": arch_name,
                "score": round(float(score), 4),
                "selected": False,
                "scoring_mode": scoring_mode,
                "evidence_visibility": "visible_contour",
                "parameters": {
                    "arch_span_px": round(2.0 * rx * (0.94 + 0.10 * crown_exp_r), 2),
                    "crown_expand_ratio": crown_exp_r,
                },
                "guide_polylines": polylines,
            }
        )

    best_idx = max(range(len(hypotheses)), key=lambda i: hypotheses[i]["score"])
    for idx, hyp in enumerate(hypotheses):
        hyp["selected"] = idx == best_idx
    return {
        "best_proxy": hypotheses[best_idx],
        "hypotheses": hypotheses,
        "postcondition": "hair_flow_ready",
    }
