"""Independent Metadata-Blind Process Plausibility Critic (Problem #7 Fix).

Eliminates ALL circular planner-metadata self-scoring!
Before any evaluation runs, this critic strips `stage`, `skill_ref`, `layer` names, `object_id`,
and `check_name` strings, inspecting ONLY observable physical execution signals:
1. Physical stroke trajectories: `(x, y, pressure, t_ms, size_px, is_eraser, is_fill)`
2. Chronological canvas snapshots on disk `{C_1, ..., C_K}` (when saved during execution)
3. Target image `I*`

Evaluates 5 objective biomechanical, perceptual & art-theoretical laws:
- `structural_construction_draft` (25%): Do early physical strokes (`first 15%`) establish a light,
  low-curvature, broad convex envelope covering >= 55% of the artwork before heavy dark strokes?
- `technique_appropriateness` (25%): Multi-regime physical tool/stroke modulation (size diversity,
  pressure dynamic range, directional parallel hatching bursts, tonal washes) vs uniform robotic wireframes.
- `causal_occlusion_and_stage_order` (20%): Anti-scanline check (penalizing robotic monotonic top-to-bottom
  `y` scanning), LineDrawer hand-travel locality, and boundary-before-enclosed-fill/shading containment!
- `motor_kinematics_consistency` (20%): Empirical regression of Viviani's Two-Thirds Power Law
  (`corr(log kappa, log v) < 0`), non-constant speed modulation, and smooth entry/exit pressure tapers!
- `tool_usage_and_verification` (10%): Canvas snapshot progression monotonicity across stages +
  meaningful residual-reducing refinement/erase actions.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def extract_blind_physical_stream(plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Strip ALL planner semantic labels (`stage`, `skill_ref`, `layer`, `object_id`) from actions!"""
    blind_strokes: list[dict[str, Any]] = []
    cur_size = 2.6
    for act in plan.get("actions", []):
        op = act.get("op")
        if op == "SET_SIZE":
            cur_size = float(act.get("size_px", cur_size))
        elif op == "DRAW_STROKE":
            pts = act.get("points") or []
            if len(pts) < 2:
                continue
            blind_strokes.append(
                {
                    "kind": "stroke",
                    "size_px": float(act.get("size_px") or cur_size),
                    "points": [
                        (float(p["x"]), float(p["y"]), float(p["pressure"]), float(p["t_ms"]))
                        for p in pts
                    ],
                }
            )
        elif op == "DRAW_GROUP":
            sz = float(act.get("size_px") or cur_size)
            for sub in act.get("stroke_group") or []:
                if len(sub) >= 2:
                    blind_strokes.append(
                        {
                            "kind": "stroke",
                            "size_px": sz,
                            "points": [
                                (float(p["x"]), float(p["y"]), float(p["pressure"]), float(p["t_ms"]))
                                for p in sub
                            ],
                        }
                    )
        elif op == "ERASE_STROKE":
            pts = act.get("points") or []
            if len(pts) >= 2:
                blind_strokes.append(
                    {
                        "kind": "erase",
                        "size_px": float(act.get("size_px") or 6.0),
                        "points": [
                            (float(p["x"]), float(p["y"]), float(p["pressure"]), float(p["t_ms"]))
                            for p in pts
                        ],
                    }
                )
        elif op == "FILL_REGION":
            poly = act.get("polygon_xy") or []
            if len(poly) >= 3:
                op_v = float(act.get("opacity", 0.85))
                blind_strokes.append(
                    {
                        "kind": "fill",
                        "size_px": 6.0,
                        "points": [(float(pt[0]), float(pt[1]), op_v, float(i * 15.0)) for i, pt in enumerate(poly)],
                    }
                )
    return blind_strokes


def _convex_hull_area(xy_pts: list[tuple[float, float]]) -> float:
    if len(xy_pts) < 3:
        return 0.0
    arr = np.array(xy_pts, dtype=np.float32).reshape(-1, 1, 2)
    hull = cv2.convexHull(arr)
    return float(cv2.contourArea(hull))


def evaluate_blind_process_plausibility(
    plan: dict[str, Any],
    trace_records: list[dict[str, Any]],
    target_darkness: np.ndarray,
    checkpoint_png_paths: list[str | Path] | None = None,
    paper_rgb_u8: list[int] | None = None,
) -> tuple[float, dict[str, float], dict[str, Any]]:
    """Evaluate process plausibility strictly from metadata-stripped physical trajectories & snapshots."""
    blind = extract_blind_physical_stream(plan)
    n_total = len(blind)
    if n_total == 0:
        zero = {
            "structural_construction_draft": 0.0,
            "technique_appropriateness": 0.0,
            "causal_occlusion_and_stage_order": 0.0,
            "motor_kinematics_consistency": 0.0,
            "tool_usage_and_verification": 0.0,
        }
        return 0.0, zero, {"blind_stroke_count": 0, "evaluation_mode": "metadata_stripped_blind_critic"}

    h, w = target_darkness.shape[:2]
    diag = max(10.0, math.hypot(w, h))

    # Precompute physical features for every stroke in chronological order
    mean_pressures: list[float] = []
    sizes: list[float] = []
    arc_lens: list[float] = []
    centroids_y: list[float] = []
    centroids_x: list[float] = []
    angles_deg: list[float] = []
    curv_densities: list[float] = []
    is_interior_wash_or_hatch: list[bool] = []

    all_xy: list[tuple[float, float]] = []
    for st in blind:
        pts = st["points"]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        prs = [p[2] for p in pts]
        all_xy.extend(zip(xs, ys))

        mp = float(np.mean(prs))
        sz = st["size_px"]
        alen = sum(math.hypot(xs[k] - xs[k - 1], ys[k] - ys[k - 1]) for k in range(1, len(pts)))
        mean_pressures.append(mp)
        sizes.append(sz)
        arc_lens.append(alen)
        centroids_x.append(float(np.mean(xs)))
        centroids_y.append(float(np.mean(ys)))
        angles_deg.append(math.degrees(math.atan2(ys[-1] - ys[0], xs[-1] - xs[0])))

        # Turning angle per unit arc length (spatial complexity)
        turn_sum = 0.0
        for k in range(1, len(pts) - 1):
            v1x, v1y = xs[k] - xs[k - 1], ys[k] - ys[k - 1]
            v2x, v2y = xs[k + 1] - xs[k], ys[k + 1] - ys[k]
            n1, n2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
            if n1 > 1e-4 and n2 > 1e-4:
                c_ang = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
                turn_sum += math.acos(c_ang)
        curv_densities.append(turn_sum / max(4.0, alen))

        is_wash_hatch = (st["kind"] == "fill") or (sz >= 5.2 and mp <= 0.62)
        is_interior_wash_or_hatch.append(is_wash_hatch)

    total_hull_area = max(16.0, _convex_hull_area(all_xy))

    # =========================================================================
    # 1. Coarse-to-Fine Structural Envelope Law (25%) — ZERO layer/stage name check!
    # =========================================================================
    # Find initial prefix of genuinely light strokes (mean_pressure <= 0.34, thin size <= 2.6)
    early_guide_xy: list[tuple[float, float]] = []
    early_guide_lens: list[float] = []
    early_guide_curv: list[float] = []
    prefix_limit = max(2, int(math.ceil(0.22 * n_total)))
    for idx in range(min(prefix_limit, n_total)):
        if mean_pressures[idx] <= 0.34 and sizes[idx] <= 2.8 and blind[idx]["kind"] == "stroke":
            early_guide_xy.extend((p[0], p[1]) for p in blind[idx]["points"])
            early_guide_lens.append(arc_lens[idx])
            early_guide_curv.append(curv_densities[idx])
        else:
            # Stop once dark committed contour strokes begin!
            if idx >= 1 and mean_pressures[idx] > 0.40:
                break

    if len(early_guide_lens) >= 1:
        early_hull_ratio = min(1.0, _convex_hull_area(early_guide_xy) / total_hull_area)
        # Also handle 1D central flow axis on narrow hair clump crops where hull area is skinny
        if early_hull_ratio < 0.25 and early_guide_xy:
            gx = [p[0] for p in early_guide_xy]
            gy = [p[1] for p in early_guide_xy]
            ax_all = [p[0] for p in all_xy]
            ay_all = [p[1] for p in all_xy]
            span_cov = max(
                (max(gx) - min(gx)) / max(8.0, max(ax_all) - min(ax_all)),
                (max(gy) - min(gy)) / max(8.0, max(ay_all) - min(ay_all)),
            )
            early_hull_ratio = max(early_hull_ratio, 0.75 * min(1.0, span_cov))

        mean_all_len = float(np.mean(arc_lens))
        scale_ratio = min(1.5, float(np.mean(early_guide_lens)) / max(4.0, mean_all_len))
        # Verify early strokes are smoother / lower-frequency than detailed contours (not dimmed copy of fine details!)
        simplicity_bonus = 1.0 if float(np.mean(early_guide_curv)) <= float(np.mean(curv_densities)) * 1.15 + 0.05 else 0.7
        s_struct = float(
            np.clip(
                52.0 + 28.0 * early_hull_ratio + 12.0 * min(1.0, scale_ratio) + 6.0 * simplicity_bonus,
                0.0,
                97.0,
            )
        )
    else:
        # Zero light structural envelope before dark contours!
        s_struct = 20.0

    # =========================================================================
    # 2. Physical Technique Diversity & Tool Modulation (25%) — ZERO skill_ref check!
    # =========================================================================
    p_std = float(np.std(mean_pressures))
    p_span = float(np.percentile(mean_pressures, 92) - np.percentile(mean_pressures, 8)) if n_total >= 4 else 0.0
    sz_span = float(np.percentile(sizes, 92) - np.percentile(sizes, 8)) if n_total >= 4 else 0.0

    # Detect genuine parallel hatching bursts (>= 3 consecutive short-medium strokes within 18 deg angle)
    hatch_burst_strokes = 0
    for i in range(1, n_total - 1):
        d1 = abs((angles_deg[i] - angles_deg[i - 1] + 90.0) % 180.0 - 90.0)
        d2 = abs((angles_deg[i + 1] - angles_deg[i] + 90.0) % 180.0 - 90.0)
        if d1 <= 18.0 and d2 <= 18.0:
            hatch_burst_strokes += 1

    # Detect distinct physical stroke regimes from (size, pressure) clustering
    has_light_regime = any(mp <= 0.34 for mp in mean_pressures)
    has_crisp_contour = any(mp >= 0.42 and sz <= 5.5 for mp, sz in zip(mean_pressures, sizes))
    has_accent_or_wash = any(mp >= 0.68 or sz >= 5.2 or blind[k]["kind"] in ("fill", "erase") for k, (mp, sz) in enumerate(zip(mean_pressures, sizes)))
    regime_count = int(has_light_regime) + int(has_crisp_contour) + int(has_accent_or_wash) + (1 if hatch_burst_strokes >= 2 else 0)

    if p_std < 0.015 and sz_span < 0.25:
        # Constant-pressure, constant-width robotic tracer!
        s_tech = 34.0
    else:
        s_tech = float(
            np.clip(
                38.0
                + 26.0 * min(1.0, p_span / 0.42)
                + 16.0 * min(1.0, sz_span / 1.8)
                + 5.5 * regime_count,
                0.0,
                96.0,
            )
        )

    # =========================================================================
    # 3. Biomechanical Locality, Anti-Scanline & Boundary-Before-Interior Order (20%)
    # =========================================================================
    # (a) Anti-scanline check: robotic top-to-bottom sorting has Spearman/Pearson corr(idx, y) ~ +0.98!
    if n_total >= 8 and float(np.std(centroids_y)) > 1.0:
        idx_arr = np.arange(n_total, dtype=np.float64)
        y_corr = abs(float(np.corrcoef(idx_arr, np.asarray(centroids_y))[0, 1]))
    else:
        y_corr = 0.35
    scanline_penalty = max(0.0, (y_corr - 0.84) / 0.16) * 32.0

    # (b) Normalized hand air-travel distance between consecutive strokes
    air_jumps = []
    for k in range(1, n_total):
        prev_end = blind[k - 1]["points"][-1]
        cur_start = blind[k]["points"][0]
        air_jumps.append(math.hypot(cur_start[0] - prev_end[0], cur_start[1] - prev_end[1]) / diag)
    mean_air_jump = float(np.mean(air_jumps)) if air_jumps else 0.15
    locality_score = 100.0 * math.exp(-max(0.0, mean_air_jump - 0.08) / 0.32)

    # (c) Boundary containment before tonal wash/fill: mean index of crisp contours < mean index of washes/fills
    wash_idxs = [i for i, flag in enumerate(is_interior_wash_or_hatch) if flag]
    contour_idxs = [
        i for i in range(n_total)
        if not is_interior_wash_or_hatch[i] and mean_pressures[i] > 0.34 and blind[i]["kind"] == "stroke"
    ]
    if wash_idxs and contour_idxs:
        containment_ok = 1.0 if float(np.mean(contour_idxs)) < float(np.mean(wash_idxs)) else 0.35
    else:
        containment_ok = 0.85

    s_order = float(
        np.clip(
            0.55 * locality_score + 45.0 * containment_ok - scanline_penalty,
            15.0,
            96.0,
        )
    )

    # =========================================================================
    # 4. Neuromotor Kinematics: Viviani Two-Thirds Power Law & Taper Smoothness (20%)
    # =========================================================================
    power_law_corrs: list[float] = []
    vel_cvs: list[float] = []
    taper_hits = 0
    kin_evaluated = 0

    for st in blind:
        if st["kind"] != "stroke":
            continue
        pts = st["points"]
        if len(pts) < 5:
            continue
        kin_evaluated += 1
        arr_xy = np.array([[p[0], p[1]] for p in pts], dtype=np.float64)
        prs = np.array([p[2] for p in pts], dtype=np.float64)
        tms = np.array([p[3] for p in pts], dtype=np.float64)

        ds = np.hypot(np.diff(arr_xy[:, 0]), np.diff(arr_xy[:, 1]))
        dt = np.maximum(1e-3, np.diff(tms) * 1e-3)
        vel = ds / dt
        m_vel = float(np.mean(vel))
        if m_vel > 1e-3:
            vel_cvs.append(float(np.std(vel) / m_vel))

        # Taper check: interior pressure exceeds min endpoint pressure (excluding closed rings)
        chord = math.hypot(arr_xy[-1, 0] - arr_xy[0, 0], arr_xy[-1, 1] - arr_xy[0, 1])
        if chord < 2.5 or float(np.max(prs[1:-1])) > float(min(prs[0], prs[-1])) + 0.025:
            taper_hits += 1

        # Empirical Two-Thirds Power Law check on curved strokes (`len >= 6`): corr(log(kappa + k0), log(v_vertex)) < 0
        if len(pts) >= 6:
            p0, p1, p2 = arr_xy[:-2], arr_xy[1:-1], arr_xy[2:]
            a = np.hypot(p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1])
            b = np.hypot(p2[:, 0] - p1[:, 0], p2[:, 1] - p1[:, 1])
            c = np.hypot(p2[:, 0] - p0[:, 0], p2[:, 1] - p0[:, 1])
            cross = np.abs((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))
            kap = np.clip(2.0 * cross / np.maximum(1e-5, a * b * c), 0.0, 1.5)
            v_mid = 0.5 * (vel[:-1] + vel[1:])
            if float(np.std(kap)) > 0.008 and float(np.std(v_mid)) > 1.0:
                corr_kv = float(np.corrcoef(np.log(kap + 0.018), np.log(np.maximum(1.0, v_mid)))[0, 1])
                if math.isfinite(corr_kv):
                    power_law_corrs.append(corr_kv)

    if kin_evaluated == 0:
        s_motor = 45.0
    else:
        mean_cv = float(np.mean(vel_cvs)) if vel_cvs else 0.0
        taper_rate = taper_hits / kin_evaluated
        mean_kv_corr = float(np.mean(power_law_corrs)) if power_law_corrs else 0.0
        if mean_cv < 0.08 and taper_rate < 0.15:
            # Constant-speed, constant-pressure mechanical generator!
            s_motor = 36.0
        else:
            # Negative log(kappa)-log(v) correlation proves genuine curvature slowdown!
            pl_score = min(1.0, max(0.0, (-mean_kv_corr + 0.05) / 0.55)) if power_law_corrs else 0.72
            cv_score = min(1.0, mean_cv / 0.28)
            s_motor = float(np.clip(34.0 + 24.0 * taper_rate + 20.0 * cv_score + 19.0 * pl_score, 0.0, 97.0))

    # =========================================================================
    # 5. Closed-Loop Progression Monotonicity & Snapshot Verification (10%)
    # =========================================================================
    snap_files = [Path(p) for p in (checkpoint_png_paths or []) if Path(p).exists()]
    p_rgb = np.maximum(40.0, np.array(paper_rgb_u8 or [248, 245, 238], dtype=np.float32))[None, None, :]
    t_fg = target_darkness > 0.075

    snap_errors: list[float] = []
    for sf in snap_files:
        sbgr = cv2.imread(str(sf), cv2.IMREAD_COLOR)
        if sbgr is None:
            continue
        if sbgr.shape[:2] != (h, w):
            sbgr = cv2.resize(sbgr, (w, h), interpolation=cv2.INTER_AREA)
        srgb = cv2.cvtColor(sbgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        str_c = np.clip(srgb / p_rgb, 0.0, 1.0)
        sdark = np.clip(1.0 - (0.299 * str_c[:, :, 0] + 0.587 * str_c[:, :, 1] + 0.114 * str_c[:, :, 2]), 0.0, 1.0)
        err = float(np.mean(np.abs(target_darkness[t_fg] - sdark[t_fg]))) if np.any(t_fg) else 0.0
        snap_errors.append(err)

    trace_ok_ratio = 1.0
    if trace_records:
        ok_states = {"DRAWN", "VERIFIED", "DURABLE"}
        trace_ok_ratio = sum(1 for r in trace_records if r.get("tx_state") in ok_states) / len(trace_records)

    if len(snap_errors) >= 2:
        # Check that final canvas error is strictly lower than initial structure-draft error!
        improves = snap_errors[-1] < snap_errors[0] - 0.01
        monotonic_steps = sum(1 for k in range(1, len(snap_errors)) if snap_errors[k] <= snap_errors[k - 1] + 0.015)
        mono_ratio = monotonic_steps / max(1, len(snap_errors) - 1)
        s_tool = float(
            np.clip(
                36.0 * trace_ok_ratio + (30.0 if improves else 10.0) + 30.0 * mono_ratio,
                0.0,
                96.0,
            )
        )
    else:
        # No intermediate snapshots saved (e.g., raw single-pass baseline without checkpoints)
        s_tool = float(np.clip(42.0 * trace_ok_ratio, 0.0, 55.0))

    total_proc = (
        0.25 * s_struct
        + 0.25 * s_tech
        + 0.20 * s_order
        + 0.20 * s_motor
        + 0.10 * s_tool
    )
    subscores = {
        "structural_construction_draft": round(s_struct, 2),
        "technique_appropriateness": round(s_tech, 2),
        "causal_occlusion_and_stage_order": round(s_order, 2),
        "motor_kinematics_consistency": round(s_motor, 2),
        "tool_usage_and_verification": round(s_tool, 2),
    }
    stats = {
        "critic_version": "blind_biomechanical_and_snapshot_v1.1",
        "planner_metadata_stripped": True,
        "blind_stroke_count": n_total,
        "detected_light_envelope_strokes": len(early_guide_lens),
        "detected_parallel_hatch_strokes": hatch_burst_strokes,
        "scanline_y_correlation": round(y_corr, 4),
        "mean_normalized_air_jump": round(mean_air_jump, 4),
        "mean_log_curvature_velocity_corr": round(float(np.mean(power_law_corrs)), 4) if power_law_corrs else None,
        "checkpoint_fg_mae_progression": [round(e, 5) for e in snap_errors],
    }
    return round(float(total_proc), 2), subscores, stats
