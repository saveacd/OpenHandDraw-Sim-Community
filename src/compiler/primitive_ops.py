"""Registered Drawing Primitives, Calibrated Brush Inverse Physics & Neuromotor Trajectory Synthesizer.

Mathematical & Scientific Foundations:
1. **Viviani & Terzuolo Two-Thirds Power Law** (Lacquaniti et al., 1983):
   Tangential hand speed scales inversely with local Menger curvature `kappa(s)`:
   `v_curv(s) ~ (kappa(s) + kappa_0)^(-1/3)`.
2. **Plamondon Sigma-Lognormal Kinematic Impulse** (Plamondon, 1995):
   Ballistic stroke speed follows a skewed lognormal impulse envelope rather than robotic constant speed.
3. **Exact Dab Width & Optical Density Inverse Solver**:
   Jointly solves per-point stylus `pressure(s)` and nominal `size_px` so the physical anti-aliased
   pencil dab at `mean(pressure)` renders at the exact target foreground width `w(s)` without
   double-shrinkage, while preserving crisp entry/exit tapers!
4. **Direct M6 Distilled Motor Binding**:
   Consumes `learned_motor_binding` from distilled `ArtistSkill` (`speed_p50_px_s`,
   `mean_entry_taper_frac`, `mean_exit_taper_frac`) when bound by M3!
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


MOTOR_PROFILES: dict[str, dict[str, float]] = {
    "structural_light": {
        "mean_speed_px_s": 410.0,
        "entry_taper_frac": 0.14,
        "exit_taper_frac": 0.18,
        "pressure_cap": 0.34,
        "pressure_floor": 0.14,
        "power_law_beta": 0.30,
        "lognormal_sigma": 0.48,
    },
    "contour_precise": {
        "mean_speed_px_s": 215.0,
        "entry_taper_frac": 0.08,
        "exit_taper_frac": 0.12,
        "pressure_cap": 0.95,
        "pressure_floor": 0.10,
        "power_law_beta": 0.35,
        "lognormal_sigma": 0.44,
    },
    "hair_contour": {
        "mean_speed_px_s": 315.0,
        "entry_taper_frac": 0.07,
        "exit_taper_frac": 0.30,
        "pressure_cap": 0.92,
        "pressure_floor": 0.07,
        "power_law_beta": 0.33,
        "lognormal_sigma": 0.52,
    },
    "hair_detail": {
        "mean_speed_px_s": 355.0,
        "entry_taper_frac": 0.12,
        "exit_taper_frac": 0.28,
        "pressure_cap": 0.72,
        "pressure_floor": 0.07,
        "power_law_beta": 0.33,
        "lognormal_sigma": 0.50,
    },
    "quick_hatch": {
        "mean_speed_px_s": 520.0,
        "entry_taper_frac": 0.14,
        "exit_taper_frac": 0.18,
        "pressure_cap": 0.68,
        "pressure_floor": 0.09,
        "power_law_beta": 0.25,
        "lognormal_sigma": 0.42,
    },
    "soft_wash_slow": {
        "mean_speed_px_s": 175.0,
        "entry_taper_frac": 0.10,
        "exit_taper_frac": 0.10,
        "pressure_cap": 0.76,
        "pressure_floor": 0.18,
        "power_law_beta": 0.28,
        "lognormal_sigma": 0.40,
    },
}

# Preset geometry parameters matching m4_pure_pencil_renderer.DEFAULT_BRUSH_PRESETS
BRUSH_GEOM_TABLE: dict[str, tuple[float, float, float, float]] = {
    # brush_id: (min_size_ratio, pressure_size_gamma, fringe_compensation, aa_fringe_pad_px)
    "pencil_2h_guide": (0.45, 0.65, 0.96, 0.0),
    "pencil_hb_calibrated": (0.25, 0.72, 1.00, 0.0),
    "pencil_4b_dark": (0.30, 0.68, 0.98, 0.0),
    "pencil_hatch_fine": (0.32, 0.75, 0.98, 0.0),
    "watercolor_wash_soft": (0.50, 0.55, 1.12, 0.0),
    "kneaded_eraser": (0.50, 0.60, 1.00, 0.0),
}

# Empirically calibrated centerline layer-alpha transfer curves on PurePencilCanvasEngine:
#   alpha(p) = a_ceil * (1 - exp(-k_a * p^gamma_a))
BRUSH_OPTICAL_TABLE: dict[str, tuple[float, float, float]] = {
    # brush_id: (a_ceil, k_a, gamma_a)
    "pencil_2h_guide": (0.6163, 1.1772, 1.2688),
    "pencil_hb_calibrated": (0.9013, 3.0433, 1.3459),
    "pencil_4b_dark": (0.9540, 4.5986, 1.1832),
    "pencil_hatch_fine": (0.8162, 1.5159, 1.2969),
}


def invert_brush_pressure(
    target_darkness: float,
    target_width_px: float,
    brush_profile: dict[str, Any] | None = None,
    brush_ref: str | None = None,
    color_srgb_u8: list[int] | None = None,
) -> float:
    """Solve required stylus pressure in [0.06, 0.98] from calibrated optical density response."""
    d = float(np.clip(target_darkness, 0.03, 0.96))
    w = float(max(0.7, target_width_px))
    profile_brush = (brush_profile or {}).get("brush_id")
    use_profile = (
        brush_profile is not None
        and "empirical_calibration" in brush_profile
        and (brush_ref is None or profile_brush in (None, brush_ref))
    )
    if use_profile:
        fit = brush_profile["empirical_calibration"].get("fitted_response_model", {})
        d_ceil = float(fit.get("darkness_ceiling", 0.91))
        k_d = max(0.25, float(fit.get("darkness_rate_k", 1.55)))
        gamma_d = max(0.35, float(fit.get("darkness_gamma", 1.02)))
        ratio = min(0.96, d / max(0.25, d_ceil))
        p_from_d = ((-math.log(1.0 - ratio)) / k_d) ** (1.0 / gamma_d)

        w_scale = max(1.0, float(fit.get("width_scale_px", 3.4)))
        w_gamma = max(0.25, float(fit.get("width_gamma", 0.68)))
        p_from_w = min(1.0, (w / w_scale) ** (1.0 / w_gamma))
        p_est = 0.80 * p_from_d + 0.20 * p_from_w
    elif brush_ref and brush_ref in BRUSH_OPTICAL_TABLE:
        a_ceil, k_a, gamma_a = BRUSH_OPTICAL_TABLE[brush_ref]
        if color_srgb_u8 and len(color_srgb_u8) >= 3:
            pig_lum = (
                0.299 * float(color_srgb_u8[0])
                + 0.587 * float(color_srgb_u8[1])
                + 0.114 * float(color_srgb_u8[2])
            ) / 255.0
            pig_lum_eff = pig_lum * 0.94 + 0.06
        else:
            pig_lum_eff = 0.22
        # Flat-top hardness=0.74-0.76 dab deposits ~12% more cross-sectional ink than a ridge crest
        a_req = min(a_ceil * 0.96, (d * 0.91) / max(0.25, 1.0 - pig_lum_eff))
        ratio = min(0.96, a_req / max(0.25, a_ceil))
        p_from_d = ((-math.log(1.0 - ratio)) / k_a) ** (1.0 / gamma_a)
        p_est = p_from_d
    else:
        # Calibrated multi-dab overlapping pencil transfer curve:
        # Single stroke overlaps ~1/spacing_ratio (~5) dabs along its spine, reaching d ~ 1 - exp(-2.1 * p^1.08)
        ratio = min(0.96, d / 0.92)
        p_from_d = ((-math.log(1.0 - ratio)) / 1.85) ** 0.92
        p_est = 0.82 * p_from_d + 0.18 * min(1.0, w / 3.6)
    return float(np.clip(p_est, 0.06, 0.98))


def solve_calibrated_base_size_px(
    target_mean_width_px: float,
    mean_stroke_pressure: float,
    brush_ref: str,
) -> float:
    """Compute exact nominal `size_px` so dab diameter at `mean_stroke_pressure` matches `target_mean_width_px`."""
    r_min, gamma_s, fringe_comp, aa_pad = BRUSH_GEOM_TABLE.get(brush_ref, (0.25, 0.72, 1.16, 0.0))
    p_eff = float(np.clip(mean_stroke_pressure, 0.12, 0.96))
    pressure_scale = max(0.30, r_min + (1.0 - r_min) * (p_eff ** gamma_s))
    eff_target_w = max(0.75, float(target_mean_width_px) - aa_pad)
    base_sz = (eff_target_w * fringe_comp) / pressure_scale
    if brush_ref == "watercolor_wash_soft":
        return float(np.clip(base_sz, 2.5, 18.0))
    # Physical pencil tips cannot expand to jumbo marker widths at light pressure
    max_pencil_sz = 5.0 if brush_ref == "pencil_4b_dark" else 4.8
    return float(np.clip(base_sz, 1.1, max_pencil_sz))


def _menger_curvature_per_vertex(pts: np.ndarray) -> np.ndarray:
    """Compute discrete Menger curvature kappa (1/px) along a 2D polyline."""
    n = len(pts)
    kappa = np.zeros(n, dtype=np.float64)
    if n < 3:
        return kappa
    p0 = pts[:-2]
    p1 = pts[1:-1]
    p2 = pts[2:]
    a = np.hypot(p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1])
    b = np.hypot(p2[:, 0] - p1[:, 0], p2[:, 1] - p1[:, 1])
    c = np.hypot(p2[:, 0] - p0[:, 0], p2[:, 1] - p0[:, 1])
    cross = np.abs((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))
    denom = np.maximum(1e-6, a * b * c)
    kappa[1:-1] = np.clip(2.0 * cross / denom, 0.0, 1.5)
    kappa[0] = kappa[1]
    kappa[-1] = kappa[-2]
    return kappa


def synthesize_motor_stroke(
    points_xy: list[list[float]],
    widths_px: list[float] | None = None,
    darkness: list[float] | None = None,
    motor_name: str = "contour_precise",
    brush_profile: dict[str, Any] | None = None,
    pressure_gain: float = 1.0,
    learned_motor_binding: dict[str, Any] | None = None,
    step_kinematics: dict[str, Any] | None = None,
    brush_ref: str | None = None,
    color_srgb_u8: list[int] | None = None,
) -> list[dict[str, float]]:
    """Generate kinematic (x, y, pressure, t_ms) obeying Two-Thirds Power Law + Sigma-Lognormal impulse."""
    n = len(points_xy)
    if n == 0:
        return []
    if n == 1:
        return [
            {
                "x": round(float(points_xy[0][0]), 3),
                "y": round(float(points_xy[0][1]), 3),
                "pressure": 0.35,
                "t_ms": 0.0,
            }
        ]

    base_prof = dict(MOTOR_PROFILES.get(motor_name, MOTOR_PROFILES["contour_precise"]))
    # Override with M6 distilled artist motor bindings when present!
    if learned_motor_binding:
        sp50 = learned_motor_binding.get("speed_p50_px_s")
        if learned_motor_binding.get("evidence_source") == "recorded_pen_log" and sp50 and float(sp50) > 20.0:
            # Blend base biomechanical role speed with artist's personal speed quantile
            base_prof["mean_speed_px_s"] = 0.55 * base_prof["mean_speed_px_s"] + 0.45 * float(sp50)
        if learned_motor_binding.get("mean_entry_taper_frac") is not None:
            base_prof["entry_taper_frac"] = float(
                np.clip(0.5 * base_prof["entry_taper_frac"] + 0.5 * float(learned_motor_binding["mean_entry_taper_frac"]), 0.04, 0.32)
            )
        if learned_motor_binding.get("mean_exit_taper_frac") is not None:
            base_prof["exit_taper_frac"] = float(
                np.clip(0.5 * base_prof["exit_taper_frac"] + 0.5 * float(learned_motor_binding["mean_exit_taper_frac"]), 0.05, 0.42)
            )
    if step_kinematics:
        if step_kinematics.get("entry_taper") is not None:
            base_prof["entry_taper_frac"] = float(np.clip(step_kinematics["entry_taper"], 0.04, 0.32))
        if step_kinematics.get("exit_taper") is not None:
            base_prof["exit_taper_frac"] = float(np.clip(step_kinematics["exit_taper"], 0.04, 0.45))

    pts = np.asarray(points_xy, dtype=np.float64)
    diffs = np.diff(pts, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    arc = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(arc[-1])
    if total_len < 1e-4:
        return [
            {"x": round(float(pts[0, 0]), 3), "y": round(float(pts[0, 1]), 3), "pressure": 0.30, "t_ms": 0.0},
            {"x": round(float(pts[-1, 0]), 3), "y": round(float(pts[-1, 1]), 3), "pressure": 0.15, "t_ms": 24.0},
        ]

    # 1. Viviani & Terzuolo Two-Thirds Power Law: v(s) ~ (kappa(s) + kappa_0)^(-beta), beta ~ 1/3
    kappa = _menger_curvature_per_vertex(pts)
    apex_slowdown = float(np.clip((step_kinematics or {}).get("apex_slowdown", 0.0), 0.0, 0.35))
    beta = base_prof["power_law_beta"] * (1.0 + apex_slowdown)
    kappa_0 = 0.018
    v_power_law = (kappa + kappa_0) ** (-beta)
    v_power_law /= max(1e-6, float(np.mean(v_power_law)))

    # 2. Plamondon Sigma-Lognormal skewed bell impulse over normalized progression u in (0, 1)
    u_arc = arc / total_len
    u_safe = np.clip(u_arc, 0.03, 0.98)
    sigma_ln = base_prof["lognormal_sigma"]
    mu_ln = -0.62  # Peak velocity slightly before stroke midpoint (characteristic ballistic skew!)
    ln_bell = (1.0 / (u_safe * sigma_ln * math.sqrt(2.0 * math.pi))) * np.exp(
        -((np.log(u_safe + 0.12) - mu_ln) ** 2) / (2.0 * sigma_ln * sigma_ln)
    )
    # Taper speed smoothly at stroke termination
    end_brake = np.sin(math.pi * np.clip(u_arc, 0.04, 0.96)) ** 0.45
    vel_profile = np.maximum(0.22, (0.35 + 0.65 * (ln_bell / max(1e-6, float(np.max(ln_bell)))) * end_brake) * v_power_law)

    base_dur_ms = max(32.0, (total_len / base_prof["mean_speed_px_s"]) * 1000.0)
    seg_vel = 0.5 * (vel_profile[:-1] + vel_profile[1:])
    raw_dt = seg_lens / np.maximum(0.15, seg_vel)
    t_cum = np.concatenate([[0.0], np.cumsum(raw_dt)])
    if t_cum[-1] > 0:
        t_ms_arr = (t_cum / t_cum[-1]) * base_dur_ms
    else:
        t_ms_arr = np.linspace(0.0, base_dur_ms, n)

    ws = widths_px if (widths_px and len(widths_px) == n) else [2.2] * n
    ds = list(darkness) if (darkness and len(darkness) == n) else [0.55] * n
    # Apply bounded artist-skill optical density conditioning when explicitly specified in step_kinematics
    if step_kinematics and step_kinematics.get("mean_darkness") is not None and ds:
        raw_mean_d = float(np.mean(ds))
        target_d = float(np.clip(step_kinematics["mean_darkness"], 0.08, 0.95))
        if raw_mean_d > 1e-3:
            # Blend gently (30% toward artist step darkness, bounded to [0.78, 1.22]x) so target geometry stays intact
            ratio = float(np.clip(0.70 + 0.30 * (target_d / raw_mean_d), 0.78, 1.22))
            ds = [float(np.clip(d * ratio, 0.02, 0.98)) for d in ds]

    # Detect closed loop so closed rings do not create an artificial gap via aggressive start/end taper
    is_closed_loop = math.hypot(pts[-1, 0] - pts[0, 0], pts[-1, 1] - pts[0, 1]) < 2.5 and total_len > 12.0
    en_f = 0.04 if is_closed_loop else base_prof["entry_taper_frac"]
    ex_f = 0.04 if is_closed_loop else base_prof["exit_taper_frac"]
    p_floor = base_prof["pressure_floor"]
    p_cap = base_prof["pressure_cap"]

    curv_boost = float(np.clip((step_kinematics or {}).get("curvature_pressure_boost", 0.0), 0.0, 0.15))
    curv_norm = np.zeros(n, dtype=np.float64)
    if curv_boost > 0.0 and n >= 3:
        k_cap = np.minimum(kappa, 0.25) / 0.25
        curv_norm = k_cap - float(np.mean(k_cap))

    top_grad = float(np.clip((step_kinematics or {}).get("top_dark_gradient", 0.0), 0.0, 0.12))
    bbox_y_min = float((step_kinematics or {}).get("bbox_y_min", 0.0))
    bbox_y_span = max(10.0, float((step_kinematics or {}).get("bbox_y_span", 100.0)))

    out_pts: list[dict[str, float]] = []
    for i in range(n):
        u = float(u_arc[i])
        taper = 1.0
        if en_f > 0 and u < en_f:
            r_u = u / en_f
            taper = min(taper, 0.62 + 0.38 * (r_u * r_u * (3.0 - 2.0 * r_u)))
        if ex_f > 0 and (1.0 - u) < ex_f:
            r_u = (1.0 - u) / ex_f
            taper = min(taper, 0.52 + 0.48 * (r_u * r_u * (3.0 - 2.0 * r_u)))

        theory_gain = 1.0
        if curv_boost > 0.0:
            theory_gain *= 1.0 + curv_boost * float(curv_norm[i])
        if top_grad > 0.0:
            rel_y = float(np.clip((float(pts[i, 1]) - bbox_y_min) / bbox_y_span, 0.0, 1.0))
            theory_gain *= 1.0 + top_grad * (0.5 - rel_y)
        theory_gain = float(np.clip(theory_gain, 0.90, 1.10))

        raw_p = invert_brush_pressure(
            ds[i], ws[i], brush_profile, brush_ref=brush_ref, color_srgb_u8=color_srgb_u8
        ) * taper * pressure_gain * theory_gain
        # Ensure interior vertices where target has visible ink (`ds[i] >= 0.08`) do not vanish below visibility floor
        eff_floor = max(p_floor, 0.14) if (0 < i < n - 1 and ds[i] >= 0.08) else p_floor
        p_clamped = float(np.clip(raw_p, eff_floor, p_cap))
        out_pts.append(
            {
                "x": round(float(pts[i, 0]), 3),
                "y": round(float(pts[i, 1]), 3),
                "pressure": round(p_clamped, 4),
                "t_ms": round(float(t_ms_arr[i]), 2),
            }
        )
    return out_pts


def op_draw_curve(
    action_id: str,
    object_id: str,
    polyline_xy: list[list[float]],
    widths_px: list[float] | None,
    darkness: list[float] | None,
    layer: str,
    brush_ref: str,
    motor_name: str,
    stage: str,
    requires: list[str],
    skill_ref: str | None = None,
    brush_profile: dict[str, Any] | None = None,
    pressure_gain: float = 1.0,
    size_px: float | None = None,
    color_srgb_u8: list[int] | None = None,
    learned_motor_binding: dict[str, Any] | None = None,
    step_kinematics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    pts = synthesize_motor_stroke(
        polyline_xy,
        widths_px=widths_px,
        darkness=darkness,
        motor_name=motor_name,
        brush_profile=brush_profile,
        pressure_gain=pressure_gain,
        learned_motor_binding=learned_motor_binding,
        step_kinematics=step_kinematics,
        brush_ref=brush_ref,
        color_srgb_u8=color_srgb_u8,
    )
    mean_pr = float(np.mean([p["pressure"] for p in pts])) if pts else 0.5
    mean_target_w = float(np.mean(widths_px)) if widths_px else (size_px or 2.2)
    calibrated_sz = (
        solve_calibrated_base_size_px(size_px if size_px is not None else mean_target_w, mean_pr, brush_ref)
    )
    act: dict[str, Any] = {
        "action_id": action_id,
        "op": "DRAW_STROKE",
        "object_id": object_id,
        "skill_ref": skill_ref,
        "stage": stage,
        "layer": layer,
        "brush_ref": brush_ref,
        "size_px": round(calibrated_sz, 3),
        "target_mean_width_px": round(mean_target_w, 3),
        "nominal_pressure": round(mean_pr, 4),
        "points": pts,
        "requires": requires,
    }
    if color_srgb_u8 is not None:
        act["color_srgb_u8"] = [int(c) for c in color_srgb_u8]
    return act


def op_draw_group(
    base_action_idx: int,
    object_id: str,
    polylines: list[dict[str, Any]],
    layer: str,
    brush_ref: str,
    motor_name: str,
    stage: str,
    prev_action_id: str,
    skill_ref: str | None = None,
    brush_profile: dict[str, Any] | None = None,
    pressure_gain: float = 1.0,
    learned_motor_binding: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], int, str]:
    actions: list[dict[str, Any]] = []
    cur_idx = base_action_idx
    last_id = prev_action_id
    for poly in polylines:
        aid = f"S{cur_idx:06d}"
        cur_idx += 1
        act = op_draw_curve(
            action_id=aid,
            object_id=object_id,
            polyline_xy=poly["points_xy"],
            widths_px=poly.get("widths_px"),
            darkness=poly.get("darkness"),
            layer=layer,
            brush_ref=brush_ref,
            motor_name=motor_name,
            stage=stage,
            requires=[last_id] if last_id else [],
            skill_ref=skill_ref,
            brush_profile=brush_profile,
            pressure_gain=pressure_gain,
            size_px=poly.get("size_px"),
            color_srgb_u8=poly.get("color_srgb_u8"),
            learned_motor_binding=learned_motor_binding,
        )
        actions.append(act)
        last_id = aid
    return actions, cur_idx, last_id


def op_draw_hatching(
    base_action_idx: int,
    object_id: str,
    hatching_lines: list[dict[str, Any]],
    layer: str,
    prev_action_id: str,
    skill_ref: str | None = None,
    brush_profile: dict[str, Any] | None = None,
    learned_motor_binding: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], int, str]:
    return op_draw_group(
        base_action_idx=base_action_idx,
        object_id=object_id,
        polylines=hatching_lines,
        layer=layer,
        brush_ref="pencil_hatch_fine",
        motor_name="quick_hatch",
        stage="shading_wash",
        prev_action_id=prev_action_id,
        skill_ref=skill_ref,
        brush_profile=brush_profile,
        learned_motor_binding=learned_motor_binding,
    )


def op_fill_shape(
    action_id: str,
    object_id: str,
    polygon_xy: list[list[float]],
    color_srgb_u8: list[int],
    opacity: float,
    layer: str,
    requires: list[str],
    skill_ref: str | None = None,
) -> dict[str, Any]:
    return {
        "action_id": action_id,
        "op": "FILL_REGION",
        "object_id": object_id,
        "skill_ref": skill_ref,
        "stage": "shading_wash",
        "layer": layer,
        "polygon_xy": polygon_xy,
        "color_srgb_u8": [int(c) for c in color_srgb_u8],
        "opacity": round(float(opacity), 3),
        "requires": requires,
    }


def op_soft_wash(
    action_id: str,
    object_id: str,
    polyline_xy: list[list[float]],
    color_srgb_u8: list[int],
    size_px: float,
    layer: str,
    requires: list[str],
    skill_ref: str | None = None,
    darkness_vals: list[float] | None = None,
) -> dict[str, Any]:
    return op_draw_curve(
        action_id=action_id,
        object_id=object_id,
        polyline_xy=polyline_xy,
        widths_px=[size_px] * len(polyline_xy),
        darkness=darkness_vals or [0.38] * len(polyline_xy),
        layer=layer,
        brush_ref="watercolor_wash_soft",
        motor_name="soft_wash_slow",
        stage="shading_wash",
        requires=requires,
        skill_ref=skill_ref,
        size_px=size_px,
        color_srgb_u8=color_srgb_u8,
    )


def op_verify_region(
    action_id: str,
    object_id: str,
    check_name: str,
    bbox_xywh: list[float],
    stage: str,
    requires: list[str],
) -> dict[str, Any]:
    return {
        "action_id": action_id,
        "op": "VERIFY_REGION",
        "object_id": object_id,
        "stage": stage,
        "check_name": check_name,
        "bbox_xywh": [round(float(v), 2) for v in bbox_xywh],
        "requires": requires,
    }
