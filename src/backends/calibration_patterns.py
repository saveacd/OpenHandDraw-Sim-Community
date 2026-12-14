"""Standardized Multi-Backend Brush & Pressure Calibration Suite (Spec Section 9.1 & P1).

Generates identical logical Drawing Plan calibration sheets for:
1. Pressure staircase (p = 0.10, 0.25, 0.45, 0.65, 0.85, 1.00)
2. Speed staircase (v = 80, 250, 650, 1400 px/s at constant p = 0.60)
3. Sine curve & tapered S-stroke
4. Orthogonal X-crossing pigment buildup test
5. Polygon fill & Eraser pass test
And measures empirical stroke width (px) and peak ink darkness [0, 1] directly from rendered pixels.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


PRESSURE_LEVELS = [0.12, 0.28, 0.45, 0.62, 0.80, 0.96]
SPEED_LEVELS_PX_S = [80.0, 240.0, 650.0, 1400.0]


def build_calibration_plan(
    brush_ref: str = "pencil_hb_calibrated",
    job_id: str = "job_p1_calibration",
) -> dict[str, Any]:
    cw, ch = 640, 420
    actions: list[dict[str, Any]] = [
        {
            "action_id": "CAL_000",
            "op": "CREATE_CANVAS",
            "width_px": cw,
            "height_px": ch,
            "requires": [],
        },
        {
            "action_id": "CAL_001",
            "op": "CREATE_LAYER",
            "layer": "calib_layer",
            "blend_mode": "multiply",
            "opacity": 1.0,
            "requires": ["CAL_000"],
        },
        {
            "action_id": "CAL_002",
            "op": "SET_COLOR",
            "color_srgb_u8": [28, 26, 26],
            "requires": ["CAL_001"],
        },
    ]

    seq = 3
    # 1. Pressure staircase (rows y = 40 .. 190, x = 40 .. 280)
    for idx, p_val in enumerate(PRESSURE_LEVELS):
        y = 40.0 + idx * 28.0
        pts = []
        for k in range(25):
            u = k / 24.0
            x = 40.0 + u * 240.0
            pts.append({"x": x, "y": y, "pressure": p_val, "t_ms": round(u * 800.0, 2)})
        actions.append(
            {
                "action_id": f"CAL_{seq:03d}",
                "op": "DRAW_STROKE",
                "object_id": f"pressure_step_{idx}",
                "stage": "calibration_pressure",
                "layer": "calib_layer",
                "brush_ref": brush_ref,
                "points": pts,
                "requires": [f"CAL_{seq - 1:03d}"],
            }
        )
        seq += 1

    # 2. Speed staircase (rows y = 230 .. 320, x = 40 .. 280)
    for idx, spd in enumerate(SPEED_LEVELS_PX_S):
        y = 230.0 + idx * 28.0
        dur_ms = (240.0 / spd) * 1000.0
        pts = []
        for k in range(25):
            u = k / 24.0
            x = 40.0 + u * 240.0
            pts.append({"x": x, "y": y, "pressure": 0.60, "t_ms": round(u * dur_ms, 2)})
        actions.append(
            {
                "action_id": f"CAL_{seq:03d}",
                "op": "DRAW_STROKE",
                "object_id": f"speed_step_{idx}",
                "stage": "calibration_speed",
                "layer": "calib_layer",
                "brush_ref": brush_ref,
                "points": pts,
                "requires": [f"CAL_{seq - 1:03d}"],
            }
        )
        seq += 1

    # 3. Tapered S-curve (right top: x = 340 .. 590, y = 75 +/- 28)
    s_pts = []
    for k in range(41):
        u = k / 40.0
        x = 340.0 + u * 250.0
        y = 80.0 + 26.0 * math.sin(2.0 * math.pi * u)
        # Bell-shaped natural taper pressure
        pr = 0.08 + 0.84 * math.sin(math.pi * u) ** 1.2
        s_pts.append({"x": x, "y": y, "pressure": round(pr, 4), "t_ms": round(u * 900.0, 2)})
    actions.append(
        {
            "action_id": f"CAL_{seq:03d}",
            "op": "DRAW_STROKE",
            "object_id": "tapered_s_curve",
            "stage": "calibration_curve",
            "layer": "calib_layer",
            "brush_ref": brush_ref,
            "points": s_pts,
            "requires": [f"CAL_{seq - 1:03d}"],
        }
    )
    seq += 1

    # 4. Orthogonal X-crossing buildup (center (410, 215))
    actions.append(
        {
            "action_id": f"CAL_{seq:03d}",
            "op": "DRAW_STROKE",
            "object_id": "cross_h",
            "stage": "calibration_cross",
            "layer": "calib_layer",
            "brush_ref": brush_ref,
            "points": [
                {"x": 350.0, "y": 215.0, "pressure": 0.55, "t_ms": 0.0},
                {"x": 470.0, "y": 215.0, "pressure": 0.55, "t_ms": 400.0},
            ],
            "requires": [f"CAL_{seq - 1:03d}"],
        }
    )
    seq += 1
    actions.append(
        {
            "action_id": f"CAL_{seq:03d}",
            "op": "DRAW_STROKE",
            "object_id": "cross_v",
            "stage": "calibration_cross",
            "layer": "calib_layer",
            "brush_ref": brush_ref,
            "points": [
                {"x": 410.0, "y": 165.0, "pressure": 0.55, "t_ms": 0.0},
                {"x": 410.0, "y": 265.0, "pressure": 0.55, "t_ms": 400.0},
            ],
            "requires": [f"CAL_{seq - 1:03d}"],
        }
    )
    seq += 1

    # 5. Polygon fill + Eraser cut-through (bottom right)
    actions.append(
        {
            "action_id": f"CAL_{seq:03d}",
            "op": "FILL_REGION",
            "object_id": "fill_patch",
            "stage": "calibration_fill_erase",
            "layer": "calib_layer",
            "polygon_xy": [[500.0, 180.0], [595.0, 180.0], [595.0, 260.0], [500.0, 260.0]],
            "opacity": 0.80,
            "requires": [f"CAL_{seq - 1:03d}"],
        }
    )
    seq += 1
    actions.append(
        {
            "action_id": f"CAL_{seq:03d}",
            "op": "ERASE_STROKE",
            "object_id": "eraser_pass",
            "stage": "calibration_fill_erase",
            "layer": "calib_layer",
            "brush_ref": "kneaded_eraser",
            "points": [
                {"x": 490.0, "y": 220.0, "pressure": 0.85, "t_ms": 0.0},
                {"x": 605.0, "y": 220.0, "pressure": 0.85, "t_ms": 350.0},
            ],
            "requires": [f"CAL_{seq - 1:03d}"],
        }
    )
    seq += 1
    actions.append(
        {
            "action_id": f"CAL_{seq:03d}",
            "op": "CHECKPOINT",
            "stage": "calibration_complete",
            "requires": [f"CAL_{seq - 1:03d}"],
        }
    )

    return {
        "schema_version": "1.0",
        "job_id": job_id,
        "coordinate_space": "canvas_px",
        "seed": 42,
        "canvas": {
            "width_px": cw,
            "height_px": ch,
            "paper_rgb_u8": [248, 245, 238],
        },
        "actions": actions,
    }


def measure_calibration_sheet(rendered_png_path: str) -> dict[str, Any]:
    """Measure empirical stroke width, peak darkness, crossing buildup, and eraser lift from pixels."""
    bgr = cv2.imread(rendered_png_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read calibration image: {rendered_png_path}")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    # Estimate paper luminance from clean top-left border
    paper_lum = float(np.median(gray[5:22, 5:280]))
    darkness = np.clip((paper_lum - gray) / max(0.15, paper_lum), 0.0, 1.0)

    pressure_measurements: list[dict[str, float]] = []
    for idx, p_val in enumerate(PRESSURE_LEVELS):
        yc = int(round(40.0 + idx * 28.0))
        strip = darkness[max(0, yc - 10) : yc + 11, 70:250]
        prof_y = np.mean(strip, axis=1)
        peak_dark = float(np.max(prof_y))
        # Effective FWHM / above-noise stroke width in pixels
        thresh = max(0.03, 0.35 * peak_dark)
        eff_width_px = float(np.sum(prof_y >= thresh))
        pressure_measurements.append(
            {
                "pressure": p_val,
                "measured_peak_darkness": round(peak_dark, 4),
                "measured_width_px": round(eff_width_px, 3),
            }
        )

    speed_measurements: list[dict[str, float]] = []
    for idx, spd in enumerate(SPEED_LEVELS_PX_S):
        yc = int(round(230.0 + idx * 28.0))
        strip = darkness[max(0, yc - 10) : yc + 11, 70:250]
        prof_y = np.mean(strip, axis=1)
        speed_measurements.append(
            {
                "speed_px_s": spd,
                "measured_peak_darkness": round(float(np.max(prof_y)), 4),
            }
        )

    # Check crossing buildup at (410, 215) vs single arm (380, 215)
    single_arm_dark = float(np.max(darkness[209:222, 370:392]))
    crossing_dark = float(np.max(darkness[210:221, 405:416]))

    # Check fill region (545, 195) vs erased band (545, 220)
    fill_dark = float(np.mean(darkness[190:202, 530:565]))
    erased_dark = float(np.mean(darkness[217:224, 530:565]))

    # Fit saturating physical graphite response: darkness(p) = d_ceil * (1 - exp(-k * p^gamma))
    ps = np.array([m["pressure"] for m in pressure_measurements], dtype=np.float64)
    ds = np.clip(np.array([m["measured_peak_darkness"] for m in pressure_measurements], dtype=np.float64), 1e-4, 0.98)
    ws = np.maximum(0.5, np.array([m["measured_width_px"] for m in pressure_measurements], dtype=np.float64))

    d_ceil = max(0.85, float(np.max(ds)) * 1.08)
    y_lin = np.log(np.maximum(1e-5, -np.log(1.0 - ds / d_ceil)))
    gamma_d, log_k = np.polyfit(np.log(ps), y_lin, 1)
    k_d = float(np.exp(log_k))
    pred_d = d_ceil * (1.0 - np.exp(-k_d * (ps ** gamma_d)))
    fit_rmse_d = float(np.sqrt(np.mean((ds - pred_d) ** 2)))

    slope_w, intercept_w = np.polyfit(np.log(ps), np.log(ws), 1)
    pred_w = np.exp(intercept_w) * (ps ** slope_w)
    fit_rmse_w = float(np.sqrt(np.mean((ws - pred_w) ** 2)))

    monotonic_darkness = all(
        ds[i] <= ds[i + 1] + 0.015 for i in range(len(ds) - 1)
    ) and (ds[-1] > ds[0] + 0.08)

    return {
        "paper_luminance": round(paper_lum, 4),
        "pressure_staircase": pressure_measurements,
        "speed_staircase": speed_measurements,
        "crossing_single_arm_darkness": round(single_arm_dark, 4),
        "crossing_center_darkness": round(crossing_dark, 4),
        "crossing_shows_pigment_buildup": bool(crossing_dark > single_arm_dark),
        "fill_patch_darkness": round(fill_dark, 4),
        "eraser_band_darkness": round(erased_dark, 4),
        "eraser_effective": bool(fill_dark - erased_dark > 0.10),
        "monotonic_pressure_response": bool(monotonic_darkness),
        "fitted_response_model": {
            "darkness_ceiling": round(float(d_ceil), 4),
            "darkness_rate_k": round(k_d, 4),
            "darkness_gamma": round(float(gamma_d), 4),
            "darkness_fit_rmse": round(fit_rmse_d, 4),
            "width_scale_px": round(float(np.exp(intercept_w)), 4),
            "width_gamma": round(float(slope_w), 4),
            "width_fit_rmse_px": round(fit_rmse_w, 4),
        },
    }
