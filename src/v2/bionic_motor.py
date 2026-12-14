"""P08, P09 & R2 Sections 23-24: MFE/HTE Five-Operator Bionic Motor Engine, Brush Inverse Calibration & HVM."""
from __future__ import annotations

import copy
import math
from dataclasses import replace
from itertools import accumulate
from typing import Any, Callable

import numpy as np

from src.arch_v2.contracts import StrokePlan
from src.m4_pure_pencil_renderer import PurePencilCanvasEngine


def measured_speed_parameters(
    observation: dict[str, Any], declared_beta: float, target_px_per_source_px: float,
) -> dict[str, float] | None:
    """Map a measured source-pixel velocity law to target pixels per millisecond."""
    fit = observation.get("power_law_fit")
    if (observation.get("velocity_observed") is not True or not isinstance(fit, dict)
            or fit.get("valid") is not True or fit.get("evidence_type") != "measured"):
        return None
    k, eps, beta = (fit.get(key) for key in ("k", "eps", "beta"))
    scale = target_px_per_source_px
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in (k, eps, beta, scale, declared_beta)):
        return None
    if (min(k, eps, scale) <= 0 or not .05 <= beta <= .90
            or not math.isclose(beta, declared_beta, abs_tol=5.01e-5)):
        return None
    # kappa_source = scale * kappa_target. The motor uses the normalized
    # form v0 * (1 + curvature_scale_px * kappa_target) ** -beta.
    v0 = scale * k * eps ** (-beta) / 1000.
    curvature_scale = scale / eps
    if not all(math.isfinite(x) and x > 0 for x in (v0, curvature_scale)):
        return None
    return {"v0_px_per_ms": v0, "curvature_scale_px": curvature_scale, "power_law_beta": beta}


def calibrate_brush_inverse_response(
    brush_ref: str = "pencil_hb_calibrated",
    size_px: float = 2.4,
) -> dict[str, Any]:
    """R2 23.3: Cross-software brush inverse calibration on real PurePencilCanvasEngine (SYNTHETIC_CALIBRATED)."""
    train_pressures = [0.15, 0.30, 0.45, 0.60, 0.75, 0.90]
    val_pressures = [0.22, 0.52, 0.82]

    def _measure(p_val: float) -> dict[str, float]:
        eng = PurePencilCanvasEngine(128, 64, paper_rgb_u8=[248, 245, 238])
        eng.create_layer("cal", blend_mode="multiply", opacity=1.0)
        eng.select_layer("cal")
        eng.set_brush(brush_ref)
        eng.set_size(size_px)
        eng.set_color_srgb(24, 24, 24)
        pts = [{"x": 16.0 + i * 6.0, "y": 32.0, "pressure": p_val, "t_ms": i * 12.0} for i in range(16)]
        eng.draw_stroke(pts)
        rgb = eng.composite_srgb_u8()
        lum = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) / 248.0
        dark = np.clip(1.0 - lum, 0.0, 1.0)
        band = dark[20:44, 26:98]
        peak_d = float(np.percentile(band, 95))
        vis_w = float(np.mean(np.sum(band > 0.08, axis=0)))
        return {"pressure": p_val, "visible_darkness": round(peak_d, 4), "visible_width_px": round(vis_w, 3)}

    train_samples = [_measure(p) for p in train_pressures]
    xs = np.array([s["pressure"] for s in train_samples], dtype=np.float64)
    ys = np.array([s["visible_darkness"] for s in train_samples], dtype=np.float64)
    slope, intercept = np.polyfit(xs, ys, 1)

    val_errors = []
    for vp in val_pressures:
        m = _measure(vp)
        pred_d = float(np.clip(slope * vp + intercept, 0.0, 1.0))
        val_errors.append(abs(pred_d - m["visible_darkness"]))

    return {
        "calibration_status": "SYNTHETIC_CALIBRATED",
        "brush_ref": brush_ref,
        "size_px": size_px,
        "forward_linear_slope": round(float(slope), 5),
        "forward_linear_intercept": round(float(intercept), 5),
        "train_samples": train_samples,
        "val_mean_abs_darkness_err": round(float(np.mean(val_errors)), 5),
        "note": "Calibrated against rendered visible darkness/width; does not claim physical tablet force recovery.",
    }


class FiveOperatorMotorEngine:
    """Implements the 5 R2 bionic operators: MOTOR_BIOMECHANICS, EXPRESSIVE_STROKE, CONTOUR_REFINEMENT, VOLUMETRIC_HATCHING, RHYTHMIC_SEQUENCE."""

    def __init__(self, *, enabled_operators: set[str] | None = None, seed: int = 42) -> None:
        self.all_ops = {
            "MOTOR_BIOMECHANICS",
            "EXPRESSIVE_STROKE",
            "CONTOUR_REFINEMENT",
            "VOLUMETRIC_HATCHING",
            "RHYTHMIC_SEQUENCE",
        }
        self.enabled = set(self.all_ops if enabled_operators is None else enabled_operators)
        self.rng = np.random.default_rng(seed)
        self.operator_telemetry: dict[str, int] = {op: 0 for op in self.all_ops}

    def apply_motor_biomechanics(
        self,
        stroke: StrokePlan,
        *,
        apex_slowdown: float = 1.25,
        corner_split_deg: float = 68.0,
        v0_px_per_ms: float = 0.24,
        confidence: float = 0.88,
        power_law_beta: float = 0.3333,
        curvature_scale_px: float = 25.,
        local_curvature_window_px: float | None = None,
        allow_split: Callable[[float], bool] | None = None,
    ) -> list[StrokePlan]:
        """Op 1: Arc-length velocity law v(s)=v0*f_phase*f_curve*f_skill*f_conf + biomechanical sharp-corner split."""
        if not all(math.isfinite(v) and v > 0 for v in (v0_px_per_ms, curvature_scale_px)):
            raise ValueError("Speed and curvature scale must be finite and positive")
        min_points = 3 if local_curvature_window_px is None else 2
        if "MOTOR_BIOMECHANICS" not in self.enabled or len(stroke.points) < min_points:
            return [stroke]
        self.operator_telemetry["MOTOR_BIOMECHANICS"] += 1
        if local_curvature_window_px is not None:
            return self._time_stroke_by_spatial_curvature(
                stroke, window_px=local_curvature_window_px, allow_split=allow_split, apex_slowdown=apex_slowdown,
                corner_split_deg=corner_split_deg, v0_px_per_ms=v0_px_per_ms,
                confidence=confidence, power_law_beta=power_law_beta, curvature_scale_px=curvature_scale_px,
            )

        pts = stroke.points
        # Detect sharp corners exceeding corner_split_deg
        split_indices = [0]
        for i in range(1, len(pts) - 1):
            v1x, v1y = pts[i]["x"] - pts[i - 1]["x"], pts[i]["y"] - pts[i - 1]["y"]
            v2x, v2y = pts[i + 1]["x"] - pts[i]["x"], pts[i + 1]["y"] - pts[i]["y"]
            n1, n2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
            if n1 < 1.5 or n2 < 1.5:
                continue
            cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
            turn = math.degrees(math.acos(cos_a))
            if turn >= corner_split_deg and (i - split_indices[-1]) >= 3 and (len(pts) - 1 - i) >= 2:
                # Resolve continuity once per stroke, only at a feasible split.
                if len(split_indices) == 1 and allow_split is not None and not allow_split(turn):
                    break
                split_indices.append(i)
        split_indices.append(len(pts) - 1)

        out: list[StrokePlan] = []
        from src.distillation.motion_learning import minimum_jerk_velocity_profile
        for seg_idx in range(len(split_indices) - 1):
            i0, i1 = split_indices[seg_idx], split_indices[seg_idx + 1]
            sp = copy.deepcopy(replace(stroke, points=pts[i0 : i1 + 1]))
            sub_pts = sp.points
            if len(sub_pts) < 2:
                continue
            # Compute arc-length parameter and local discrete curvature |kappa(s)| = dtheta / ds
            arc = [0.0]
            for k in range(1, len(sub_pts)):
                arc.append(arc[-1] + math.hypot(sub_pts[k]["x"] - sub_pts[k - 1]["x"], sub_pts[k]["y"] - sub_pts[k - 1]["y"]))
            n_seg = len(sub_pts)
            total_l = max(1e-6, arc[-1])
            local_kappa = [0.0] * n_seg
            for k in range(1, n_seg - 1):
                v1x, v1y = sub_pts[k]["x"] - sub_pts[k - 1]["x"], sub_pts[k]["y"] - sub_pts[k - 1]["y"]
                v2x, v2y = sub_pts[k + 1]["x"] - sub_pts[k]["x"], sub_pts[k + 1]["y"] - sub_pts[k]["y"]
                n1, n2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
                if n1 > 1e-3 and n2 > 1e-3:
                    cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
                    dtheta = math.acos(cos_a)
                    local_kappa[k] = dtheta / max(1.0, 0.5 * (n1 + n2))

            t_ms = 0.0
            sub_pts[0]["t_ms"] = 0.0
            beta = float(np.clip(power_law_beta, 0.05, 0.90))
            f_conf = max(0.65, min(1.15, 0.7 + 0.4 * confidence))
            n_quad = 8
            for k in range(1, n_seg):
                ds = arc[k] - arc[k - 1]
                if ds <= 1e-9:
                    sub_pts[k]["t_ms"] = round(t_ms, 2)
                    continue
                # Local Curvature-Velocity Power Law: v_curve ~ (1 + |kappa| * curvature_scale_px)^(-beta) / apex_scale
                kap = local_kappa[k]
                corner_w = 0.6 if ((seg_idx > 0 and k == 1) or (seg_idx < len(split_indices) - 2 and k == n_seg - 1)) else 0.0
                slow_w = max(min(1.0, kap * 12.0), corner_w)
                apex_factor = max(0.55, 1.0 + (apex_slowdown - 1.0) * slow_w)
                f_curve = ((1.0 + kap * curvature_scale_px) ** (-beta)) / apex_factor
                # Integrate dt = ds / v(s) over normalized arc length using midpoint quadrature.
                s0 = arc[k - 1] / total_l
                s1 = arc[k] / total_l
                sub_ds = ds / n_quad
                for q in range(n_quad):
                    sq = s0 + (q + 0.5) * (s1 - s0) / n_quad
                    mj_s = 0.35 + 0.65 * (16.0 * (sq * sq) * ((1.0 - sq) * (1.0 - sq)))
                    f_phase = float(np.clip(mj_s, 0.40, 1.35))
                    v_s = max(0.05, min(0.85, v0_px_per_ms * f_phase * f_curve * f_conf))
                    t_ms += sub_ds / v_s
                sub_pts[k]["t_ms"] = round(t_ms, 2)

            sp.stroke_id = f"{stroke.stroke_id}_b{seg_idx}" if len(split_indices) > 2 else stroke.stroke_id
            sp.planned_duration_ms = round(t_ms, 2)
            out.append(sp)
        return out or [stroke]

    @staticmethod
    def _time_stroke_by_spatial_curvature(
        stroke: StrokePlan, *, window_px: float, apex_slowdown: float, corner_split_deg: float,
        v0_px_per_ms: float, confidence: float, power_law_beta: float, curvature_scale_px: float,
        allow_split: Callable[[float], bool] | None = None,
    ) -> list[StrokePlan]:
        """Spread each geometric turn over a fixed arc-length neighborhood."""
        if not math.isfinite(window_px) or window_px < 1.:
            raise ValueError("The local curvature window must be finite and at least one pixel")
        xy = np.array([(point["x"], point["y"]) for point in stroke.points], dtype=np.float64)
        edges = np.diff(xy, axis=0)
        lengths = np.linalg.norm(edges, axis=1)
        arc = np.concatenate(([0.], np.cumsum(lengths)))
        nonzero = np.flatnonzero(lengths > 1e-9)
        if not nonzero.size:
            stationary = copy.deepcopy(stroke)
            for point in stationary.points:
                point["t_ms"] = 0.
            stationary.planned_duration_ms = 0.
            return [stationary]

        edge_units = edges[nonzero] / lengths[nonzero, None]
        incoming, outgoing = edge_units[:-1], edge_units[1:]
        cross = incoming[:, 0] * outgoing[:, 1] - incoming[:, 1] * outgoing[:, 0]
        dots = np.sum(incoming * outgoing, axis=1)
        turns = np.abs(np.arctan2(cross, dots))
        corners = nonzero[1:]
        bends = [(int(index), float(angle)) for index, angle in zip(corners, turns) if angle > 1e-9]
        split = [0]
        for index, turn in bends:
            if (math.degrees(turn) >= corner_split_deg and arc[index] - arc[split[-1]] >= window_px
                    and arc[-1] - arc[index] >= window_px):
                # Resolve continuity once per stroke, only at a feasible split.
                if len(split) == 1 and allow_split is not None and not allow_split(math.degrees(turn)):
                    break
                split.append(index)
        split.append(len(stroke.points) - 1)

        beta = float(np.clip(power_law_beta, .05, .90))
        f_conf = float(np.clip(.7 + .4 * confidence, .65, 1.15))
        timed: list[StrokePlan] = []
        bend_idx = 0
        for lo, hi in zip(split, split[1:]):
            origin = arc[lo]
            length = arc[hi] - origin
            grid = np.linspace(0., length, max(1, math.ceil(round(float(length), 9) / .5)) + 1)
            centers = (grid[1:] + grid[:-1]) / 2.
            curvature = np.zeros_like(centers)
            # Both lists follow path order. Consume each interior turn once.
            while bend_idx < len(bends) and bends[bend_idx][0] < hi:
                index, turn = bends[bend_idx]
                bend_idx += 1
                if lo < index:
                    center = arc[index] - origin
                    a, b = np.searchsorted(centers, [center - window_px, center + window_px])
                    curvature[a:b] += turn * np.maximum(0., 1. - np.abs(centers[a:b] - center) / window_px) / window_px
            slow = np.minimum(1., curvature * 12.)
            if lo > 0:
                slow = np.maximum(slow, .6 * np.maximum(0., 1. - centers / window_px))
            if hi < split[-1]:
                slow = np.maximum(slow, .6 * np.maximum(0., 1. - (length - centers) / window_px))
            phase = centers / length
            taper = np.clip(.35 + .65 * 16. * phase**2 * (1. - phase)**2, .40, 1.35)
            apex = np.maximum(.55, 1. + (apex_slowdown - 1.) * slow)
            speed = np.clip(v0_px_per_ms * taper * (1. + curvature_scale_px * curvature)**(-beta) * f_conf / apex, .05, .85)
            times = np.concatenate(([0.], np.cumsum(np.diff(grid) / speed)))
            positions = arc[lo:hi + 1] - origin
            piece = copy.deepcopy(replace(stroke, points=stroke.points[lo:hi + 1]))
            if len(split) > 2:
                piece.stroke_id = f"{stroke.stroke_id}_b{len(timed)}"
            for point, t_ms in zip(piece.points, np.interp(positions, grid, times)):
                point["t_ms"] = round(float(t_ms), 2)
            piece.planned_duration_ms = piece.points[-1]["t_ms"]
            if piece.planned_duration_ms > 0.:
                piece.provenance_params["native_timing_mode"] = "stroke_deadlines"
            timed.append(piece)
        return timed

    def apply_expressive_stroke(
        self,
        stroke: StrokePlan,
        *,
        entry_taper: float = 0.14,
        exit_taper: float = 0.26,
        focal_weight: float = 1.0,
        taper_by_arclength: bool = False,
    ) -> StrokePlan:
        """Op 2: Entry/exit taper & focal-weight pressure modulation (preserving solid contour integrity)."""
        if "EXPRESSIVE_STROKE" not in self.enabled or len(stroke.points) < 2:
            return stroke
        self.operator_telemetry["EXPRESSIVE_STROKE"] += 1
        sp = copy.deepcopy(stroke)
        n = len(sp.points)
        segment_lengths = [
            math.hypot(sp.points[k]["x"] - sp.points[k - 1]["x"], sp.points[k]["y"] - sp.points[k - 1]["y"])
            for k in range(1, n)
        ]
        arc_len = sum(segment_lengths)
        arc_positions = list(accumulate(segment_lengths, initial=0.0)) if taper_by_arclength and arc_len > 0 else None
        short_scale = min(1.0, max(0.25, arc_len / 14.0))
        eff_entry = entry_taper * short_scale
        eff_exit = exit_taper * short_scale
        w_mult = max(0.88 if sp.stage == "lineart" else 0.75, min(1.18, 0.85 + 0.25 * focal_weight))
        for i, pt in enumerate(sp.points):
            u = arc_positions[i] / arc_len if arc_positions is not None else i / float(n - 1)
            taper = 1.0
            local_attenuation = 0.0
            if u < 0.18 and eff_entry > 0:
                local_attenuation = eff_entry * (1.0 - u / 0.18)
                taper = max(0.35, 1.0 - local_attenuation)
            if u > 0.78 and eff_exit > 0:
                local_attenuation = eff_exit * ((u - 0.78) / 0.22)
                taper = max(0.30, 1.0 - local_attenuation)
            base_pr = float(pt.get("pressure", 0.55))
            # Relax the strong-contour floor continuously, only at the
            # attenuated end. A sharp exit must not weaken the entry.
            min_pr = 0.12
            if sp.stage == "lineart" and base_pr >= 0.38:
                relaxation = min(1., max(0., (local_attenuation - .55) / .45))
                min_pr = .34 - (.34 - .12) * relaxation
            pt["pressure"] = round(max(min_pr, min(0.98, base_pr * taper * w_mult)), 4)
        return sp

    def apply_contour_refinement(
        self,
        strokes: list[StrokePlan],
        *,
        focal_weight: float = 1.0,
        region_darkness: float = 0.55,
        accent_passes: int = 1,
        min_darkness_gate: float = 0.42,
    ) -> list[StrokePlan]:
        """Op 3: Gated focal contour refinement emphasizing curvature-turn / high-pressure focal segments with tapered ends."""
        if "CONTOUR_REFINEMENT" not in self.enabled or accent_passes <= 0 or focal_weight < 0.75 or region_darkness < min_darkness_gate:
            return strokes

        def _curvature_score(sp: StrokePlan) -> float:
            pts = sp.points
            if len(pts) < 6:
                return 0.0
            turn_sum = 0.0
            for i in range(1, len(pts) - 1):
                v1x, v1y = pts[i]["x"] - pts[i - 1]["x"], pts[i]["y"] - pts[i - 1]["y"]
                v2x, v2y = pts[i + 1]["x"] - pts[i]["x"], pts[i + 1]["y"] - pts[i]["y"]
                n1, n2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
                if n1 < 1.0 or n2 < 1.0:
                    continue
                cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
                turn_sum += math.degrees(math.acos(cos_a))
            mean_pr = sum(float(p.get("pressure", 0.5)) for p in pts) / len(pts)
            return turn_sum * (0.5 + mean_pr)

        cands = [s for s in strokes if len(s.points) >= 6]
        if not cands:
            return strokes
        # One requested accent selects one distinct supported focal band.
        # Do not duplicate the same line when too few candidates survive.
        out = list(strokes)
        used_ids = {s.stroke_id for s in strokes}
        used_bands = set()
        used_paths = set()
        for candidate in sorted(cands, key=_curvature_score, reverse=True):
            n = len(candidate.points)
            i0 = int(n * .15)
            i1 = min(n, max(i0 + 3, int(n * .85)))
            band = candidate.points[i0:i1]
            coords = tuple((p["x"], p["y"]) for p in band)
            key = min(coords, coords[::-1])
            path = tuple((p["x"], p["y"]) for p in candidate.points)
            path_key = min(path, path[::-1])
            aid = f"{candidate.stroke_id}_accent"
            if aid in used_ids or key in used_bands or path_key in used_paths or len(set(coords)) < 2:
                continue
            top = copy.deepcopy(candidate)
            top.stroke_id = aid
            top.points = top.points[i0:i1]
            start = top.points[0].get("t_ms", 0.)
            for k, pt in enumerate(top.points):
                env = math.sin(math.pi * k / (len(band) - 1))
                pt["pressure"] = round(min(.75, float(pt.get("pressure", .55)) * (.32 + .25 * env)), 4)
                if "t_ms" in pt:
                    pt["t_ms"] -= start
            if "t_ms" in top.points[-1]:
                top.planned_duration_ms = top.points[-1]["t_ms"]
            top.opacity = round(min(.55, float(top.opacity) * .65), 4)
            top.brush_ref = "pencil_4b_dark"
            top.provenance_params.update(contour_refinement_mode="focal_curvature_accent",
                                         accent_parent_id=candidate.stroke_id, accent_rank=len(used_bands) + 1)
            used_ids.add(aid)
            used_bands.add(key)
            used_paths.add(path_key)
            out.append(top)
            if len(used_bands) >= min(3, accent_passes):
                break
        if used_bands:
            self.operator_telemetry["CONTOUR_REFINEMENT"] += 1
        return out

    def synthesize_volumetric_hatching(
        self,
        bbox_xywh: list[float],
        *,
        task_id: str,
        region_id: str,
        angle_deg: float = 135.0,
        burst_size: int = 4,
        spacing_px: float = 5.5,
        mean_darkness: float = 0.45,
        highlight_mask: np.ndarray | None = None,
        shadow_mask: np.ndarray | None = None,
        structure_revision: int = 1,
    ) -> list[StrokePlan]:
        """Op 4: Grouped curved volumetric hatching bursts strictly gated by shadow_mask and highlight_mask."""
        if "VOLUMETRIC_HATCHING" not in self.enabled:
            return []
        bx, by, bw, bh = bbox_xywh
        cx, cy = bx + 0.5 * bw, by + 0.5 * bh
        rad = math.radians(angle_deg)
        dx, dy = math.cos(rad), math.sin(rad)
        nx, ny = -dy, dx
        span = max(10.0, min(bw, bh) * 0.44)
        n_lines = max(2, min(12, int(burst_size) * 2))
        n_samples = max(7, min(25, int(round(span / 3.0)) + 1))
        out: list[StrokePlan] = []
        for k in range(n_lines):
            b_idx = k // max(1, burst_size)
            off = (k - 0.5 * (n_lines - 1)) * spacing_px + b_idx * 2.5
            segments: list[list[dict[str, float]]] = []
            cur_pts: list[dict[str, float]] = []
            t_acc = 0.0
            for j in range(n_samples):
                u = j / float(max(1, n_samples - 1))
                # Gentle natural wrist arc curvature
                arc_bulge = 1.6 * math.sin(math.pi * u)
                px = cx + (off + arc_bulge) * nx + (u - 0.5) * span * dx
                py = cy + (off + arc_bulge) * ny + (u - 0.5) * span * dy
                ix, iy = int(round(px)), int(round(py))
                blocked = False
                if highlight_mask is not None:
                    if not (0 <= iy < highlight_mask.shape[0] and 0 <= ix < highlight_mask.shape[1]) or bool(highlight_mask[iy, ix]):
                        blocked = True
                if not blocked and shadow_mask is not None:
                    if not (0 <= iy < shadow_mask.shape[0] and 0 <= ix < shadow_mask.shape[1]) or not bool(shadow_mask[iy, ix]):
                        blocked = True
                if blocked:
                    if len(cur_pts) >= 2:
                        segments.append(cur_pts)
                    cur_pts = []
                    t_acc = 0.0
                    continue
                if cur_pts:
                    t_acc += math.hypot(px - cur_pts[-1]["x"], py - cur_pts[-1]["y"]) / 0.30
                pr = max(0.14, min(0.85, mean_darkness * (0.45 + 0.55 * math.sin(math.pi * u))))
                cur_pts.append({"x": round(px, 2), "y": round(py, 2), "pressure": round(pr, 4), "t_ms": round(t_acc, 2)})
            if len(cur_pts) >= 2:
                segments.append(cur_pts)
            for s_idx, pts in enumerate(segments):
                out.append(StrokePlan(
                    stroke_id=f"{task_id}_vhatch_b{b_idx}_{k}_{s_idx}" if len(segments) > 1 else f"{task_id}_vhatch_b{b_idx}_{k}",
                    task_id=task_id,
                    object_id=region_id,
                    stage="shading_wash",
                    layer="shading_wash",
                    geometry_source="shadow_mask_hatching",
                    structure_revision=structure_revision,
                    points=pts,
                    brush_ref="pencil_hatch_fine",
                    size_px=1.6,
                    color_srgb_u8=[36, 36, 36],
                    planned_duration_ms=round(pts[-1]["t_ms"], 2),
                    knowledge_refs=["VOLUMETRIC_HATCHING"],
                ))
        if out:
            self.operator_telemetry["VOLUMETRIC_HATCHING"] += 1
        return out

    def modulate_volumetric_wash(
        self,
        strokes: list[StrokePlan],
        *,
        dominant_angle_deg: float = 135.0,
        median_darkness: float | None = None,
        burst_size: int = 4,
    ) -> list[StrokePlan]:
        """Op 4 (reference-safe): Order shading/wash strokes along K-E dominant angle & gently modulate pressure without inventing fake hatch lines."""
        if "VOLUMETRIC_HATCHING" not in self.enabled or not strokes:
            return strokes
        self.operator_telemetry["VOLUMETRIC_HATCHING"] += 1
        rad = math.radians(dominant_angle_deg)
        nx, ny = -math.sin(rad), math.cos(rad)

        def _proj_key(sp: StrokePlan) -> float:
            if not sp.points:
                return 0.0
            cx = sum(float(p["x"]) for p in sp.points) / len(sp.points)
            cy = sum(float(p["y"]) for p in sp.points) / len(sp.points)
            return cx * nx + cy * ny

        # Bounded darkness scale [0.94, 1.06] so reference optical balance is preserved
        d_scale = 1.0
        if median_darkness is not None:
            d_scale = float(np.clip(0.94 + 0.12 * float(median_darkness), 0.94, 1.06))

        ordered = sorted(strokes, key=_proj_key)
        out: list[StrokePlan] = []
        for idx, s in enumerate(ordered):
            sp = copy.deepcopy(s)
            for p in sp.points:
                p["pressure"] = round(float(np.clip(float(p.get("pressure", 0.5)) * d_scale, 0.08, 1.0)), 4)
            sp.provenance_params["volumetric_angle_deg"] = round(float(dominant_angle_deg), 2)
            sp.provenance_params["volumetric_burst_idx"] = idx // max(1, burst_size)
            out.append(sp)
        return out

    def apply_rhythmic_sequence(
        self,
        strokes: list[StrokePlan],
        *,
        burst_size: int = 4,
        intra_burst_gap_ms: float = 28.0,
        inter_burst_gap_ms: float = 110.0,
    ) -> list[StrokePlan]:
        """Op 5: Conditional burst cadence metadata (no decorative WAIT ops; pure inter-stroke timing)."""
        if "RHYTHMIC_SEQUENCE" not in self.enabled or not strokes:
            return strokes
        self.operator_telemetry["RHYTHMIC_SEQUENCE"] += 1
        out = []
        for idx, s in enumerate(strokes):
            sp = copy.deepcopy(s)
            is_burst_end = ((idx + 1) % max(1, burst_size) == 0)
            sp.provenance_params["cadence_gap_ms"] = inter_burst_gap_ms if is_burst_end else intra_burst_gap_ms
            sp.provenance_params["burst_group"] = idx // max(1, burst_size)
            out.append(sp)
        return out


def probe_real_stylus_pressure_status() -> dict[str, Any]:
    """S06b.3: Explicitly probe Linux /dev/uinput kernel stylus pressure capability (never fake PASS)."""
    import os
    dev = "/dev/uinput"
    exists = os.path.exists(dev)
    writable = os.access(dev, os.W_OK) if exists else False
    if exists and writable:
        return {"status": "SUPPORTED", "device": dev, "real_kernel_stylus_pressure_available": True}
    reason = "UINPUT_DEVICE_MISSING" if not exists else "UINPUT_PERMISSION_DENIED"
    return {
        "status": "BLOCKED",
        "device": dev,
        "real_kernel_stylus_pressure_available": False,
        "reason": reason,
        "fallback_mode": "DEGRADED_DYNAMIC_SIZE_OPACITY_NO_UINPUT",
    }


def calibrate_motor_kinematics(strokes: list[dict[str, Any]]) -> dict[str, Any]:
    """S06b.1: Compute speed distribution and arc-length timing calibration stats across strokes."""
    speeds: list[float] = []
    durations: list[float] = []
    for st in strokes:
        pts = st.get("points") or []
        if len(pts) < 2:
            continue
        arc = 0.0
        for k in range(1, len(pts)):
            arc += math.hypot(float(pts[k]["x"]) - float(pts[k - 1]["x"]), float(pts[k]["y"]) - float(pts[k - 1]["y"]))
        dt_ms = max(0.0, float(pts[-1].get("t_ms", 0.0)) - float(pts[0].get("t_ms", 0.0)))
        if dt_ms > 0.0 and arc > 0.0:
            speeds.append(arc / (dt_ms / 1000.0))
            durations.append(dt_ms)
    if not speeds:
        return {"n_strokes": 0, "status": "EMPTY"}
    arr_s = np.array(speeds, dtype=np.float64)
    arr_d = np.array(durations, dtype=np.float64)
    return {
        "n_strokes": len(speeds),
        "speed_px_s_p50": round(float(np.percentile(arr_s, 50)), 2),
        "speed_px_s_p90": round(float(np.percentile(arr_s, 90)), 2),
        "duration_ms_p50": round(float(np.percentile(arr_d, 50)), 2),
        "duration_ms_total_s": round(float(np.sum(arr_d) / 1000.0), 2),
        "status": "CALIBRATED",
    }
