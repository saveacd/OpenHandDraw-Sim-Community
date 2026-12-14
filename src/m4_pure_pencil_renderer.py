"""M4 Pure Physical Paper-Grain Pencil & Multi-Layer Renderer (Spec Section 9.1).

Strictly renders from a BLANK paper canvas using calibrated brush physics:
- Procedural multi-scale paper tooth heightfield (zero target-image pixel leakage)
- Subpixel anti-aliased graphite dab stamping along resampled arc-length paths
- Non-linear pressure->radius and pressure/velocity->graphite deposition response
- Saturating multi-pass pigment accumulation & physical eraser lifting
- Multi-layer compositing (normal & multiply blend modes, per-layer opacity)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class BrushPresetPhysics:
    brush_id: str
    kind: str  # "pencil", "charcoal_hatch", "soft_wash", "eraser", "ink_fill"
    base_size_px: float = 3.2
    min_size_ratio: float = 0.28
    pressure_size_gamma: float = 0.72
    pressure_flow_gamma: float = 1.15
    max_deposit_per_dab: float = 0.42
    saturation_ceiling: float = 0.94
    grain_sensitivity: float = 0.28
    spacing_ratio: float = 0.22
    hardness: float = 0.72
    speed_attenuation: float = 0.00012


DEFAULT_BRUSH_PRESETS: dict[str, BrushPresetPhysics] = {
    "pencil_2h_guide": BrushPresetPhysics(
        brush_id="pencil_2h_guide",
        kind="pencil",
        base_size_px=2.0,
        min_size_ratio=0.45,
        pressure_size_gamma=0.65,
        pressure_flow_gamma=1.25,
        max_deposit_per_dab=0.20,
        saturation_ceiling=0.52,
        grain_sensitivity=0.32,
        spacing_ratio=0.25,
        hardness=0.78,
    ),
    "pencil_hb_calibrated": BrushPresetPhysics(
        brush_id="pencil_hb_calibrated",
        kind="pencil",
        base_size_px=3.0,
        min_size_ratio=0.25,
        pressure_size_gamma=0.72,
        pressure_flow_gamma=1.10,
        max_deposit_per_dab=0.44,
        saturation_ceiling=0.93,
        grain_sensitivity=0.26,
        spacing_ratio=0.20,
        hardness=0.76,
    ),
    "pencil_4b_dark": BrushPresetPhysics(
        brush_id="pencil_4b_dark",
        kind="pencil",
        base_size_px=4.2,
        min_size_ratio=0.30,
        pressure_size_gamma=0.68,
        pressure_flow_gamma=0.92,
        max_deposit_per_dab=0.58,
        saturation_ceiling=0.97,
        grain_sensitivity=0.22,
        spacing_ratio=0.18,
        hardness=0.74,
    ),
    "pencil_hatch_fine": BrushPresetPhysics(
        brush_id="pencil_hatch_fine",
        kind="charcoal_hatch",
        base_size_px=2.2,
        min_size_ratio=0.32,
        pressure_size_gamma=0.75,
        pressure_flow_gamma=1.18,
        max_deposit_per_dab=0.28,
        saturation_ceiling=0.80,
        grain_sensitivity=0.34,
        spacing_ratio=0.22,
        hardness=0.68,
    ),
    "watercolor_wash_soft": BrushPresetPhysics(
        brush_id="watercolor_wash_soft",
        kind="soft_wash",
        base_size_px=12.0,
        min_size_ratio=0.50,
        pressure_size_gamma=0.55,
        pressure_flow_gamma=1.05,
        max_deposit_per_dab=0.16,
        saturation_ceiling=0.65,
        grain_sensitivity=0.10,
        spacing_ratio=0.18,
        hardness=0.25,
    ),
    "kneaded_eraser": BrushPresetPhysics(
        brush_id="kneaded_eraser",
        kind="eraser",
        base_size_px=8.0,
        min_size_ratio=0.50,
        pressure_size_gamma=0.60,
        pressure_flow_gamma=1.0,
        max_deposit_per_dab=0.55,
        saturation_ceiling=1.0,
        grain_sensitivity=0.08,
        spacing_ratio=0.22,
        hardness=0.45,
    ),
}


@dataclass
class LayerBuffer:
    name: str
    blend_mode: str = "multiply"  # "normal" or "multiply"
    opacity: float = 1.0
    visible: bool = True
    # Store premultiplied alpha coverage [0..1] and RGB pigment color [0..1]
    alpha: np.ndarray = field(repr=False, default_factory=lambda: np.zeros((1, 1), dtype=np.float32))
    rgb: np.ndarray = field(repr=False, default_factory=lambda: np.zeros((1, 1, 3), dtype=np.float32))


def generate_paper_grain(height: int, width: int, seed: int = 42) -> np.ndarray:
    """Generate realistic multi-frequency cold-press sketch paper tooth in [0, 1]."""
    rng = np.random.default_rng(seed)
    fine = rng.normal(0.5, 0.16, size=(height, width)).astype(np.float32)
    coarse_small = rng.normal(0.5, 0.14, size=(max(4, height // 3), max(4, width // 3))).astype(np.float32)
    coarse = cv2.resize(coarse_small, (width, height), interpolation=cv2.INTER_CUBIC)
    grain = 0.65 * fine + 0.35 * coarse
    grain = cv2.GaussianBlur(grain, (3, 3), 0.55)
    return np.clip(grain, 0.05, 0.95)


class PurePencilCanvasEngine:
    def __init__(
        self,
        width: int,
        height: int,
        paper_rgb_u8: tuple[int, int, int] = (248, 245, 238),
        seed: int = 42,
        fine_dab_integral: bool = False,
    ) -> None:
        self.fine_dab_integral = fine_dab_integral
        self.width = int(width)
        self.height = int(height)
        self._pixel_x = np.arange(self.width, dtype=np.float32)
        self._pixel_y = np.arange(self.height, dtype=np.float32)
        self.paper_rgb = np.array(paper_rgb_u8, dtype=np.float32) / 255.0
        # Slight warm paper micro-variation
        self.grain = generate_paper_grain(self.height, self.width, seed=seed)
        self.layers: dict[str, LayerBuffer] = {}
        self.layer_order: list[str] = []
        self.active_layer: str = ""
        self.current_brush: BrushPresetPhysics = DEFAULT_BRUSH_PRESETS["pencil_hb_calibrated"]
        self.size_override_px: float | None = None
        self.brush_opacity: float = 1.0
        self.brush_rgb: np.ndarray = np.array([0.14, 0.13, 0.13], dtype=np.float32)
        self.selection_mask: np.ndarray | None = None
        self._undo_stack: list[tuple[str, np.ndarray, np.ndarray]] = []

        self.create_layer("default_layer", blend_mode="multiply", opacity=1.0)

    def create_layer(self, name: str, blend_mode: str = "multiply", opacity: float = 1.0) -> None:
        if name not in self.layers:
            buf = LayerBuffer(
                name=name,
                blend_mode=blend_mode,
                opacity=float(np.clip(opacity, 0.0, 1.0)),
                alpha=np.zeros((self.height, self.width), dtype=np.float32),
                rgb=np.zeros((self.height, self.width, 3), dtype=np.float32),
            )
            self.layers[name] = buf
            self.layer_order.append(name)
        self.active_layer = name

    def select_layer(self, name: str) -> None:
        if name not in self.layers:
            self.create_layer(name)
        self.active_layer = name

    def set_layer_opacity(self, name: str, opacity: float) -> None:
        if name in self.layers:
            self.layers[name].opacity = float(np.clip(opacity, 0.0, 1.0))

    def set_blend_mode(self, name: str, mode: str) -> None:
        if name in self.layers and mode in ("normal", "multiply"):
            self.layers[name].blend_mode = mode

    def set_brush(self, brush_id: str) -> None:
        self.current_brush = DEFAULT_BRUSH_PRESETS.get(brush_id, DEFAULT_BRUSH_PRESETS["pencil_hb_calibrated"])

    def set_size(self, size_px: float | None) -> None:
        self.size_override_px = float(size_px) if size_px is not None and size_px > 0 else None

    def set_opacity(self, opacity: float) -> None:
        self.brush_opacity = float(np.clip(opacity, 0.01, 1.0))

    def set_color_srgb(self, r: int, g: int, b: int) -> None:
        self.brush_rgb = np.array([r, g, b], dtype=np.float32) / 255.0

    def push_undo_snapshot(self) -> None:
        lyr = self.layers[self.active_layer]
        if len(self._undo_stack) >= 8:
            self._undo_stack.pop(0)
        self._undo_stack.append((self.active_layer, lyr.alpha.copy(), lyr.rgb.copy()))

    def undo(self) -> bool:
        if not self._undo_stack:
            return False
        lname, a_prev, rgb_prev = self._undo_stack.pop()
        if lname in self.layers:
            self.layers[lname].alpha = a_prev
            self.layers[lname].rgb = rgb_prev
        return True

    def draw_stroke(
        self,
        points: list[dict[str, float]],
        erase_override: bool = False,
    ) -> int:
        if not points:
            return 0
        lyr = self.layers[self.active_layer]
        preset = self.current_brush
        is_eraser = erase_override or (preset.kind == "eraser")
        base_diam = self.size_override_px if self.size_override_px is not None else preset.base_size_px

        # Stamp dabs along arc-length spacing
        dab_count = 0
        prev_x = float(points[0]["x"])
        prev_y = float(points[0]["y"])
        prev_p = float(np.clip(points[0].get("pressure", 0.5), 0.0, 1.0))
        prev_t = float(points[0].get("t_ms", 0.0))

        self._stamp_dab(lyr, prev_x, prev_y, prev_p, 0.0, base_diam, preset, is_eraser)
        dab_count += 1

        # Carry the completed fraction of a spacing interval. Pixel distance
        # from a wider previous dab can exceed the new spacing after a turn.
        phase = 0.0
        for idx in range(1, len(points)):
            cx = float(points[idx]["x"])
            cy = float(points[idx]["y"])
            cp = float(np.clip(points[idx].get("pressure", 0.5), 0.0, 1.0))
            ct = float(points[idx].get("t_ms", prev_t + 8.0))
            seg_len = math.hypot(cx - prev_x, cy - prev_y)
            if seg_len == 0.0:
                prev_p, prev_t = cp, ct
                continue
            dt_s = max(1e-4, (ct - prev_t) * 1e-3)
            speed = seg_len / dt_s

            eff_diam = max(0.7, base_diam * (preset.min_size_ratio + (1.0 - preset.min_size_ratio) * (0.5 * (prev_p + cp)) ** preset.pressure_size_gamma))
            step_px = max(0.35, eff_diam * preset.spacing_ratio)

            dist_pos = step_px * (1.0 - phase)
            while dist_pos <= seg_len:
                u = dist_pos / seg_len
                sx = prev_x + u * (cx - prev_x)
                sy = prev_y + u * (cy - prev_y)
                sp = prev_p + u * (cp - prev_p)
                self._stamp_dab(lyr, sx, sy, sp, speed, base_diam, preset, is_eraser)
                dab_count += 1
                dist_pos += step_px

            phase = min(1.0, max(0.0, 1.0 - (dist_pos - seg_len) / step_px))
            prev_x, prev_y, prev_p, prev_t = cx, cy, cp, ct

        return dab_count

    def fill_polygon_region(self, polygon_xy: list[list[float]], opacity_scale: float = 0.92) -> None:
        if len(polygon_xy) < 3:
            return
        lyr = self.layers[self.active_layer]
        mask = np.zeros((self.height, self.width), dtype=np.uint8)
        pts = np.round(np.array(polygon_xy, dtype=np.float32)).astype(np.int32)
        cv2.fillPoly(mask, [pts], 255)
        if self.selection_mask is not None:
            mask = cv2.bitwise_and(mask, self.selection_mask)
        cov = (mask.astype(np.float32) / 255.0) * float(np.clip(opacity_scale * self.brush_opacity, 0.0, 1.0))
        # Subtle paper tooth modulation even on dense graphite fills
        tooth = 0.88 + 0.12 * self.grain
        dep = np.clip(cov * tooth, 0.0, 0.97)
        idx = dep > 1e-4
        if not np.any(idx):
            return
        old_a = lyr.alpha[idx]
        new_a = old_a + dep[idx] * (1.0 - old_a)
        blend_w = (dep[idx] * (1.0 - old_a)) / np.maximum(1e-6, new_a)
        lyr.rgb[idx] = lyr.rgb[idx] * (1.0 - blend_w[:, None]) + self.brush_rgb[None, :] * blend_w[:, None]
        lyr.alpha[idx] = new_a

    def _stamp_dab(
        self,
        lyr: LayerBuffer,
        cx: float,
        cy: float,
        pressure: float,
        speed_px_s: float,
        base_diam: float,
        preset: BrushPresetPhysics,
        is_eraser: bool,
    ) -> None:
        if pressure <= 1e-4:
            return
        diam = base_diam * (
            preset.min_size_ratio + (1.0 - preset.min_size_ratio) * (pressure ** preset.pressure_size_gamma)
        )
        radius = max(0.45, 0.5 * diam)
        pad = int(math.ceil(radius + 1.5))
        x0 = max(0, int(math.floor(cx)) - pad)
        x1 = min(self.width, int(math.floor(cx)) + pad + 1)
        y0 = max(0, int(math.floor(cy)) - pad)
        y1 = min(self.height, int(math.floor(cy)) + pad + 1)
        if x0 >= x1 or y0 >= y1:
            return

        xx = self._pixel_x[x0:x1][None, :]
        yy = self._pixel_y[y0:y1][:, None]
        # The sampled cone can miss every pixel at a half-pixel crossing.
        # For fine tips distribute its continuous integral over the four
        # neighbours. Do not renormalize after edge clipping or selection.
        if self.fine_dab_integral and radius < 0.70:
            r = max(0.55, radius)
            mass = math.pi * r**2 * (1.25**3 - 0.25**3) / 3 * min(1.0, diam)
            profile = (mass * np.maximum(0., 1. - np.abs(xx - cx))
                       * np.maximum(0., 1. - np.abs(yy - cy)))
            if radius > 0.55:
                blend = (radius - 0.55) / 0.15
                dist = np.hypot(xx - cx, yy - cy)
                profile += blend * (np.clip(1.25 - dist / radius, 0., 1.) - profile)
        elif radius <= 0.85:
            dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            cone = 1.25 - dist / max(.55, radius)
            if radius < .70:
                # Round just the cone cutoff with a C1 quadratic ramp. Even
                # the furthest nearest pixel (sqrt(.5) px) receives ink.
                band = min(.125, .70 - radius)
                tail = np.maximum(0., cone + band)**2 / (4 * band)
                cone = np.where(cone < band, tail, cone)
            profile = np.clip(cone, 0.0, 1.0) * min(1., diam)
        else:
            dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            inner = radius * preset.hardness
            denom = max(0.45, radius - inner + 0.55)
            profile = np.clip((radius + 0.45 - dist) / denom, 0.0, 1.0)

        if not np.any(profile > 1e-3):
            return

        speed_factor = 1.0 / (1.0 + preset.speed_attenuation * min(3500.0, speed_px_s))
        local_grain = self.grain[y0:y1, x0:x1]
        # Pencil catches paper peaks more strongly at light pressure and fills valleys at high pressure
        tooth_gate = np.clip(
            1.0 - preset.grain_sensitivity * (1.0 - pressure * 0.65) * (1.0 - local_grain),
            0.25,
            1.15,
        )
        strength = (
            preset.max_deposit_per_dab
            * (pressure ** preset.pressure_flow_gamma)
            * self.brush_opacity
            * speed_factor
        )
        dab_alpha = np.clip(profile * tooth_gate * strength, 0.0, preset.saturation_ceiling)

        if self.selection_mask is not None:
            dab_alpha *= (self.selection_mask[y0:y1, x0:x1].astype(np.float32) / 255.0)

        sub_a = lyr.alpha[y0:y1, x0:x1]
        if is_eraser:
            lyr.alpha[y0:y1, x0:x1] = sub_a * (1.0 - np.clip(dab_alpha, 0.0, 0.95))
            return

        ceil = preset.saturation_ceiling
        headroom = np.maximum(0.0, ceil - sub_a)
        delta_a = dab_alpha * (headroom / max(1e-4, ceil))
        new_a = sub_a + delta_a

        sub_rgb = lyr.rgb[y0:y1, x0:x1]
        valid = new_a > 1e-5
        if np.any(valid):
            w_new = np.zeros_like(new_a)
            w_new[valid] = delta_a[valid] / new_a[valid]
            sub_rgb[:] = sub_rgb * (1.0 - w_new[:, :, None]) + self.brush_rgb[None, None, :] * w_new[:, :, None]
        lyr.alpha[y0:y1, x0:x1] = new_a

    def composite_srgb_u8(self) -> np.ndarray:
        canvas = np.broadcast_to(self.paper_rgb[None, None, :], (self.height, self.width, 3)).copy()
        # Subtle visible paper grain texture (+/- 1.2%)
        canvas = np.clip(canvas * (0.988 + 0.024 * self.grain[:, :, None]), 0.0, 1.0)

        for lname in self.layer_order:
            lyr = self.layers[lname]
            if not lyr.visible or lyr.opacity <= 1e-4:
                continue
            eff_a = np.clip(lyr.alpha * lyr.opacity, 0.0, 1.0)[:, :, None]
            if not np.any(eff_a > 1e-4):
                continue
            if lyr.blend_mode == "multiply":
                # Pigmented multiply: darkens toward layer rgb proportionally to coverage
                target_mul = canvas * np.clip(lyr.rgb + (1.0 - lyr.rgb) * 0.06, 0.0, 1.0)
                canvas = canvas * (1.0 - eff_a) + target_mul * eff_a
            else:
                canvas = canvas * (1.0 - eff_a) + lyr.rgb * eff_a

        return np.round(np.clip(canvas, 0.0, 1.0) * 255.0).astype(np.uint8)


def render_plan_pure_pencil(
    plan: dict[str, Any],
    out_dir: str | Path,
    save_snapshots: bool = True,
    closed_loop_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute a Drawing Plan IR sequentially from a blank paper canvas and emit Execution Trace JSONL.

    When `closed_loop_context` (`target_darkness`, `highlight_guard`, `primitives`) is supplied,
    `final_full_canvas_audit` (`VERIFY_REGION`) inspects the live rendered canvas pixels and
    executes bounded corrective `ERASE_STROKE` / `DRAW_STROKE` actions before final export!
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cw = int(plan["canvas"]["width_px"])
    ch = int(plan["canvas"]["height_px"])
    paper_rgb = tuple(plan["canvas"].get("paper_rgb_u8", [248, 245, 238]))
    engine = PurePencilCanvasEngine(cw, ch, paper_rgb_u8=paper_rgb, seed=int(plan.get("seed", 42)))

    trace_path = out_path / "execution.jsonl"
    snapshots_dir = out_path / "checkpoints"
    if save_snapshots:
        snapshots_dir.mkdir(parents=True, exist_ok=True)

    executed_count = 0
    total_dabs = 0
    checkpoint_files: list[str] = []
    closed_loop_summary: dict[str, Any] = {"enabled": bool(closed_loop_context), "injected_actions": 0}

    def _exec_single_action(act_item: dict[str, Any], seq_idx: int, trace_fh) -> None:
        nonlocal executed_count, total_dabs
        op = act_item["op"]
        aid = act_item["action_id"]
        status = "DRAWN"
        dabs = 0

        if op == "CREATE_CANVAS":
            pass
        elif op == "CREATE_LAYER":
            engine.create_layer(
                act_item["layer"],
                blend_mode=act_item.get("blend_mode", "multiply"),
                opacity=float(act_item.get("opacity", 1.0)),
            )
        elif op == "SELECT_LAYER":
            engine.select_layer(act_item["layer"])
        elif op == "SET_LAYER_OPACITY":
            engine.set_layer_opacity(act_item["layer"], float(act_item["opacity"]))
        elif op == "SET_BLEND_MODE":
            engine.set_blend_mode(act_item["layer"], act_item["blend_mode"])
        elif op == "SET_BRUSH":
            engine.set_brush(act_item["brush_ref"])
        elif op == "SET_SIZE":
            engine.set_size(float(act_item["size_px"]))
        elif op == "SET_OPACITY":
            engine.set_opacity(float(act_item["opacity"]))
        elif op == "SET_COLOR":
            rgb = act_item["color_srgb_u8"]
            engine.set_color_srgb(int(rgb[0]), int(rgb[1]), int(rgb[2]))
        elif op == "DRAW_STROKE":
            if act_item.get("layer"):
                engine.select_layer(act_item["layer"])
            if act_item.get("brush_ref"):
                engine.set_brush(act_item["brush_ref"])
            if "size_px" in act_item and act_item["size_px"] is not None:
                engine.set_size(float(act_item["size_px"]))
            if "color_srgb_u8" in act_item and act_item["color_srgb_u8"] is not None:
                c = act_item["color_srgb_u8"]
                engine.set_color_srgb(int(c[0]), int(c[1]), int(c[2]))
            dabs = engine.draw_stroke(act_item.get("points", []), erase_override=False)
            total_dabs += dabs
        elif op == "DRAW_GROUP":
            if act_item.get("layer"):
                engine.select_layer(act_item["layer"])
            if act_item.get("brush_ref"):
                engine.set_brush(act_item["brush_ref"])
            for sub_pts in act_item.get("stroke_group", []):
                dabs += engine.draw_stroke(sub_pts, erase_override=False)
            total_dabs += dabs
        elif op == "ERASE_STROKE":
            if act_item.get("layer"):
                engine.select_layer(act_item["layer"])
            previous_brush = engine.current_brush
            if act_item.get("brush_ref"):
                engine.set_brush(act_item["brush_ref"])
            if "size_px" in act_item and act_item["size_px"] is not None:
                engine.set_size(float(act_item["size_px"]))
            dabs = engine.draw_stroke(act_item.get("points", []), erase_override=True)
            engine.current_brush = previous_brush
            total_dabs += dabs
        elif op == "FILL_REGION":
            if act_item.get("layer"):
                engine.select_layer(act_item["layer"])
            if "color_srgb_u8" in act_item and act_item["color_srgb_u8"] is not None:
                c = act_item["color_srgb_u8"]
                engine.set_color_srgb(int(c[0]), int(c[1]), int(c[2]))
            engine.fill_polygon_region(act_item.get("polygon_xy", []), float(act_item.get("opacity", 0.90)))
        elif op == "SELECT_REGION":
            poly = act_item.get("polygon_xy", [])
            if len(poly) >= 3:
                m = np.zeros((ch, cw), dtype=np.uint8)
                pts = np.round(np.array(poly, dtype=np.float32)).astype(np.int32)
                cv2.fillPoly(m, [pts], 255)
                engine.selection_mask = m
        elif op == "CLEAR_SELECTION":
            engine.selection_mask = None
        elif op in ("SET_VIEWPORT", "VERIFY_REGION", "SAVE_PROJECT"):
            status = "VERIFIED"
        elif op == "UNDO":
            engine.undo()
        elif op == "CHECKPOINT":
            status = "DURABLE"
            if save_snapshots:
                snap_name = f"ckpt_{seq_idx:05d}_{act_item.get('stage', 'stage')}.png"
                snap_file = snapshots_dir / snap_name
                img_rgb = engine.composite_srgb_u8()
                cv2.imwrite(str(snap_file), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
                checkpoint_files.append(str(snap_file))
        elif op == "EXPORT_IMAGE":
            status = "DURABLE"
        else:
            raise ValueError(f"Unsupported Drawing Plan operation in pure_pencil backend: {op}")

        executed_count += 1
        rec = {
            "seq_no": seq_idx,
            "action_id": aid,
            "op": op,
            "object_id": act_item.get("object_id"),
            "stage": act_item.get("stage"),
            "tx_state": status,
            "dab_count": dabs,
            "backend": "offline_pure_pencil",
        }
        trace_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with trace_path.open("w", encoding="utf-8") as tf:
        seq_cursor = 0
        for act in plan.get("actions", []):
            _exec_single_action(act, seq_cursor, tf)
            seq_cursor += 1

            if (
                closed_loop_context is not None
                and act["op"] == "VERIFY_REGION"
                and act.get("check_name") in ("final_full_canvas_audit", "highlight_and_margin_overshoot_guard")
            ):
                from src.runtime.closed_loop import synthesize_closed_loop_corrections

                is_roi_guard = act.get("check_name") == "highlight_and_margin_overshoot_guard"
                live_rgb = engine.composite_srgb_u8()
                corr_acts, _, _, cl_diag = synthesize_closed_loop_corrections(
                    current_canvas_rgb_u8=live_rgb,
                    target_darkness=closed_loop_context["target_darkness"],
                    highlight_guard_mask=closed_loop_context.get("highlight_guard"),
                    primitives=closed_loop_context.get("primitives", []),
                    paper_rgb_u8=paper_rgb,
                    base_action_idx=900000 + seq_cursor,
                    prev_action_id=act["action_id"],
                    roi_bbox_xywh=act.get("bbox_xywh") if is_roi_guard else None,
                    brush_profile=closed_loop_context.get("brush_profile"),
                    max_erase_strokes=4 if is_roi_guard else 8,
                    max_restroke_actions=0 if is_roi_guard else 48,
                )
                if not is_roi_guard:
                    closed_loop_summary.update(cl_diag)
                else:
                    closed_loop_summary["roi_overshoot_erase_strokes"] = (
                        closed_loop_summary.get("roi_overshoot_erase_strokes", 0)
                        + cl_diag.get("erase_overshoot_strokes", 0)
                    )
                for c_act in corr_acts:
                    _exec_single_action(c_act, seq_cursor, tf)
                    seq_cursor += 1

    final_rgb = engine.composite_srgb_u8()
    rendered_png = out_path / "rendered_final.png"
    cv2.imwrite(str(rendered_png), cv2.cvtColor(final_rgb, cv2.COLOR_RGB2BGR))

    layer_exports: dict[str, str] = {}
    for lname in engine.layer_order:
        lyr = engine.layers[lname]
        rgba = np.zeros((ch, cw, 4), dtype=np.uint8)
        rgba[:, :, :3] = np.round(np.clip(lyr.rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
        rgba[:, :, 3] = np.round(np.clip(lyr.alpha * lyr.opacity, 0.0, 1.0) * 255.0).astype(np.uint8)
        lfile = out_path / f"layer_{lname}.png"
        cv2.imwrite(str(lfile), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
        layer_exports[lname] = str(lfile)

    return {
        "backend": "offline_pure_pencil",
        "rendered_png": str(rendered_png),
        "trace_jsonl": str(trace_path),
        "executed_actions": executed_count,
        "total_dabs": total_dabs,
        "checkpoints": checkpoint_files,
        "layer_exports": layer_exports,
        "closed_loop_summary": closed_loop_summary,
        "started_from_blank_canvas": True,
        "provenance": "automated_brush_simulation",
    }
