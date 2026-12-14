"""R07: Unified CanvasAdapter Protocol (CPU PurePencilCanvasEngine + Real Krita Live Readback & Checkpoint/Restore)."""
from __future__ import annotations

import copy
import tempfile
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.arch_v2.contracts import CanvasObservation, CoordinateFrame, StrokePlan
from src.m4_pure_pencil_renderer import LayerBuffer, PurePencilCanvasEngine


class CpuPurePencilAdapter:
    """Real live-buffer CanvasAdapter wrapping frozen PurePencilCanvasEngine (M4)."""

    def __init__(
        self,
        width_px: int,
        height_px: int,
        *,
        paper_rgb_u8: list[int] | tuple[int, ...] = (248, 245, 238),
        target_darkness: np.ndarray | None = None,
        checkpoint_dir: str | Path | None = None,
        local_pressure_search: bool = False,
        local_width_search: bool = False,
        fine_dab_integral: bool = False,
    ) -> None:
        self.width_px = int(width_px)
        self.height_px = int(height_px)
        self.paper_rgb_u8 = list(paper_rgb_u8)
        if (local_pressure_search or local_width_search) and (target_darkness is None or target_darkness.shape != (height_px, width_px)
                                      or not np.isfinite(target_darkness).all()):
            raise ValueError("Local brush search requires a finite target darkness map")
        self.local_pressure_search = local_pressure_search
        self.local_width_search = local_width_search
        self.target_darkness = target_darkness
        self.coord_frame = CoordinateFrame(width_px=self.width_px, height_px=self.height_px)
        self.engine = PurePencilCanvasEngine(self.width_px, self.height_px, paper_rgb_u8=self.paper_rgb_u8,
                                             fine_dab_integral=fine_dab_integral)
        for lname, op in (("sketch_guides", 0.56), ("shading_wash", 1.0), ("main_lineart", 1.0)):
            self.engine.create_layer(lname, blend_mode="multiply", opacity=op)
        self.revision = 0
        self.committed_action_ids: set[str] = set()
        self.executed_actions_log: list[dict[str, Any]] = []
        self._checkpoints: dict[str, dict[str, Any]] = {}
        self._checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        if self._checkpoint_dir:
            self._checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self._history_chunks: list[str] = []
        self._history_length = 0
        self._owned_disk_checkpoints: set[str] = set()
        self._simulate_obs_failure = False

    def set_viewport(self, *, zoom: float = 1.0, rotation_deg: float = 0.0, pan_xy: tuple[float, float] = (0.0, 0.0)) -> None:
        """Update viewport transform metadata while preserving canonical document-pixel coordinates."""
        self.coord_frame.zoom = float(zoom)
        self.coord_frame.rotation_deg = float(rotation_deg)
        self.coord_frame.pan_xy = (float(pan_xy[0]), float(pan_xy[1]))

    def set_layer_opacity(self, layer: str, opacity: float) -> None:
        if layer in self.engine.layers:
            self.engine.set_layer_opacity(layer, float(opacity))
            self.revision += 1

    def refresh_canvas(self) -> None:
        """The CPU engine provides its current pixels synchronously."""
        self._cpu_render_cache = None

    def render_rgb_u8(self) -> np.ndarray:
        if type(self) is CpuPurePencilAdapter:
            cache = getattr(self, "_cpu_render_cache", None)
            if cache is not None and cache[0] == self.revision:
                return cache[1]
            rgb = self.engine.composite_srgb_u8()
            self._cpu_render_cache = (self.revision, rgb, None, None)
            return rgb
        return self.engine.composite_srgb_u8()

    def _darkness_from_rgb(self, rgb: np.ndarray) -> np.ndarray:
        p_safe = np.maximum(40.0, np.array(self.paper_rgb_u8, dtype=np.float32))[None, None, :]
        tr = np.clip(rgb.astype(np.float32) / p_safe, 0.0, 1.0)
        lum = 0.299 * tr[:, :, 0] + 0.587 * tr[:, :, 1] + 0.114 * tr[:, :, 2]
        return np.clip(1.0 - lum, 0.0, 1.0).astype(np.float32)

    def current_darkness(self) -> np.ndarray:
        if type(self) is CpuPurePencilAdapter:
            rgb = self.render_rgb_u8()
            cache = getattr(self, "_cpu_render_cache", None)
            if cache is not None and cache[0] == self.revision and cache[3] is not None:
                return cache[3]
            cur_d = self._darkness_from_rgb(rgb)
            if cache is not None and cache[0] == self.revision:
                self._cpu_render_cache = (cache[0], cache[1], cache[2], cur_d)
            return cur_d
        return self._darkness_from_rgb(self.render_rgb_u8())

    def inject_external_perturbation(
        self,
        kind: str,
        bbox_xywh: list[float],
        *,
        layer: str = "main_lineart",
        intensity: float = 0.65,
    ) -> None:
        """Mutate actual rendered layer pixels externally to test true closed-loop observation & replanning (T09/T10)."""
        x0 = max(0, int(round(bbox_xywh[0])))
        y0 = max(0, int(round(bbox_xywh[1])))
        x1 = min(self.width_px, int(round(bbox_xywh[0] + bbox_xywh[2])))
        y1 = min(self.height_px, int(round(bbox_xywh[1] + bbox_xywh[3])))
        if x1 <= x0 or y1 <= y0 or layer not in self.engine.layers:
            return
        lyr = self.engine.layers[layer]
        if kind == "erase_region":
            lyr.alpha[y0:y1, x0:x1] = 0.0
        elif kind == "darken_region":
            lyr.alpha[y0:y1, x0:x1] = np.clip(lyr.alpha[y0:y1, x0:x1] + float(intensity), 0.0, 1.0)
            lyr.rgb[y0:y1, x0:x1, :] = 15.0 / 255.0
        elif kind == "precomplete_region" and self.target_darkness is not None:
            td = self.target_darkness[y0:y1, x0:x1]
            lyr.alpha[y0:y1, x0:x1] = np.clip(td, 0.0, 1.0)
            lyr.rgb[y0:y1, x0:x1, :] = 22.0 / 255.0
        self.revision += 1
        self._cpu_render_cache = None

    def observe(
        self,
        regions: dict[str, list[float]],
        *,
        target_darkness: np.ndarray | None = None,
    ) -> CanvasObservation:
        """Read actual live composited canvas pixels and compute per-region metrics."""
        t_now = time.monotonic()
        if self._simulate_obs_failure:
            return CanvasObservation(
                revision=self.revision,
                frame_hash="",
                coord_frame=copy.deepcopy(self.coord_frame),
                region_metrics={},
                receipt={"observed_regions": 0},
                observed_monotonic_s=t_now,
                valid=False,
                confidence=0.0,
                error_reason="SIMULATED_OBSERVATION_FAILURE",
            )
        rgb = self.render_rgb_u8()
        if type(self) is CpuPurePencilAdapter:
            cache = getattr(self, "_cpu_render_cache", None)
            if cache is not None and cache[0] == self.revision and cache[2] is not None and cache[3] is not None:
                fhash, cur_d = cache[2], cache[3]
            else:
                fhash = hashlib.sha256(rgb.tobytes()).hexdigest()[:16]
                cur_d = self._darkness_from_rgb(rgb)
                self._cpu_render_cache = (self.revision, rgb, fhash, cur_d)
        else:
            fhash = hashlib.sha256(rgb.tobytes()).hexdigest()[:16]
            cur_d = self._darkness_from_rgb(rgb)
        t_d = target_darkness if target_darkness is not None else self.target_darkness

        metrics: dict[str, dict[str, float]] = {}
        for rid, bbox in regions.items():
            x0 = max(0, int(round(bbox[0])))
            y0 = max(0, int(round(bbox[1])))
            x1 = min(self.width_px, int(round(bbox[0] + bbox[2])))
            y1 = min(self.height_px, int(round(bbox[1] + bbox[3])))
            if x1 <= x0 or y1 <= y0:
                metrics[rid] = {"mean_darkness": 0.0, "coverage": 0.0, "residual_mae": 0.0, "overdark_ratio": 0.0}
                continue
            patch_c = cur_d[y0:y1, x0:x1]
            mean_c = float(np.mean(patch_c))
            if t_d is not None:
                patch_t = t_d[y0:y1, x0:x1]
                t_fg = patch_t > 0.10
                c_fg = patch_c > 0.08
                cov = float(np.mean(c_fg[t_fg])) if np.any(t_fg) else 1.0
                res_mae = float(np.mean(np.abs(patch_t - patch_c)))
                overdark = float(np.mean((patch_c - patch_t) > 0.28))
            else:
                cov = float(np.mean(patch_c > 0.08))
                res_mae = 0.0
                overdark = 0.0
            metrics[rid] = {
                "mean_darkness": round(mean_c, 5),
                "coverage": round(cov, 4),
                "residual_mae": round(res_mae, 5),
                "overdark_ratio": round(overdark, 4),
            }

        return CanvasObservation(
            revision=self.revision,
            frame_hash=fhash,
            coord_frame=copy.deepcopy(self.coord_frame),
            region_metrics=metrics,
            receipt={"observed_regions": len(metrics), "frame_hash": fhash},
            observed_monotonic_s=t_now,
            valid=True,
            confidence=1.0,
        )

    def execute_protected_batch(self, strokes: list[StrokePlan], protected: np.ndarray) -> dict[str, Any]:
        """Intersect the normal brush selection with the batch's protected pixels."""
        if protected.dtype != np.bool_ or protected.shape != (self.height_px, self.width_px):
            raise ValueError("Invalid CPU protection mask dimensions or type")
        prior_selection = self.engine.selection_mask
        selection = (np.full(protected.shape, 255, dtype=np.uint8)
                     if prior_selection is None else prior_selection.copy())
        selection[protected] = 0
        self.engine.selection_mask = selection
        try:
            return self.execute_bounded_batch(strokes)
        finally:
            self.engine.selection_mask = prior_selection

    def _select_local_brush(self, points: list[dict], size: float, *, width: bool) -> tuple[list[dict], dict]:
        """Compare one brush parameter at a time on private copies of the live ROI."""
        import math

        engine = self.engine
        scales = (1., .8, 1.35, 1.7) if width else (1., .8, 1.2)
        pad = math.ceil(size * .5 * (max(scales) if width else 1.)) + 3
        xs, ys = zip(*((p["x"], p["y"]) for p in points))
        left, top = max(0, math.floor(min(xs)) - pad), max(0, math.floor(min(ys)) - pad)
        right = min(engine.width, math.ceil(max(xs)) + pad + 1)
        bottom = min(engine.height, math.ceil(max(ys)) + pad + 1)
        if left >= right or top >= bottom:
            return points, {}
        roi = np.s_[top:bottom, left:right]
        probe = copy.copy(engine)
        probe.width, probe.height = right - left, bottom - top
        probe.grain = engine.grain[roi]
        probe._pixel_x, probe._pixel_y = engine._pixel_x[:probe.width], engine._pixel_y[:probe.height]
        if engine.selection_mask is not None:
            probe.selection_mask = engine.selection_mask[roi]
        probe.layers = {}
        for name, layer in engine.layers.items():
            local = copy.copy(layer)
            local.alpha, local.rgb = layer.alpha[roi], layer.rgb[roi]
            probe.layers[name] = local
        active = probe.layers[engine.active_layer]
        original_alpha, original_rgb = active.alpha, active.rgb
        target = self.target_darkness[roi]
        scores = []
        candidates = []
        for scale in scales:
            active.alpha, active.rgb = original_alpha.copy(), original_rgb.copy()
            if width:
                probe.set_size(size * scale)
            proposed = points if width or scale == 1. else [
                dict(p, pressure=min(1., scale * p.get("pressure", .5))) for p in points
            ]
            probe.draw_stroke([dict(p, x=p["x"] - left, y=p["y"] - top) for p in proposed])
            residual = self._darkness_from_rgb(probe.composite_srgb_u8()) - target
            # A second penalty for excess ink reflects the cost of erasure.
            excess = float(np.maximum(residual, 0.).sum(dtype=np.float64))
            loss = float(np.abs(residual).sum(dtype=np.float64)) + excess
            scores.append((loss, excess, scale))
            candidates.append(proposed)
        best = min(range(len(scores)), key=lambda i: scores[i][0])
        return candidates[best], {
            "scale": scores[best][2], "base_loss": round(scores[0][0], 6),
            "chosen_loss": round(scores[best][0], 6), "excess_delta": round(scores[best][1] - scores[0][1], 6),
        }

    def execute_bounded_batch(self, strokes: list[StrokePlan | dict[str, Any]]) -> dict[str, Any]:
        """Execute a bounded batch of strokes, skipping already-committed action IDs on resume."""
        t0 = time.monotonic()
        executed_ids: list[str] = []
        skipped_ids: list[str] = []
        planned_ms_total = 0.0

        for s in strokes:
            sd = s.to_dict() if isinstance(s, StrokePlan) else dict(s)
            aid = str(sd.get("stroke_id") or sd.get("action_id"))
            if aid in self.committed_action_ids:
                skipped_ids.append(aid)
                continue
            op = sd.get("op", "DRAW_STROKE")
            layer = sd.get("layer", "main_lineart")
            if layer not in self.engine.layers:
                self.engine.create_layer(layer, blend_mode="multiply", opacity=1.0)
            pts = sd.get("points") or []
            if len(pts) >= 2:
                self.engine.select_layer(layer)
                self.engine.set_brush(str(sd.get("brush_ref", "pencil_hb_calibrated")))
                self.engine.set_size(float(sd.get("size_px", 2.2)))
                self.engine.set_opacity(float(sd.get("opacity", 1.0)))
                col = sd.get("color_srgb_u8") or [30, 30, 30]
                self.engine.set_color_srgb(int(col[0]), int(col[1]), int(col[2]))
                if ((self.local_pressure_search or self.local_width_search) and op == "DRAW_STROKE"
                        and sd.get("geometry_source") == "m2_reference_fallback"
                        and sd.get("stage") in {"lineart", "shading_wash"}
                        and sd.get("brush_ref") in {"pencil_hb_calibrated", "pencil_4b_dark", "pencil_hatch_fine"}):
                    size = self.engine.size_override_px or self.engine.current_brush.base_size_px
                    for width, enabled in ((False, self.local_pressure_search), (True, self.local_width_search)):
                        if not enabled:
                            continue
                        pts, search = self._select_local_brush(pts, size, width=width)
                        if search:
                            key = "local_width_search" if width else "local_pressure_search"
                            if width:
                                sd["size_px"] = size * search["scale"]
                                self.engine.set_size(sd["size_px"])
                            sd["points"] = pts
                            sd["provenance_params"] = {**(sd.get("provenance_params") or {}), key: search}
                self.engine.draw_stroke(pts, erase_override=(op == "ERASE_STROKE"))
            self.committed_action_ids.add(aid)
            executed_ids.append(aid)
            planned_ms_total += float(sd.get("planned_duration_ms", 0.0))
            rec = {
                **sd,
                "op": op,
                "action_id": aid,
            }
            self.executed_actions_log.append(rec)

        if executed_ids:
            self.revision += 1
        actual_ms = (time.monotonic() - t0) * 1000.0
        return {
            "executed_count": len(executed_ids),
            "skipped_already_committed": len(skipped_ids),
            "executed_ids": executed_ids,
            "planned_duration_ms": round(planned_ms_total, 2),
            "actual_duration_ms": round(actual_ms, 2),
            "canvas_revision": self.revision,
        }

    def _snapshot_actions(self) -> dict:
        # Histories branch after rollback. A length alone cannot distinguish
        # equal-length branches or recover retained evidence after a restart.
        if self._checkpoint_dir is None:
            return {"actions": copy.deepcopy(self.executed_actions_log)}
        pending = self.executed_actions_log[self._history_length:]
        if pending:
            payload = json.dumps(pending, allow_nan=False, separators=(",", ":")).encode()
            digest = hashlib.sha256(payload).hexdigest()
            folder = self._checkpoint_dir / "actions"
            folder.mkdir(exist_ok=True)
            path = folder / f"{digest}.json"
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                staged = Path(tmp) / "chunk"
                staged.write_bytes(payload)
                staged.replace(path)
            self._history_chunks.append(digest)
            self._history_length += len(pending)
        return {"action_chunks": self._history_chunks.copy()}

    def _checkpoint_actions(self, snap: dict) -> list[dict]:
        if "actions" in snap:
            actions = copy.deepcopy(snap["actions"])
        elif "action_chunks" in snap and self._checkpoint_dir is not None:
            actions = []
            for digest in snap["action_chunks"]:
                if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                    raise ValueError("Invalid checkpoint action digest")
                payload = (self._checkpoint_dir / "actions" / f"{digest}.json").read_bytes()
                if hashlib.sha256(payload).hexdigest() != digest:
                    raise ValueError("Checkpoint action digest mismatch")
                actions.extend(json.loads(payload))
        else:
            raise ValueError("Checkpoint lacks retained action history")
        ids = [a["action_id"] for a in actions]
        if (len(ids) != snap["log_len"] or len(set(ids)) != len(ids)
                or sorted(ids) != snap["committed_action_ids"]):
            raise ValueError("Checkpoint action history mismatch")
        return actions

    def _restore_actions(self, snap: dict, actions: list[dict]) -> None:
        self.committed_action_ids = set(snap["committed_action_ids"])
        self.executed_actions_log = actions
        self._history_chunks = list(snap.get("action_chunks", []))
        self._history_length = len(actions)

    def _render_settings(self) -> dict:
        return dict(width=self.width_px, height=self.height_px, paper=self.paper_rgb_u8,
                    fine_dab_integral=self.engine.fine_dab_integral,
                    pressure_search=self.local_pressure_search, width_search=self.local_width_search)

    def checkpoint(self, checkpoint_id: str, *, state_revision: int, pending_task_ids: list[str]) -> dict[str, Any]:
        """Save exact live layer buffers + revision + committed IDs + pending tasks."""
        layers_copy = {
            lname: {
                "rgb": lyr.rgb.copy(),
                "alpha": lyr.alpha.copy(),
                "opacity": float(lyr.opacity),
                "blend_mode": str(lyr.blend_mode),
                "visible": lyr.visible,
            }
            for lname, lyr in self.engine.layers.items()
        }
        snap = {
            "checkpoint_id": checkpoint_id,
            "canvas_revision": self.revision,
            "state_revision": state_revision,
            "committed_action_ids": sorted(self.committed_action_ids),
            "pending_task_ids": list(pending_task_ids),
            "layers": layers_copy,
            "render_settings": self._render_settings(),
            "layer_order": self.engine.layer_order.copy(),
            "active_layer": self.engine.active_layer,
            **self._snapshot_actions(),
            "log_len": len(self.executed_actions_log),
        }
        if self._checkpoint_dir:
            # One atomic archive binds the metadata to the exact layer arrays.
            meta = {k: v for k, v in snap.items() if k != "layers"}
            meta["layers"] = {n: {k: v for k, v in layer.items() if k not in ("rgb", "alpha")}
                              for n, layer in layers_copy.items()}
            arrays = {f"{n}__{k}": layer[k] for n, layer in layers_copy.items() for k in ("rgb", "alpha")}
            with tempfile.TemporaryDirectory(dir=self._checkpoint_dir) as tmp:
                staged = Path(tmp) / "snapshot.npz"
                np.savez(staged, metadata=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8), **arrays)
                staged.replace(self._checkpoint_dir / f"{checkpoint_id}.npz")
            self._owned_disk_checkpoints.add(checkpoint_id)
        self._checkpoints[checkpoint_id] = snap
        for key in list(self._checkpoints):
            if len(self._checkpoints) <= 3:
                break
            if key != checkpoint_id and not key.startswith("best_"):
                del self._checkpoints[key]
        while len(self._checkpoints) > 4:
            del self._checkpoints[next(k for k in self._checkpoints if k != checkpoint_id)]
        if self._checkpoint_dir:
            for key in self._owned_disk_checkpoints.difference(self._checkpoints):
                if not key.startswith("best_"):
                    (self._checkpoint_dir / f"{key}.npz").unlink(missing_ok=True)
                    self._owned_disk_checkpoints.remove(key)
        return {"checkpoint_id": checkpoint_id, "canvas_revision": self.revision, "committed_count": len(self.committed_action_ids)}

    def restore(self, checkpoint_id: str) -> dict[str, Any]:
        """Restore live layer buffers & committed IDs (either from memory or persisted disk checkpoint)."""
        if checkpoint_id in self._checkpoints:
            snap = self._checkpoints[checkpoint_id]
        elif self._checkpoint_dir and (self._checkpoint_dir / f"{checkpoint_id}.npz").exists():
            with np.load(self._checkpoint_dir / f"{checkpoint_id}.npz", allow_pickle=False) as data:
                if "metadata" not in data:
                    raise ValueError("Legacy CPU checkpoint lacks complete layer and action metadata")
                snap = json.loads(data["metadata"].tobytes())
                for name, layer in snap["layers"].items():
                    for key in ("rgb", "alpha"):
                        layer[key] = data[f"{name}__{key}"]
        else:
            raise KeyError(f"Checkpoint not found: {checkpoint_id}")
        if snap["checkpoint_id"] != checkpoint_id or snap["render_settings"] != self._render_settings():
            raise ValueError("CPU checkpoint identity or render settings mismatch")
        actions = self._checkpoint_actions(snap)
        order = list(snap["layer_order"])
        if (len(order) != len(set(order)) or set(order) != set(snap["layers"])
                or snap["active_layer"] not in order):
            raise ValueError("Invalid CPU checkpoint layer order")
        layers = {}
        for name in order:
            layer = snap["layers"][name]
            shape = (self.height_px, self.width_px)
            if layer["alpha"].shape != shape or layer["rgb"].shape != (*shape, 3):
                raise ValueError("CPU checkpoint layer dimensions mismatch")
            layers[name] = LayerBuffer(name=name, rgb=layer["rgb"].copy(), alpha=layer["alpha"].copy(),
                                       opacity=layer["opacity"], visible=layer["visible"],
                                       blend_mode=layer["blend_mode"])
        revision = int(snap["canvas_revision"])
        pending = list(snap["pending_task_ids"])
        self.engine.layers = layers
        self.engine.layer_order = order
        self.engine.active_layer = snap["active_layer"]
        self.revision = revision
        self._cpu_render_cache = None
        self._restore_actions(snap, actions)
        return {"restored": True, "canvas_revision": revision, "pending_task_ids": pending}
