"""P06 & P07: Unified V2.0-R2 `llm_guided` Production Runner (`src/v2/v2_production_runner.py`).

Wires the complete R2 chain IN-LOOP:
Reference -> M1/M2 -> VAM -> L1 CognitiveDrawingPlanner (Live Multimodal Relay API + K-C)
-> L2 PDL Strict Compiler (Authoritative Task DAG) -> Runtime HDA Arbiter
-> L3 RollingPlanner + IN-LOOP FiveOperatorMotorEngine (12 DKH K-E .npz models)
-> M4 CpuPurePencilAdapter OR KritaBidirectionalSession (Krita 5.1.5 Live IPC)
-> Real Canvas Observation -> CaseMemoryStore.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import resource
import shutil
import tempfile
import time
from pathlib import Path
from dataclasses import replace
from typing import Any
from uuid import uuid4

import cv2
import numpy as np

from src.arch_v2.canvas_adapter import CpuPurePencilAdapter
from src.arch_v2.contracts import CanvasObservation, DrawingTask, StrokePlan
from src.arch_v2.coverage_conserver import conserve_reference_geometry
from src.arch_v2.knowledge_registry import KnowledgeRegistry, axial_mode_center_deg, load_artist_profile
from src.arch_v2.krita_live_session import KritaBidirectionalSession, RecordingRejected
from src.arch_v2.m5_v2_evaluator import compute_reference_fidelity, diagnose_foreground_ink
from src.arch_v2.rolling_planner import extract_ir_task_hints as _extract_ir_task_hints, run_rolling_drawing_loop
from src.arch_v2.scene_parser import bind_measured_facial_features, parse_reference_scene
from src.arch_v2.structure_solver import initialize_structure_state
from src.v2.bionic_motor import FiveOperatorMotorEngine, measured_speed_parameters
from src.v2.case_memory import CaseMemoryStore
from src.v2.dkh import DrawingKnowledgeHub
from src.v2.llm_planner import CognitiveDrawingPlanner, RelayAttemptBudget
from src.v2.pdl_compiler import arbitrate_runtime_conflict
from src.v2.vam import build_visual_anchor_map, render_som_overview

REPO_ROOT = Path(__file__).resolve().parents[2]

# Applicability mapping for all 12 verified DKH K-E .npz execution models
_LEGACY_MOTOR_ADAPTERS = {
    "FIT_HEAD_ELLIPSOID_25D": "MOTOR_BIOMECHANICS",
    "BUILD_HAIR_FLOW_GUIDE": "MOTOR_BIOMECHANICS",
    "DRAW_CURVE": "EXPRESSIVE_STROKE",
    "DRAW_GROUP": "EXPRESSIVE_STROKE",
    "DRAW_HATCHING_PATCH": "VOLUMETRIC_HATCHING",
    "RESTROKE_WEIGHT_ACCENT": "CONTOUR_REFINEMENT",
}

KE_MODEL_RULES: dict[str, dict[str, Any]] = {
    "KE_u3257_head_light_draft_v1__2.0.0.npz": {"object_types": {"head"}, "stages": {"structure_draft"}, "operator": "MOTOR_BIOMECHANICS"},
    "KE_u3257_hair_flow_guide_v1__2.0.0.npz": {"object_types": {"hair_clump"}, "stages": {"structure_draft", "lineart"}, "operator": "MOTOR_BIOMECHANICS"},
    "KE_u3257_eye_oblique_lineart_v1__2.0.0.npz": {"object_types": {"eye", "eyewear_glasses"}, "stages": {"lineart"}, "operator": "EXPRESSIVE_STROKE"},
    "KE_u3257_hair_oblique_sweep_v1__2.0.0.npz": {"object_types": {"hair_clump"}, "stages": {"lineart"}, "operator": "EXPRESSIVE_STROKE"},
    "KE_u3257_head_oblique_hatching_v1__2.0.0.npz": {"object_types": {"head", "hair_clump", "garment", "unknown"}, "stages": {"shading_wash"}, "operator": "VOLUMETRIC_HATCHING"},
    "KE_u3257_eye_late_accent_cleanup_v1__2.0.0.npz": {"object_types": {"eye", "eyewear_glasses"}, "stages": {"lineart"}, "operator": "CONTOUR_REFINEMENT"},
    "KE_GEMINI_HEAD_CONSTRUCT_V2__2.1.0.npz": {"object_types": {"head"}, "stages": {"structure_draft", "lineart"}, "operator": "MOTOR_BIOMECHANICS"},
    "KE_GEMINI_EYE_ARTICULATION_V2__2.1.0.npz": {"object_types": {"eye", "eyewear_glasses"}, "stages": {"lineart"}, "operator": "CONTOUR_REFINEMENT"},
    "KE_GEMINI_HAIR_SWEEP_V2__2.1.0.npz": {"object_types": {"hair_clump"}, "stages": {"lineart"}, "operator": "EXPRESSIVE_STROKE"},
    "KE_GEMINI_HAND_BLOCK_V2__2.1.0.npz": {"object_types": {"hand"}, "stages": {"structure_draft", "lineart"}, "operator": "MOTOR_BIOMECHANICS"},
    "KE_GEMINI_LINE_WEIGHT_V2__2.1.0.npz": {"object_types": {"head", "eye", "hair_clump", "hand", "garment", "eyewear_glasses", "unknown", "residual_cluster"}, "stages": {"lineart"}, "operator": "EXPRESSIVE_STROKE"},
    "KE_GEMINI_VOL_HATCH_V2__2.1.0.npz": {"object_types": {"head", "hair_clump", "garment", "hand", "unknown"}, "stages": {"shading_wash"}, "operator": "VOLUMETRIC_HATCHING"},
    "KE_GEMINI_HEAD_CONSTRUCT_V2__2.2.0.npz": {"object_types": {"head"}, "stages": {"structure_draft", "lineart"}, "operator": "MOTOR_BIOMECHANICS"},
    "KE_GEMINI_EYE_ARTICULATION_V2__2.2.0.npz": {"object_types": {"eye", "eyewear_glasses"}, "stages": {"lineart"}, "operator": "CONTOUR_REFINEMENT"},
    "KE_GEMINI_HAIR_SWEEP_V2__2.2.0.npz": {"object_types": {"hair_clump"}, "stages": {"lineart"}, "operator": "EXPRESSIVE_STROKE"},
    "KE_GEMINI_HAND_BLOCK_V2__2.2.0.npz": {"object_types": {"hand"}, "stages": {"structure_draft", "lineart"}, "operator": "MOTOR_BIOMECHANICS"},
    "KE_GEMINI_LINE_WEIGHT_V2__2.2.0.npz": {"object_types": {"head", "eye", "hair_clump", "hand", "garment", "eyewear_glasses", "unknown", "residual_cluster"}, "stages": {"lineart"}, "operator": "EXPRESSIVE_STROKE"},
    "KE_GEMINI_VOL_HATCH_V2__2.2.0.npz": {"object_types": {"head", "hair_clump", "garment", "hand", "unknown"}, "stages": {"shading_wash"}, "operator": "VOLUMETRIC_HATCHING"},
    "KE_GEMINI_HEAD_CONSTRUCT_V2__2.3.0.npz": {"object_types": {"head"}, "stages": {"structure_draft", "lineart"}, "operator": "MOTOR_BIOMECHANICS"},
    "KE_GEMINI_EYE_ARTICULATION_V2__2.3.0.npz": {"object_types": {"eye", "eyewear_glasses"}, "stages": {"lineart"}, "operator": "CONTOUR_REFINEMENT"},
    "KE_GEMINI_HAIR_SWEEP_V2__2.3.0.npz": {"object_types": {"hair_clump"}, "stages": {"lineart"}, "operator": "EXPRESSIVE_STROKE"},
    "KE_GEMINI_HAND_BLOCK_V2__2.3.0.npz": {"object_types": {"hand"}, "stages": {"structure_draft", "lineart"}, "operator": "MOTOR_BIOMECHANICS"},
    "KE_GEMINI_LINE_WEIGHT_V2__2.3.0.npz": {"object_types": {"head", "eye", "hair_clump", "hand", "garment", "eyewear_glasses", "unknown", "residual_cluster"}, "stages": {"lineart"}, "operator": "EXPRESSIVE_STROKE"},
    "KE_GEMINI_VOL_HATCH_V2__2.3.0.npz": {"object_types": {"head", "hair_clump", "garment", "hand", "unknown"}, "stages": {"shading_wash"}, "operator": "VOLUMETRIC_HATCHING"},
    "KE_GEMINI_HEAD_CONSTRUCT_V2__2.4.0.npz": {"object_types": {"head"}, "stages": {"structure_draft", "lineart"}, "operator": "MOTOR_BIOMECHANICS"},
    "KE_GEMINI_EYE_ARTICULATION_V2__2.4.0.npz": {"object_types": {"eye", "eyewear_glasses"}, "stages": {"lineart"}, "operator": "CONTOUR_REFINEMENT"},
    "KE_GEMINI_HAIR_SWEEP_V2__2.4.0.npz": {"object_types": {"hair_clump"}, "stages": {"lineart"}, "operator": "EXPRESSIVE_STROKE"},
    "KE_GEMINI_HAND_BLOCK_V2__2.4.0.npz": {"object_types": {"hand"}, "stages": {"structure_draft", "lineart"}, "operator": "MOTOR_BIOMECHANICS"},
    "KE_GEMINI_LINE_WEIGHT_V2__2.4.0.npz": {"object_types": {"head", "eye", "hair_clump", "hand", "garment", "eyewear_glasses", "unknown", "residual_cluster"}, "stages": {"lineart"}, "operator": "EXPRESSIVE_STROKE"},
    "KE_GEMINI_VOL_HATCH_V2__2.4.0.npz": {"object_types": {"head", "hair_clump", "garment", "hand", "unknown"}, "stages": {"shading_wash"}, "operator": "VOLUMETRIC_HATCHING"},
}


def _limit_fine_hb_ink(action: dict, current: np.ndarray, target: np.ndarray,
                       protected: np.ndarray | None, revision: int, *, projection: dict) -> dict:
    """Estimate a two-pixel HB footprint on the last observed native batch."""
    params = action.get("provenance_params") or {}
    if (action.get("op") != "DRAW_STROKE" or action.get("brush_ref") != "pencil_hb_calibrated"
            or action.get("layer") != "main_lineart" or action.get("stage") != "lineart"
            or action.get("geometry_source") != "m2_reference_fallback"
            or not 0 < action.get("target_mean_width_px", action.get("size_px", 0)) <= 1.62
            or "hb_ink_limit" in params):
        return action
    pts = action["points"]
    xy = np.array([(p["x"], p["y"]) for p in pts], dtype=np.float64)
    if len(pts) < 2 or not np.isfinite(xy).all():
        return action
    h, w = current.shape
    if (xy < 0).any() or (xy >= (w, h)).any():
        return action
    lengths = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    if lengths.sum() <= 0:
        return action
    pressure = np.array([p.get("pressure", .5) for p in pts])
    mean = float(np.average(.5 * (pressure[:-1] + pressure[1:]), weights=lengths))
    opacity = action.get("opacity", 1.)
    if not 0 <= mean <= 1 or not 0 < opacity <= 1:
        return action
    # Map the X11 event back through the measured alpha-centroid
    # calibration. At 1:1 the taps typically straddle rows y and y+1.
    scale_xy = np.array([projection["scale_x"], projection["scale_y"]], dtype=float)
    offset = np.array([projection["ox"], projection["oy"]], dtype=float)
    if not np.isfinite(offset).all() or not np.isfinite(scale_xy).all() or (scale_xy <= 0).any():
        raise ValueError("Invalid native brush projection")
    pad = np.array([max(0, 520 - w) // 2, max(0, 380 - h) // 2])
    screen = np.floor(offset + (xy + pad) * scale_xy + .5)
    centers = (screen - offset) / scale_xy - pad
    pixels = np.floor(centers).astype(np.int32)
    origin = np.maximum(pixels.min(axis=0), 0)
    stop = np.minimum(pixels.max(axis=0)+2, (w, h))
    if (stop <= origin).any():
        return action
    left, top = origin
    right, bottom = stop
    roi = np.s_[top:bottom, left:right]
    mask = np.zeros((bottom-top, right-left), np.uint8)
    cv2.polylines(mask, [pixels-origin], False, 1)
    # Basic-1 straddles the two rows on a horizontal and two columns on a vertical.
    footprint = cv2.dilate(mask, np.ones((2, 2), np.uint8), anchor=(1, 1)).astype(bool)
    area = int(footprint.sum())
    if protected is not None:
        footprint &= ~protected[roi]
    if not footprint.any():
        return action
    prev = current[roi][footprint]
    wanted = target[roi][footprint]
    # First-pass integral ~2.24 x reported opacity per px of path. Distribute
    # that estimate over the footprint, capped at remaining paper headroom.
    alpha = max(.16, .48 * mean ** .95) * opacity
    per_pixel = min(1., 2.24 * alpha * lengths.sum() / area)
    gain = (1. - prev) * per_pixel
    full, reduced = (float(np.abs(prev + gain * scale - wanted).mean()) for scale in (1., .69))
    scale = .69 if reduced < full else 1.
    evidence = dict(scale=scale, revision=revision, pixels=int(footprint.sum()),
                    predicted_mae=full, reduced_mae=reduced)
    return {**action, "opacity": opacity * scale,
            "provenance_params": {**params, "hb_ink_limit": evidence}}


class KritaLiveCanvasAdapter(CpuPurePencilAdapter):
    """Live Krita 5.1.5 bidirectional adapter that executes bounded batches in real Krita and reads back real canvas pixels."""

    def __init__(
        self,
        width_px: int,
        height_px: int,
        *,
        out_dir: Path,
        session_id: str,
        target_darkness: np.ndarray | None = None,
        checkpoint_dir: Path | None = None,
        record_video: bool = False,
        context: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(width_px, height_px, target_darkness=target_darkness, checkpoint_dir=checkpoint_dir)
        self.session = KritaBidirectionalSession(
            out_dir,
            width_px=width_px,
            height_px=height_px,
            session_id=session_id,
            record_video=record_video,
            context=context,
        )
        self.session.start()
        self._apply_native_receipt(self.session.ipc_log[-1]["receipt"])
        self.real_batch_timings_ms: list[dict[str, Any]] = []
        self.krita_receipts: list[dict[str, Any]] = []
        self._control_seq = 0

    def render_rgb_u8(self) -> np.ndarray:
        if not self.session.frame_available:
            raise RuntimeError("No verified native Krita frame")
        return cv2.cvtColor(self.session.canvas_bgr, cv2.COLOR_BGR2RGB)

    def refresh_canvas(self) -> None:
        self._apply_native_receipt(self.session.command("OBSERVE"))

    def _apply_native_receipt(self, rec: dict[str, Any]) -> None:
        self.revision = rec["canvas_revision"]

    def observe(
        self, regions: dict[str, list[float]], *, target_darkness: np.ndarray | None = None,
    ) -> CanvasObservation:
        if not self.session.frame_available:
            return CanvasObservation(self.revision, "", self.coord_frame, {}, {}, time.monotonic(),
                                     valid=False, confidence=0.0, error_reason="KRITA_FRAME_UNAVAILABLE")
        obs = super().observe(regions, target_darkness=target_darkness)
        if obs.valid:
            native = self.session.ipc_log[-1]["receipt"]
            obs.receipt.update({k: native[k] for k in (
                "session_id", "batch_id", "canvas_revision", "canvas_png_sha256", "canvas_transform",
            )})
        return obs

    def execute_protected_batch(self, strokes: list[StrokePlan], protected: np.ndarray) -> dict[str, Any]:
        return self.execute_bounded_batch(strokes, protected=protected)

    @staticmethod
    def _native_batch_timeout_s(actions: list[dict[str, Any]]) -> float:
        # The bridge schedules point timestamps and inter-action gaps, not the
        # descriptive planned_duration_ms carried in the report.
        scheduled_ms = 0.0
        for index, action in enumerate(actions):
            if action["op"] not in {"DRAW_STROKE", "ERASE_STROKE"}:
                continue
            points = action.get("points") or []
            if len(points) > 1 and isinstance(points[0], dict) and isinstance(points[-1], dict):
                start, end = points[0].get("t_ms"), points[-1].get("t_ms")
                if type(start) in (float, int) and type(end) in (float, int) and 0 <= start <= end <= 60_000:
                    scheduled_ms += end - start
            gap = (action.get("provenance_params") or {}).get("cadence_gap_ms")
            if index < len(actions) - 1 and type(gap) in (float, int) and 0 < gap <= 1_200:
                scheduled_ms += gap
        return max(180.0, scheduled_ms / 1000.0 + 3.0 * len(actions) + 60.0)

    def execute_bounded_batch(
        self, strokes: list[StrokePlan | dict[str, Any]], *, task_id: str | None = None,
        state_revision: int | None = None,
        protected: np.ndarray | None = None,
    ) -> dict[str, Any]:
        actions: list[dict[str, Any]] = []
        skipped = 0
        for stroke in strokes:
            sd = stroke.to_dict() if isinstance(stroke, StrokePlan) else dict(stroke)
            aid = sd.get("stroke_id") or sd.get("action_id")
            if not isinstance(aid, str) or not aid:
                raise ValueError("Krita action requires a stable ID")
            if aid in self.committed_action_ids:
                skipped += 1
                continue
            sd["action_id"] = aid
            sd.setdefault("op", "DRAW_STROKE")
            if sd["op"] == "ERASE_STROKE":
                sd.setdefault("brush_ref", "kneaded_eraser")
            actions.append(sd)

        executed: list[str] = []
        actual_ms = 0.0
        if actions:
            if self.session.context.get("hb_ink_limit") == "v2":
                if self.target_darkness is None or self.target_darkness.shape != (self.height_px, self.width_px):
                    raise ValueError("HB ink limiting needs a matching target")
                current = self.current_darkness()
                projection = self.session.capabilities["document_to_screen"]
                actions = [_limit_fine_hb_ink(a, current, self.target_darkness, protected, self.revision,
                                              projection=projection) for a in actions]
            first = actions[0]
            task_id = task_id or first.get("task_id", "canvas")
            if state_revision is None:
                state_revision = first.get("structure_revision", first.get("evidence_obs_revision", 0))
            batch_timeout = self._native_batch_timeout_s(actions)
            rec = self.session.execute_batch(
                actions, task_id=task_id, state_revision=int(state_revision), timeout_s=batch_timeout, protected=protected,
            )
            self._apply_native_receipt(rec)
            self.krita_receipts.append(rec)
            actual_ms = rec["actual_duration_ms"]
            executed = rec["executed_action_ids"]
            self.committed_action_ids.update(executed)
            self.executed_actions_log.extend(actions)
            self.real_batch_timings_ms.append({"task_id": task_id, "n_actions": len(executed), "real_wall_ms": actual_ms})
        return {
            "executed_count": len(executed), "skipped_already_committed": skipped,
            "executed_ids": executed, "actual_duration_ms": actual_ms,
            "planned_duration_ms": round(sum(float(a.get("planned_duration_ms", 0)) for a in actions), 2),
            "canvas_revision": self.revision,
        }

    def set_layer_opacity(self, layer: str, opacity: float) -> None:
        self._control_seq += 1
        self.execute_bounded_batch([{"action_id": f"krita_opacity_{self._control_seq}",
                                     "op": "SET_LAYER_OPACITY", "layer": layer, "opacity": opacity}])

    def set_layer_visibility(self, layer: str, visible: bool) -> None:
        self._control_seq += 1
        self.execute_bounded_batch([{"action_id": f"krita_visibility_{self._control_seq}",
                                     "op": "SET_LAYER_VISIBILITY", "layer": layer, "visible": visible}])

    def inject_external_perturbation(
        self, kind: str, bbox_xywh: list[float], *, layer: str = "main_lineart", intensity: float = 0.65,
    ) -> None:
        self._apply_native_receipt(self.session.command(
            "PERTURB", kind=kind, bbox_xywh=list(bbox_xywh), layer=layer, intensity=intensity,
        ))

    def checkpoint(self, checkpoint_id: str, *, state_revision: int, pending_task_ids: list[str]) -> dict[str, Any]:
        cdir_arg = str(self._checkpoint_dir) if self._checkpoint_dir is not None else None
        rec = self.session.command(
            "CHECKPOINT", checkpoint_id=checkpoint_id, state_revision=state_revision, checkpoint_dir=cdir_arg,
        )
        self._apply_native_receipt(rec)
        snap = {
            "checkpoint_id": checkpoint_id, "canvas_revision": self.revision, "state_revision": state_revision,
            "committed_action_ids": sorted(self.committed_action_ids), "pending_task_ids": list(pending_task_ids),
            "canvas_png_sha256": rec["canvas_png_sha256"], "log_len": len(self.executed_actions_log),
            "control_seq": self._control_seq,
            **self._snapshot_actions(),
        }
        self._checkpoints[checkpoint_id] = snap
        if len(self._checkpoints) > 4:
            for old_k in list(self._checkpoints.keys()):
                if old_k != checkpoint_id and not old_k.startswith("best_"):
                    del self._checkpoints[old_k]
                    if len(self._checkpoints) <= 4:
                        break
        if self._checkpoint_dir is not None:
            layers = self._checkpoint_dir / f"{checkpoint_id}.krita_layers.json"
            snap["layers_sha256"] = hashlib.sha256(layers.read_bytes()).hexdigest()
            meta = self._checkpoint_dir / f"{checkpoint_id}.json"
            tmp = meta.with_suffix(".tmp")
            tmp.write_text(json.dumps(snap, indent=2), encoding="utf-8")
            tmp.replace(meta)
        return {"checkpoint_id": checkpoint_id, "canvas_revision": self.revision,
                "committed_count": len(self.committed_action_ids)}

    def restore(self, checkpoint_id: str) -> dict[str, Any]:
        if checkpoint_id in self._checkpoints:
            snap = self._checkpoints[checkpoint_id]
        elif self._checkpoint_dir is not None and (self._checkpoint_dir / f"{checkpoint_id}.json").exists():
            snap = json.loads((self._checkpoint_dir / f"{checkpoint_id}.json").read_text(encoding="utf-8"))
        else:
            raise KeyError(f"Checkpoint not found: {checkpoint_id}")
        if snap["checkpoint_id"] != checkpoint_id:
            raise ValueError("Krita checkpoint identity mismatch")
        actions = self._checkpoint_actions(snap)
        control_seq = max(self._control_seq, int(snap["control_seq"]))
        cdir_arg = str(self._checkpoint_dir) if self._checkpoint_dir is not None else None
        rec = self.session.command(
            "RESTORE", checkpoint_id=checkpoint_id, state_revision=snap["state_revision"], checkpoint_dir=cdir_arg,
            layers_sha256=snap.get("layers_sha256"),
        )
        self._apply_native_receipt(rec)
        if rec["canvas_png_sha256"] != snap["canvas_png_sha256"]:
            self.session.abort()
            raise RuntimeError(f"Krita checkpoint export differs after restoring {checkpoint_id}")
        self._restore_actions(snap, actions)
        self._control_seq = control_seq
        return {"restored": True, "canvas_revision": self.revision, "pending_task_ids": snap["pending_task_ids"]}

    def close(self) -> dict[str, Any]:
        return self.session.finish(timeout_s=25.0)


def _ke_scope_matches(rule: dict[str, Any], object_type: str, stage: str) -> bool:
    objects, stages = rule["object_types"], rule["stages"]
    return (object_type in objects or "any" in objects) and (
        stage in stages or "any" in stages or "multi_stage" in stages
    )


def _required_ke_locks(hint: dict) -> dict[str, set[str]]:
    """Only explicit IR parameters bind. Extracted default values do not."""
    if hint.get("authority") != "REQUIRED":
        return {}
    skills = hint["skills"]
    curve = set(skills.get("DRAW_CURVE", {}))
    motor = curve | set(skills.get("MOTOR_BIOMECHANICS", {}))
    expression = curve | set(skills.get("EXPRESSIVE_STROKE", {}))
    hatch = set(skills.get("DRAW_HATCHING_PATCH", {})) | set(skills.get("VOLUMETRIC_HATCHING", {}))
    return {
        "EXPRESSIVE_STROKE": expression & {"entry_taper", "exit_taper"},
        "MOTOR_BIOMECHANICS": motor & {"apex_slowdown", "corner_split_deg"},
        "VOLUMETRIC_HATCHING": (
            ({"burst_size"} if hatch & {"burst_size", "hatch_burst_count"} else set())
            | ({"dominant_angle_deg"} if "hatch_angle_deg" in hatch else set())
        ),
        "CONTOUR_REFINEMENT": set(skills.get("CONTOUR_REFINEMENT", {})) & {"accent_passes"},
    }


def _book_motor_inputs(stroke, entry, exit_, apex, locks, owners, enabled):
    """Book priors fill unbound motor inputs. Required and learned values win."""
    match = stroke.provenance_params.get("priority_match", {})
    kin = match.get("kinematics", {})
    roles = {"entry_taper": "EXPRESSIVE_STROKE", "exit_taper": "EXPRESSIVE_STROKE",
             "apex_slowdown": "MOTOR_BIOMECHANICS", "curvature_pressure_boost": "EXPRESSIVE_STROKE"}
    if not kin.keys() & roles.keys():
        return stroke, entry, exit_, apex
    from src.compiler.primitive_ops import _menger_curvature_per_vertex

    resolved, skipped = {}, {}
    for key, op in roles.items():
        if key not in kin:
            continue
        if op not in enabled:
            skipped[key] = "DISABLED"
        elif key in locks.get(op, ()):
            skipped[key] = "REQUIRED"
        elif (op, key) in owners:
            skipped[key] = owners[op, key]
        else:
            # The DSL stores incremental slowdown. V2 expects a multiplier.
            resolved[key] = kin[key] + (1. if key == "apex_slowdown" else 0.)
    points = stroke.points
    if "curvature_pressure_boost" in resolved:
        coords = np.array([(pt["x"], pt["y"]) for pt in points], dtype=float)
        k = np.minimum(_menger_curvature_per_vertex(coords), .25) / .25
        if not len(k) or np.ptp(k) < 1e-8:
            skipped["curvature_pressure_boost"] = "NO_CURVATURE_VARIATION"
            resolved.pop("curvature_pressure_boost")
        else:
            gain = np.clip(1. + resolved["curvature_pressure_boost"] * (k - k.mean()), .9, 1.1)
            points = [{**pt, "pressure": min(.98, pt["pressure"] * float(g))} for pt, g in zip(points, gain)]
    updated = {**match, "motor_inputs": resolved, "motor_skipped": skipped}
    stroke = replace(stroke, points=points, provenance_params={**stroke.provenance_params, "priority_match": updated})
    return stroke, resolved.get("entry_taper", entry), resolved.get("exit_taper", exit_), resolved.get("apex_slowdown", apex)


def _ke_binding_order(item: tuple[str, dict[str, Any]]) -> tuple:
    """Broad scopes bind first. Break equal scope sizes by numeric version then name."""
    name, model = item
    rule = model["rule"]
    objects, stages = rule["object_types"], rule["stages"]
    version = re.search(r"__(\d+)\.(\d+)\.(\d+)", name)
    semver = tuple(map(int, version.groups())) if version else (0, 0, 0)
    return (
        -math.inf if "any" in objects else -len(objects),
        -math.inf if stages.intersection({"any", "multi_stage"}) else -len(stages),
        semver, name,
    )


def _load_dkh_ke_profiles(
    hub: DrawingKnowledgeHub | None,
    knowledge_root: Path,
    disabled_ke_models: set[str] | None = None,
    *,
    release_id: str | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load verified K-E execution skills (both NPZ arrays and JSON params/observability) with allow_pickle=False."""
    disabled = disabled_ke_models or set()
    mp_dir = knowledge_root / "execution" / "motor_profiles"
    loaded_models: dict[str, dict[str, Any]] = {}
    telemetry: dict[str, dict[str, Any]] = {}
    if not mp_dir.exists():
        return loaded_models, telemetry

    npz_sha_counts: dict[str, int] = {}
    npz_shas: dict[str, str] = {}
    for npz_p in sorted(mp_dir.glob("*.npz")):
        h = hashlib.sha256(npz_p.read_bytes()).hexdigest()
        npz_shas[npz_p.name] = h
        npz_sha_counts[h] = npz_sha_counts.get(h, 0) + 1

    for npz_p in sorted(mp_dir.glob("*.npz")):
        name = npz_p.name
        rule = KE_MODEL_RULES.get(name, {"object_types": {"unknown"}, "stages": {"lineart"}, "operator": "EXPRESSIVE_STROKE"})
        if name in disabled:
            telemetry[name] = {
                "loaded": False,
                "bound": False,
                "applicable": False,
                "consumed": False,
                "verify_reason": "DISABLED_BY_INTERVENTION",
                "disabled_by_ablation": True,
                "bound_operator": rule["operator"],
                "object_types": sorted(rule["object_types"]),
                "stages": sorted(rule["stages"]),
                "applied_params": [],
                "triggered_count": 0,
                "applied_strokes": 0,
                "status": "DISABLED_BY_INTERVENTION",
            }
            continue
        verify_reason = "NO_HUB"
        arr: dict[str, np.ndarray] | None = None
        skill_doc: dict[str, Any] = {}
        if hub is not None:
            if "__" in npz_p.stem:
                sid, ver = npz_p.stem.split("__", 1)
                if hasattr(hub, "load_verified_ke_skill"):
                    arr, doc, verify_reason = hub.load_verified_ke_skill(sid, ver, release_id=release_id)
                    skill_doc = doc or {}
                else:
                    loaded = hub.load_verified_npz(sid, ver, release_id=release_id)
                    arr, verify_reason = loaded if isinstance(loaded, tuple) else (loaded, "OK" if loaded is not None else "INVALID_MODEL")
            else:
                arr = None
                verify_reason = "UNINDEXED_NPZ_FILENAME"
            if arr is None:
                telemetry[name] = {
                    "loaded": False,
                    "bound": False,
                    "applicable": False,
                    "consumed": False,
                    "verify_reason": verify_reason,
                    "bound_operator": rule["operator"],
                    "object_types": sorted(rule["object_types"]),
                    "stages": sorted(rule["stages"]),
                    "applied_params": [],
                    "triggered_count": 0,
                    "applied_strokes": 0,
                    "status": "REJECTED_UNVERIFIED",
                }
                continue
        else:
            with np.load(npz_p, allow_pickle=False) as raw_data:
                arr = {k: raw_data[k].copy() for k in raw_data.files}

        # Legacy filenames provide operator adapters, never permission to
        # broaden a verified document's objects or stages.
        doc_op = skill_doc.get("operator")
        if skill_doc:
            def scope_set(field: str) -> set[str]:
                values = skill_doc.get(field)
                if not isinstance(values, list) or not all(isinstance(v, str) and v.strip() for v in values):
                    return set()
                return set(values)

            bound_op = doc_op if isinstance(doc_op, str) else ""
            if name in KE_MODEL_RULES:
                bound_op = _LEGACY_MOTOR_ADAPTERS.get(bound_op, bound_op)
            if "ERASER_CORRECT" in name.upper() and bound_op in ("EXPRESSIVE_STROKE", "MOTOR_BIOMECHANICS"):
                bound_op = "ERASER_CORRECT"
            rule = {"object_types": scope_set("applicable_objects"), "stages": scope_set("applicable_stages"),
                    "operator": bound_op or ""}

        declared_params = skill_doc.get("params", {})
        observability = skill_doc.get("observability") or {}
        evidence = skill_doc.get("evidence_ids", [{"source": f"npz:{npz_shas[name]}"}])
        from src.distillation.knowledge_compiler import compile_artist_skill_ir
        skill_ir_res = compile_artist_skill_ir({
            "skill_id": str(skill_doc.get("id") or npz_p.stem),
            "status": str(skill_doc.get("status") or "candidate").lower(),
            "scope": {
                "region": sorted(rule["object_types"])[0] if rule["object_types"] else "",
                "medium": str(skill_doc.get("medium") or "pencil"),
            },
            "trigger": {"phase": sorted(rule["stages"])[0] if rule["stages"] else ""},
            "operator": rule["operator"],
            "parameters": declared_params,
            "evidence": evidence,
        })
        if not isinstance(observability, dict):
            skill_ir_res["ok"] = False
            skill_ir_res["errors"].append({"code": "INVALID_OBSERVABILITY"})
        if not skill_ir_res.get("ok"):
            err_items = [
                str(e.get("message") or e) if isinstance(e, dict) else str(e)
                for e in (skill_ir_res.get("errors") or [])
            ]
            telemetry[name] = {
                "loaded": False,
                "bound": False,
                "applicable": False,
                "consumed": False,
                "verify_reason": f"SKILL_IR_COMPILE_FAILED:{'; '.join(err_items)}",
                "bound_operator": rule["operator"],
                "object_types": sorted(rule["object_types"]),
                "stages": sorted(rule["stages"]),
                "applied_params": [],
                "triggered_count": 0,
                "applied_strokes": 0,
                "status": "REJECTED_INVALID_SKILL_IR",
            }
            continue
        compiled_params = dict((skill_ir_res.get("compiled") or {}).get("parameters") or declared_params)
        orient = arr.get("orientation_8bin")
        dom_angle = None if observability.get("visible_orientation_observed") is False else axial_mode_center_deg(orient)
        angle_source = "observed_npz:orientation_8bin->dominant_angle_deg" if dom_angle is not None else None
        if dom_angle is None and compiled_params.get("preferred_axial_deg") is not None:
            dom_angle = float(compiled_params["preferred_axial_deg"])
            angle_source = "declared_skill_param:preferred_axial_deg"
        taper = arr.get("taper_pair")
        entry_taper = float(taper[0]) if taper is not None and len(taper) >= 2 else (
            float(compiled_params["entry_taper"]) if compiled_params.get("entry_taper") is not None else None
        )
        exit_taper = float(taper[1]) if taper is not None and len(taper) >= 2 else (
            float(compiled_params["exit_taper"]) if compiled_params.get("exit_taper") is not None else None
        )
        taper_source = "observed_npz" if (taper is not None and len(taper) >= 2) else (
            "declared_skill_param" if (entry_taper is not None or exit_taper is not None) else None
        )
        # Older D06 archives expanded a global scalar (or a default) into synthetic quantiles.
        quantile_source = ("legacy_global_proxy" if observability.get("algo_version") == "v3.1-d06-knowledge-graph-compiler"
                           else "observed_npz")
        dq = None if observability.get("visible_darkness_observed") is False else arr.get("darkness_quantiles")
        mean_dark = float(np.median(dq)) if dq is not None and len(dq) > 0 else None
        wq = None if observability.get("visible_width_observed") is False else arr.get("width_quantiles")
        med_w = float(np.median(wq)) if wq is not None and len(wq) > 0 else None
        sha = npz_shas.get(name, "")
        shared_prior = npz_sha_counts.get(sha, 1) > 1

        loaded_models[name] = {
            "path": str(npz_p),
            "verified_steps": skill_doc if skill_doc.get("steps") and verify_reason == "OK" else None,
            "rule": rule,
            "npz_sha256": sha,
            "shared_npz_prior": shared_prior,
            "declared_params": compiled_params,
            "observability": observability,
            "dominant_angle_deg": dom_angle,
            "angle_source": angle_source,
            "entry_taper": entry_taper,
            "exit_taper": exit_taper,
            "taper_source": taper_source,
            "median_darkness": mean_dark,
            "median_width": med_w,
            "quantile_source": quantile_source,
            "apex_slowdown": float(compiled_params["apex_slowdown"]) if compiled_params.get("apex_slowdown") is not None else None,
            "corner_split_deg": float(compiled_params["corner_split_deg"]) if compiled_params.get("corner_split_deg") is not None else None,
            "power_law_beta": float(compiled_params["power_law_beta"]) if compiled_params.get("power_law_beta") is not None else None,
            "accent_passes": int(compiled_params["accent_passes"]) if compiled_params.get("accent_passes") is not None else None,
            "min_darkness_gate": float(compiled_params["min_darkness_gate"]) if compiled_params.get("min_darkness_gate") is not None else None,
            "burst_size": int(compiled_params["burst_size"]) if compiled_params.get("burst_size") is not None else None,
            "focal_weight_boost": float(compiled_params["focal_weight_boost"]) if compiled_params.get("focal_weight_boost") is not None else None,
        }
        telemetry[name] = {
            "loaded": True,
            "bound": True,
            "applicable": False,
            "consumed": False,
            "verify_reason": verify_reason,
            "npz_sha256": sha[:16],
            "shared_npz_prior": shared_prior,
            "has_declared_params": bool(declared_params),
            "declared_operator": doc_op,
            "scope_source": "skill_document" if skill_doc else "legacy_registry",
            "evidence_source": "declared_ids" if "evidence_ids" in skill_doc else "npz_only",
            "quantile_source": quantile_source,
            "observability": observability,
            "bound_operator": rule["operator"],
            "object_types": sorted(rule["object_types"]),
            "stages": sorted(rule["stages"]),
            "applied_params": [],
            "triggered_count": 0,
            "applied_strokes": 0,
            "status": "NOT_APPLICABLE",
        }
    return loaded_models, telemetry


def _bind_legacy_video_priors(
    registry: KnowledgeRegistry, models: dict[str, dict[str, Any]], skills_path: Path, profile_path: Path,
) -> None:
    """Allow local step metadata only for verified, non-ablated DKH members."""
    verified = {doc["id"]: doc for model in models.values() if (doc := model.get("verified_steps"))}
    if not verified or not skills_path.is_file():
        return
    before = set(registry.rules)
    registry.register_video_skills(skills_path, verified_skills=verified)
    active = {f"KE_{rid.split('::', 1)[0]}" for rid in set(registry.rules) - before}
    if active and profile_path.is_file():
        profile = load_artist_profile(profile_path)
        if {verified[sid].get("artist_id") for sid in active} == {profile.artist_id}:
            registry.set_artist_profile(profile)


def _summarize_native_contacts(receipts: list[dict[str, Any]]) -> dict[str, int]:
    """Dispatched X11 contacts, including actions later rolled back."""
    counts = [stroke["down_count"] for batch in receipts for stroke in batch["stylus_timing"].values()]
    return {
        "stroke_receipts": len(counts),
        "contact_pairs": sum(counts),
        "multi_contact_strokes": sum(count > 1 for count in counts),
        "additional_contacts": sum(counts) - len(counts),
    }


def _summarize_native_deadline_timing(receipts: list[dict[str, Any]]) -> dict[str, Any]:
    errors = [
        stroke["elapsed_ms"] - stroke["scheduled_last_move_ms"]
        for batch in receipts for stroke in batch["stylus_timing"].values()
        if stroke.get("timing_mode") == "stroke_deadlines"
    ]
    if not errors:
        return {"stroke_receipts": 0}
    return {
        "stroke_receipts": len(errors),
        "median_signed_error_ms": round(float(np.median(errors)), 2),
        "p95_absolute_error_ms": round(float(np.percentile(np.abs(errors), 95)), 2),
    }


def _summarize_native_selection_timing(receipts: list[dict[str, Any]]) -> dict[str, Any]:
    timings = [(batch["ink_selection_apply_ms"], batch["ink_selection_clear_ms"])
               for batch in receipts if "ink_selection_sha256" in batch]
    if not timings:
        return {"batches": 0}
    apply, clear = np.asarray(timings).T
    return {
        "batches": len(timings),
        "apply_p50_ms": round(float(np.median(apply)), 2),
        "clear_p50_ms": round(float(np.median(clear)), 2),
        "total_p95_ms": round(float(np.percentile(apply + clear, 95)), 2),
    }


def _reconcile_ke_execution(telemetry: dict[str, dict[str, Any]], run: dict[str, Any]) -> None:
    """Promote synthesis telemetry to application only for retained acknowledged actions."""
    for batch in run["batch_generation_log"]:
        for name, count in batch.get("ke_dispatched_strokes", {}).items():
            if name in telemetry:
                info = telemetry[name]
                info["dispatched_strokes"] = info.get("dispatched_strokes", 0) + count
    for action in run["executed_actions"]:
        for name, tags in action.get("provenance_params", {}).get("ke_parameter_sources", {}).items():
            if name in telemetry and tags:
                info = telemetry[name]
                info["consumed"] = True
                info["applied_strokes"] += 1
                info["applied_params"] = sorted(set(info["applied_params"]).union(tags))
                info["status"] = "APPLIED"


def _validate_cached_ownership(objects: list[dict], primitives: list[dict]) -> None:
    """Cross-check direct geometry IDs and the eye slot's child aggregation."""
    direct: dict[str, set[str]] = {}
    children: dict[str, list[str]] = {}
    for obj in objects:
        oid = obj.get("object_id")
        if not isinstance(oid, str) or not oid or oid in direct:
            raise ValueError("Analysis cache has missing or duplicate object IDs")
        direct[oid] = set()
        if obj.get("parent_id"):
            children.setdefault(obj["parent_id"], []).append(oid)
    if not direct:
        raise ValueError("Analysis cache lacks artwork objects")
    for prim in primitives:
        if prim.get("object_id") not in direct:
            raise ValueError("Analysis cache M1/M2 stroke ownership mismatch")
        direct[prim["object_id"]].add(prim["stroke_id"])
    for obj in objects:
        oid = obj["object_id"]
        strokes = obj.get("stroke_ids")
        if not isinstance(strokes, list) or not all(isinstance(s, str) for s in strokes):
            raise ValueError("Analysis cache lacks M1/M2 stroke ownership")
        expected = direct[oid].copy()
        # Mirror _build_structured_slots: no slot without direct primitives.
        if expected and obj.get("object_type") in {"eye", "iris_pupil"}:
            for child in children.get(oid, ()):
                expected.update(direct[child])
        if len(strokes) != len(expected) or set(strokes) != expected:
            raise ValueError("Analysis cache M1/M2 stroke ownership mismatch")


def _load_reference_geometry(
    reference: Path,
    analysis_dir: Path,
    *,
    image_size: tuple[int, int],
    generate: bool,
    reference_scope: str = "auto",
    allow_legacy_unverified_masks: bool = False,
    geometry_metadata: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    expected_hash = hashlib.sha256(reference.read_bytes()).hexdigest()

    def load(directory: Path) -> list[dict[str, Any]]:
        artwork_bytes = (directory / "artwork_ir.json").read_bytes()
        artwork = json.loads(artwork_bytes)
        from src.stroke_graph.topology import OWNERSHIP_MODEL_VERSION, RIBBON_MODEL_VERSION, RIDGE_MODEL_VERSION

        graph_bytes = (directory / "stroke_graph.json").read_bytes()
        graph = json.loads(graph_bytes)
        for artifact in (artwork, graph):
            if (artifact.get("source_sha256") != expected_hash or artifact.get("schema_version") != "1.0"
                    or artifact.get("coordinate_space") != "canvas_px"):
                raise ValueError(f"Analysis cache source, schema, or coordinates mismatch: {directory}")
        canvas = artwork.get("canvas", {})
        if (canvas.get("width_px"), canvas.get("height_px")) != image_size or graph.get("job_id") != artwork.get("job_id"):
            raise ValueError(f"Analysis cache canvas or job mismatch: {directory}")
        primitives = graph.get("primitives")
        if not isinstance(primitives, list):
            raise ValueError(f"Analysis cache lacks primitives: {directory}")
        ids = [p.get("stroke_id") for p in primitives]
        if any(not isinstance(sid, str) or not sid for sid in ids) or len(ids) != len(set(ids)):
            raise ValueError(f"Analysis cache has missing or duplicate geometry IDs: {directory}")
        _validate_cached_ownership(artwork["objects"], primitives)
        mask_manifest_p = directory / "mask_manifest.json"
        provenance_version = None
        if not mask_manifest_p.exists():
            if not allow_legacy_unverified_masks or reference_scope != "auto":
                raise ValueError(
                    f"Analysis cache missing mask_manifest.json (unverified masks rejected; regenerate M1 or pass allow_legacy_unverified_masks=True): {directory}"
                )
        else:
            mman = json.loads(mask_manifest_p.read_text(encoding="utf-8"))
            provenance_version = mman.get("semantic_provenance_version")
            if mman.get("source_sha256") != expected_hash or mman.get("algo_version") != "m1_m2_v2":
                raise ValueError(f"Analysis cache mask manifest source or version mismatch: {directory}")
            if mman.get("roi_hint", "auto") != reference_scope:
                raise ValueError(f"Analysis cache reference scope mismatch: {directory}")
            required_masks = ("lineart_mul.png", "shading_mul.png", "highlight_guard_mask.png")
            masks_dict = mman.get("masks") or {}
            for fname in required_masks:
                exp_msha = masks_dict.get(fname)
                mp = directory / fname
                if not exp_msha or not mp.exists() or hashlib.sha256(mp.read_bytes()).hexdigest() != exp_msha:
                    raise ValueError(f"Analysis cache mask SHA-256 missing or mismatch for {fname}: {directory}")
        ribbon_version = (graph.get("stats") or {}).get("ribbon_model_version", "UNKNOWN")
        if ribbon_version == RIBBON_MODEL_VERSION:
            medial_ids = {p["stroke_id"] for p in primitives if p.get("ribbon_kind") == "medial"}
            for primitive in primitives:
                if primitive.get("ribbon_kind") == "restroke_ribbon":
                    parent = primitive.get("ribbon_parent_id")
                    if not isinstance(parent, str) or parent not in medial_ids:
                        raise ValueError("Invalid M2 ribbon parent")
                elif "ribbon_parent_id" in primitive:
                    raise ValueError("Unexpected M2 ribbon parent")
        if generate and ribbon_version != RIBBON_MODEL_VERSION:
            raise ValueError("Stale M2 ribbon model. Use a fresh output directory or explicitly supply historical analysis_dir.")
        ownership_version = (graph.get("stats") or {}).get("ownership_model_version", "UNKNOWN")
        if generate and ownership_version != OWNERSHIP_MODEL_VERSION:
            raise ValueError("Stale M2 ownership model. Use a fresh output directory or explicit analysis_dir.")
        ridge_version = (graph.get("stats") or {}).get("ridge_model_version", "UNKNOWN")
        if generate and ridge_version != RIDGE_MODEL_VERSION:
            raise ValueError("Stale M2 ridge model. Use a fresh output directory or explicit analysis_dir.")
        current_provenance = type(provenance_version) is int and provenance_version == 1
        if generate and not current_provenance:
            raise ValueError("Stale M1 semantic provenance. Use a fresh output directory or explicit analysis_dir.")
        if geometry_metadata is not None:
            geometry_metadata.update({
                "graph_sha256": hashlib.sha256(graph_bytes).hexdigest(),
                "artwork_sha256": hashlib.sha256(artwork_bytes).hexdigest(),
                "semantic_provenance_version": provenance_version,
                "current_semantic_provenance": current_provenance,
                "ridge_model_version": ridge_version,
                "current_ridge_model": ridge_version == RIDGE_MODEL_VERSION,
                "ownership_model_version": ownership_version,
                "current_ownership_model": ownership_version == OWNERSHIP_MODEL_VERSION,
                "ribbon_model_version": ribbon_version,
                "current_ribbon_model": ribbon_version == RIBBON_MODEL_VERSION,
                "explicit_analysis": not generate,
            })
        return primitives

    if analysis_dir.exists() or not generate:
        return load(analysis_dir)
    from src.m1_decomposer import decompose_artwork
    from src.m2_vectorizer_py import extract_stroke_graph

    with tempfile.TemporaryDirectory(prefix=".analyze-", dir=analysis_dir.parent) as temp:
        staged = Path(temp) / "analysis"
        decompose_artwork(reference, staged, job_id=f"v2_{expected_hash[:16]}", roi_hint=reference_scope)
        extract_stroke_graph(staged, staged)
        primitives = load(staged)
        try:
            staged.rename(analysis_dir)
        except OSError:
            if not analysis_dir.is_dir():
                raise
            return load(analysis_dir)
        return primitives


def _build_authoritative_tasks_from_ir(
    ir: dict[str, Any],
    vam_dict: dict[str, Any],
    scene: Any,
    state: Any,
    *,
    max_batch_strokes: int,
    coverage: dict[str, Any],
) -> list[DrawingTask]:
    """Translate compiled L2 PDL IR tasks into authoritative DrawingTasks bound to scene.objects."""
    vam_regions = vam_dict.get("regions") or {}
    scene_by_id = {o.object_id: o for o in scene.objects}
    auth_tasks: list[DrawingTask] = []
    priority = {rid: idx for idx, rid in enumerate(ir.get("priority_region_ids", []))}
    for t in ir.get("tasks", []):
        tid = str(t["id"])
        rrefs = t.get("region_refs") or []
        if len(rrefs) != 1:
            raise ValueError(f"CAPABILITY_GAP: task {tid} requires exactly one execution region")
        rid = str(rrefs[0]["id"])
        rinfo = vam_regions.get(rid) or {}
        oid = rinfo.get("source_object_id")
        sobj = scene_by_id.get(oid)
        stg = str(t.get("stage", "lineart"))
        if sobj is not None:
            object_type = sobj.object_type
            primitives = coverage["by_region"][oid]
            if object_type != rinfo.get("semantic_type"):
                raise ValueError(f"CAPABILITY_GAP: semantic binding changed for {rid}")
        elif oid in coverage["residual_clusters"] and rinfo.get("semantic_type") == "UNKNOWN_RESIDUAL":
            object_type = "residual_cluster"
            primitives = coverage["residual_clusters"][oid]
            if stg not in {"lineart", "shading_wash"}:
                raise ValueError(f"CAPABILITY_GAP: {tid} requests structure without reference anchors")
        else:
            raise ValueError(f"CAPABILITY_GAP: {tid} cannot bind {rid} to {oid}")
        if {p["stroke_id"] for p in primitives} != set(rinfo.get("geometry_ids") or []):
            raise ValueError(f"CAPABILITY_GAP: geometry binding changed for {rid}")
        pred = {"min_coverage": 0.0, "max_residual_mae": 1.0} if stg == "structure_draft" else (
            {"min_coverage": 0.35, "max_residual_mae": 0.28} if stg == "lineart" else {"min_coverage": 0.25, "max_residual_mae": 0.32}
        )
        auth_tasks.append(
            DrawingTask(
                task_id=tid,
                goal=str(t.get("goal_id", f"{stg}_{oid}")),
                region_id=oid,
                object_type=object_type,
                stage=stg,
                dependencies=[str(d) for d in (t.get("depends_on") or [])],
                preconditions=["pdl_compiled"],
                completion_predicate=pred,
                max_retries=3,
                max_batch_strokes=max_batch_strokes,
                state_revision=state.revision,
                pdl={**t, "priority_rank": priority.get(rid), "binding_region_id": rid,
                     "binding_revision": rrefs[0].get("revision")},
            )
        )

    coordination = ir.get("coordination") or {}
    anchors = {task.region_id: task.task_id for task in auth_tasks
               if task.task_id in coordination.get("anchor_task_ids", [])}
    valid_tids = {task.task_id for task in auth_tasks}
    for task in auth_tasks:
        if task.task_id in task.dependencies or set(task.dependencies) - valid_tids:
            raise ValueError(f"CAPABILITY_GAP: unresolved dependencies for {task.task_id}")

    # Preserve measured geometry for stages the semantic plan left open.
    bound = {(task.region_id, task.stage): task.task_id for task in auth_tasks}
    for rid, region in vam_regions.items():
        oid = region["source_object_id"]
        primitives = coverage["by_region"].get(oid, coverage["residual_clusters"].get(oid, []))
        object_type = scene_by_id[oid].object_type if oid in scene_by_id else "residual_cluster"
        roles = {primitive.get("role", "primary_contour") for primitive in primitives}
        for stage, stage_roles in (
            ("lineart", {"primary_contour", "secondary_detail"}),
            ("shading_wash", {"hatching_shade", "color_wash", "solid_fill"}),
        ):
            if (oid, stage) in bound or not roles & stage_roles:
                continue
            task_id = f"T_reference_{stage}_{oid}"
            previous = bound.get((oid, "lineart")) if stage == "shading_wash" else None
            dependencies = [previous] if previous else []
            if stage == "shading_wash" and oid in anchors:
                required = (coordination["anchor_task_ids"] if coordination["mode"] == "anchors_first"
                            else [anchors[oid]])
                dependencies = list(dict.fromkeys([*dependencies, *required]))
            triggers = (
                [{"predicate": "excess_darkness", "action": "LOCAL_TONE_CORRECTION", "max_retries": 2},
                 {"predicate": "low_contour_f1", "action": "RE_FIT_CURVE", "max_retries": 1}]
                if stage == "lineart"
                else [{"predicate": "excess_darkness", "action": "LOCAL_TONE_CORRECTION", "max_retries": 2}]
            )
            auth_tasks.append(DrawingTask(
                task_id, "Conserve measured reference geometry", oid, object_type, stage,
                dependencies, ["reference_geometry_bound"],
                {"min_coverage": .35 if stage == "lineart" else .25, "max_residual_mae": .28},
                max_batch_strokes=max_batch_strokes, state_revision=state.revision,
                pdl={"authority": "DELEGATED", "origin": "reference_preservation",
                     "binding_region_id": rid, "binding_revision": region["revision"],
                     "correction_triggers": triggers},
            ))
            bound[(oid, stage)] = task_id
    return auth_tasks


def run_v2_llm_guided_production(
    *,
    image_path: str | Path,
    analysis_dir: str | Path | None = None,
    out_dir: str | Path,
    planner_mode: str = "economy",
    strategy_override: str | None = None,
    cached_plan_path: str | Path | None = None,
    release_id: str | None = "rel_v2_2_real_video_distilled",
    use_cognitive_knowledge: bool = True,
    use_execution_knowledge: bool = True,
    enabled_bionic_ops: set[str] | None = None,
    disabled_ke_models: set[str] | None = None,
    backend: str = "cpu",
    record_video: bool = False,
    strict_api: bool = False,
    l1_request_limit: int | None = None,
    http_attempt_limit: int | None = None,
    l1_rescue_limit: int = 2,
    reserved_replan_requests: int = 0,
    phase_review: bool = False,
    review_frozen_plan: bool = False,
    freeze_grounding: bool = False,
    runtime_rescue: bool = True,
    stage_aware_rollback: bool = False,
    ribbon_feedback: bool = False,
    separate_ink_passes: bool = False,
    rank_cognitive_retrieval: bool = False,
    contextual_kc: bool = False,
    enable_priority_rules: bool = False,
    arc_length_taper: bool = False,
    local_curvature_window_px: float | None = None,
    motor_pixel_scale: float | None = None,
    local_pressure_search: bool = False,
    local_width_search: bool = False,
    fine_dab_integral: bool = False,
    hb_nib_calibration: bool = False,
    hb_ink_limit: bool = False,
    defer_geometry_conflicts: bool = False,
    reference_scope: str = "auto",
    profile_run: bool = False,
    split: str = "dev",
    max_batch_strokes: int = 64,
    knowledge_root: str | Path | None = None,
    mid_run_hook: Any | None = None,
) -> dict[str, Any]:
    """Execute complete V2.0-R2 `llm_guided` production pipeline (CPU or real Krita 5.1.5)."""
    if review_frozen_plan and not (planner_mode in {"economy", "quality"} and phase_review
                                   and cached_plan_path and not strict_api and not runtime_rescue):
        raise ValueError("Frozen review requires a cached initial contract and only live phase review")
    if enable_priority_rules and not (use_cognitive_knowledge and use_execution_knowledge and release_id):
        raise ValueError("Priority rules require K-C and K-E from an active release")
    live = planner_mode in {"economy", "quality"}
    if l1_request_limit is not None and (not live or type(l1_request_limit) is not int
                                         or l1_request_limit not in (3, 6, 10, 20, 40)):
        raise ValueError("Invalid live L1 request limit")
    if any(type(n) is not int or n < 0 for n in (l1_rescue_limit, reserved_replan_requests)):
        raise ValueError("Invalid L1 rescue quota")
    max_l1_replans = l1_rescue_limit if runtime_rescue else 0
    total = l1_request_limit or CognitiveDrawingPlanner.MODE_BUDGETS.get(planner_mode, 3)
    if http_attempt_limit is not None and not live:
        raise ValueError("HTTP attempt limit requires live planning")
    http_budget = RelayAttemptBudget(total, http_attempt_limit) if http_attempt_limit is not None else None
    reserved = reserved_replan_requests + int(phase_review)
    if reserved and (not live or reserved >= total):
        raise ValueError("Runtime reservations require a live planner and at least one initial request")
    report_budget = live or l1_rescue_limit != 2

    def budget_snapshot():
        return {**planner.request_budget(), **(http_budget.snapshot() if http_budget else {}),
                "rescue_attempt_limit": max_l1_replans,
                "total_limit": total, "planner_limit": planner.max_requests,
                "grounding_requests_used": grounding_count,
                "total_used": grounding_count + planner.requests_used,
                "grounding_relay": vlm_grounding_meta.get("relay")}

    if reference_scope not in {"auto", "full_scene", "eye_crop", "hair_clump_crop", "geometry_only"}:
        raise ValueError("Invalid reference scope")
    if reserved_replan_requests > max_l1_replans:
        raise ValueError(f"Cannot reserve more than {max_l1_replans} runtime replans")
    if hb_nib_calibration and hb_ink_limit:
        raise ValueError("Select only one HB calibration mode")
    if (hb_nib_calibration or hb_ink_limit) and backend != "krita":
        raise ValueError("HB nib calibration requires Krita")
    if fine_dab_integral and backend != "cpu":
        raise ValueError("Integral fine dabs require CPU")
    if (local_pressure_search or local_width_search) and backend != "cpu":
        raise ValueError("Local brush search is calibrated only for CPU")
    if motor_pixel_scale is not None:
        if not math.isfinite(motor_pixel_scale) or motor_pixel_scale <= 0:
            raise ValueError("motor_pixel_scale must be finite and positive")
        if not use_execution_knowledge or local_curvature_window_px is None:
            raise ValueError("Measured timing requires execution knowledge and a curvature window")
    if local_curvature_window_px is not None and (
        not math.isfinite(local_curvature_window_px) or local_curvature_window_px < 1.
    ):
        raise ValueError("The local curvature window must be finite and at least one pixel")
    t0 = time.monotonic()
    stage_timings: dict[str, float] = {}
    stage_started = t0

    def finish_profile_stage(stage: str) -> None:
        nonlocal stage_started
        if profile_run:
            now = time.monotonic()
            stage_timings[stage] = round(now - stage_started, 6)
            stage_started = now

    ref_p = Path(image_path)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    bgr = cv2.imread(str(ref_p), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read reference image: {ref_p}")
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    td = np.clip(1.0 - gray / max(120.0, float(np.percentile(gray, 96))), 0.0, 1.0)

    analysis_path = Path(analysis_dir) if analysis_dir else out_p / "analysis"
    geometry_metadata = {}
    m2_prims = _load_reference_geometry(
        ref_p, analysis_path,
        image_size=(w, h), generate=analysis_dir is None, reference_scope=reference_scope,
        geometry_metadata=geometry_metadata,
    )
    ribbon_feedback = ribbon_feedback or separate_ink_passes
    if ribbon_feedback and not geometry_metadata["current_ribbon_model"]:
        raise ValueError("Ribbon feedback requires current M2 ribbon parents. Regenerate analysis.")
    if not ribbon_feedback:
        # Keep the graph and its provenance intact on disk. The baseline
        # planner must retain the original fusion and nearest-path policy.
        m2_prims = [{k: v for k, v in p.items() if k != "ribbon_parent_id"}
                    if "ribbon_parent_id" in p else p for p in m2_prims]
    if defer_geometry_conflicts and not geometry_metadata["current_semantic_provenance"]:
        raise ValueError("Conflict deferral requires current M1 semantic provenance. Regenerate analysis.")
    masks = {key: cv2.imread(str(analysis_path / name), cv2.IMREAD_GRAYSCALE)
             for key, name in {"line": "lineart_mul.png", "shade": "shading_mul.png",
                               "highlights": "highlight_guard_mask.png"}.items()}
    if any(mask is None or mask.shape != (h, w) for mask in masks.values()):
        raise ValueError(f"Missing or mismatched M1 reference layer: {analysis_path}")
    reference_evidence = {
        "line": 1.0 - masks["line"].astype(np.float32) / 255.0,
        "shade": 1.0 - masks["shade"].astype(np.float32) / 255.0,
        "highlights": masks["highlights"] > 0,
    }
    finish_profile_stage("input_and_m1_m2")
    scene = parse_reference_scene(bgr, image_id=ref_p.stem, reference_scope=reference_scope)
    artwork_bytes = (analysis_path / "artwork_ir.json").read_bytes()
    if hashlib.sha256(artwork_bytes).hexdigest() != geometry_metadata["artwork_sha256"]:
        raise ValueError("Artwork IR changed after geometry validation")
    artwork_objects = json.loads(artwork_bytes)["objects"]
    bind_measured_facial_features(scene, artwork_objects, m2_prims)
    vlm_grounding_meta: dict[str, Any] = {"used_vlm_grounding": False}
    if freeze_grounding:
        vlm_grounding_meta["reason"] = "FROZEN_GEOMETRY_CONTROL"
    elif reference_scope == "geometry_only":
        vlm_grounding_meta["reason"] = "GEOMETRY_ONLY_SCOPE"
    elif live and total - reserved <= 1:
        vlm_grounding_meta["reason"] = "RESERVED_FOR_INITIAL_AND_RUNTIME"
    elif live and not cached_plan_path:
        from src.v2.vam import refine_scene_with_vlm_grounding
        scene, vlm_grounding_meta = refine_scene_with_vlm_grounding(
            ref_p, bgr, scene, mode=planner_mode, **({"http_budget": http_budget} if http_budget else {}))
    grounding_count = int("relay" in vlm_grounding_meta)
    coverage = conserve_reference_geometry(scene, m2_prims, require_contained_geometry=True,
                                            artwork_objects=artwork_objects, defer_conflicts=defer_geometry_conflicts)
    if not coverage["conservation_verified"]:
        raise RuntimeError("Reference assignment lost geometry")
    geometry_metadata["ownership_conflicts"] = len(coverage["ownership_conflicts"])
    geometry_metadata["defer_geometry_conflicts"] = defer_geometry_conflicts

    # 1. Build VAM (P02) from the same SceneGraph and geometry binding L3 consumes.
    vam, _ = build_visual_anchor_map(bgr, scene=scene, coverage=coverage)
    som_path = out_p / "vam_som_overview.png"
    render_som_overview(bgr, vam, out_path=som_path)
    vam_dict = vam.to_dict()
    vam_dict["reference_scope"] = reference_scope
    vam_dict["reference_geometry"] = geometry_metadata
    vam_dict["vlm_grounding_meta"] = vlm_grounding_meta
    (out_p / "vam.json").write_text(json.dumps(vam_dict, indent=2, ensure_ascii=False), encoding="utf-8")
    finish_profile_stage("scene_and_vam")

    # 2. L1 Cognitive Planner (Live Multimodal Relay API + K-C) + L2 PDL Strict Compiler
    k_root = Path(knowledge_root) if knowledge_root else (REPO_ROOT / "knowledge")
    hub = DrawingKnowledgeHub(root=k_root) if (use_cognitive_knowledge or use_execution_knowledge) else None
    planner = CognitiveDrawingPlanner(
        (hub if use_cognitive_knowledge else None),
        release_id=release_id,
        use_cognitive_knowledge=use_cognitive_knowledge,
        mode=planner_mode,
        max_requests=total - grounding_count if live else None, http_budget=http_budget,
        reserved_replan_requests=reserved_replan_requests,
        reserve_phase_review=phase_review,
        rank_cognitive_retrieval=rank_cognitive_retrieval,
        contextual_kc=contextual_kc, enable_priority_rules=enable_priority_rules,
        backend=backend,
    )
    initial_planner = planner
    if review_frozen_plan:
        initial_planner = CognitiveDrawingPlanner(
            hub if use_cognitive_knowledge else None, release_id=release_id,
            use_cognitive_knowledge=use_cognitive_knowledge, mode="cached_plan", backend=backend,
            enable_priority_rules=enable_priority_rules)
    plan_res = initial_planner.generate_and_compile_plan(
        vam,
        strategy_override=strategy_override,
        cached_plan_path=cached_plan_path,
        image_path=ref_p,
        som_image_path=som_path,
        strict_api=strict_api,
    )
    plan_res["reference_scope"] = reference_scope
    if report_budget:
        plan_res["l1_request_budget"] = budget_snapshot()
    finish_profile_stage("l1_and_pdl")
    if profile_run and (not plan_res["ok"] or planner_mode == "plan_only"):
        plan_res["profile"] = {"stage_wall_s": stage_timings}
    (out_p / "l1_plan_and_compile.json").write_text(json.dumps(plan_res, indent=2, ensure_ascii=False), encoding="utf-8")
    if not plan_res["ok"]:
        return {"ok": False, "terminal_status": "PLAN_OR_COMPILE_FAILED", "plan_result": plan_res}
    if planner_mode == "plan_only":
        return {"ok": True, "terminal_status": "PLAN_ONLY_COMPLETED", "plan_result": plan_res, "wall_time_s": round(time.monotonic() - t0, 4)}

    ir = plan_res["ir"]
    include_draft = any(t["stage"] == "structure_draft" for t in ir["tasks"])
    if planner_mode == "cached_plan" or review_frozen_plan:
        if plan_res["contract"].get("vam_binding_hash") != vam.binding_hash():
            return {"ok": False, "terminal_status": "CACHED_PLAN_UNBOUND_VAM", "plan_result": plan_res}
        ir_rel = None if ir.get("knowledge_release_id") in (None, "", "none") else ir.get("knowledge_release_id")
        req_rel = None if release_id in (None, "", "none") else release_id
        if ir_rel not in {None, req_rel}:
            return {"ok": False, "terminal_status": "CACHED_PLAN_RELEASE_MISMATCH", "plan_result": plan_res}
    ir_hints = _extract_ir_task_hints(ir)

    # Load the selected release once, including deterministic parameter precedence.
    ke_models, ke_telemetry = (
        _load_dkh_ke_profiles(hub, k_root, disabled_ke_models=disabled_ke_models, release_id=release_id)
        if use_execution_knowledge
        else ({}, {})
    )
    ordered_ke = sorted(ke_models.items(), key=_ke_binding_order)
    from src.contracts import CONFIGS_DIR
    reg = KnowledgeRegistry()
    if use_execution_knowledge:
        for bp in (CONFIGS_DIR / "art_theory_priors_v1.json", CONFIGS_DIR / "local_book_priors.json"):
            try:
                if bp.exists():
                    reg.register_book_prior(bp)
            except OSError:
                continue
        _bind_legacy_video_priors(
            reg, ke_models, CONFIGS_DIR / "local_video_skills.json",
            REPO_ROOT / "local_data/artist_behavioral_profile.json",
        )

    bionic = FiveOperatorMotorEngine(enabled_operators=enabled_bionic_ops)
    hda_arbitration_log: list[dict[str, Any]] = []
    hda_seq = 0
    state = initialize_structure_state(scene, ref_darkness=td, revision=1, draft_layer_visible=include_draft)
    authoritative_tasks = _build_authoritative_tasks_from_ir(
        ir, vam_dict, scene, state, max_batch_strokes=max_batch_strokes, coverage=coverage,
    )

    def _in_loop_bionic_synthesizer(
        batch_strokes: list[StrokePlan],
        task: DrawingTask,
        k_params: dict[str, Any],
        hint: dict[str, Any],
    ) -> list[StrokePlan]:
        """Real IN-LOOP L3 bionic synthesis using loaded DKH K-E skills (NPZ + JSON params) + Runtime HDA arbitration."""
        nonlocal hda_seq
        if task.object_type == "residual_cluster":
            # Only retime delegated reference paths. Preserve corners, pressure and geometry.
            if local_curvature_window_px is None or "MOTOR_BIOMECHANICS" not in hint.get("skills", {}):
                return batch_strokes
            return [
                timed
                for stroke in batch_strokes
                for timed in bionic.apply_motor_biomechanics(
                    stroke, apex_slowdown=float(hint.get("apex_slowdown", 1.15)),
                    corner_split_deg=math.inf, local_curvature_window_px=local_curvature_window_px,
                )
            ]
        if not hint:
            # Inherit stage-appropriate skills for delegated reference_preservation semantic regions (AUD-04)
            if task.stage == "lineart":
                hint = {
                    "authority": "DELEGATED",
                    "skills": {"MOTOR_BIOMECHANICS": {}, "EXPRESSIVE_STROKE": {}},
                    "focal_weight": 0.90 if task.object_type in ("eye", "eyewear_glasses", "head") else 0.78,
                    "burst_size": 4,
                    "burst_pause_ms": 110.0,
                }
            elif task.stage == "shading_wash":
                hint = {
                    "authority": "DELEGATED",
                    "skills": {"VOLUMETRIC_HATCHING": {}},
                    "focal_weight": 0.78,
                    "burst_size": 4,
                    "burst_pause_ms": 110.0,
                }
            else:
                return batch_strokes

        skills = hint["skills"]
        has_motor = bool({"DRAW_CURVE", "MOTOR_BIOMECHANICS", "FIT_HEAD_ELLIPSOID_25D", "BUILD_HAIR_FLOW_GUIDE", "FIT_HAND_JOINT_BLOCKS"} & skills.keys())
        has_expression = bool({"DRAW_CURVE", "EXPRESSIVE_STROKE"} & skills.keys())
        has_volumetric = bool({"VOLUMETRIC_HATCHING", "DRAW_HATCHING_PATCH"} & skills.keys())
        # Match applicable loaded DKH K-E skills (observed NPZ + declared JSON params) for this (object_type, stage)
        e_tap = float(hint.get("entry_taper", 0.10))
        x_tap = float(hint.get("exit_taper", 0.18))
        apex = float(hint.get("apex_slowdown", k_params.get("apex_slowdown", 1.15)))
        c_split = float(hint.get("corner_split_deg", 72.0))
        contract_angle = hint.get("hatch_angle_deg")
        angle = contract_angle if contract_angle is not None else k_params.get("hatch_angle_deg")
        vol_angle = 135.0 if angle is None else float(angle)
        locks = _required_ke_locks(hint)
        vol_dark: float | None = None
        vol_burst = int(hint.get("burst_size", 4))
        accent_dark: float | None = None
        ke_accent_passes = 0
        ke_min_dark_gate = 0.42
        speed_params = {"power_law_beta": .3333}
        focal_boost = 0.0
        raw_matched: list[tuple[str, str, list[tuple[str, str]]]] = []
        param_owner: dict[tuple[str, str], str] = {}

        for mname, mdata in ordered_ke:
            rule = mdata["rule"]
            if _ke_scope_matches(rule, task.object_type, task.stage):
                op_name = str(rule["operator"])
                blocked = locks.get(op_name, set())
                if blocked:
                    # Median width also supplies an indirect slowdown estimate.
                    excluded = blocked | ({"median_width"} if "apex_slowdown" in blocked else set())
                    for field in excluded:
                        if mdata.get(field) is not None:
                            history = ke_telemetry[mname].setdefault("required_parameter_blocks", {})
                            counts = history.setdefault(task.task_id, {})
                            counts[field] = counts.get(field, 0) + 1
                    mdata = {key: value for key, value in mdata.items() if key not in excluded}
                params_used_pairs: list[tuple[str, str]] = []
                ke_telemetry[mname]["applicable"] = True
                if ke_telemetry[mname]["status"] == "NOT_APPLICABLE":
                    ke_telemetry[mname]["status"] = "APPLICABLE_NOT_CONSUMED"
                if op_name == "EXPRESSIVE_STROKE":
                    src_tag = mdata.get("taper_source") or "declared_skill_param"
                    if mdata.get("entry_taper") is not None:
                        e_tap = float(mdata["entry_taper"])
                        params_used_pairs.append(("entry_taper", f"{src_tag}:entry_taper"))
                        param_owner[(op_name, "entry_taper")] = mname
                    if mdata.get("exit_taper") is not None:
                        x_tap = float(mdata["exit_taper"])
                        params_used_pairs.append(("exit_taper", f"{src_tag}:exit_taper"))
                        param_owner[(op_name, "exit_taper")] = mname
                    if mdata.get("focal_weight_boost") is not None:
                        fb = float(mdata["focal_weight_boost"])
                        if fb >= focal_boost:
                            focal_boost = fb
                            param_owner[(op_name, "focal_weight_boost")] = mname
                        params_used_pairs.append(("focal_weight_boost", "declared_skill_param:focal_weight_boost"))
                elif op_name == "MOTOR_BIOMECHANICS":
                    if mdata.get("apex_slowdown") is not None:
                        apex = float(np.clip(mdata["apex_slowdown"], 1.0, 1.6))
                        params_used_pairs.append(("apex_slowdown", "declared_skill_param:apex_slowdown"))
                        param_owner[(op_name, "apex_slowdown")] = mname
                    elif mdata.get("median_width") is not None:
                        apex = float(np.clip(1.0 + 0.04 * mdata["median_width"], 1.05, 1.45))
                        params_used_pairs.append(("apex_slowdown", f"{mdata['quantile_source']}:median_width->apex_slowdown"))
                        param_owner[(op_name, "apex_slowdown")] = mname
                    if mdata.get("corner_split_deg") is not None:
                        c_split = float(np.clip(mdata["corner_split_deg"], 45.0, 145.0))
                        params_used_pairs.append(("corner_split_deg", "declared_skill_param:corner_split_deg"))
                        param_owner[(op_name, "corner_split_deg")] = mname
                    if mdata.get("power_law_beta") is not None:
                        declared = mdata["power_law_beta"]
                        obs = mdata.get("observability") or {}
                        fit_params = measured_speed_parameters(obs, declared, motor_pixel_scale or 1.)
                        measured = fit_params if motor_pixel_scale is not None else None
                        speed_params = measured or {"power_law_beta": float(np.clip(declared, .05, .90))}
                        beta_src = ("measured_video:k_eps_beta" if measured is not None
                                    else "measured_video:power_law_beta" if fit_params is not None
                                    else "declared_or_proxy:power_law_beta")
                        if motor_pixel_scale is not None:
                            ke_telemetry[mname]["timing_parameters"] = dict(speed_params)
                        params_used_pairs.append(("power_law_beta", beta_src))
                        param_owner[(op_name, "power_law_beta")] = mname
                elif op_name == "VOLUMETRIC_HATCHING":
                    if mdata.get("dominant_angle_deg") is not None:
                        vol_angle = float(mdata["dominant_angle_deg"])
                        params_used_pairs.append(("dominant_angle_deg", mdata["angle_source"]))
                        param_owner[(op_name, "dominant_angle_deg")] = mname
                    if mdata.get("median_darkness") is not None:
                        vol_dark = float(mdata["median_darkness"])
                        params_used_pairs.append(("median_darkness", f"{mdata['quantile_source']}:darkness_quantiles->median_darkness"))
                        param_owner[(op_name, "median_darkness")] = mname
                    if mdata.get("burst_size") is not None:
                        vol_burst = int(mdata["burst_size"])
                        params_used_pairs.append(("burst_size", "declared_skill_param:burst_size"))
                        param_owner[(op_name, "burst_size")] = mname
                elif op_name == "CONTOUR_REFINEMENT":
                    if mdata.get("median_darkness") is not None:
                        accent_dark = float(mdata["median_darkness"])
                        params_used_pairs.append(("median_darkness", f"{mdata['quantile_source']}:darkness_quantiles->focal_accent"))
                        param_owner[(op_name, "median_darkness")] = mname
                    if mdata.get("accent_passes") is not None:
                        ap = int(mdata["accent_passes"])
                        if ap >= ke_accent_passes:
                            ke_accent_passes = ap
                            param_owner[(op_name, "accent_passes")] = mname
                        params_used_pairs.append(("accent_passes", "declared_skill_param:accent_passes"))
                    if mdata.get("min_darkness_gate") is not None:
                        ke_min_dark_gate = float(mdata["min_darkness_gate"])
                        params_used_pairs.append(("min_darkness_gate", "declared_skill_param:min_darkness_gate"))
                        param_owner[(op_name, "min_darkness_gate")] = mname
                raw_matched.append((mname, op_name, params_used_pairs))

        matched_models: list[tuple[str, str, list[str]]] = []
        for mname, op_name, params_used_pairs in raw_matched:
            effective_tags = []
            for pkey, tag in params_used_pairs:
                owner = param_owner.get((op_name, pkey))
                if owner == mname:
                    effective_tags.append(tag)
                elif owner:
                    # Counts are per synthesis attempt, including partial overrides
                    # and rejected batches, never evidence of retained strokes.
                    overrides = ke_telemetry[mname].setdefault("parameter_overrides", {})
                    by_owner = overrides.setdefault(pkey, {})
                    by_owner[owner] = by_owner.get(owner, 0) + 1
            if effective_tags:
                matched_models.append((mname, op_name, effective_tags))
            elif params_used_pairs and ke_telemetry[mname]["status"] != "APPLIED":
                ke_telemetry[mname]["status"] = "OVERRIDDEN_BY_MORE_SPECIFIC"

        synthesized_models: set[str] = set()

        def record_stroke_inputs(strokes: list[StrokePlan], operator: str, *, suppressed: str = "") -> None:
            for name, op_name, tags in matched_models:
                if op_name != operator or not strokes:
                    continue
                actual_tags = [tag for tag in tags if tag != suppressed]
                if not actual_tags:
                    continue
                for stroke in strokes:
                    sources = stroke.provenance_params.setdefault("ke_parameter_sources", {})
                    sources[name] = sorted(set(sources.get(name, [])).union(actual_tags))
                info = ke_telemetry[name]
                if name not in synthesized_models:
                    info["triggered_count"] += 1
                    synthesized_models.add(name)
                info["synthesized_strokes"] = info.get("synthesized_strokes", 0) + len(strokes)
                info["status"] = "SYNTHESIZED"

        # Apply MOTOR_BIOMECHANICS to structure_draft so drafting strokes follow human velocity/corner laws (AUD-08)
        if task.stage == "structure_draft":
            if has_motor and "MOTOR_BIOMECHANICS" in bionic.enabled:
                draft_out: list[StrokePlan] = []
                for sp in batch_strokes:
                    segments = bionic.apply_motor_biomechanics(
                        sp, apex_slowdown=apex, corner_split_deg=c_split, **speed_params,
                        local_curvature_window_px=local_curvature_window_px,
                    )
                    if segments and segments[0] is not sp:
                        record_stroke_inputs(segments, "MOTOR_BIOMECHANICS")
                    draft_out.extend(segments)
                return draft_out
            return batch_strokes

        # Citations document intent. Only executable parameters may change the motor.
        focal = float(hint.get("focal_weight", 0.90)) + focal_boost

        # Honor PDL soft constraints (AUD-03)
        soft_ops = {
            str(c.get("op", ""))
            for c in ((task.pdl.get("constraints") or {}).get("soft") or [])
            if isinstance(c, dict)
        } if isinstance(task.pdl, dict) else set()
        if "cap_relative_darkness" in soft_ops:
            focal = min(focal, 0.95)
        if "preserve_reference_curvature" in soft_ops and "corner_split_deg" not in locks.get("MOTOR_BIOMECHANICS", ()):
            c_split = min(140.0, c_split + 12.0)

        authority = str(hint.get("authority", "PREFERRED"))
        reg_dark = float(k_params.get("mean_darkness", 0.45))
        if reference_evidence is not None and "line" in reference_evidence:
            sobj_map_d = {o.object_id: o.bbox_xywh for o in scene.objects}
            bbox_d = sobj_map_d.get(task.region_id)
            if bbox_d is not None:
                bx, by, bw, bh = [int(round(v)) for v in bbox_d]
                line_roi = reference_evidence["line"][max(0, by):min(h, by + bh), max(0, bx):min(w, bx + bw)]
                ink_px = line_roi[line_roi >= 0.12]
                if ink_px.size >= 12:
                    reg_dark = max(reg_dark, float(np.percentile(ink_px, 75)))

        out_batch: list[StrokePlan] = []
        for sp in batch_strokes:
            sp, stroke_entry, stroke_exit, stroke_apex = _book_motor_inputs(
                sp, e_tap, x_tap, apex, locks, param_owner, bionic.enabled)
            split_vetoed = False

            def allow_split(turn_deg: float) -> bool:
                nonlocal hda_seq, split_vetoed
                hda_seq += 1
                winner, rec = arbitrate_runtime_conflict(
                    conflict_id=f"HDA_{hda_seq:04d}",
                    task_id=task.task_id,
                    region_id=task.region_id,
                    plan_revision=ir["plan_revision"],
                    state_revision=state.revision,
                    knowledge_release_id=str(release_id or "none"),
                    decision_a={"source": "llm_plan", "authority": authority, "action": "single_continuous_stroke"},
                    decision_b={"source": "mfe_motor", "authority": "CONSTRAINED", "action": "curvature_split"},
                    conflicting_constraint="biomechanical_curvature_limit",
                )
                if len(hda_arbitration_log) < 64:
                    hda_arbitration_log.append({
                        "conflict_id": rec.conflict_id,
                        "task_id": task.task_id,
                        "region_id": task.region_id,
                        "winner": winner,
                        "constraint": "biomechanical_curvature_limit",
                        "turn_deg": round(turn_deg, 2),
                    })
                split_vetoed = winner == "A"
                return not split_vetoed

            if has_motor and "MOTOR_BIOMECHANICS" in bionic.enabled:
                segments = bionic.apply_motor_biomechanics(
                    sp, apex_slowdown=stroke_apex, corner_split_deg=c_split, allow_split=allow_split, **speed_params,
                    local_curvature_window_px=local_curvature_window_px,
                )
                if segments and segments[0] is not sp:
                    suppressed = "declared_skill_param:corner_split_deg" if split_vetoed else ""
                    record_stroke_inputs(segments, "MOTOR_BIOMECHANICS", suppressed=suppressed)
            else:
                segments = [sp]
            for segment in segments:
                if has_expression and "EXPRESSIVE_STROKE" in bionic.enabled:
                    expressed = bionic.apply_expressive_stroke(
                        segment, entry_taper=stroke_entry, exit_taper=stroke_exit, focal_weight=focal,
                        taper_by_arclength=arc_length_taper,
                    )
                    if expressed is not segment:
                        record_stroke_inputs([expressed], "EXPRESSIVE_STROKE")
                    out_batch.append(expressed)
                else:
                    out_batch.append(segment)

        # DEF-V2-03: Genuine CONTOUR_REFINEMENT (gated by darkness & focal weight)
        req_accent = max(int(hint.get("accent_passes", 0)), ke_accent_passes if task.object_type in ("eye", "eyewear_glasses") else 0)
        prior_accents = hint.get("_retained_accents", 0)
        remaining_accents = max(0, req_accent - prior_accents)
        accent = {"requested": req_accent, "previously_retained": prior_accents, "generated": 0}
        if "_attempt" in hint and (req_accent or "CONTOUR_REFINEMENT" in skills):
            hint["_attempt"]["accent"] = accent
            accent["reason"] = ("ZERO_REQUEST" if not req_accent else
                                "TASK_BUDGET_SPENT" if not remaining_accents else
                                "STAGE_NOT_APPLICABLE" if task.stage != "lineart" else "OPERATOR_DISABLED")
        if task.stage == "lineart" and remaining_accents > 0 and "CONTOUR_REFINEMENT" in bionic.enabled:
            # Runtime HDA Arbitration 2: Reference darkness cap vs restroke darkening (DEF-V2-04)
            allow_accent = True
            if reg_dark >= 0.85:
                hda_seq += 1
                winner, rec = arbitrate_runtime_conflict(
                    conflict_id=f"HDA_{hda_seq:04d}",
                    task_id=task.task_id,
                    region_id=task.region_id,
                    plan_revision=ir["plan_revision"],
                    state_revision=state.revision,
                    knowledge_release_id=str(release_id or "none"),
                    decision_a={"source": "llm_plan", "authority": authority, "action": "restroke_accent"},
                    decision_b={"source": "fidelity_guard", "authority": "REQUIRED", "action": "veto_overdarkening",
                                "is_hard_safety_or_fidelity": True},
                    conflicting_constraint="reference_fidelity_darkness_cap",
                )
                if len(hda_arbitration_log) < 64:
                    hda_arbitration_log.append({
                        "conflict_id": rec.conflict_id,
                        "task_id": task.task_id,
                        "region_id": task.region_id,
                        "winner": winner,
                        "constraint": "reference_fidelity_darkness_cap",
                        "region_darkness": round(reg_dark, 3),
                    })
                if winner == "B":
                    allow_accent = False
                    accent.update(reason=rec.reason, conflict_id=rec.conflict_id)
            if allow_accent:
                eff_passes = remaining_accents
                if eff_passes > 0:
                    eff_focal = focal if accent_dark is None else float(np.clip(focal * (0.95 + 0.10 * accent_dark), 0.75, 1.12))
                    before_cr = len(out_batch)
                    out_batch = bionic.apply_contour_refinement(
                        out_batch,
                        focal_weight=eff_focal,
                        region_darkness=reg_dark,
                        accent_passes=eff_passes,
                        min_darkness_gate=ke_min_dark_gate,
                    )
                    generated = len(out_batch) - before_cr
                    reason = ("GENERATED" if generated == eff_passes else
                              "FOCAL_OR_INK_GATE" if eff_focal < .75 or reg_dark < ke_min_dark_gate
                              else "INSUFFICIENT_DISTINCT_BANDS")
                    accent.update(generated=generated, reason=reason)
                    record_stroke_inputs(out_batch[before_cr:], "CONTOUR_REFINEMENT")

        if task.stage == "shading_wash" and has_volumetric and "VOLUMETRIC_HATCHING" in bionic.enabled:
            if out_batch:
                out_batch = bionic.modulate_volumetric_wash(
                    out_batch,
                    dominant_angle_deg=vol_angle,
                    median_darkness=vol_dark,
                    burst_size=vol_burst,
                )
                record_stroke_inputs(out_batch, "VOLUMETRIC_HATCHING")
            elif reference_evidence is not None and "shade" in reference_evidence:
                # Shadow-mask-gated volumetric hatching synthesis only when real visible shadow exists (AUD-05, C05)
                sobj_map = {o.object_id: o.bbox_xywh for o in scene.objects}
                bbox = sobj_map.get(task.region_id)
                if bbox is not None:
                    shade_arr = reference_evidence["shade"]
                    shadow_mask = shade_arr > 0.16
                    bx, by, bw, bh = [int(round(v)) for v in bbox]
                    roi_shadow = shadow_mask[max(0, by):min(h, by + bh), max(0, bx):min(w, bx + bw)]
                    if int(np.sum(roi_shadow)) >= 24:
                        synth_h = bionic.synthesize_volumetric_hatching(
                            bbox,
                            task_id=task.task_id,
                            region_id=task.region_id,
                            angle_deg=vol_angle,
                            burst_size=vol_burst,
                            spacing_px=float(hint.get("spacing_px", 5.5)),
                            mean_darkness=min(0.45, float(vol_dark or 0.35)),
                            highlight_mask=reference_evidence.get("highlights"),
                            shadow_mask=shadow_mask,
                            structure_revision=state.revision,
                        )
                        if synth_h:
                            out_batch.extend(synth_h)
                            record_stroke_inputs(synth_h, "VOLUMETRIC_HATCHING")

        if (
            "RHYTHMIC_SEQUENCE" in bionic.enabled
            and out_batch
            and (
                "RHYTHMIC_SEQUENCE" in skills
                or (len(out_batch) >= 4 and (task.stage == "shading_wash" or task.object_type == "hair_clump"))
            )
        ):
            out_batch = bionic.apply_rhythmic_sequence(
                out_batch, burst_size=vol_burst, inter_burst_gap_ms=hint["burst_pause_ms"],
            )
        return out_batch

    # 4. Live Execution Backend: CPU OR Real Krita 5.1.5 Bidirectional Session (DEF-V2-04)
    krita_finish_res: dict[str, Any] | None = None
    if backend == "krita":
        adapter: CpuPurePencilAdapter = KritaLiveCanvasAdapter(
            w,
            h,
            out_dir=out_p / "krita_live",
            session_id=f"v2_{ref_p.stem}",
            target_darkness=td,
            checkpoint_dir=out_p / "checkpoints",
            record_video=record_video,
            context={"reference_hash": ir["reference_hash"], "plan_hash": ir["plan_hash"],
                     "plan_revision": ir["plan_revision"], "region_revision": ir["vam_revision"],
                     **({"hb_ink_limit": "v2"} if hb_ink_limit else {}),
                     **({"hb_nib_calibration": "v1"} if hb_nib_calibration else {})},
        )
    else:
        adapter = CpuPurePencilAdapter(w, h, target_darkness=td, checkpoint_dir=out_p / "checkpoints",
                                       fine_dab_integral=fine_dab_integral,
                                       local_pressure_search=local_pressure_search, local_width_search=local_width_search)
    finish_profile_stage("knowledge_and_backend_setup")

    l1_replan_events: list[dict[str, Any]] = []

    def _l1_canvas_feedback_replan(
        failed_task: DrawingTask,
        fb_summary: dict[str, Any],
        cur_adapter: CpuPurePencilAdapter,
    ) -> dict[str, Any]:
        is_phase_review = "phase_transition" in fb_summary
        if not is_phase_review and sum(event.get("kind") != "phase_review" for event in l1_replan_events) >= max_l1_replans:
            return {"ok": False, "code": "REPLAN_BUDGET_EXHAUSTED"}
        if not isinstance(failed_task.pdl, dict) or failed_task.pdl.get("origin") == "reference_preservation":
            return {"ok": False, "code": "NON_PDL_TASK"}
        tmp_canvas = out_p / f".replan_canvas_{len(l1_replan_events)}.png"
        try:
            cur_bgr = cv2.cvtColor(cur_adapter.render_rgb_u8(), cv2.COLOR_RGB2BGR)
            if not cv2.imwrite(str(tmp_canvas), cur_bgr):
                return {"ok": False, "code": "CANVAS_SNAPSHOT_FAILED"}
            replan_res = planner.replan_failed_task_with_canvas_feedback(
                failed_task=failed_task.pdl,
                feedback_summary=fb_summary,
                vam=vam,
                canvas_png_path=tmp_canvas,
                reference_image_path=ref_p,
                strict_api=strict_api,
                phase_review=is_phase_review,
            )
            l1_replan_events.append({
                "task_id": failed_task.task_id,
                "region_id": failed_task.region_id,
                "ok": bool(replan_res.get("ok")),
                "intent": fb_summary.get("phase_transition", fb_summary).get("intent"),
                "source": replan_res.get("source") or replan_res.get("code"),
                "rationale": replan_res.get("rationale", ""),
                "relay": replan_res.get("relay"),
                **({"kind": "phase_review", "decision": replan_res.get("decision")}
                   if is_phase_review else {}),
                **({"kc_context": replan_res["kc_context"]} if "kc_context" in replan_res else {}),
            })
            return replan_res
        finally:
            if tmp_canvas.exists():
                tmp_canvas.unlink(missing_ok=True)

    try:
        run = run_rolling_drawing_loop(
            scene,
            state,
            adapter,
            registry=(reg if use_execution_knowledge else None),
            reference_m2_primitives=m2_prims,
            reference_coverage=coverage,
            reference_evidence=reference_evidence,
            target_darkness=td,
            include_draft=include_draft,
            include_shading=True,
            max_batch_strokes=max_batch_strokes,
            global_action_budget=max(6000, int(len(m2_prims) * 2.5) + 2000),
            mid_run_hook=mid_run_hook,
            stroke_synthesizer=_in_loop_bionic_synthesizer,
            ir_task_hints=ir_hints,
            authoritative_tasks=authoritative_tasks,
            replan_callback=_l1_canvas_feedback_replan if runtime_rescue else None,
            phase_review_callback=_l1_canvas_feedback_replan if phase_review else None,
            stage_aware_rollback=stage_aware_rollback,
            separate_ink_passes=separate_ink_passes,
            coordination=ir.get("coordination"),
            knowledge_release_id=ir.get("knowledge_release_id"),
            profile_batches=profile_run,
        )
    except BaseException:
        if isinstance(adapter, KritaLiveCanvasAdapter):
            adapter.session.abort()
        raise
    finish_profile_stage("drawing_loop")

    execution_report = {key: run[key] for key in (
        "tasks", "decision_traces", "feedback_events", "arbitration_log", "batch_generation_log",
        "eraser_correction_events", "unconfirmed_eraser_actions",
    )}
    execution_report["decision_contracts"] = run.get("decision_contracts", {})
    execution_report["decision_context"] = {"plan_hash": ir["plan_hash"],
                                            "plan_revision": ir["plan_revision"],
                                            "planner_source": plan_res.get("planner_source"),
                                            "coordination": ir.get("coordination"),
                                            "ribbon_feedback": ribbon_feedback,
                                            "separate_ink_passes": separate_ink_passes,
                                            "configured_release": release_id,
                                            "priority_rules_enabled": enable_priority_rules,
                                            "cognitive_knowledge_enabled": use_cognitive_knowledge,
                                            "execution_knowledge_enabled": use_execution_knowledge,
                                            "knowledge_release": release_id if hub is not None else None,
                                            "backend": backend}
    execution_report["ownership_conflicts"] = coverage["ownership_conflicts"]
    execution_report["filtered_reference_noise_ids"] = run.get("filtered_reference_noise_ids", [])
    (out_p / "v2_execution_report.json").write_text(json.dumps(execution_report, indent=2), encoding="utf-8")
    if run["terminal_status"] in {"ROLLBACK_UNVERIFIED", "OBSERVATION_FAILED"}:
        if isinstance(adapter, KritaLiveCanvasAdapter):
            adapter.session.abort()
        summary = {"terminal_status": run["terminal_status"], "quality_pass": False,
                   "l1_requests_used": planner.requests_used, "l1_replan_events": l1_replan_events,
                   "l1_request_budget": budget_snapshot()}
        (out_p / "v2_run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return {"ok": False, "summary": summary, "plan_result": plan_res}

    recording_rejected = False
    rendered_png = out_p / "rendered_final.png"
    if isinstance(adapter, KritaLiveCanvasAdapter):
        observed_bgr = adapter.session.canvas_bgr.copy()
        try:
            krita_finish_res = adapter.close()
        except RecordingRejected as exc:
            # Preserve the painting and its score, but never accept the run.
            recording_rejected = True
            krita_finish_res = exc.result
        if not np.array_equal(observed_bgr, adapter.session.canvas_bgr):
            raise RuntimeError("Final Krita export differs from the last observed native frame")
        shutil.copyfile(adapter.session.final_png, rendered_png)
        native_bytes = rendered_png.read_bytes()
        if hashlib.sha256(native_bytes).hexdigest() != krita_finish_res["canvas_png_sha256"]:
            raise RuntimeError("Krita evaluation input differs from the verified native export")
        rendered_bgr = cv2.imdecode(np.frombuffer(native_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    else:
        rendered_bgr = cv2.cvtColor(adapter.render_rgb_u8(), cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(rendered_png), rendered_bgr):
            raise RuntimeError("Could not save CPU evaluation input")
    fid = compute_reference_fidelity(bgr, rendered_bgr)
    finish_profile_stage("final_render_and_scoring")
    evaluation_sha256 = hashlib.sha256(rendered_png.read_bytes()).hexdigest()
    quality_pass = run["terminal_status"] == "QUALITY_PASS" and fid["skeleton_f1_2px"] >= .95
    terminal_status = ("FINAL_REFERENCE_FIDELITY_FAILED"
                       if run["terminal_status"] == "QUALITY_PASS" and not quality_pass
                       else run["terminal_status"])
    drawing_status = terminal_status
    if recording_rejected:
        terminal_status = "RECORDING_REJECTED"
        quality_pass = False
    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    wall_s = round(time.monotonic() - t0, 4)

    # Raw runs belong to execution evidence and never enter the planner's case catalog.
    cases_dir = out_p / "case_evidence"
    case_id = f"run_{uuid4().hex}"
    CaseMemoryStore(cases_dir).record_case(
        case_id=case_id,
        split=split,
        reference_hash=vam.manifest.image_hash,
        strategy_selected=ir["strategy_selected"],
        metrics={
            "fidelity": fid, "batches": run["incremental_batches"], "wall_time_s": wall_s,
            "plan_hash": ir["plan_hash"],
            "terminal_status": terminal_status, "evaluation_input_sha256": evaluation_sha256,
        },
        status="RAW_RUN",
    )

    ke_consumption_funnel: dict[str, Any] = {
        "counts": {
            "AVAILABLE": 0, "RETRIEVED": 0, "APPLICABLE": 0, "COMPILED": 0,
            "DISPATCHED": 0, "APPLIED": 0, "EVALUATED": 0, "EFFECTIVE": 0,
        },
        "per_model": {},
    }
    _reconcile_ke_execution(ke_telemetry, run)
    for mname, info in sorted(ke_telemetry.items()):
        loaded = bool(info.get("loaded"))
        bound = bool(info.get("bound"))
        applicable = bool(info.get("applicable"))
        available = loaded or info.get("verify_reason") not in {
            None, "NOT_FOUND_IN_RELEASE", "NO_HUB", "UNINDEXED_NPZ_FILENAME", "DISABLED_BY_INTERVENTION",
        }
        applied = bool(info.get("consumed")) and int(info.get("applied_strokes", 0)) > 0
        compiled = applicable and loaded and bound
        dispatched = int(info.get("dispatched_strokes", 0)) > 0
        # The final image score does not evaluate any individual model.
        evaluated = False
        effective = False
        stages_reached = {
            "AVAILABLE": available,
            "RETRIEVED": loaded,
            "APPLICABLE": applicable and loaded,
            "COMPILED": compiled,
            "DISPATCHED": dispatched,
            "APPLIED": applied,
            "EVALUATED": evaluated,
            "EFFECTIVE": effective,
        }
        for st_name, ok_flag in stages_reached.items():
            if ok_flag:
                ke_consumption_funnel["counts"][st_name] += 1
        untriggered_reason = None
        if not applied:
            if not loaded:
                untriggered_reason = str(info.get("verify_reason") or "NOT_LOADED_IN_RELEASE")
            elif not applicable:
                untriggered_reason = "NO_MATCHING_OBJECT_OR_STAGE_IN_SCENE"
            elif dispatched:
                untriggered_reason = "DISPATCHED_NOT_RETAINED"
            elif info.get("synthesized_strokes"):
                untriggered_reason = "SYNTHESIZED_NOT_DISPATCHED"
            elif not info.get("has_declared_params") and info.get("bound_operator") == "MOTOR_BIOMECHANICS":
                untriggered_reason = "NO_DECLARED_OR_OBSERVED_MOTOR_PARAM_OVERRIDE"
            else:
                untriggered_reason = "OPERATOR_GATE_NOT_MET_OR_SUPERSEDED"
        ke_consumption_funnel["per_model"][mname] = {
            "stages": stages_reached,
            "highest_stage": next((s for s in reversed(list(stages_reached.keys())) if stages_reached[s]), "CATALOGUED_ONLY"),
            "effectiveness_status": "UNVERIFIED_REQUIRES_COUNTERFACTUAL_ABLATION" if applied else "NOT_APPLIED",
            "synthesized_strokes": int(info.get("synthesized_strokes", 0)),
            "dispatched_strokes": int(info.get("dispatched_strokes", 0)),
            "applied_strokes": int(info.get("applied_strokes", 0)),
            "applied_params": list(info.get("applied_params", [])),
            "untriggered_reason": untriggered_reason,
        }

    # OHD-002: Do not emit post-hoc hardcoded VALIDATED decision hypotheses after drawing completes.
    # Strategy selection is performed pre-execution by CognitiveDrawingPlanner; only real L1 decision
    # artifacts (if any) may be reported here.
    cognitive_decision_ranking = list(ir.get("cognitive_decision_ranking") or [])
    if not cognitive_decision_ranking:
        cognitive_decision_ranking = [
            {
                "task_id": t.get("task_id"),
                "region_id": t.get("region_id"),
                "stage": t.get("stage"),
                "priority_total": (t.get("priority_breakdown") or {}).get("total", 0.0),
                "status": t.get("status"),
            }
            for t in (run.get("tasks") or [])
            if isinstance(t, dict)
        ]

    from src.v2.bionic_motor import calibrate_motor_kinematics, probe_real_stylus_pressure_status
    stylus_pressure_probe = probe_real_stylus_pressure_status()
    motor_kinematics_calibration = calibrate_motor_kinematics(run.get("executed_actions") or [])

    profile = None
    if profile_run:
        finish_profile_stage("post_run_evidence")
        durations = [batch["backend_batch_duration_ms"] for batch in run["batch_generation_log"] if batch["executed_count"]]
        profile = {
            "stage_wall_s": stage_timings,
            "peak_process_rss_mb": rss_mb,
            "opencv_threads": cv2.getNumThreads(),
            "observed_backend_batches": len(durations),
            "backend_batch_duration_ms": (
                {"p50": float(np.percentile(durations, 50)), "p95": float(np.percentile(durations, 95))}
                if durations else None
            ),
        }

    plan_out = {
        "schema_version": "2.0-r2",
        "reference_scope": reference_scope,
        "stylus_pressure_probe": stylus_pressure_probe,
        "motor_kinematics_calibration": motor_kinematics_calibration,
        "execution_mode": "llm_guided",
        "backend": backend,
        "plan_hash": ir["plan_hash"],
        "strategy_selected": ir["strategy_selected"],
        "cognitive_decision_ranking": cognitive_decision_ranking,
        "pdl_authoritative_tasks_count": len(authoritative_tasks),
        "pregenerated_all_before_stroke_1": False,
        "actions_pregenerated_before_stroke_1": 0,
        "incremental_batches": run["incremental_batches"],
        "cache_invalidations": run["cache_invalidations"],
        "terminal_status": terminal_status,
        "case_record_path": str(cases_dir / f"{case_id}.json"),
        "quality_pass": quality_pass,
        **({"drawing_status": drawing_status} if recording_rejected else {}),
        "final_task_quality": run["final_task_quality"],
        "coverage_conservation": run["coverage_conservation"],
        "reference_drawn_count": run["reference_drawn_count"],
        "rejected_reference_ids": run["rejected_reference_ids"],
        "execution_knowledge_enabled": use_execution_knowledge,
        "legacy_video_bindings": {
            "artist_id": reg.artist_profile.artist_id if reg.artist_profile else None,
            "rule_ids": sorted(rid for rid in reg.rules if "::step" in rid),
            "rejected": [item for item in reg.telemetry["rejected"]
                         if item["reason"].startswith("NOT_IN_VERIFIED_EXECUTION_SET:")],
        },
        "bionic_in_loop_active": any(bionic.operator_telemetry.values()),
        "bionic_operator_telemetry": bionic.operator_telemetry,
        "ke_model_runtime_telemetry": ke_telemetry,
        "ke_consumption_funnel": ke_consumption_funnel,
        "hda_arbitration_count": hda_seq,
        "hda_arbitration_log_omitted": hda_seq - len(hda_arbitration_log),
        "hda_arbitration_log": hda_arbitration_log,
        "l1_requests_used": planner.requests_used,
        "review_frozen_plan": review_frozen_plan,
        "runtime_rescue": runtime_rescue,
        "freeze_grounding": freeze_grounding,
        **({"stage_aware_rollback": True} if stage_aware_rollback else {}),
        **({"ribbon_feedback": True} if ribbon_feedback else {}),
        **({"separate_ink_passes": True} if separate_ink_passes else {}),
        **({"arc_length_taper": True} if arc_length_taper else {}),
        **({"motor_pixel_scale": motor_pixel_scale,
            "measured_timing_retained_strokes": sum(
                any("measured_video:k_eps_beta" in tags for tags in
                    action.get("provenance_params", {}).get("ke_parameter_sources", {}).values())
                for action in run["executed_actions"]
            )} if motor_pixel_scale is not None else {}),
        **({"local_curvature_window_px": local_curvature_window_px} if local_curvature_window_px is not None else {}),
        **({"l1_request_budget": budget_snapshot()} if report_budget else {}),
        "l1_replan_events": l1_replan_events,
        "planner_source": plan_res["planner_source"],
        "live_api_meta": plan_res.get("live_api_meta"),
        "krita_live_telemetry": (
            {
                "batches_sent": len(adapter.krita_receipts),
                "dispatched_contacts": _summarize_native_contacts(adapter.krita_receipts),
                "real_batch_timings_ms": adapter.real_batch_timings_ms,
                "ink_selection_timing": _summarize_native_selection_timing(adapter.krita_receipts),
                **({"stroke_deadline_timing": _summarize_native_deadline_timing(adapter.krita_receipts)}
                   if local_curvature_window_px is not None else {}),
                "finish_result": krita_finish_res,
                "recording_mp4": str(out_p / "krita_live" / "krita_live_feedback_recording.mp4") if record_video else None,
            }
            if isinstance(adapter, KritaLiveCanvasAdapter)
            else None
        ),
        **({"fine_dab_integral": True} if fine_dab_integral else {}),
        **({"local_pressure_scales": {
            str(scale): sum((action.get("provenance_params") or {}).get("local_pressure_search", {}).get("scale") == scale
                            for action in run["executed_actions"])
            for scale in (.8, 1., 1.2)
        }} if local_pressure_search else {}),
        **({"local_width_scales": {
            str(scale): sum((action.get("provenance_params") or {}).get("local_width_search", {}).get("scale") == scale
                            for action in run["executed_actions"])
            for scale in (.8, 1., 1.35, 1.7)
        }} if local_width_search else {}),
        **({"hb_nib_calibration": "v1"} if hb_nib_calibration else {}),
        **({"hb_ink_limit": {"version": "v2", "retained": sum(
            (action.get("provenance_params") or {}).get("hb_ink_limit", {}).get("scale") == .69
            for action in run["executed_actions"])}} if hb_ink_limit else {}),
        "reference_geometry": geometry_metadata,
        "reference_fidelity": fid,
        "foreground_ink_diagnostic": diagnose_foreground_ink(bgr, rendered_bgr),
        "evaluation_input_sha256": evaluation_sha256,
        "wall_time_s": wall_s,
        "peak_rss_mb": rss_mb,
        **({"profile": profile} if profile_run else {}),
    }
    (out_p / "v2_run_summary.json").write_text(json.dumps(plan_out, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "ok": quality_pass,
        "summary": plan_out,
        "rendered_png": str(rendered_png),
        "plan_result": plan_res,
        "executed_actions": run["executed_actions"],
    }
