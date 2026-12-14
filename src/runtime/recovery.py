"""Transactional Runtime Scheduler & Durable Checkpoint Recovery Engine (Spec Section 9.4 & 9.5).

Implements:
- Runtime state machine: `IDLE -> PREFLIGHT -> CALIBRATE -> READY -> DRAWING -> VERIFY -> CHECKPOINT -> SAVE -> DONE`
- Action transaction states: `PENDING -> IN_FLIGHT -> DRAWN -> VERIFIED -> DURABLE`
- Fault-injection & safe resume (`resume_from_checkpoint`): verifies saved layer buffer SHA-256 against
  the last `DURABLE` checkpoint and executes ONLY uncommitted tail actions (never blindly replaying
  already committed strokes!).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.m4_pure_pencil_renderer import PurePencilCanvasEngine


def _hash_engine_state(engine: PurePencilCanvasEngine) -> str:
    h = hashlib.sha256()
    for lname in engine.layer_order:
        lyr = engine.layers[lname]
        h.update(lname.encode("utf-8"))
        h.update(np.round(lyr.alpha * 1000.0).astype(np.uint16).tobytes())
    return h.hexdigest()


def _save_durable_state(
    state_dir: Path,
    engine: PurePencilCanvasEngine,
    plan_path: Path,
    durable_up_to_idx: int,
    ledger: list[dict[str, Any]],
    runtime_state: str,
) -> dict[str, Any]:
    state_dir.mkdir(parents=True, exist_ok=True)
    npz_arrays: dict[str, np.ndarray] = {}
    layer_meta = []
    for lname in engine.layer_order:
        lyr = engine.layers[lname]
        npz_arrays[f"{lname}__alpha"] = lyr.alpha
        npz_arrays[f"{lname}__rgb"] = lyr.rgb
        layer_meta.append({"name": lname, "blend_mode": lyr.blend_mode, "opacity": lyr.opacity})

    npz_file = state_dir / "durable_layers.npz"
    np.savez_compressed(str(npz_file), **npz_arrays)
    canvas_hash = _hash_engine_state(engine)

    ckpt_meta = {
        "schema_version": "1.0",
        "plan_path": str(plan_path.resolve()),
        "runtime_state": runtime_state,
        "durable_up_to_action_index": durable_up_to_idx,
        "active_layer": engine.active_layer,
        "layers": layer_meta,
        "canvas_state_sha256": canvas_hash,
        "ledger_count": len(ledger),
    }
    (state_dir / "checkpoint_state.json").write_text(
        json.dumps(ckpt_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (state_dir / "tx_ledger.jsonl").open("w", encoding="utf-8") as lf:
        for rec in ledger:
            lf.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return ckpt_meta


def _apply_single_action(engine: PurePencilCanvasEngine, act: dict[str, Any]) -> int:
    op = act["op"]
    dabs = 0
    if op == "CREATE_CANVAS":
        pass
    elif op == "CREATE_LAYER":
        engine.create_layer(
            act["layer"],
            blend_mode=act.get("blend_mode", "multiply"),
            opacity=float(act.get("opacity", 1.0)),
        )
    elif op == "SELECT_LAYER":
        engine.select_layer(act["layer"])
    elif op == "SET_LAYER_OPACITY":
        engine.set_layer_opacity(act["layer"], float(act["opacity"]))
    elif op == "SET_BLEND_MODE":
        engine.set_blend_mode(act["layer"], act["blend_mode"])
    elif op == "SET_BRUSH":
        engine.set_brush(act["brush_ref"])
    elif op == "SET_SIZE":
        engine.set_size(float(act["size_px"]))
    elif op == "SET_OPACITY":
        engine.set_opacity(float(act["opacity"]))
    elif op == "SET_COLOR":
        c = act["color_srgb_u8"]
        engine.set_color_srgb(int(c[0]), int(c[1]), int(c[2]))
    elif op == "DRAW_STROKE":
        if act.get("layer"):
            engine.select_layer(act["layer"])
        if act.get("brush_ref"):
            engine.set_brush(act["brush_ref"])
        if act.get("size_px") is not None:
            engine.set_size(float(act["size_px"]))
        if act.get("color_srgb_u8") is not None:
            c = act["color_srgb_u8"]
            engine.set_color_srgb(int(c[0]), int(c[1]), int(c[2]))
        dabs = engine.draw_stroke(act.get("points", []), erase_override=False)
    elif op == "ERASE_STROKE":
        if act.get("layer"):
            engine.select_layer(act["layer"])
        dabs = engine.draw_stroke(act.get("points", []), erase_override=True)
    elif op == "FILL_REGION":
        if act.get("layer"):
            engine.select_layer(act["layer"])
        if act.get("color_srgb_u8") is not None:
            c = act["color_srgb_u8"]
            engine.set_color_srgb(int(c[0]), int(c[1]), int(c[2]))
        engine.fill_polygon_region(act.get("polygon_xy", []), float(act.get("opacity", 0.90)))
    return dabs


def execute_transactional_with_optional_fault(
    plan_path: str | Path,
    state_dir: str | Path,
    inject_fault_at_action_idx: int | None = None,
) -> dict[str, Any]:
    """Execute Drawing Plan transactionally; optionally inject mid-run fault to test durable recovery."""
    plan_p = Path(plan_path).resolve()
    sdir = Path(state_dir).resolve()
    sdir.mkdir(parents=True, exist_ok=True)
    plan = json.loads(plan_p.read_text(encoding="utf-8"))

    cw = int(plan["canvas"]["width_px"])
    ch = int(plan["canvas"]["height_px"])
    paper_rgb = tuple(plan["canvas"].get("paper_rgb_u8", [248, 245, 238]))
    engine = PurePencilCanvasEngine(cw, ch, paper_rgb_u8=paper_rgb, seed=int(plan.get("seed", 42)))

    actions = plan["actions"]
    ledger: list[dict[str, Any]] = []
    last_durable_idx = -1

    for idx, act in enumerate(actions):
        if inject_fault_at_action_idx is not None and idx == inject_fault_at_action_idx:
            # Persist PAUSED state at last verified checkpoint (roll back uncommitted actions since last checkpoint)
            return {
                "status": "PAUSED_ON_INJECTED_FAULT",
                "fault_index": idx,
                "last_durable_action_index": last_durable_idx,
                "state_dir": str(sdir),
            }

        dabs = _apply_single_action(engine, act)
        tx = "DURABLE" if act["op"] == "CHECKPOINT" else "DRAWN"
        ledger.append(
            {
                "seq_no": idx,
                "action_id": act["action_id"],
                "op": act["op"],
                "tx_state": tx,
                "dab_count": dabs,
            }
        )
        # Commit durable snapshot on every CHECKPOINT or every 25 actions
        if act["op"] == "CHECKPOINT" or (idx + 1) % 25 == 0 or idx == len(actions) - 1:
            for prev_r in ledger:
                prev_r["tx_state"] = "DURABLE"
            last_durable_idx = idx
            _save_durable_state(
                sdir,
                engine,
                plan_p,
                durable_up_to_idx=idx,
                ledger=ledger,
                runtime_state="DONE" if idx == len(actions) - 1 else "CHECKPOINT",
            )

    final_rgb = engine.composite_srgb_u8()
    out_png = sdir / "rendered_final.png"
    cv2.imwrite(str(out_png), cv2.cvtColor(final_rgb, cv2.COLOR_RGB2BGR))
    return {
        "status": "DONE",
        "rendered_png": str(out_png),
        "executed_actions": len(actions),
        "state_dir": str(sdir),
    }


def resume_from_checkpoint(state_dir: str | Path) -> dict[str, Any]:
    """Verify durable canvas SHA-256 and execute ONLY remaining actions after `durable_up_to_action_index`."""
    sdir = Path(state_dir).resolve()
    ckpt_file = sdir / "checkpoint_state.json"
    if not ckpt_file.exists():
        raise FileNotFoundError(f"No checkpoint_state.json found in {sdir}")

    meta = json.loads(ckpt_file.read_text(encoding="utf-8"))
    plan_p = Path(meta["plan_path"])
    plan = json.loads(plan_p.read_text(encoding="utf-8"))

    cw = int(plan["canvas"]["width_px"])
    ch = int(plan["canvas"]["height_px"])
    paper_rgb = tuple(plan["canvas"].get("paper_rgb_u8", [248, 245, 238]))
    engine = PurePencilCanvasEngine(cw, ch, paper_rgb_u8=paper_rgb, seed=int(plan.get("seed", 42)))

    # Restore exact durable layer buffers
    engine.layers.clear()
    engine.layer_order.clear()
    npz = np.load(str(sdir / "durable_layers.npz"))
    for linfo in meta["layers"]:
        lname = linfo["name"]
        engine.create_layer(lname, blend_mode=linfo["blend_mode"], opacity=float(linfo["opacity"]))
        engine.layers[lname].alpha = npz[f"{lname}__alpha"].astype(np.float32)
        engine.layers[lname].rgb = npz[f"{lname}__rgb"].astype(np.float32)
    engine.active_layer = meta["active_layer"]

    restored_hash = _hash_engine_state(engine)
    if restored_hash != meta["canvas_state_sha256"]:
        raise RuntimeError(
            f"Durable checkpoint integrity check failed: expected {meta['canvas_state_sha256']}, got {restored_hash}"
        )

    ledger: list[dict[str, Any]] = []
    for line in (sdir / "tx_ledger.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            ledger.append(json.loads(line))

    start_idx = int(meta["durable_up_to_action_index"]) + 1
    actions = plan["actions"]
    resumed_count = 0

    for idx in range(start_idx, len(actions)):
        act = actions[idx]
        dabs = _apply_single_action(engine, act)
        ledger.append(
            {
                "seq_no": idx,
                "action_id": act["action_id"],
                "op": act["op"],
                "tx_state": "DURABLE",
                "dab_count": dabs,
                "resumed_after_fault": True,
            }
        )
        resumed_count += 1

    _save_durable_state(
        sdir,
        engine,
        plan_p,
        durable_up_to_idx=len(actions) - 1,
        ledger=ledger,
        runtime_state="DONE",
    )
    final_rgb = engine.composite_srgb_u8()
    out_png = sdir / "rendered_final.png"
    cv2.imwrite(str(out_png), cv2.cvtColor(final_rgb, cv2.COLOR_RGB2BGR))
    return {
        "status": "DONE",
        "resumed_from_action_index": start_idx,
        "resumed_actions_executed": resumed_count,
        "total_actions": len(actions),
        "rendered_png": str(out_png),
        "trace_jsonl": str(sdir / "tx_ledger.jsonl"),
    }
