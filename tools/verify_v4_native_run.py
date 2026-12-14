"""Read-only replay of a complete V4 Krita production run.

Run with python -m tools.verify_v4_native_run RUN_DIRECTORY REFERENCE_IMAGE.
Integrity checks do not certify artistic quality or physical tablet input.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

import cv2
import numpy as np

from src.arch_v2.krita_live_session import RecordingDiscontinuity, validate_brush_readbacks, verify_recording_timeline
from src.arch_v2.m5_v2_evaluator import compute_reference_fidelity


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _read(path):
    return json.loads(path.read_bytes())


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _frame(path, receipt, size, final):
    w, h = size
    dw, dh = (w, h) if final else (max(520, w), max(380, h))
    x, y = (dw - w) // 2, (dh - h) // 2
    expected = dict(orig_w=w, orig_h=h, doc_w=dw, doc_h=dh, pad_x=x, pad_y=y,
                    coordinate_space="document_px", origin="top_left")
    _require(receipt["canvas_transform"] == expected, f"Coordinate mismatch: {path.name}")
    data = path.read_bytes()
    _require(_sha(data) == receipt["canvas_png_sha256"], f"PNG hash mismatch: {path.name}")
    raw = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    _require(raw is not None and raw.dtype == np.uint8 and raw.shape in ((dh, dw, 3), (dh, dw, 4)),
             f"Invalid frame: {path.name}")
    roi = raw[y:y+h, x:x+w]
    if roi.shape[2] == 3:
        roi = cv2.cvtColor(roi, cv2.COLOR_BGR2BGRA)
    _require(receipt["live_obs_bytes"] == roi.nbytes and _sha(roi.tobytes())[:16] == receipt["live_obs_hash"],
             f"Projection mismatch: {path.name}")
    return roi


def _verify_contacts(event):
    down, up = event["down_count"], event["up_count"]
    _require(type(down) is int and type(up) is int and 1 <= down == up <= 4, "Unbalanced contacts")
    start, end, elapsed = event["first_down_s"], event["last_up_s"], event["elapsed_ms"]
    _require(all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in (start, end, elapsed))
             and end >= start and abs(elapsed - 1000 * (end - start)) <= .01, "Invalid contact timing")


def _accent_effect(actions, before, after, target):
    """Immediate RGB error only. Do not attribute mixed batches to a skill."""
    accents = [a for a in actions if (a.get("provenance_params") or {}).get("accent_parent_id")]
    if not accents:
        return None
    if len(actions) != 1 or accents[0]["op"] != "DRAW_STROKE":
        return {"scope": "MIXED_OR_MULTIPLE", "segments": len(accents)}
    a, b = before[:, :, :3], after[:, :, :3]
    changed = np.any(a != b, axis=2)
    # Sum in signed integers: uint8 subtraction wraps before abs().
    ref = target[changed].astype(np.int32)
    pre = int(np.abs(a[changed] - ref).sum(dtype=np.int64))
    post = int(np.abs(b[changed] - ref).sum(dtype=np.int64))
    return {"scope": "SINGLE_SEGMENT", "action_id": accents[0]["action_id"],
            "changed_pixels": int(changed.sum()), "rgb_l1_u8_before": pre,
            "rgb_l1_u8_after": post, "rgb_l1_u8_delta": post - pre}


def _verify_decision_evidence(report, plan_hash, native, retained):
    """Join by attempt, not by reusable action ID. Absence is not success."""
    _require(report["decision_context"]["plan_hash"] == plan_hash, "Decision plan mismatch")
    contracts = report["decision_contracts"]
    for key, contract in contracts.items():
        _require(_sha(json.dumps(contract, sort_keys=True, allow_nan=False).encode()) == key,
                 "Decision contract digest mismatch")
    kept = {(a["provenance_params"]["dispatch_step"], a["action_id"]) for a in retained
            if "decision_ref" in (a.get("provenance_params") or {})}
    seen, steps = set(), set()
    total = accents = 0
    impacts = []
    for batch in report["batch_generation_log"]:
        ev = batch["decision_evidence"]
        step, ref = batch["step_seq"], ev["decision_ref"]
        receipt = ev["native_receipt"]
        bid = receipt["batch_id"]
        _require(bid not in seen and step not in steps and bid in native, f"Decision attempt mismatch: {bid}")
        seen.add(bid)
        steps.add(step)
        tx = native[bid]
        _require(receipt == tx["receipt"] and contracts[ref]["task_id"] == batch["task_id"],
                 f"Decision identity mismatch: {bid}")
        _require((ev["frame_before"], ev["frame_after_dispatch"]) == (tx["before"], tx["after"]),
                 f"Decision frames mismatch: {bid}")
        _require(not tx.get("correction"), f"Correction reported as drawing: {bid}")
        for key in ("accent_headroom", "ribbon_headroom"):
            recorded = ev.get(key, {})
            scales = {aid: params[key] for aid, _, params in tx["actions"] if key in params}
            _require(all(type(v) in (int, float) and 0 <= v <= 1 for v in recorded.values())
                     and {aid: v for aid, v in recorded.items() if v} == scales
                     and all(recorded.get(aid) != 0 for aid, _, _ in tx["actions"]),
                     f"Decision ink mismatch: {bid}")
        ids, survivors, bands = [], [], []
        for aid, task, params in tx["actions"]:
            _require(params.get("decision_ref") == ref and params.get("dispatch_step") == step
                     and task == batch["task_id"], f"Action contract mismatch: {bid}")
            ids.append(aid)
            if (step, aid) in kept:
                survivors.append(aid)
                if params.get("accent_parent_id"):
                    bands.append(dict(action_id=aid, parent_id=params["accent_parent_id"],
                                      synthesis_step=params["synthesis_step"]))
        _require(ids == ev["acknowledged_ids"] and survivors == ev["retained_ids"]
                 and bands == ev["retained_accents"], f"Decision actions mismatch: {bid}")
        if ev.get("frame_after_restore") is not None:
            _require(not survivors and ev["frame_after_restore"] == tx["before"]
                     and tx.get("restored") == tx["before"], f"Decision rollback mismatch: {bid}")
        _require(not ev.get("stale_decision_ids"), f"Stale decision: {bid}")
        if ev.get("frame_after_restore") is not None:
            expected = "RESTORED"
        elif not ids:
            expected = "NO_ACTION"
        elif not survivors:
            expected = "NOT_RETAINED"
        elif tx["before"] == tx["after"]:
            expected = "NO_PIXEL_CHANGE"
        else:
            expected = "BATCH_CHANGED_CANVAS"
        _require(ev.get("observation") == expected, f"Observation mismatch: {bid}")
        if tx.get("accent_effect"):
            impacts.append({"batch_id": bid, "observation": expected,
                            "retained_segments": len(bands), **tx["accent_effect"]})
        total += len(survivors)
        accents += len(bands)
    parents = {b["step_seq"]: b["decision_evidence"] for b in report["batch_generation_log"]}
    for event in report.get("eraser_correction_events", []):
        if event["status"] == "ERASER_BUDGET_EXHAUSTED":
            _require(not event.get("executed_ids"), "Budget-exhausted eraser dispatched")
            continue
        receipt = event.get("native_receipt", {})
        bid, step = receipt.get("batch_id"), event["step"]
        _require(bid in native and bid not in seen and step in parents, "Missing eraser receipt")
        seen.add(bid)
        tx, parent = native[bid], parents[step]
        ref = parent["decision_ref"]
        _require(tx.get("correction") and tx["receipt"] == receipt and event["decision_ref"] == ref
                 and tx["before"] == event["frame_before"] == parent["frame_after_dispatch"]
                 and tx["after"] == event["frame_after"] and tx["after"] != tx["before"],
                 f"Eraser frame mismatch: {bid}")
        ids = [aid for aid, _, _ in tx["actions"]]
        _require(ids and ids == event["executed_ids"] and all(
            task == event["task_id"] == contracts[ref]["task_id"] and params.get("decision_ref") == ref
            and params.get("dispatch_step") == step for _, task, params in tx["actions"]),
            f"Eraser decision mismatch: {bid}")
        if event["status"] == "ERASER_VERIFIED":
            _require(all((step, aid) in kept for aid in ids), f"Eraser not retained: {bid}")
            total += len(ids)
        else:
            expected = (event.get("frame_restored") if event["status"] == "ERASER_RESTORED"
                        else parent.get("frame_after_restore") if event["status"] == "ERASER_BATCH_RESTORED" else None)
            _require(expected and tx.get("restored") == expected and not any((step, aid) in kept for aid in ids)
                     and (event["status"] != "ERASER_RESTORED" or expected == tx["before"]),
                     f"Eraser rollback mismatch: {bid}")
    _require(all(bid in seen or not tx["actions"] for bid, tx in native.items()), "Unreported decision batch")
    return {"attempts": len(steps), "retained_actions": total, "retained_accent_segments": accents,
            **({"accent_frame_effects": impacts} if impacts else {})}


def _transactions(root: Path, reference: Path):
    live = root / "krita_live"
    ipc, = (live / "live_ipc").iterdir()
    target = cv2.imread(str(reference))
    _require(target is not None, "Cannot decode reference")
    h, w = target.shape[:2]
    requests = {p.stem for p in ipc.glob("batch_*.json") if re.fullmatch(r"batch_\d+", p.stem)}
    receipts = sorted(ipc.glob("batch_*_receipt.json"), key=lambda p: int(p.name.split("_")[1]))
    _require(len(requests) == len(receipts) >= 2, "Missing requests or receipts")
    seen, checkpoints, retained, trace, logs = set(), {}, [], [], []
    digest = hashlib.sha256()
    previous = None
    native = {}
    previous_hash = None
    context = None
    restores = 0
    for i, path in enumerate(receipts, 1):
        bid = f"batch_{i:04d}"
        _require(path.name == bid + "_receipt.json", f"Receipt sequence gap: {bid}")
        request_file = ipc / (bid + ".json")
        req, rec = _read(request_file), _read(path)
        for file in (request_file, path):
            digest.update(hashlib.sha256(file.read_bytes()).digest())
        keys = ("session_id", "batch_id", "state_revision", "request_id", "task_id",
                "command", "canvas_revision", "context")
        _require(all(rec[k] == req[k] for k in keys) and rec["request_id"] not in seen, f"Identity: {bid}")
        seen.add(rec["request_id"])
        _require(req["previous_canvas_revision"] == i-1 and rec["canvas_revision"] == i
                 and rec["batch_id"] == bid, f"Revision: {bid}")
        cmd = req["command"]
        _require(cmd in {"OBSERVE", "CHECKPOINT", "RESTORE", "EXECUTE_BATCH", "FINISH"},
                 f"Unknown command: {bid}")
        if i == 1:
            context = (rec["session_id"], rec["context"])
            _require(cmd == "OBSERVE" and context[1]["reference_hash"] == _sha(target.tobytes()), "Reference mismatch")
        _require(context == (rec["session_id"], rec["context"]), f"Foreign context: {bid}")
        final = i == len(receipts)
        _require((cmd == "FINISH") == final and rec["status"] == ("FINISHED" if final else "BATCH_DONE"),
                 f"Incomplete run or failed batch: {bid}")
        image = live / "rendered_final.png" if final else ipc / (bid + "_canvas.png")
        roi = _frame(image, rec, (w, h), final)
        if final:
            _require(np.array_equal(previous, roi), "Final export changed")
        rgb_hash = _sha(cv2.cvtColor(roi, cv2.COLOR_BGRA2RGB).tobytes())[:16]
        linked = [(a["action_id"], a["task_id"], a["provenance_params"]) for a in req["actions"]
                  if "decision_ref" in (a.get("provenance_params") or {})]
        if linked or cmd == "CHECKPOINT":
            correction = bool(linked) and all(a["op"] == "ERASE_STROKE"
                and a.get("geometry_source") == "closed_loop_eraser_correction" for a in req["actions"])
            native[bid] = dict(before=previous_hash, after=rgb_hash, actions=linked, correction=correction,
                               accent_effect=_accent_effect(req["actions"], previous, roi, target),
                               receipt={key: rec[key] for key in (
                                   "session_id", "batch_id", "canvas_revision", "canvas_png_sha256")})
        previous, previous_hash = roi, rgb_hash
        if cmd == "CHECKPOINT":
            # Retain exact branch history, including when restoring a longer
            # branch after first returning to an earlier canvas.
            checkpoints[req["checkpoint_id"]] = (_sha(roi.tobytes()), tuple(retained), bid)
        if cmd == "RESTORE":
            pixel_hash, saved, checkpoint_bid = checkpoints[req["checkpoint_id"]]
            _require(pixel_hash == _sha(roi.tobytes()), f"Restore mismatch: {bid}")
            for prior in reversed(native):
                if prior == checkpoint_bid:
                    break
                if native[prior]["actions"]:
                    native[prior].setdefault("restored", rgb_hash)
            retained = list(saved)
            restores += 1
        mask = req.get("ink_selection_sha256")
        _require(mask == rec.get("ink_selection_sha256"), f"Selection acknowledgement: {bid}")
        if mask is not None:
            _require(re.fullmatch("[0-9a-f]{64}", mask), f"Selection ID: {bid}")
            selection = (ipc / f"selection_{mask}.bin").read_bytes()
            _require(len(selection) == w*h and _sha(selection) == mask, f"Selection bytes: {bid}")
        ids = [a["action_id"] for a in req["actions"]]
        _require(ids == rec["executed_action_ids"] and len(set(ids)) == len(ids), f"Action mismatch: {bid}")
        strokes = [a for a in req["actions"] if a["op"] in {"DRAW_STROKE", "ERASE_STROKE"}]
        timings = rec.get("stylus_timing", {})
        _require(set(timings) == {a["action_id"] for a in strokes}, f"Missing pen events: {bid}")
        for action in strokes:
            aid = action["action_id"]
            event = timings[aid]
            _verify_contacts(event)
            if "brush_readbacks" in event or "document_to_screen" in rec.get("capabilities", {}):
                validate_brush_readbacks(event)
            _require(not trace or event["first_down_s"] >= trace[-1][2]["last_up_s"],
                     f"Overlapping pen events: {bid}")
            trace.append((aid, rec["live_obs_hash"], event))
            retained.append(action)
        logs.append({"receipt": rec})

    trace_file = live / "execution.jsonl"
    trace_sha = _sha(trace_file.read_bytes())
    records = [json.loads(line) for line in trace_file.read_bytes().splitlines()]
    _require(all(row["seq_no"] == i for i, row in enumerate(records)), "Discontinuous execution trace")
    actual = [(row["action_id"], row["live_obs_hash"], row["stylus_timing"])
              for row in records if row.get("stylus_timing")]
    _require(actual == trace, "Trace differs from dispatched strokes")
    scores = compute_reference_fidelity(target, roi[:, :, :3])
    counts = [s[2]["down_count"] for s in trace]
    result = _read(live / "krita_result.json")
    _require(result["status"] == "OK" and result["canvas_png_sha256"] == rec["canvas_png_sha256"],
             "Native export mismatch")
    evidence = {"trace_sha256": trace_sha, "plan_hash": context[1]["plan_hash"],
            "canvas_sha256": rec["canvas_png_sha256"], "receipts": len(logs),
            "transaction_sha256": digest.hexdigest(), "restores": restores,
            "brush_readbacks": sum(len(e.get("brush_readbacks", [])) for _, _, e in trace),
            "dispatches": len(trace), "contact_pairs": sum(counts),
            "post_restore_strokes": len(retained), "sources": dict(Counter(
                a.get("geometry_source", "unknown") for a in retained)),
            "reference_fidelity": scores}


    report_path = root / "v2_execution_report.json"
    report = _read(report_path) if report_path.exists() else {}
    if any(tx["actions"] for tx in native.values()) or "decision_context" in report or "decision_contracts" in report:
        _require(all("decision_ref" in (a.get("provenance_params") or {}) for a in retained),
                 "Missing retained decision reference")
        evidence["decision_evidence"] = _verify_decision_evidence(
            report, context[1]["plan_hash"], native, retained)
    return evidence, logs, counts


def verify_run(root: Path, reference: Path, *, require_video: bool = False) -> dict:
    live = root / "krita_live"
    evidence, logs, counts = _transactions(root, reference)
    scores = evidence["reference_fidelity"]
    summary = _read(root / "v2_run_summary.json")
    telemetry = summary["krita_live_telemetry"]
    _require(counts and telemetry["dispatched_contacts"] == {
        "stroke_receipts": len(counts), "contact_pairs": sum(counts),
        "multi_contact_strokes": sum(count > 1 for count in counts),
        "additional_contacts": sum(counts) - len(counts)}, "Contact totals mismatch")
    finish = telemetry["finish_result"]
    _require(evidence["trace_sha256"] == finish["execution_trace_sha256"], "Trace hash mismatch")
    _require(summary["evaluation_input_sha256"] == _sha((root / "rendered_final.png").read_bytes())
             == evidence["canvas_sha256"] == finish["canvas_png_sha256"],
             "Evaluation input mismatch")
    _require(evidence["plan_hash"] == summary["plan_hash"], "Plan mismatch")
    _require(scores == summary["reference_fidelity"], "Recomputed metrics differ")
    video = live / "krita_live_feedback_recording.mp4"
    timeline = None
    if require_video or telemetry.get("recording_mp4") or video.exists() or finish.get("recording"):
        with video.open("rb") as handle:
            _require(hashlib.file_digest(handle, "sha256").hexdigest() == finish["recording"]["sha256"],
                     "Recording hash mismatch")
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                                "-show_entries", "stream=duration,nb_read_packets:packet=pts_time",
                                "-of", "json", str(video)], capture_output=True, check=True, timeout=60)
        _require(not probe.stderr.strip(), "Recording probe errors")
        timeline = verify_recording_timeline(json.loads(probe.stdout), logs)
    return {**evidence, "terminal_status": summary["terminal_status"], "timeline": timeline}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("reference_image", type=Path)
    parser.add_argument("--require-video", action="store_true")
    args = parser.parse_args()
    try:
        result = verify_run(args.run_directory, args.reference_image, require_video=args.require_video)
    except RecordingDiscontinuity as exc:
        print(json.dumps({"timeline_verified": False, "discontinuity": exc.details}, indent=2))
        raise SystemExit(2) from exc
    print(json.dumps(result, indent=2))
