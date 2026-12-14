"""Adversarial checks on an offline run, without a Krita installation."""
import hashlib
import json

import cv2
import numpy as np
import pytest

from tools.verify_v4_native_run import verify_run, _verify_contacts
from src.arch_v2.m5_v2_evaluator import compute_reference_fidelity


def sha(data):
    return hashlib.sha256(data).hexdigest()


event = dict(first_down_s=1., last_up_s=1.2, elapsed_ms=200., down_count=2, up_count=2)


@pytest.mark.parametrize("changes", [
    {"up_count": 1}, {"down_count": True, "up_count": True},
    {"elapsed_ms": 201.}, {"last_up_s": float("nan")},
])
def test_invalid_contact(changes):
    with pytest.raises(ValueError):
        _verify_contacts({**event, **changes})


def test_replay_detects_tampering(tmp_path):
    live = tmp_path / "krita_live"
    ipc = live / "live_ipc" / "session"
    ipc.mkdir(parents=True)
    target = np.full((32, 32, 3), 245, np.uint8)
    reference = tmp_path / "ref.png"
    cv2.imwrite(str(reference), target)
    canvas = target.copy()
    context = {"reference_hash": sha(target.tobytes()), "plan_hash": "plan"}
    for i, cmd in enumerate(["OBSERVE", "EXECUTE_BATCH", "FINISH"], 1):
        bid = f"batch_{i:04}"
        identity = dict(session_id="test", batch_id=bid, request_id=bid, state_revision=i,
                        canvas_revision=i, command=cmd, context=context, task_id="task")
        actions = [{"action_id": "pen", "op": "DRAW_STROKE"}] if i == 2 else []
        req = dict(**identity, previous_canvas_revision=i-1, actions=actions)
        (ipc / f"{bid}.json").write_text(json.dumps(req))
        if actions:
            canvas[10:15] = 0
        x, y = (0, 0) if i == 3 else (244, 174)
        padded = cv2.copyMakeBorder(canvas, y, y, x, x, cv2.BORDER_CONSTANT)
        image = live / "rendered_final.png" if i == 3 else ipc / f"{bid}_canvas.png"
        cv2.imwrite(str(image), padded)
        obs = sha(cv2.cvtColor(canvas, cv2.COLOR_BGR2BGRA).tobytes())[:16]
        transform = dict(pad_x=x, pad_y=y, orig_w=32, orig_h=32, doc_w=32+2*x, doc_h=32+2*y,
                         coordinate_space="document_px", origin="top_left")
        rec = dict(**identity, canvas_transform=transform, canvas_png_sha256=sha(image.read_bytes()),
                   live_obs_hash=obs, live_obs_bytes=4096, status="FINISHED" if i == 3 else "BATCH_DONE",
                   executed_action_ids=["pen"] if actions else [], stylus_timing={"pen": event} if actions else {})
        (ipc / f"{bid}_receipt.json").write_text(json.dumps(rec))
    trace = live / "execution.jsonl"
    trace.write_text(json.dumps(dict(seq_no=0, action_id="pen", live_obs_hash=obs, stylus_timing=event)))
    (tmp_path / image.name).write_bytes(image.read_bytes())
    finish = dict(status="OK", canvas_png_sha256=sha(image.read_bytes()), execution_trace_sha256=sha(trace.read_bytes()))
    (live / "krita_result.json").write_text(json.dumps(finish))
    contacts = dict(stroke_receipts=1, contact_pairs=2, additional_contacts=1, multi_contact_strokes=1)
    summary = dict(terminal_status="PARTIAL", plan_hash="plan", evaluation_input_sha256=finish["canvas_png_sha256"],
                   reference_fidelity=compute_reference_fidelity(target, canvas),
                   krita_live_telemetry=dict(finish_result=finish, dispatched_contacts=contacts))
    path = tmp_path / "v2_run_summary.json"
    path.write_text(json.dumps(summary))
    assert verify_run(tmp_path, reference)["terminal_status"] == "PARTIAL"
    execution = tmp_path / "v2_execution_report.json"
    execution.write_text(json.dumps({"decision_context": {"plan_hash": "plan"}}))
    with pytest.raises(ValueError, match="Missing retained decision"):
        verify_run(tmp_path, reference)
    execution.unlink()
    with pytest.raises(FileNotFoundError):
        verify_run(tmp_path, reference, require_video=True)
    path.write_text(json.dumps({**summary, "reference_fidelity": {}}))
    with pytest.raises(ValueError, match="metrics"):
        verify_run(tmp_path, reference)
    path.write_text(json.dumps(summary))
    (ipc / "batch_0002_canvas.png").write_bytes(image.read_bytes())
    with pytest.raises(ValueError, match="PNG hash"):
        verify_run(tmp_path, reference)
    (ipc / "batch_0003_receipt.json").unlink()
    with pytest.raises(ValueError, match="Missing"):
        verify_run(tmp_path, reference)


@pytest.mark.parametrize("krita_exit,encoder_exit,expected", [
    (7, None, 7), (0, None, 0), (0, 3, 1), (0, 0, 1),
])
def test_session_exit_survives_window_manager_cleanup(tmp_path, krita_exit, encoder_exit, expected):
    import subprocess
    from src.arch_v2.krita_live_session import _session_command

    script = f"""
    openbox() {{ :; }}
    krita() {{ sleep 0.05; return {krita_exit}; }}
    ffmpeg() {{ return {encoder_exit or 0}; }}
    """
    video = tmp_path / "test file.mp4" if encoder_exit is not None else None
    status = subprocess.run(["sh", "-c", script + _session_command(800, 600, video)], timeout=5)
    assert status.returncode == expected


def test_native_calibration_design_pairs_identical_paths_without_overlap():
    from tools.probe_v4_krita_ink import _actions, _conditions
    rows = _conditions()
    assert len(set(rows)) == len(rows) == 32
    assert all(len(set(column)) == 2 for column in zip(*rows))
    first, second = _actions(rows, 1), _actions(rows, 2)
    assert len({a["action_id"] for a in first + second}) == 64
    for i, ((length, width, opacity, speed, pressure), a, b) in enumerate(zip(rows, first, second)):
        assert dict(a, action_id=b["action_id"]) == b
        assert a["size_px"] == width > 1.62 and a["opacity"] == opacity
        assert a["points"][-1]["t_ms"] == pytest.approx(1000 * length / speed)
        assert {p["pressure"] for p in a["points"]} == {pressure}
        assert {p["y"] for p in a["points"]} == {14. + i * 17}
        assert 8 <= a["points"][0]["y"] < 571 - 8


def test_brush_readbacks_must_match_every_contact():
    from src.arch_v2.krita_live_session import validate_brush_readbacks
    brush = {"preset": "b) Basic-1", "size_px": 1.32, "opacity": .4}
    validate_brush_readbacks({**event, "brush_readbacks": [brush, brush]})
    for readings in ([], [brush], [brush, None], [brush, dict(brush, opacity=1.1)],
                     [brush, dict(brush, preset="")], [brush, dict(brush, size_px=float("nan"))]):
        with pytest.raises(RuntimeError, match="brush readback"):
            validate_brush_readbacks({**event, "brush_readbacks": readings})


def test_crossover_validation_is_disjoint_and_krita_only(tmp_path):
    from tools.probe_v4_krita_ink import _conditions
    from src.v2.v2_production_runner import run_v2_llm_guided_production

    train = _conditions(crossover=True)
    validation = _conditions(crossover=True, validation=True)
    assert len(set(validation)) == 32
    for index, (a, b) in enumerate(zip(zip(*train), zip(*validation))):
        if index == 1:
            assert set(a) == set(b) == {1.62, 1.63}
        else:
            assert set(a).isdisjoint(b)
    with pytest.raises(ValueError, match="requires Krita"):
        run_v2_llm_guided_production(image_path="unused", out_dir=tmp_path, backend="cpu",
                                     hb_nib_calibration=True)


def test_fine_hb_limiter_uses_observation_and_protection_without_mutation():
    from functools import partial
    from src.v2.v2_production_runner import _limit_fine_hb_ink
    limit = partial(_limit_fine_hb_ink, projection=dict(ox=219.5, oy=285.5, scale_x=1., scale_y=1.))

    action = dict(op="DRAW_STROKE", stage="lineart", layer="main_lineart",
                  brush_ref="pencil_hb_calibrated", geometry_source="m2_reference_fallback",
                  size_px=1.4, opacity=1., points=[dict(x=x, y=6., pressure=.6) for x in (1., 24.)])
    blank = np.zeros((12, 25), np.float32)
    target = blank + .55
    assert limit(action, blank, target, None, 1)["opacity"] == 1.
    below = np.ones_like(blank, bool)
    below[7] = False
    assert limit(action, blank, target, below, 1)["provenance_params"]["hb_ink_limit"]["pixels"] == 24
    above = np.ones_like(blank, bool)
    above[5] = False
    assert limit(action, blank, target, above, 1) is action
    dark = blank + .53
    result = limit(action, dark, target, None, 2)
    assert result["opacity"] == .69
    assert result["provenance_params"]["hb_ink_limit"]["revision"] == 2
    assert action["opacity"] == 1. and "provenance_params" not in action
    assert limit(result, dark, target, None, 3) is result
    assert limit(action, dark, target, np.ones_like(blank, bool), 2) is action
    dark[:, :12] = 0.
    protected = blank.astype(bool)
    protected[:, 12:] = True
    assert limit(action, dark, target, protected, 2)["opacity"] == 1.
    assert limit(action, dark, target, ~protected, 2)["opacity"] == .69
    for overrides in (dict(size_px=2.), dict(op="ERASE_STROKE"), dict(stage="shading_wash"),
                      dict(geometry_source="semantic_structure_solver")):
        other = {**action, **overrides}
        assert limit(other, dark, target, None, 2) is other


@pytest.mark.parametrize("bad_export", [False, True])
def test_failed_video_retains_only_verified_export(tmp_path, monkeypatch, bad_export):
    from unittest.mock import Mock
    from src.arch_v2.krita_live_session import KritaBidirectionalSession, RecordingRejected
    import subprocess

    session = KritaBidirectionalSession(tmp_path, record_video=True)
    session.initial_canvas_evidence = {}
    session._proc = Mock()
    session._proc.wait.return_value = 0
    session._proc.poll.return_value = 0
    session.command = Mock(return_value={"canvas_png": "final", "canvas_png_sha256": "verified"})
    trace = tmp_path / "execution.jsonl"
    trace.write_bytes(b"trace")
    (tmp_path / "krita_result.json").write_text(json.dumps(dict(
        status="OK", rendered_png="final", canvas_png_sha256="wrong" if bad_export else "verified",
        trace_jsonl=str(trace))))
    (tmp_path / "krita_live_feedback_recording.mp4").write_bytes(b"truncated")
    monkeypatch.setattr(subprocess, "run", Mock(return_value=Mock(stderr="", stdout="{}")))
    with pytest.raises(RuntimeError) as err:
        session.finish()
    if bad_export:
        assert not isinstance(err.value, RecordingRejected)
        assert "export result mismatch" in str(err.value)
    else:
        assert isinstance(err.value, RecordingRejected)
        result = err.value.result
        assert result["recording"]["timeline_verified"] is False
        assert result["recording"]["sha256"] == sha(b"truncated")
        assert result["execution_trace_sha256"] == sha(b"trace")
    assert not session.frame_available


def test_video_gap_diagnostics_retain_limit_and_bound_report():
    from src.arch_v2.krita_live_session import RecordingDiscontinuity, verify_recording_timeline

    def probe(pts):
        return {"streams": [{"duration": pts[-1] - pts[0] + 1/15, "nb_read_packets": len(pts)}],
                "packets": [{"pts_time": t} for t in pts]}

    assert verify_recording_timeline(probe([439.5, 439.6]), [])["timeline_verified"]
    with pytest.raises(RecordingDiscontinuity) as err:
        verify_recording_timeline(probe([0., 0., .100001, .25]), [])
    diag = err.value.details
    assert diag["nonpositive_intervals"] == 1 and diag["over_limit_intervals"] == 2
    assert diag["intervals"][1]["gap_us"] == 100001
    assert diag["max_pts_gap_s"] == .149999
    with pytest.raises(RecordingDiscontinuity) as err:
        verify_recording_timeline(probe(list(range(90))), [])
    assert len(err.value.details["intervals"]) == 64 and err.value.details["intervals_omitted"] == 25


def test_capture_trace_preserves_input_gaps_and_marks_unmatched_tail(tmp_path):
    from src.arch_v2.capture_trace import capture_trace
    from src.arch_v2.krita_live_session import _session_command

    assert "-debug_ts" not in _session_command(640, 480, tmp_path / "session.mp4")
    assert "-debug_ts" in _session_command(640, 480, tmp_path / "session.mp4", trace=True)
    log = tmp_path / "krita_process.log"
    log.write_text("demuxer -> ist_index:0:0 type:video pkt_pts:11000000\n"
                   "encoder <- type:video frame_pts:0 frame_pts_time:0 time_base:1/1000000\n"
                   "demuxer -> ist_index:0:0 type:video pkt_pts:11120000\n"
                   "encoder <- type:video frame_pts:120000 frame_pts_time:0.12 time_base:1/1000000\n"
                   "demuxer -> ist_index:0:0 type:video pkt_pts:11190000\n"
                   "muxer <- pts:0 latency(total:100.03ms, encode 87.56ms/87%)\n")
    packets = [{"pts_time": "0"}, {"pts_time": "0.12"}]
    receipts = [{"stylus_timing": {"a": event}}]
    clocks = [(10., 1e-6), (10., 1e-6)]
    info = capture_trace(log, packets, receipts, clocks, 100000)
    assert info["status"] == "MATCHED_INPUT_PREFIX" and info["unmatched_input_tail"] == 1
    assert info["max_mux_latency_ms"] == 100.03
    assert info["examples"] == [dict(from_packet=0, gap_us=120000, overlapping_strokes=["a"])]
    # The unmatched final capture is at 1.19s but the last packet is 1.12s.
    def coverage(down, up):
        sample = [{"stylus_timing": {"a": dict(first_down_s=down, last_up_s=up)}}]
        return capture_trace(log, packets, sample, clocks, 100000)["estimated_pen_coverage"]
    assert coverage(1.01, 1.15)["status"] == "OUTSIDE_MATCHED_PTS"
    assert coverage(1.01, 1.15)["last_up_tail_s"] == -.03
    assert coverage(.99, 1.08)["status"] == "OUTSIDE_MATCHED_PTS"
    assert coverage(1., 1.1)["status"] == "BOUNDARY_UNCERTAIN"
    assert coverage(1.01, 1.1)["status"] == "BRACKETED"
    clocks[1] = (10.1, 1e-6)
    assert coverage(1.01, 1.1)["status"] == "UNVERIFIED"
    info = capture_trace(log, packets, receipts, clocks, 100000)
    assert not info["estimated_clock_alignment"] and "overlapping_strokes" not in info["examples"][0]
    packets[1]["pts_time"] = ".121"
    assert capture_trace(log, packets, receipts, clocks, 100000)["status"] == "PTS_MISMATCH"
    assert capture_trace(log, packets[:1], receipts, clocks, 100000)["status"] == "INCOMPLETE_TRACE"


def test_decision_evidence_separates_retried_ids_and_rejects_miscredit():
    import copy
    from tools.verify_v4_native_run import _verify_decision_evidence

    contract = {"task_id": "eye", "goal": "accent"}
    ref = sha(json.dumps(contract, sort_keys=True).encode())
    native = {}
    batches = []
    for step in range(2):
        bid = f"batch_{step}"
        receipt = dict(batch_id=bid, canvas_revision=step+1, session_id="test", canvas_png_sha256=bid)
        params = dict(decision_ref=ref, dispatch_step=step, accent_parent_id="base", synthesis_step=0)
        native[bid] = dict(receipt=receipt, before="paper", after="ink",
                           actions=[("repeat", "eye", params)])
        ev = dict(decision_ref=ref, native_receipt=receipt, frame_before="paper",
                  frame_after_dispatch="ink", acknowledged_ids=["repeat"],
                  observation="BATCH_CHANGED_CANVAS" if step else "RESTORED",
                  retained_ids=["repeat"] if step else [],
                  retained_accents=[dict(action_id="repeat", parent_id="base", synthesis_step=0)] if step else [])
        if not step:
            native[bid]["restored"] = ev["frame_after_restore"] = "paper"
        batches.append(dict(step_seq=step, task_id="eye", decision_evidence=ev))
    retained = [dict(action_id="repeat", provenance_params=params)]
    report = dict(decision_context={"plan_hash": "abc"}, decision_contracts={ref: contract},
                  batch_generation_log=batches)
    result = _verify_decision_evidence(report, "abc", native, retained)
    assert result == dict(attempts=2, retained_actions=1, retained_accent_segments=1)
    for field, value in [("retained_ids", ["repeat"]), ("frame_before", "wrong"),
                         ("frame_after_restore", "wrong"), ("acknowledged_ids", []),
                         ("accent_headroom", {"repeat": 0.}), ("ribbon_headroom", {"repeat": .2}),
                         ("observation", "BATCH_CHANGED_CANVAS"), ("stale_decision_ids", ["repeat"])]:
        bad = copy.deepcopy(report)
        bad["batch_generation_log"][0]["decision_evidence"][field] = value
        with pytest.raises(ValueError):
            _verify_decision_evidence(bad, "abc", native, retained)
    receipt = dict(batch_id="erase", canvas_revision=3, session_id="test", canvas_png_sha256="lighter")
    correction = dict(decision_ref=ref, dispatch_step=1)
    native["erase"] = dict(receipt=receipt, before="ink", after="lighter", correction=True,
                           actions=[("erase1", "eye", correction)])
    event = dict(task_id="eye", step=1, decision_ref=ref, native_receipt=receipt,
                 executed_ids=["erase1"], frame_before="ink", frame_after="lighter", status="ERASER_VERIFIED")
    report["eraser_correction_events"] = [event]
    with pytest.raises(ValueError, match="not retained"):
        _verify_decision_evidence(report, "abc", native, retained)
    kept = retained + [dict(action_id="erase1", provenance_params=correction)]
    assert _verify_decision_evidence(report, "abc", native, kept)["retained_actions"] == 2
    event.update(status="ERASER_RESTORED", frame_restored="ink")
    native["erase"]["restored"] = "ink"
    assert _verify_decision_evidence(report, "abc", native, retained) == result
    with pytest.raises(ValueError, match="rollback"):
        _verify_decision_evidence(report, "abc", native, kept)
    event["step"] = 0
    with pytest.raises(ValueError, match="decision mismatch"):
        _verify_decision_evidence(report, "abc", native, retained)
    report["decision_contracts"][ref]["goal"] = "other"
    with pytest.raises(ValueError, match="digest"):
        _verify_decision_evidence(report, "abc", native, retained)


def test_accent_effect_is_signed_local_and_never_attributed_in_mixed_batches():
    from tools.verify_v4_native_run import _accent_effect

    action = dict(action_id="accent", op="DRAW_STROKE", provenance_params={"accent_parent_id": "base"})
    target = np.array([[[255, 255, 255], [0, 0, 0]]], np.uint8)
    before = np.zeros((1, 2, 4), np.uint8)
    after = before.copy()
    after[0, 0] = 255
    assert _accent_effect([action], before, after, target)["rgb_l1_u8_delta"] == -765
    assert _accent_effect([action], after, before, target)["rgb_l1_u8_delta"] == 765
    after[:, :, 3] = 0
    assert _accent_effect([action], before, after, target)["changed_pixels"] == 1
    assert _accent_effect([action], before, before, target)["changed_pixels"] == 0
    assert _accent_effect([action, {}], before, after, target) == {
        "scope": "MIXED_OR_MULTIPLE", "segments": 1}
    assert _accent_effect([{}], before, after, target) is None
