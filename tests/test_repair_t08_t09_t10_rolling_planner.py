"""T08, T09, T10: Rolling Incremental Planning, Mid-Drawing External Perturbation & Safe Convergence (R04/R07)."""
from __future__ import annotations

import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_repair_t03_t04_scene_graph import _make_synthetic_portrait

from src.arch_v2.canvas_adapter import CpuPurePencilAdapter
from src.arch_v2.contracts import CoordinateFrame, DrawingTask, SceneGraph, SceneObject, StructureState
from src.arch_v2.knowledge_registry import KnowledgeRegistry
from src.arch_v2.rolling_planner import run_rolling_drawing_loop
from src.arch_v2.scene_parser import parse_reference_scene
from src.arch_v2.structure_solver import initialize_structure_state

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_light_contour(slope, darkness, width, retry_limit, *,
                       adapter_cls=CpuPurePencilAdapter, global_action_budget=6000, frame=(80, 48),
                       stage_aware_rollback=False):
    canvas_w, canvas_h = frame
    target = np.zeros((canvas_h, canvas_w), np.float32)
    if slope:
        cv2.line(target, (14, 20), (64, 20 + slope), darkness, 3)
        points = [[float(x), 20. + slope * (x - 14) / 50.] for x in range(14, 65, 5)]
    else:
        target[23:26, 14:65] = darkness
        points = [[float(x), 24.] for x in range(14, 65, 5)]
    bbox = [10, 18, canvas_w - 20, canvas_h - 34]
    scene = SceneGraph("fixture", "fixture", CoordinateFrame(canvas_w, canvas_h), [
        SceneObject("detail", "nose", bbox, {}, {}, .9, bbox),
    ], [])
    task = DrawingTask(
        "draw", "contour", "detail", "nose", "lineart", [], [],
        {"min_coverage": .45, "max_residual_mae": .35},
        max_retries=retry_limit, pdl={"authority": "REQUIRED"},
    )
    primitive = {
        "stroke_id": "s", "points_xy": points, "role": "primary_contour",
        "widths_px": [width] * len(points), "darkness": [.64] * len(points),
    }
    adapter = adapter_cls(canvas_w, canvas_h, target_darkness=target)

    def heavy_stroke(strokes, *_args):
        return [
            replace(s, opacity=1., color_srgb_u8=[0, 0, 0],
                    points=[{**p, "pressure": 1.0} for p in s.points])
            for s in strokes
        ]

    result = run_rolling_drawing_loop(
        scene, StructureState(1, "fixture", frame, {}), adapter, include_draft=False,
        reference_m2_primitives=[primitive], authoritative_tasks=[task],
        target_darkness=target, stroke_synthesizer=heavy_stroke,
        reference_evidence={"line": target, "shade": np.zeros_like(target), "highlights": target < -1},
        global_action_budget=global_action_budget,
        stage_aware_rollback=stage_aware_rollback,
    )
    return task, result, adapter


@pytest.mark.parametrize("stage_aware", [False, True])
def test_stage_rollback_keeps_only_verified_low_ink_contour_progress(stage_aware):
    target = np.zeros((60, 80), np.float32)
    target[30, 14:65] = .10
    bbox = [10, 23, 60, 14]
    scene = SceneGraph("fixture", "fixture", CoordinateFrame(80, 60), [
        SceneObject("detail", "nose", bbox, {}, {}, .9, bbox),
    ], [])
    task = DrawingTask("draw", "line", "detail", "nose", "lineart", [], [],
                       {"min_coverage": .45, "max_residual_mae": .35}, pdl={"authority": "REQUIRED"})
    primitive = {
        "stroke_id": "s", "points_xy": [[float(x), 30.] for x in range(14, 65, 5)],
        "role": "primary_contour", "widths_px": [3.] * 11, "darkness": [.64] * 11,
    }
    adapter = CpuPurePencilAdapter(80, 60, target_darkness=target)

    def stroke(strokes, *_args):
        return [replace(s, opacity=.16, color_srgb_u8=[0, 0, 0],
                        points=[{**p, "pressure": 1.0} for p in s.points]) for s in strokes]

    result = run_rolling_drawing_loop(
        scene, StructureState(1, "fixture", (80, 60), {}), adapter,
        authoritative_tasks=[task], reference_m2_primitives=[primitive], include_draft=False,
        target_darkness=target, reference_evidence={"line": target, "shade": np.zeros_like(target), "highlights": target < -1},
        stroke_synthesizer=stroke, stage_aware_rollback=stage_aware,
    )
    events = [e for e in result["feedback_events"] if e.get("reason") == "CONTOUR_ADVANCE_WITHIN_ROI_TOLERANCE"]
    if stage_aware:
        advance, = events
        assert -1 / 255 <= advance["residual_reduction"] < -.002
        assert advance["quality_after"]["coverage_ratio"] > advance["quality_before"]["coverage_ratio"]
        assert advance["quality_after"]["overink_ratio"] <= advance["overink_cap"]
        assert advance["frame_before"] != advance["frame_after"]
        assert result["terminal_status"] == "QUALITY_PASS"
        assert result["reference_drawn_count"] == 1
    else:
        assert not events
        assert result["terminal_status"] == "PARTIAL_WITH_FAILURES"
        assert result["reference_drawn_count"] == 0


def test_stage_rollback_does_not_waive_overink_for_high_coverage():
    _, result, _ = _run_light_contour(0, .12, 2., 3, stage_aware_rollback=True)
    risky = result["decision_traces"][1]["feedback_outcome"]
    assert risky["quality"]["coverage_ratio"] == 1
    assert risky["quality"]["overink_ratio"] > .30
    assert risky["rolled_back"]
    assert result["final_task_quality"]["draw"]["pass"]


@pytest.mark.parametrize(("slope", "retry_limit", "below_cap"), [
    (0, 3, True), (9, 3, False), (0, 0, False),
])
def test_light_reference_stays_retriable_below_overink_cap(slope, retry_limit, below_cap):
    task, result, adapter = _run_light_contour(slope, .12, 2., retry_limit)
    rollbacks = [e for e in result["feedback_events"] if e.get("reason") == "REGRESSING_BATCH_RESTORED"]
    evidence = [b["decision_evidence"] for b in result["batch_generation_log"]]
    first = evidence[0]
    assert result["decision_contracts"][first["decision_ref"]]["task_id"] == task.task_id
    assert first["observation"] == "RESTORED" and first["acknowledged_ids"]
    assert first["frame_after_dispatch"] != first["frame_before"] == first["frame_after_restore"]
    assert not first["retained_ids"]
    if retry_limit == 0:
        assert task.status == "FAILED" and task.retries_used == 0
        assert result["reference_drawn_count"] == 0
        assert rollbacks[0]["next_opacity_scale"] is None
        assert not adapter.committed_action_ids
        return

    assert evidence[-1]["observation"] == "BATCH_CHANGED_CANVAS"
    assert set(evidence[-1]["retained_ids"]) == adapter.committed_action_ids
    assert evidence[-1]["decision_ref"] == first["decision_ref"]
    assert all(not e["retained_ids"] for e in evidence[:-1])
    second_attempt = result["decision_traces"][1]["feedback_outcome"]
    assert second_attempt["gain"] < -.002
    assert (second_attempt["quality"]["overink_ratio"] < .35) is below_cap
    assert second_attempt["quality"]["coverage_ratio"] > .95
    assert 0 < rollbacks[1]["next_opacity_scale"] < rollbacks[0]["next_opacity_scale"]
    assert task.status == "COMPLETED" and task.retries_used == 2
    assert result["reference_drawn_count"] == 1
    assert result["final_task_quality"]["draw"]["pass"]
    assert len(adapter.committed_action_ids) == 1


@pytest.mark.parametrize("fault", ["none", "geometry_damage", "missing_receipt", "restore_failure", "budget"])
def test_production_eraser_requires_verified_effect_and_restore(fault):
    class FaultAdapter(CpuPurePencilAdapter):
        def execute_bounded_batch(self, strokes):
            result = super().execute_bounded_batch(strokes)
            if fault in {"missing_receipt", "restore_failure"} and strokes and strokes[0].op == "ERASE_STROKE":
                return {**result, "executed_ids": [], "executed_count": 0}
            return result

        def restore(self, checkpoint_id):
            if fault == "restore_failure" and checkpoint_id.endswith("_before_erase"):
                raise RuntimeError("Injected restore failure")
            return super().restore(checkpoint_id)

    if fault == "geometry_damage":
        args = (9, .26, 2., 3)
    else:
        args = (4, .22, 3., 3)
    _, result, adapter = _run_light_contour(
        *args, adapter_cls=FaultAdapter, global_action_budget=2 if fault == "budget" else 6000,
    )
    event, = result["eraser_correction_events"]
    if fault == "none":
        assert event["status"] == "ERASER_VERIFIED"
        assert event["frame_after"] != event["frame_before"]
        assert event["quality_after"]["contour_f1"] == event["quality_before"]["contour_f1"]
        assert event["quality_after"]["overink_ratio"] < event["quality_before"]["overink_ratio"]
        assert set(event["executed_ids"]) <= adapter.committed_action_ids
        assert any(action["op"] == "ERASE_STROKE" for action in result["executed_actions"])
    elif fault == "restore_failure":
        assert event["status"] == result["terminal_status"] == "ROLLBACK_UNVERIFIED"
    elif fault == "budget":
        assert event["status"] == "ERASER_BUDGET_EXHAUSTED"
        assert result["total_executed_strokes"] == 2
    else:
        assert event["status"] == "ERASER_RESTORED"
        assert event["frame_restored"] == event["frame_before"]
        assert all(action["op"] != "ERASE_STROKE" for action in result["executed_actions"])
        if fault == "missing_receipt":
            assert result["unconfirmed_eraser_actions"] == 1


@pytest.mark.skipif(not (shutil.which("krita") and shutil.which("xvfb-run")), reason="requires native Krita/Xvfb")
def test_production_eraser_observes_a_native_action(tmp_path):
    from src.v2.v2_production_runner import KritaLiveCanvasAdapter

    adapter = None

    def make_adapter(w, h, **kwargs):
        nonlocal adapter
        adapter = KritaLiveCanvasAdapter(w, h, out_dir=tmp_path, session_id="auto_eraser", **kwargs)
        return adapter

    try:
        _, result, _ = _run_light_contour(4, .22, 3., 3, adapter_cls=make_adapter, frame=(240, 190))
        events = result["eraser_correction_events"]
        assert events, result["decision_traces"]
        native_action_ids = {
            aid for receipt in adapter.krita_receipts for aid in receipt["stylus_timing"]
        }
        for batch in result["batch_generation_log"]:
            ev = batch["decision_evidence"]
            assert set(ev["acknowledged_ids"]) <= native_action_ids
            assert set(ev["retained_ids"]) <= adapter.committed_action_ids
            assert ev["frame_before"] and ev["frame_after_dispatch"]
        for event in events:
            parent = next(b["decision_evidence"] for b in result["batch_generation_log"]
                          if b["step_seq"] == event["step"])
            assert event["decision_ref"] == parent["decision_ref"]
            rec = next(r for r in adapter.krita_receipts if r["batch_id"] == event["native_receipt"]["batch_id"])
            assert rec["executed_action_ids"] == event["executed_ids"]
            assert rec["canvas_png_sha256"] == event["native_receipt"]["canvas_png_sha256"]
            assert event["status"] in {"ERASER_RESTORED", "ERASER_VERIFIED", "ERASER_BATCH_RESTORED"}
            assert event["executed_ids"] and set(event["executed_ids"]) <= native_action_ids
            assert event["frame_after"] != event["frame_before"]
            if event["status"] == "ERASER_RESTORED":
                assert event["frame_restored"] == event["frame_before"]
        assert adapter.close()["status"] == "OK"
    finally:
        if adapter is not None:
            adapter.session.abort()


@pytest.mark.parametrize("terminal_status", ["ROLLBACK_UNVERIFIED", "OBSERVATION_FAILED"])
def test_production_does_not_score_an_unverified_canvas(monkeypatch, tmp_path, terminal_status):
    from src.v2 import v2_production_runner

    def failed_restore(*_args, **_kwargs):
        events = {"status": terminal_status, "frame_before": "fixture"}
        return {
            "tasks": [], "decision_traces": [], "feedback_events": [], "arbitration_log": [],
            "batch_generation_log": [], "terminal_status": terminal_status,
            "eraser_correction_events": [events], "unconfirmed_eraser_actions": 1,
        }

    image = np.full((176, 176, 3), 255, np.uint8)
    cv2.circle(image, (88, 88), 58, (25, 25, 25), 3)
    path = tmp_path / "line.png"
    assert cv2.imwrite(str(path), image)
    monkeypatch.setattr(v2_production_runner, "run_rolling_drawing_loop", failed_restore)
    out = tmp_path / "output"
    result = v2_production_runner.run_v2_llm_guided_production(
        image_path=path, out_dir=out, strategy_override="direct_contour_focal_first",
        use_cognitive_knowledge=False, use_execution_knowledge=False,
    )
    assert result["ok"] is False and result["summary"]["terminal_status"] == terminal_status
    assert not (out / "rendered_final.png").exists()
    saved = json.loads((out / "v2_execution_report.json").read_text())
    assert saved["eraser_correction_events"][0]["status"] == terminal_status


def _target_dark_from_bgr(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return np.clip(1.0 - gray / max(120.0, float(np.percentile(gray, 96))), 0.0, 1.0)


@pytest.mark.parametrize("with_motor", [False, True])
def test_production_reports_motor_use_separately_from_execution_knowledge(tmp_path, with_motor):
    from src.v2.v2_production_runner import run_v2_llm_guided_production

    image = np.full((104, 120, 3), 255, np.uint8)
    cv2.ellipse(image, (60, 52), (35, 22), 0, 0, 360, (25, 25, 25), 3)
    reference = tmp_path / "contour.png"
    assert cv2.imwrite(str(reference), image)
    result = run_v2_llm_guided_production(
        image_path=reference, out_dir=tmp_path / "run", strategy_override="direct_contour_focal_first",
        use_cognitive_knowledge=False, use_execution_knowledge=False,
        enabled_bionic_ops={"MOTOR_BIOMECHANICS"} if with_motor else set(),
    )["summary"]
    assert result["execution_knowledge_enabled"] is False
    assert result["ke_consumption_funnel"]["counts"]["APPLIED"] == 0
    assert result["bionic_in_loop_active"] is with_motor
    assert bool(result["bionic_operator_telemetry"]["MOTOR_BIOMECHANICS"]) is with_motor


def test_t08_incremental_bounded_batches_and_cache_invalidation() -> None:
    """New mode must NOT pre-compile all strokes before stroke 1; batches respect bounds & invalidate stale cache."""
    img = _make_synthetic_portrait(320, 320, cx=160, cy=145, scale=0.85, with_hand_at=(75, 230))
    td = _target_dark_from_bgr(img)
    sg = parse_reference_scene(img, image_id="t08")
    st = initialize_structure_state(sg, ref_darkness=td)
    adapter = CpuPurePencilAdapter(320, 320, target_darkness=td)
    reg = KnowledgeRegistry()
    reg.register_book_prior(REPO_ROOT / "configs" / "art_theory_priors_v1.json")

    res = run_rolling_drawing_loop(sg, st, adapter, registry=reg, target_darkness=td, max_batch_strokes=32)
    assert res["pregenerated_all_before_stroke_1"] is False
    assert res["actions_pregenerated_before_stroke_1"] == 0
    assert res["incremental_batches"] >= 4
    assert all(b["batch_size"] <= 32 for b in res["batch_generation_log"])
    assert res["cache_invalidations"] >= 1
    assert res["terminal_status"] == "COMPLETED"


def test_t09_mid_drawing_perturbations_change_subsequent_plan() -> None:
    """Mid-drawing external erase, pre-completion, and viewport transform must dynamically alter pending tasks."""
    img = _make_synthetic_portrait(320, 320, cx=160, cy=145, scale=0.85, with_hand_at=(75, 230))
    td = _target_dark_from_bgr(img)
    sg = parse_reference_scene(img, image_id="t09")
    st = initialize_structure_state(sg, ref_darkness=td)
    adapter = CpuPurePencilAdapter(320, 320, target_darkness=td)

    hand_obj = next(o for o in sg.objects if o.object_type == "hand")
    head_obj = next(o for o in sg.objects if o.object_type == "head")
    injected = {"precomplete": False, "erase": False, "viewport": False}

    def _hook(step_seq: int, ad: CpuPurePencilAdapter, cur_st, tasks, obs) -> bool:
        # 1. Pre-complete hand region externally before hand lineart starts -> should SKIP hand lineart!
        if step_seq == 0 and not injected["precomplete"]:
            ad.inject_external_perturbation("precomplete_region", hand_obj.bbox_xywh)
            injected["precomplete"] = True
            return True
        # 2. Change viewport zoom & rotation mid-drawing -> document coordinates must stay consistent!
        if step_seq == 2 and not injected["viewport"]:
            ad.set_viewport(zoom=1.5, rotation_deg=15.0, pan_xy=(20.0, -10.0))
            injected["viewport"] = True
            return True
        # 3. Externally erase head_0 right after head_0 lineart completes -> must schedule repair task!
        head_t = next((t for t in tasks if t.task_id == "lineart_head_0"), None)
        if head_t and head_t.status == "COMPLETED" and not injected["erase"]:
            ad.inject_external_perturbation("erase_region", head_obj.bbox_xywh)
            injected["erase"] = True
            return True
        return False

    res = run_rolling_drawing_loop(sg, st, adapter, target_darkness=td, mid_run_hook=_hook)
    hand_task = next(t for t in res["tasks"] if t["task_id"] == f"lineart_{hand_obj.object_id}")
    assert hand_task["status"] == "SKIPPED", f"Expected pre-completed hand to be SKIPPED, got {hand_task['status']}"
    repair_tasks = [t for t in res["tasks"] if t["stage"] == "repair"]
    assert len(repair_tasks) >= 1, "External erase of completed head_0 must trigger dynamic repair task!"
    assert adapter.coord_frame.zoom == 1.5 and adapter.coord_frame.rotation_deg == 15.0


def test_t10_clean_canvas_no_spurious_erase_and_obs_failure_halts_safely() -> None:
    """Clean run triggers zero unmotivated erasures; observation failure halts honestly without fake VERIFIED."""
    img = _make_synthetic_portrait(320, 320, cx=160, cy=145, scale=0.85)
    td = _target_dark_from_bgr(img)
    sg = parse_reference_scene(img, image_id="t10_clean")
    st = initialize_structure_state(sg, ref_darkness=td)
    adapter = CpuPurePencilAdapter(320, 320, target_darkness=td)
    res_clean = run_rolling_drawing_loop(sg, st, adapter, target_darkness=td)
    assert res_clean["terminal_status"] == "COMPLETED"
    unmotivated = [a for a in res_clean["executed_actions"] if a.get("op") == "ERASE_STROKE" and not a.get("evidence_obs_revision")]
    assert unmotivated == []

    # Observation failure -> halts cleanly with OBSERVATION_FAILED!
    adapter_fail = CpuPurePencilAdapter(320, 320, target_darkness=td)
    adapter_fail._simulate_obs_failure = True
    res_fail = run_rolling_drawing_loop(sg, initialize_structure_state(sg, ref_darkness=td), adapter_fail, target_darkness=td)
    assert res_fail["terminal_status"] == "OBSERVATION_FAILED"
    assert res_fail["total_executed_strokes"] == 0


def test_restored_overwide_contour_reduces_brush_footprint_without_losing_coverage():
    task, result, adapter = _run_light_contour(0, .8, 4., 3)
    first, second = [trace["feedback_outcome"] for trace in result["decision_traces"]]
    assert first["rolled_back"] and first["gain"] > 0
    before, after = first["quality"], second["quality"]
    assert before["overink_ratio"] > .35
    retry, = [e for e in result["feedback_events"] if "next_width_scales" in e]
    scale = retry["next_width_scales"]["s"]
    assert 0 < scale < 1
    action, = result["executed_actions"]
    assert action["size_px"] == pytest.approx(4 * scale)
    assert after["coverage_ratio"] == before["coverage_ratio"] == 1
    assert after["overink_ratio"] < .1
    assert after["foreground_mae"] < before["foreground_mae"]
    assert task.status == "COMPLETED" and len(adapter.committed_action_ids) == 1


def test_tone_retry_does_not_dampen_a_different_path_in_the_same_task():
    target = np.zeros((60, 80), np.float32)
    target[20:23, 14:65] = .12
    target[36:39, 14:65] = .75
    bbox = [10, 12, 60, 36]
    scene = SceneGraph("fixture", "fixture", CoordinateFrame(80, 60), [
        SceneObject("detail", "nose", bbox, {}, {}, .9, bbox),
    ], [])
    task = DrawingTask("draw", "contour", "detail", "nose", "lineart", [], [],
                       {"min_coverage": .45, "max_residual_mae": .35},
                       max_batch_strokes=1, max_retries=3, pdl={"authority": "REQUIRED"})
    primitives = [dict(stroke_id=name, points_xy=[[float(x), y] for x in range(14, 65, 5)],
                       role="primary_contour", widths_px=[2.] * 11, darkness=[.64] * 11)
                  for name, y in (("light", 21.), ("dark", 37.))]
    attempts = []

    class RecordingAdapter(CpuPurePencilAdapter):
        def execute_bounded_batch(self, strokes):
            for stroke in strokes:
                attempts.append((stroke.provenance_params["reference_geometry_id"], stroke.opacity))
            return super().execute_bounded_batch(strokes)

    def heavy(strokes, *_):
        return [replace(s, opacity=1., color_srgb_u8=[0]*3,
                        points=[{**p, "pressure": 1.} for p in s.points]) for s in strokes]

    run_rolling_drawing_loop(
        scene, StructureState(1, "fixture", (80, 60), {}), RecordingAdapter(80, 60, target_darkness=target),
        include_draft=False, authoritative_tasks=[task], reference_m2_primitives=primitives,
        target_darkness=target, stroke_synthesizer=heavy, max_batch_strokes=1,
        reference_evidence={"line": target, "shade": np.zeros_like(target), "highlights": target < -1})
    assert attempts[0] == ("light", 1.)
    assert any(name == "light" and opacity < 1 for name, opacity in attempts)
    assert next(opacity for name, opacity in attempts if name == "dark") == 1.
