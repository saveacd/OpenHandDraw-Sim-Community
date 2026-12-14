import json
import shutil

import numpy as np
import pytest

from src.arch_v2.canvas_adapter import CpuPurePencilAdapter
from src.arch_v2.contracts import CoordinateFrame, DrawingTask, SceneGraph, SceneObject, StructureState
from src.arch_v2.rolling_planner import run_rolling_drawing_loop


def test_full_scene_scope_propagates_through_m1_and_vam_and_binds_the_cache(tmp_path):
    import cv2

    from src.v2.v2_production_runner import _load_reference_geometry, run_v2_llm_guided_production

    image = np.full((84, 148, 3), 255, np.uint8)
    cv2.ellipse(image, (74, 40), (59, 32), 0, 0, 360, (29, 29, 29), 2)
    cv2.circle(image, (51, 34), 9, (29, 29, 29), 2)
    cv2.circle(image, (96, 34), 9, (29, 29, 29), 2)
    reference = tmp_path / "wide.png"
    assert cv2.imwrite(str(reference), image)

    out = tmp_path / "full"
    run_v2_llm_guided_production(image_path=reference, out_dir=out, planner_mode="plan_only",
                                 reference_scope="full_scene", use_cognitive_knowledge=False,
                                 use_execution_knowledge=False)
    artwork = json.loads((out / "analysis" / "artwork_ir.json").read_text())
    assert not any(obj["object_id"] == "eye_roi_0" for obj in artwork["objects"])
    vam = json.loads((out / "vam.json").read_text())
    assert vam["reference_scope"] == "full_scene"
    assert vam["reference_geometry"]["current_ribbon_model"]
    graph_path = out / "analysis" / "stroke_graph.json"
    graph = json.loads(graph_path.read_text())
    assert len(vam["reference_geometry"]["artwork_sha256"]) == 64
    assert vam["reference_geometry"]["current_semantic_provenance"]
    manifest_path = out / "analysis" / "mask_manifest.json"
    original = manifest_path.read_bytes()
    manifest = json.loads(original)
    for version in (None, True, 1.0, 2):
        if version is None:
            del manifest["semantic_provenance_version"]
        else:
            manifest["semantic_provenance_version"] = version
        manifest_path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="Conflict deferral requires current M1"):
            run_v2_llm_guided_production(
                image_path=reference, out_dir=tmp_path / f"legacy-{version}", planner_mode="plan_only",
                analysis_dir=out / "analysis", reference_scope="full_scene", defer_geometry_conflicts=True,
                use_cognitive_knowledge=False, use_execution_knowledge=False)
        metadata = {}
        _load_reference_geometry(reference, out / "analysis", image_size=(148, 84),
                                 generate=False, reference_scope="full_scene", geometry_metadata=metadata)
        assert metadata["current_semantic_provenance"] is False
    manifest_path.write_bytes(original)
    original_owner = graph["primitives"][0]["object_id"]
    graph["primitives"][0]["object_id"] = next(
        obj["object_id"] for obj in artwork["objects"] if obj["object_id"] != original_owner)
    graph_path.write_text(json.dumps(graph))
    with pytest.raises(ValueError, match="stroke ownership mismatch"):
        _load_reference_geometry(reference, out / "analysis", image_size=(148, 84),
                                 generate=False, reference_scope="full_scene")
    graph["primitives"][0]["object_id"] = original_owner
    assert vam["reference_geometry"]["current_ridge_model"]
    version = graph["stats"].pop("ridge_model_version")
    graph_path.write_text(json.dumps(graph))
    with pytest.raises(ValueError, match="Stale M2 ridge"):
        _load_reference_geometry(reference, out / "analysis", image_size=(148, 84),
                                 generate=True, reference_scope="full_scene")
    metadata = {}
    _load_reference_geometry(reference, out / "analysis", image_size=(148, 84),
                             generate=False, reference_scope="full_scene", geometry_metadata=metadata)
    assert not metadata["current_ridge_model"]
    graph["stats"]["ridge_model_version"] = version
    del graph["stats"]["ribbon_model_version"]
    graph_path.write_text(json.dumps(graph))
    with pytest.raises(ValueError, match="Stale M2"):
        _load_reference_geometry(reference, out / "analysis", image_size=(148, 84),
                                 generate=True, reference_scope="full_scene")
    metadata = {}
    _load_reference_geometry(reference, out / "analysis", image_size=(148, 84),
                             generate=False, reference_scope="full_scene", geometry_metadata=metadata)
    assert not metadata["current_ribbon_model"] and metadata["ribbon_model_version"] == "UNKNOWN"
    for feature in ("ribbon_feedback", "separate_ink_passes"):
        with pytest.raises(ValueError, match="requires current M2 ribbon parents"):
            run_v2_llm_guided_production(
                image_path=reference, out_dir=tmp_path / feature, planner_mode="plan_only",
                analysis_dir=out / "analysis", reference_scope="full_scene",
                use_cognitive_knowledge=False, use_execution_knowledge=False, **{feature: True})
    assert metadata["graph_sha256"] != vam["reference_geometry"]["graph_sha256"]
    assert any(region["semantic_type"] == "head" for region in vam["regions"].values())
    with pytest.raises(ValueError, match="reference scope mismatch"):
        _load_reference_geometry(reference, out / "analysis", image_size=(148, 84), generate=False)

    cropped = tmp_path / "eye"
    run_v2_llm_guided_production(image_path=reference, out_dir=cropped, planner_mode="plan_only",
                                 reference_scope="eye_crop", use_cognitive_knowledge=False,
                                 use_execution_knowledge=False)
    artwork = json.loads((cropped / "analysis" / "artwork_ir.json").read_text())
    assert artwork["objects"][0]["object_id"] == "eye_roi_0"
    with pytest.raises(ValueError, match="reference scope mismatch"):
        _load_reference_geometry(reference, cropped / "analysis", image_size=(148, 84),
                                 generate=False, reference_scope="full_scene")


def test_geometry_only_scope_keeps_measured_paths_without_anatomy(tmp_path, monkeypatch):
    import cv2

    from src.v2 import vam
    from src.v2.v2_production_runner import run_v2_llm_guided_production

    def unexpected_grounding(*_args, **_kwargs):
        pytest.fail("geometry-only scope requested semantic grounding")

    monkeypatch.setattr(vam, "refine_scene_with_vlm_grounding", unexpected_grounding)
    image = np.full((84, 148, 3), 255, np.uint8)
    cv2.rectangle(image, (18, 18), (125, 68), (29, 29, 29), 2)
    cv2.line(image, (19, 19), (123, 68), (29, 29, 29), 2)
    reference = tmp_path / "geometric.png"
    assert cv2.imwrite(str(reference), image)
    out = tmp_path / "geometry"
    result = run_v2_llm_guided_production(image_path=reference, out_dir=out, reference_scope="geometry_only",
                                 local_curvature_window_px=4.,
                                 strategy_override="direct_contour_focal_first", use_cognitive_knowledge=False,
                                 use_execution_knowledge=False)
    artwork = json.loads((out / "analysis" / "artwork_ir.json").read_text())
    assert result["summary"]["bionic_operator_telemetry"]["MOTOR_BIOMECHANICS"] > 0
    assert [obj["object_type"] for obj in artwork["objects"]] == ["generic_contour_group"]
    anchor_map = json.loads((out / "vam.json").read_text())
    assert anchor_map["reference_scope"] == "geometry_only"
    assert anchor_map["vlm_grounding_meta"]["reason"] == "GEOMETRY_ONLY_SCOPE"
    assert {region["semantic_type"] for region in anchor_map["regions"].values()} == {"UNKNOWN_RESIDUAL"}
    report = json.loads((out / "v2_execution_report.json").read_text())
    assert report["tasks"] and {task["object_type"] for task in report["tasks"]} == {"residual_cluster"}
    assert sum(batch["executed_count"] for batch in report["batch_generation_log"]) > 0


@pytest.mark.parametrize(("scenario", "status"), [
    ("empty", "PARTIAL_WITH_FAILURES"),
    ("dependency", "BLOCKED_DEPENDENCIES"),
    ("budget", "BUDGET_EXHAUSTED"),
    ("observation", "OBSERVATION_FAILED"),
])
def test_required_drawing_cannot_complete_without_observed_ink(scenario, status):
    target = np.zeros((32, 32), dtype=np.float32)
    target[6:25, 15:17] = .6
    scene = SceneGraph("sample", "test", CoordinateFrame(32, 32), [
        SceneObject("sample", "eye", [4, 4, 24, 24], {}, {}, .9, [4, 4, 24, 24]),
    ], [])
    state = StructureState(revision=1, reference_version="test", canvas_wh=(32, 32), models={})
    adapter = CpuPurePencilAdapter(32, 32)
    adapter._simulate_obs_failure = scenario == "observation"
    task = DrawingTask(
        "required", "draw eye", "sample", "eye", "lineart",
        ["missing"] if scenario == "dependency" else [], [],
        {"min_coverage": .3, "max_residual_mae": .22}, pdl={"authority": "REQUIRED"},
    )
    result = run_rolling_drawing_loop(
        scene, state, adapter, global_action_budget=0 if scenario == "budget" else 1,
        authoritative_tasks=[task], include_draft=False, target_darkness=target,
        reference_evidence={"line": target, "shade": np.zeros_like(target), "highlights": target < -1},
    )
    assert result["terminal_status"] == status
    assert result["total_executed_strokes"] == 0
    assert task.status != "COMPLETED"
    if scenario == "dependency":
        blocked, = result["feedback_events"]
        assert blocked["reason"] == "TASK_BLOCKED_BY_DEPENDENCIES"
        assert blocked["dependencies"] == {"missing": "MISSING"}
    elif scenario == "empty":
        diagnostic = result["batch_generation_log"][0]["empty_candidate_diagnostic"]
        assert diagnostic["reference_bound"] == 0 and diagnostic["frame_hash"]


@pytest.mark.parametrize("scenario", ["role", "guard"])
def test_empty_reference_diagnostic_distinguishes_role_and_protection(scenario):
    target = np.zeros((30, 40), dtype=np.float32)
    target[12:15, 4:36] = .58
    protected = np.full_like(target, scenario == "guard", dtype=bool)
    bbox = [2, 7, 36, 14]
    scene = SceneGraph("fixture", "fixture", CoordinateFrame(40, 30), [
        SceneObject("frame", "eyewear_glasses", bbox, {}, {}, .9, bbox),
    ], [])
    task = DrawingTask("frame", "frame", "frame", "eyewear_glasses", "lineart", [], [],
                       {"min_coverage": .3, "max_residual_mae": .35}, pdl={"authority": "REQUIRED"})
    callbacks = []

    def replan(_, summary, _adapter):
        callbacks.append(summary)
        return {"ok": False}

    result = run_rolling_drawing_loop(
        scene, StructureState(1, "fixture", (40, 30), {}), CpuPurePencilAdapter(40, 30), include_draft=False,
        authoritative_tasks=[task], target_darkness=target, replan_callback=replan,
        reference_evidence={"line": target, "shade": np.zeros_like(target), "highlights": protected},
        reference_m2_primitives=[{
            "stroke_id": "rim", "object_id": "frame",
            "role": "hatching_shade" if scenario == "role" else "primary_contour",
            "points_xy": [[4., 13.], [35., 13.]], "darkness": [.55, .55], "widths_px": [2., 2.],
        }],
    )
    assert task.status == "FAILED" and result["total_executed_strokes"] == 0
    diagnostic = result["batch_generation_log"][0]["empty_candidate_diagnostic"]
    assert diagnostic["reference_bound"] == 1
    assert callbacks[0]["empty_candidate_diagnostic"] == diagnostic
    intent = callbacks[0]["intent"]
    assert intent["acknowledged_count"] == 0
    assert intent["dispatch_changed_canvas"] == "FALSE"
    assert intent["current_frame"] == callbacks[0]["canvas_frame_hash"]
    assert intent["causal_contribution"] == "UNVERIFIED"
    if scenario == "role":
        assert diagnostic["reference_filtered"] == {"ROLE_MISMATCH": 1}
        assert not diagnostic["reference_guard_rejected_ids"]
    else:
        assert diagnostic["reference_candidates_before_guard"] == 1
        assert diagnostic["reference_guard_rejected_ids"] == ["rim"]


@pytest.mark.parametrize("budget", [1, 1000])
def test_draft_batch_obeys_global_stroke_budget_after_motor_expansion(budget):
    from dataclasses import replace

    from src.arch_v2.structure_solver import initialize_structure_state

    box = [10, 8, 62, 49]
    scene = SceneGraph("fixture", "fixture", CoordinateFrame(80, 65), [
        SceneObject("head", "head", box, {"center": [40., 32.]}, {}, .9, box),
    ], [])
    target = np.zeros((65, 80), dtype=np.float32)
    target[24:28, 17:60] = .5
    task = DrawingTask("draft", "construct", "head", "head", "structure_draft", [], [],
                       {"min_coverage": .1}, pdl={"authority": "REQUIRED"})
    task.max_batch_strokes = 1
    expanded = []

    def motor(strokes, _task, _params, _hints):
        expanded.extend(replace(stroke, stroke_id=f"{stroke.stroke_id}_{i}")
                        for stroke in strokes for i in range(2))
        return expanded

    result = run_rolling_drawing_loop(
        scene, initialize_structure_state(scene), CpuPurePencilAdapter(80, 65, target_darkness=target),
        authoritative_tasks=[task], global_action_budget=budget, target_darkness=target,
        stroke_synthesizer=motor,
        reference_evidence={"line": target, "shade": np.zeros_like(target), "highlights": target < -1},
    )
    assert len(expanded) > 1
    if budget >= len(expanded):
        assert result["total_executed_strokes"] == len(expanded)
        assert task.status == "COMPLETED"
        return
    assert result["total_executed_strokes"] == 1
    assert result["terminal_status"] == "BUDGET_EXHAUSTED"
    assert task.status != "COMPLETED"
    assert result["batch_generation_log"][0]["draft_strokes_limited_by_budget"] == len(expanded) - 1


def test_replan_cycle_preserves_original_dependencies_and_blocking_evidence():
    target = np.zeros((32, 32), dtype=np.float32)
    target[10:24, 15:17] = .6
    bbox = [4, 4, 24, 24]
    scene = SceneGraph("sample", "test", CoordinateFrame(32, 32), [
        SceneObject("face", "eye", bbox, {}, {}, .9, bbox),
    ], [])
    primary = DrawingTask("primary", "outline", "face", "eye", "lineart", [], [],
                          {"min_coverage": .3}, pdl={"authority": "REQUIRED"})
    secondary = DrawingTask("secondary", "detail", "face", "eye", "lineart", ["primary"], [],
                            {"min_coverage": .3}, pdl={"authority": "REQUIRED"})

    def cyclic_patch(task, _summary, _adapter):
        return {"ok": True, "revised_task": {"id": task.task_id, "depends_on": ["secondary"]}}

    result = run_rolling_drawing_loop(
        scene, StructureState(1, "test", (32, 32), {}), CpuPurePencilAdapter(32, 32),
        authoritative_tasks=[primary, secondary], include_draft=False, target_darkness=target,
        replan_callback=cyclic_patch,
        reference_evidence={"line": target, "shade": np.zeros_like(target), "highlights": target < -1},
    )
    assert primary.status == "FAILED" and primary.dependencies == []
    assert secondary.status == "BLOCKED" and secondary.dependencies == ["primary"]
    assert any(e.get("reason") == "L1_REPLAN_DEPENDENCIES_REJECTED" for e in result["feedback_events"])
    blocked, = [e for e in result["feedback_events"] if e.get("reason") == "TASK_BLOCKED_BY_DEPENDENCIES"]
    assert blocked["dependencies"] == {"primary": "FAILED"}


@pytest.mark.parametrize("supported", [True, False])
def test_tiny_light_residual_uses_reference_pixels_before_noise_filter(supported):
    target = np.zeros((32, 32), dtype=np.float32)
    if supported:
        target[13:16, 14:18] = .14
    else:
        target[4:12, 4:28] = .75
    bbox = [4, 4, 24, 24]
    scene = SceneGraph("sample", "test", CoordinateFrame(32, 32), [], [])
    cluster = "residual_0"
    task = DrawingTask("residual", "fill missing line", cluster, "residual_cluster", "lineart", [], [],
                       {"min_coverage": .25, "max_residual_mae": .35}, pdl={"authority": "REQUIRED"})
    primitive = {"stroke_id": "small", "points_xy": [[14., 14.], [17., 14.]], "role": "primary_contour",
                 "widths_px": [1.8, 1.8], "darkness": [.12, .12]}
    adapter = CpuPurePencilAdapter(32, 32)
    result = run_rolling_drawing_loop(
        scene, StructureState(1, "test", (32, 32), {}), adapter,
        authoritative_tasks=[task], include_draft=False, target_darkness=target,
        reference_coverage={"by_region": {}, "residual_clusters": {cluster: [primitive]},
                            "residual_bboxes": {cluster: bbox}, "counts": {}},
        reference_evidence={"line": target, "shade": np.zeros_like(target), "highlights": target < -1},
    )
    if supported:
        assert not result["filtered_reference_noise_ids"]
        assert result["batch_generation_log"][0]["executed_count"] == 1
        assert adapter.current_darkness()[14, 15] > .085
    else:
        assert result["filtered_reference_noise_ids"] == ["small"]
        assert result["reference_drawn_count"] == 0 and task.status == "FAILED"
        diagnostic = result["batch_generation_log"][0]["empty_candidate_diagnostic"]
        assert diagnostic["reference_filtered"] == {"RESIDUAL_NOISE_FILTER": 1}


def test_shader_preserves_highlight_and_ignores_isolated_contour():
    from src.arch_v2.candidate_arbitrator import guard_stroke_footprints
    from src.arch_v2.contracts import StrokePlan
    from src.arch_v2.rolling_planner import _task_drawing_masks

    scene = SceneGraph("sample", "test", CoordinateFrame(32, 22), [], [])
    task = DrawingTask("shade", "shade", "unresolved", "residual_cluster", "shading_wash", [], [], {})
    blank = np.zeros((22, 32), np.float32)
    line = blank.copy()
    line[10, 3:27] = 1.
    evidence = {"shade": blank.copy(), "line": line, "highlights": blank.astype(bool)}
    stroke = StrokePlan(
        "stroke", "shade", "unresolved", "shading_wash", "shading_wash", "test", 1,
        [{"x": 3., "y": 10., "pressure": .8, "t_ms": 0.},
         {"x": 27., "y": 10., "pressure": .8, "t_ms": 110.}],
        "pencil_hatch_fine", 2., [30] * 3, 110.,
    )
    allowed, support = _task_drawing_masks(task, scene, {}, evidence, blank, line)
    assert not guard_stroke_footprints([stroke], allowed, support=support)
    evidence["shade"][5:16, 2:30] = .35
    evidence["highlights"][5:16, 14:18] = True
    allowed, support = _task_drawing_masks(task, scene, {}, evidence, blank, evidence["shade"])
    paths = guard_stroke_footprints([stroke], allowed, support=support)
    assert len(paths) == 2
    assert max(point["x"] for point in paths[0].points) < 14
    assert min(point["x"] for point in paths[1].points) >= 18
    allowed, support = _task_drawing_masks(task, scene, {}, evidence, evidence["shade"] + .2, evidence["shade"])
    assert not guard_stroke_footprints([stroke], allowed, support=support)


def test_native_pixel_regression_is_rolled_back_with_negative_gain():
    class BadRenderer(CpuPurePencilAdapter):
        def execute_bounded_batch(self, strokes):
            result = super().execute_bounded_batch(strokes)
            if result["executed_count"]:
                self.inject_external_perturbation("darken_region", [4, 4, 24, 24], intensity=.98)
            return result

    target = np.zeros((32, 32), dtype=np.float32)
    target[6:25, 14:18] = .6
    scene = SceneGraph("sample", "test", CoordinateFrame(32, 32), [
        SceneObject("sample", "eye", [3, 3, 26, 26], {}, {}, .9, [3, 3, 26, 26]),
    ], [])
    state = StructureState(1, "test", (32, 32), {})
    task = DrawingTask("r", "line", "sample", "eye", "lineart", [], [],
                       {"min_coverage": .3, "max_residual_mae": .22}, pdl={"authority": "REQUIRED"})
    adapter = BadRenderer(32, 32)
    result = run_rolling_drawing_loop(
        scene, state, adapter, authoritative_tasks=[task], include_draft=False,
        target_darkness=target, reference_m2_primitives=[
            {"stroke_id": "ref1", "points_xy": [[15., 7.], [15., 22.]], "role": "primary_contour"},
        ],
        reference_evidence={"line": target, "shade": np.zeros_like(target), "highlights": target < -1},
    )
    rollback = next(event for event in result["feedback_events"] if event.get("reason") == "REGRESSING_BATCH_RESTORED")
    assert rollback["raw_gain"] < 0 < rollback["restore_gain"]
    assert result["batch_generation_log"][0]["acknowledged_geometry"]
    assert not any(row["retained_geometry"] for row in result["batch_generation_log"])
    assert result["terminal_status"] == "PARTIAL_WITH_FAILURES"
    assert adapter.current_darkness().max() < .01


def test_live_task_plan_rejects_absent_config_and_compiles_card_text(monkeypatch, tmp_path):
    from src.v2 import llm_planner
    from src.v2.vam import build_visual_anchor_map

    class CardHub:
        def search(self, *args, **kwargs):
            return [{"id": "KC_test", "content_hash": "a" * 64, "card": {
                "concept": "soft edge",
                "theory_explanation": "Anchor the contour at the nearer corner before tapering the far end.",
                "counter_examples": ["Do not cut a clear silhouette at an occluded edge."],
            }}]

    ref = tmp_path / "local_fixture.png"
    ref.touch()  # The relay function is replaced below and never reads or sends the image.
    scene = SceneGraph("sample", "test", CoordinateFrame(80, 80), [
        SceneObject("eye", "eye", [10, 10, 60, 30], {}, {}, .9, [10, 10, 60, 30]),
    ], [])
    vam, _ = build_visual_anchor_map(np.full((80, 80, 3), 255, dtype=np.uint8), scene=scene)
    monkeypatch.setattr(llm_planner, "load_local_env", lambda: None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    planner = llm_planner.CognitiveDrawingPlanner(mode="economy")
    no_api = planner.generate_and_compile_plan(vam, strict_api=True, image_path=ref)
    assert no_api["code"] == "STRICT_API_UNAVAILABLE" and no_api["requests_used"] == 0

    calls = []
    rid, reg = next(iter(vam.regions.items()))

    def fixture_relay(prompt, **kwargs):
        assert "Anchor the contour at the nearer corner" in prompt
        assert "Do not cut a clear silhouette" in prompt
        calls.append(prompt)
        taper = .7 if "nearer corner" in prompt else .1
        return {
            "strategy_selected": "direct_contour_focal_first", "priority_region_ids": [rid],
            "tasks": [{
                "id": "focus", "stage": "lineart", "authority": "REQUIRED",
                "region_refs": [{"id": rid, "revision": reg.revision}], "depends_on": [],
                "strategy": {"id": "prioritize contour", "knowledge_refs": ["KC_test"]},
                "skills": [{"id": "EXPRESSIVE_STROKE", "params": {"exit_taper": taper}}],
            }],
        }, {"status": "OK", "model": "fixture"}

    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://fixture.invalid")
    monkeypatch.setattr(llm_planner, "call_multimodal_relay_planner", fixture_relay)
    planner = llm_planner.CognitiveDrawingPlanner(hub=CardHub(), mode="economy")
    result = planner.generate_and_compile_plan(vam, image_path=ref, strict_api=True)
    assert result["ok"] and len(calls) == result["requests_used"] == 1
    assert result["ir"]["priority_region_ids"] == [rid]
    assert [(t["id"], t["skills"][0]["params"]["exit_taper"]) for t in result["ir"]["tasks"]] == [("focus", .7)]


@pytest.mark.parametrize(("reserve", "total", "compiled", "rescue_ok"), [
    (0, 3, True, ()),
    (2, 5, True, (True, True)),
    (2, 5, True, (False, True)),
    (2, 5, False, ()),
])
def test_initial_revisions_preserve_opt_in_rescue_budget(
    monkeypatch, tmp_path, reserve, total, compiled, rescue_ok,
):
    from src.v2 import llm_planner
    from src.v2.vam import build_visual_anchor_map

    image = np.full((32, 32, 3), 255, dtype=np.uint8)
    scene = SceneGraph("sample", "test", CoordinateFrame(32, 32), [
        SceneObject("eye", "eye", [2, 2, 24, 24], {}, {}, .9, [2, 2, 24, 24]),
    ], [])
    vam, _ = build_visual_anchor_map(image, scene=scene)
    rid, region = next(iter(vam.regions.items()))
    ref = tmp_path / "reference.png"
    ref.touch()
    task = {
        "id": "first", "stage": "lineart", "authority": "REQUIRED",
        "region_refs": [{"id": rid, "revision": region.revision}], "depends_on": [],
        "strategy": {"id": "contour", "knowledge_refs": []},
        "skills": [{"id": "EXPRESSIVE_STROKE", "params": {"exit_taper": .5}}],
    }
    second = {**task, "id": "second"}
    calls = []

    def relay(prompt, **_kwargs):
        calls.append(prompt)
        if "A drawing task failed" in prompt:
            failed = prompt.split("Failed task: ", 1)[1].split(" Canvas feedback:", 1)[0]
            requested = second if '"id": "second"' in failed else task
            if requested is task and not rescue_ok[0]:
                return None, {"status": "RELAY_ERROR"}
            return {"revised_task": requested}, {"model": "fixture", "status": "OK"}
        tasks = [task, second] if len(calls) == 3 and compiled else []
        return {
            "strategy_selected": "direct_contour_focal_first",
            "priority_region_ids": [rid],
            "tasks": tasks,
        }, {"model": "fixture", "status": "OK"}

    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://fixture.invalid")
    monkeypatch.setattr(llm_planner, "load_local_env", lambda: None)
    monkeypatch.setattr(llm_planner, "call_multimodal_relay_planner", relay)
    planner = llm_planner.CognitiveDrawingPlanner(
        mode="quality", max_requests=total, reserved_replan_requests=reserve,
        use_cognitive_knowledge=False,
    )
    result = planner.generate_and_compile_plan(vam, image_path=ref, strict_api=True)
    assert result["ok"] is compiled
    assert len(calls) == planner.initial_requests_used == 3
    if not compiled:
        assert result["code"] == "INVALID_API_PLAN"
        assert planner.request_budget()["remaining_requests"] == 2
        assert planner.generate_and_compile_plan(vam, image_path=ref, strict_api=True)["code"] == "RESOURCE_LIMIT"
        assert len(calls) == 3
        return

    for failed_task, ok in zip((task, second), rescue_ok):
        response = planner.replan_failed_task_with_canvas_feedback(
            failed_task=failed_task, feedback_summary={"existing_tasks": [task, second]},
            vam=vam, canvas_png_path=ref, strict_api=True,
        )
        assert response["ok"] is ok, response
        if ok:
            assert response["revised_task"]["id"] == failed_task["id"]
        else:
            assert response["code"] == "LIVE_REPLAN_FAILED"
    denied = planner.replan_failed_task_with_canvas_feedback(
        failed_task=task, feedback_summary={}, vam=vam, canvas_png_path=ref, strict_api=True,
    )
    assert denied["code"] == "RESOURCE_LIMIT"
    assert len(calls) == planner.requests_used == total
    assert planner.request_budget()["replan_requests_used"] == len(rescue_ok)


@pytest.mark.parametrize("decision", ["KEEP", "PATCH", "unsafe", "invalid", "relay_error"])
def test_phase_review_reservation_requires_new_canvas_and_valid_decision(monkeypatch, tmp_path, decision):
    from src.v2 import llm_planner
    from src.v2.vam import build_visual_anchor_map

    image = np.full((32, 32, 3), 255, dtype=np.uint8)
    scene = SceneGraph("sample", "test", CoordinateFrame(32, 32), [
        SceneObject("eye", "eye", [2, 2, 24, 24], {}, {}, .9, [2, 2, 24, 24]),
    ], [])
    vam, _ = build_visual_anchor_map(image, scene=scene)
    rid, region = next(iter(vam.regions.items()))
    reference, canvas = tmp_path / "reference.png", tmp_path / "canvas.png"
    for path in (reference, canvas):
        path.touch()
    task = {
        "id": "focus", "stage": "lineart", "authority": "REQUIRED",
        "region_refs": [{"id": rid, "revision": region.revision}], "depends_on": [],
        "strategy": {"id": "contour", "knowledge_refs": []},
        "skills": [{"id": "EXPRESSIVE_STROKE", "params": {"exit_taper": .5}}],
    }
    calls = []

    def relay(prompt, **kwargs):
        calls.append(prompt)
        if "normal drawing phase transition" in prompt:
            assert kwargs["image_paths"] == [reference, canvas] and kwargs["max_retries"] == 0
            if decision == "relay_error":
                return None, {"status": "RELAY_ERROR", "http_status": 403, "error_type": "HTTPError",
                              "http_attempts": 1, "body": "untrusted provider content"}
            response = {"decision": "PATCH" if decision == "unsafe" else decision, "rationale": "fixture"}
            if decision in {"PATCH", "unsafe"}:
                response["revised_task"] = {**task, "id": "rebound" if decision == "unsafe" else "focus",
                                            "skills": [{"id": "EXPRESSIVE_STROKE", "params": {"exit_taper": .7}}]}
            return response, {"model": "fixture", "status": "OK", "http_attempts": 1}
        if "A drawing task failed" in prompt:
            return {"revised_task": task}, {"model": "fixture", "status": "OK"}
        return {"strategy_selected": "direct_contour_focal_first", "priority_region_ids": [rid],
                "tasks": [task]}, {"model": "fixture", "status": "OK"}

    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://fixture.invalid")
    monkeypatch.setattr(llm_planner, "load_local_env", lambda: None)
    monkeypatch.setattr(llm_planner, "call_multimodal_relay_planner", relay)
    planner = llm_planner.CognitiveDrawingPlanner(
        mode="economy", reserved_replan_requests=1, reserve_phase_review=True, use_cognitive_knowledge=False,
    )
    assert planner.generate_and_compile_plan(vam, image_path=reference, strict_api=True)["ok"]
    kwargs = {"failed_task": task, "vam": vam, "reference_image_path": reference, "canvas_png_path": canvas}
    feedback = {"canvas_frame_hash": "a" * 64, "previous_frame_hash": "a" * 64, "canvas_revision": 2}
    assert planner.replan_failed_task_with_canvas_feedback(
        **kwargs, feedback_summary=feedback, phase_review=True,
    )["code"] == "PHASE_REVIEW_NO_NEW_CANVAS_EVIDENCE"
    assert planner.replan_failed_task_with_canvas_feedback(**kwargs, feedback_summary={})["ok"]
    assert planner.replan_failed_task_with_canvas_feedback(**kwargs, feedback_summary={})["code"] == "RESOURCE_LIMIT"
    assert len(calls) == 2
    feedback["canvas_frame_hash"] = "b" * 64
    review = planner.replan_failed_task_with_canvas_feedback(**kwargs, feedback_summary=feedback, phase_review=True)
    assert review["relay"]["http_attempts"] == 1
    if decision in {"KEEP", "PATCH"}:
        assert review["ok"] and review["decision"] == decision
        assert review["kc_context"]["included_ids"] == []
        if decision == "PATCH":
            assert review["revised_task"]["skills"][0]["params"]["exit_taper"] == .7
    else:
        assert not review["ok"]
        assert review["code"] == {
            "unsafe": "REPLAN_TASK_ID_MISMATCH", "invalid": "INVALID_PHASE_REVIEW_DECISION",
            "relay_error": "LIVE_PHASE_REVIEW_FAILED",
        }[decision]
        if decision == "relay_error":
            assert review["relay"]["http_status"] == 403
            assert review["relay"]["error_type"] == "HTTPError"
            assert "body" not in review["relay"]
    assert not planner.replan_failed_task_with_canvas_feedback(**kwargs, feedback_summary=feedback, phase_review=True)["ok"]
    assert len(calls) == 3
    assert planner.request_budget()["phase_review_requests_used"] == planner.request_budget()["replan_requests_used"] == 1


@pytest.mark.parametrize(("content_type", "end", "expected_status"), [
    ("text/event-stream", b'data: [DONE]\n\n', "OK"),
    ("application/json", b'data: {"choices":[{"finish_reason":"stop"}]}\n\n', "OK"),
    ("text/event-stream", b'', "RELAY_ERROR"),
    ("text/event-stream", b'data: {"choices":[{"finish_reason":"length"}]}\n\ndata: [DONE]\n\n', "RELAY_ERROR"),
    ("text/event-stream", b'data: bad-json\n\ndata: [DONE]\n\n', "RELAY_ERROR"),
])
def test_multimodal_stream_requires_complete_response(monkeypatch, content_type, end, expected_status):
    import io
    import urllib.request

    from src.v2 import llm_planner

    body = (b'data: {"choices":[{"delta":{"content":"{\\"tasks\\":[]}"}}]}\n\n'
            b'data: {"choices":[],"usage":{"total_tokens":42}}\n\n' + end)
    calls = []

    def urlopen(req, **_kwargs):
        calls.append(req)
        response = io.BytesIO(body)
        response.headers = {"Content-Type": content_type}
        return response

    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://fixture.invalid")
    monkeypatch.setattr(llm_planner, "load_local_env", lambda: None)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    parsed, meta = llm_planner.call_multimodal_relay_planner("fixture")
    assert meta["status"] == expected_status
    assert meta["http_attempts"] == len(calls) == 1
    assert meta["usage"] == {"total_tokens": 42}
    assert meta["attempt_log"][0]["content_chunks"] == 1
    assert len(meta["attempt_log"][0]["content_sha256"]) == 64
    assert parsed == ({"tasks": []} if expected_status == "OK" else None)


@pytest.mark.parametrize("after_headers", [False, True])
def test_multimodal_transport_does_not_retry_without_authorization(monkeypatch, after_headers):
    import io
    import urllib.request

    from src.v2 import llm_planner

    class InterruptedStream(io.BytesIO):
        headers = {"Content-Type": "text/event-stream"}

        def __iter__(self):
            yield b'data: {"choices":[{"delta":{"content":"{"}}]}\n'
            raise TimeoutError

    calls = []

    def urlopen(req, **_kwargs):
        calls.append(req)
        if after_headers:
            return InterruptedStream()
        raise TimeoutError

    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://fixture.invalid")
    monkeypatch.setattr(llm_planner, "load_local_env", lambda: None)
    monkeypatch.setattr(llm_planner.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    parsed, meta = llm_planner.call_multimodal_relay_planner("fixture", max_retries=int(after_headers))
    assert parsed is None and meta["status"] == "RELAY_ERROR"
    assert meta["http_attempts"] == len(calls) == 1 and meta["usage"] is None
    attempt, = meta["attempt_log"]
    assert attempt["opened"] is after_headers
    assert attempt.get("content_bytes", 0) == int(after_headers)


def test_multimodal_retries_transient_http_error_and_accepts_plain_json(monkeypatch):
    import io
    import urllib.error
    import urllib.request

    from src.v2 import llm_planner

    attempts = []

    def urlopen(req, **_kwargs):
        attempts.append(req)
        if len(attempts) == 1:
            raise urllib.error.HTTPError(req.full_url, 503, "fixture", None, None)
        response = io.BytesIO(b'{"choices":[{"message":{"content":"{\\"tasks\\":[]}"},"finish_reason":"stop"}]}')
        response.headers = {"Content-Type": "application/json"}
        return response

    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://fixture.invalid")
    monkeypatch.setattr(llm_planner, "load_local_env", lambda: None)
    monkeypatch.setattr(llm_planner.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    parsed, meta = llm_planner.call_multimodal_relay_planner("fixture", max_retries=1)
    assert parsed == {"tasks": []}
    assert meta["status"] == "OK" and meta["http_attempts"] == len(attempts) == 2
    first, second = meta["attempt_log"]
    assert first["http_status"] == 503 and first["backoff_s"] == 2.5
    assert second["transport"] == "JSON" and second["opened"]


def test_context_packing_never_truncates_structured_conditions():
    from src.v2.llm_planner import _pack_kc_context

    condition = "发根已放置，脸部外轮廓可见"
    cards = {
        "oversize": {"strategy": "发束" * 3000, "preconditions": [condition]},
        "complete": {"preconditions": [condition], "dependencies": ["root_line"], "confidence": .72,
                     "runtime_purpose": "L3_CORRECTION_GUARD", "artist_id": "a", "knowledge_scope": "artist"},
    }
    payload, omitted = _pack_kc_context(cards)
    assert omitted == ["oversize"]
    included, = payload
    assert included["preconditions"] == [condition]
    assert included["artist_id"] == "a" and included["knowledge_scope"] == "artist"
    assert included["runtime_purpose"] == "L3_CORRECTION_GUARD"
    assert included["dependencies"] == ["root_line"] and included["confidence"] == .72
    assert "completion_conditions" in included["unknown_fields"]
    assert len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) <= 5200


def test_feedback_context_filters_the_frozen_release_by_region_and_stage(monkeypatch, tmp_path):
    from src.v2 import llm_planner
    from src.v2.dkh import DrawingKnowledgeHub
    from src.v2.vam import build_visual_anchor_map

    hub = DrawingKnowledgeHub(root=tmp_path / "knowledge")
    condition = "Eye contour must be present before edge retouch."
    for card_id, stage, precondition in [
        ("KC_contour", "lineart", condition), ("KC_shading", "shading_wash", "SHADING_ONLY_CONDITION"),
    ]:
        hub.add_cognitive_card({
            "id": card_id, "version": "1.0.0", "concept": "eye contour",
            "status": "PROMOTED", "intent_status": "OBSERVED", "applicable_objects": ["eye"],
            "applicable_stages": [stage], "preconditions": [precondition],
        }, "eye contour")
    hub.publish_release("rel_feedback")
    scene = SceneGraph("sample", "test", CoordinateFrame(32, 32), [
        SceneObject("eye", "eye", [2, 2, 24, 24], {}, {}, .9, [2, 2, 24, 24]),
    ], [])
    vam, _ = build_visual_anchor_map(np.full((32, 32, 3), 255, dtype=np.uint8), scene=scene)
    rid, region = next(iter(vam.regions.items()))
    task = {
        "id": "recover", "stage": "lineart", "authority": "REQUIRED", "depends_on": [],
        "region_refs": [{"id": rid, "revision": region.revision}],
        "strategy": {"id": "continue", "knowledge_refs": []},
        "skills": [{"id": "DRAW_CURVE", "params": {}}],
    }
    ref = tmp_path / "reference.png"
    ref.touch()
    emitted = iter([("KC_shading", "lineart"), ("KC_contour", "shading_wash"), ("KC_contour", "lineart")])

    def relay(prompt, **_kwargs):
        assert condition in prompt and "SHADING_ONLY_CONDITION" not in prompt
        card_id, stage = next(emitted)
        revised = {**task, "stage": stage, "strategy": {"id": "continue", "knowledge_refs": [card_id]}}
        return {"revised_task": revised}, {"status": "OK", "model": "fixture"}

    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://fixture.invalid")
    monkeypatch.setattr(llm_planner, "load_local_env", lambda: None)
    monkeypatch.setattr(llm_planner, "call_multimodal_relay_planner", relay)
    planner = llm_planner.CognitiveDrawingPlanner(hub, release_id="rel_feedback", contextual_kc=True,
                                                   rank_cognitive_retrieval=True)
    kwargs = dict(failed_task=task, feedback_summary={}, vam=vam, reference_image_path=ref, strict_api=True)
    denied = planner.replan_failed_task_with_canvas_feedback(**kwargs)
    assert denied["code"] == "REPLAN_UNVERIFIED_KNOWLEDGE_REF"
    denied_stage_change = planner.replan_failed_task_with_canvas_feedback(**kwargs)
    assert denied_stage_change["code"] == "REPLAN_UNVERIFIED_KNOWLEDGE_REF"
    accepted = planner.replan_failed_task_with_canvas_feedback(**kwargs)
    assert accepted["ok"] and accepted["kc_context"]["included_ids"] == ["KC_contour"]
    assert accepted["kc_context"]["card_provenance"][0]["version"] == "1.0.0"
    assert accepted["requests_used"] == 3


@pytest.mark.parametrize(("rank_a", "rank_b", "required", "expected"), [
    (0, 1, False, ["a", "b"]),
    (1, 0, False, ["b", "a"]),
    (1, 0, True, ["a", "b"]),
])
def test_pdl_ready_priority_uses_task_identity(rank_a, rank_b, required, expected):
    canvas = np.zeros((32, 32), np.float32)
    scene = SceneGraph("sample", "test", CoordinateFrame(32, 32), [
        SceneObject("left", "eye", [1, 1, 14, 30], {}, {}, .9, [1, 1, 14, 30]),
        SceneObject("right", "eye", [16, 1, 14, 30], {}, {}, .9, [16, 1, 14, 30]),
    ], [])
    tasks = [
        DrawingTask("a", "left", "left", "eye", "lineart", [], [], {},
                    pdl={"priority_rank": rank_a, "authority": "REQUIRED" if required else "PREFERRED"}),
        DrawingTask("b", "right", "right", "eye", "lineart", [], [], {},
                    pdl={"priority_rank": rank_b, "authority": "PREFERRED"}),
    ]
    result = run_rolling_drawing_loop(
        scene, StructureState(1, "test", (32, 32), {}), CpuPurePencilAdapter(32, 32), include_draft=False,
        authoritative_tasks=tasks, target_darkness=canvas,
        reference_evidence={"line": canvas, "shade": canvas, "highlights": canvas < -1},
    )
    assert [entry["task_id"] for entry in result["batch_generation_log"]] == expected


def test_measured_eye_and_eyewear_ownership_beats_overlapping_boxes():
    from src.arch_v2.coverage_conserver import conserve_reference_geometry
    from src.arch_v2.scene_parser import bind_measured_facial_features

    def scene_object(oid, kind, bbox):
        return SceneObject(oid, kind, bbox, {}, {}, .9, bbox)
    scene = SceneGraph("fixture", "fixture", CoordinateFrame(100, 50), [
        scene_object("head_0", "head", [4, 4, 92, 40]),
        scene_object("eye_right", "eye", [78, 10, 17, 10]),
    ], [])
    definitions = [
        ("eye_left", "eye", [14, 12, 22, 14]),
        ("eye_right", "eye", [62, 10, 22, 14]),
        ("glasses_0", "eyewear_glasses", [10, 10, 80, 25]),
    ]
    objects = [
        {"object_id": oid, "object_type": kind, "bbox_xywh": bbox, "confidence": .9,
         "evidence_kind": "measured", "parent_id": "head_0"}
        for oid, kind, bbox in definitions
    ]
    paths = [
        {"stroke_id": f"{oid}_{i}", "object_id": oid, "points_xy": [[x + 7, y + 2 + i], [x + 15, y + 2 + i]]}
        for oid, _, (x, y, _, _) in definitions for i in range(3)
    ]
    # This part of the measured frame physically overlaps the left-eye box.
    paths[-1]["points_xy"] = [[18, 16], [24, 18]]
    bind_measured_facial_features(scene, objects, paths)
    ownership = conserve_reference_geometry(scene, paths, require_contained_geometry=True)["by_region"]
    assert [p["stroke_id"] for p in ownership["eye_left"]] == [f"eye_left_{i}" for i in range(3)]
    assert [p["stroke_id"] for p in ownership["glasses_0"]] == [f"glasses_0_{i}" for i in range(3)]
    assert next(o for o in scene.objects if o.object_id == "eye_right").bbox_xywh == [62, 10, 22, 14]


def test_reference_fragments_wait_for_next_batch_without_crossing_protection():
    target = np.zeros((30, 40), dtype=np.float32)
    target[12:15, 4:36] = .58
    target[12:15, 17:23] = 0.
    protected = np.zeros_like(target, dtype=bool)
    protected[:, 17:23] = True
    scene = SceneGraph("fixture", "fixture", CoordinateFrame(40, 30), [
        SceneObject("frame", "eyewear_glasses", [2, 7, 36, 14], {}, {}, .9, [2, 7, 36, 14]),
    ], [])
    task = DrawingTask("frame", "frame", "frame", "eyewear_glasses", "lineart", [], [],
                       {"min_coverage": .3, "max_residual_mae": .35}, max_batch_strokes=1,
                       pdl={"authority": "REQUIRED", "origin": "reference_preservation"})
    adapter = CpuPurePencilAdapter(40, 30)
    result = run_rolling_drawing_loop(
        scene, StructureState(1, "fixture", (40, 30), {}), adapter, include_draft=False,
        authoritative_tasks=[task], target_darkness=target,
        reference_evidence={"line": target, "shade": np.zeros_like(target), "highlights": protected},
        reference_m2_primitives=[{
            "stroke_id": "rim", "object_id": "frame", "role": "primary_contour",
            "points_xy": [[4., 13.], [35., 13.]], "darkness": [.55, .55], "widths_px": [2., 2.],
        }],
    )
    assert [batch["executed_count"] for batch in result["batch_generation_log"]] == [1, 1]
    assert result["reference_drawn_count"] == 1
    decision, = result["arbitration_log"]
    assert [b["deferred_reference_input_count"] for b in result["batch_generation_log"]] == [0, 1]
    assert decision["decision"] == "REFERENCE_CONSTRAINED" and decision["step_seq"] == 0
    for step, batch in enumerate(result["batch_generation_log"]):
        assert batch["acknowledged_geometry"] == batch["retained_geometry"] == {"reference_constrained_m2": 1}
        assert result["executed_actions"][step]["provenance_params"]["dispatch_step"] == step
    assert decision["constrained_reference_candidates"] == 2
    assert decision["semantic_candidates_before_guard"] == decision["semantic_candidates"] == 0
    assert decision["semantic_score"] is None
    assert len(result["executed_actions"]) == 2
    assert all(action["geometry_source"] == "reference_constrained_m2"
               and action["opacity"] == 1. for action in result["executed_actions"])
    actual = adapter.current_darkness()
    assert actual[:, :17].max() > .12 and actual[:, 23:].max() > .12
    assert actual[protected].max() < .01


def test_closed_loop_and_adjacent_highlight_contours_are_preserved_without_spill():
    import math
    from src.arch_v2.candidate_arbitrator import guard_stroke_footprints
    from src.arch_v2.contracts import StrokePlan

    h, w = 40, 40
    highlights = np.zeros((h, w), dtype=bool)
    highlights[18:22, 18:22] = True  # Enclosed corneal highlight right beside iris contour
    allowed = ~highlights
    support = np.ones((h, w), dtype=bool)

    # Closed circular iris loop starting/ending at nearly identical coordinates, Grazing 1px outside highlight
    pts = []
    for k in range(25):
        ang = 2.0 * math.pi * k / 24.0
        pts.append({"x": 20.0 + 4.2 * math.cos(ang), "y": 20.0 + 4.2 * math.sin(ang), "pressure": 0.65, "t_ms": k * 5.0})
    # Also clip one point into highlight to force chunk path (`all_safe == False`) with nearly closed endpoints
    pts[0] = {"x": 20.0, "y": 20.0, "pressure": 0.65, "t_ms": 0.0}
    pts[-1] = {"x": 20.1, "y": 20.0, "pressure": 0.65, "t_ms": 120.0}
    loop = StrokePlan(
        "iris_loop", "eye", "eye_left", "lineart", "main_lineart", "m2_reference_fallback", 1,
        pts, "pencil_hb_calibrated", 3.2, [24, 24, 24], 120.0,
        provenance_params={"reference_geometry_id": "STK_IRIS"},
    )
    guarded = guard_stroke_footprints([loop], allowed, support=support, adapt_edge_width=True)
    assert len(guarded) >= 1
    adapter = CpuPurePencilAdapter(w, h)
    adapter.execute_bounded_batch(guarded)
    dark = adapter.current_darkness()
    assert dark[~highlights].max() > 0.16
    assert dark[highlights].max() < 0.01


def test_cpu_protected_batch_keeps_existing_selection_and_clips_draft_ink():
    from src.arch_v2.contracts import StrokePlan

    adapter = CpuPurePencilAdapter(52, 40)
    selection = np.full((40, 52), 255, np.uint8)
    selection[:, :8] = 0
    adapter.engine.selection_mask = selection
    protected = np.zeros(selection.shape, dtype=bool)
    protected[:, 20:25] = True
    stroke = StrokePlan(
        "draft", "test", "region", "structure_draft", "sketch_guides", "test", 1,
        [
            {"x": 2., "y": 19., "pressure": .9, "t_ms": 0.},
            {"x": 47., "y": 19., "pressure": .9, "t_ms": 245.},
        ],
        "pencil_hb_calibrated", 5., [20] * 3, 245.,
    )
    before = adapter.current_darkness().copy()
    assert adapter.execute_protected_batch([stroke], protected)["executed_ids"] == ["draft"]
    after = adapter.current_darkness()
    assert np.array_equal(before[protected], after[protected])
    assert np.array_equal(before[:, :8], after[:, :8])
    assert np.max(after[:, 9:17] - before[:, 9:17]) > .1
    assert adapter.engine.selection_mask is selection
    assert np.all(selection[protected] == 255)
    stroke.stroke_id = "unprotected"
    adapter.execute_bounded_batch([stroke])
    assert np.max(adapter.current_darkness()[protected] - after[protected]) > .1


@pytest.mark.parametrize("protection", ["highlight", "contract_mask", "restore_error", "none"])
def test_readback_rolls_back_one_protected_pixel_even_when_contour_improves(protection):
    class LeakingAdapter(CpuPurePencilAdapter):
        def execute_bounded_batch(self, strokes, **kwargs):
            receipt = super().execute_bounded_batch(strokes, **kwargs)
            if receipt["executed_count"]:
                self.inject_external_perturbation("darken_region", [5., 5., 1., 1.], intensity=.5)
            return receipt

        def restore(self, checkpoint_id):
            if protection == "restore_error":
                raise RuntimeError("injected failure")
            return super().restore(checkpoint_id)

    target = np.zeros((30, 44), dtype=np.float32)
    target[14:17, 7:37] = .5
    highlights = target < 0.
    highlights[5, 5] = protection in {"highlight", "restore_error"}
    bbox = [2, 2, 40, 25]
    scene = SceneGraph("test", "test", CoordinateFrame(44, 30), [
        SceneObject("eye", "eye", bbox, {}, {}, .9, bbox),
    ], [])
    pdl = {"authority": "REQUIRED"}
    if protection == "contract_mask":
        pdl["constraints"] = {"hard": [{"op": "protect_mask", "bbox_xywh": [5., 5., 1., 1.]}]}
    task = DrawingTask("line", "contour", "eye", "eye", "lineart", [], [], {"min_coverage": .35}, pdl=pdl)
    adapter = LeakingAdapter(44, 30, target_darkness=target)
    blank = adapter.current_darkness().copy()
    result = run_rolling_drawing_loop(
        scene, StructureState(1, "fixture", (44, 30), {}), adapter, target_darkness=target,
        include_draft=False, authoritative_tasks=[task],
        reference_evidence={"line": target, "shade": np.zeros_like(target), "highlights": highlights},
        reference_m2_primitives=[{
            "stroke_id": "edge", "object_id": "eye", "role": "primary_contour",
            "points_xy": [[7., 15.], [36., 15.]], "darkness": [.5, .5], "widths_px": [2.4, 2.4],
        }],
    )
    if protection == "none":
        assert result["terminal_status"] == "QUALITY_PASS"
        assert adapter.current_darkness()[5, 5] > .1
    elif protection == "restore_error":
        assert result["terminal_status"] == "ROLLBACK_UNVERIFIED"
        assert result["final_task_quality"] == {}
        rollback, = [event for event in result["feedback_events"] if event.get("protected_spill_pixels")]
        assert rollback["reason"] == "REGRESSING_BATCH_RESTORE_UNVERIFIED"
    else:
        rollback, = [event for event in result["feedback_events"] if event.get("protected_spill_pixels")]
        assert rollback["protected_spill_pixels"] == 1
        assert rollback["reason"] == "REGRESSING_BATCH_RESTORED"
        assert result["terminal_status"] == "PARTIAL_WITH_FAILURES"
        np.testing.assert_array_equal(adapter.current_darkness(), blank)


def test_shade_highlight_metric_uses_full_observed_ink_outside_shade_support():
    from src.arch_v2.rolling_planner import _production_quality

    target = np.zeros((20, 20), dtype=np.float32)
    target[12:16, 4:16] = .4
    observed = target.copy()
    observed[4, 4] = .3
    highlights = target < 0.
    highlights[4, 4] = True
    task = DrawingTask("shade", "wash", "eye", "eye", "shading_wash", [], [], {}, pdl={
        "calibrated_metrics": [{"metric": "highlight_spill", "max_threshold": .02}],
    })
    ok, scores = _production_quality(task, [0, 0, 20, 20], observed, target, {
        "line": np.zeros_like(target), "shade": target, "highlights": highlights,
    })
    assert ok is False
    assert scores["highlight_spill"] == 1.
    assert scores["coverage_ratio"] == 1.


def test_deferred_fragments_do_not_orphan_head_strokes_on_rollback():
    target = np.zeros((30, 40), dtype=np.float32)
    target[12:16, 4:36] = 0.16
    target[12:16, 17:23] = 0.0
    protected = np.zeros_like(target, dtype=bool)
    protected[:, 17:23] = True
    scene = SceneGraph("fixture", "fixture", CoordinateFrame(40, 30), [
        SceneObject("eye_left", "eye", [2, 8, 36, 12], {}, {}, 0.9, [2, 8, 36, 12]),
    ], [])
    task = DrawingTask(
        "T_reference_lineart_eye_left", "Conserve measured reference geometry",
        "eye_left", "eye", "lineart", [], ["reference_geometry_bound"],
        {"min_coverage": 0.35, "max_residual_mae": 0.28}, max_batch_strokes=1,
        pdl={
            "authority": "REQUIRED", "origin": "reference_preservation",
            "correction_triggers": [{"predicate": "excess_darkness", "action": "LOCAL_TONE_CORRECTION", "max_retries": 2}],
        },
    )
    adapter = CpuPurePencilAdapter(40, 30)
    result = run_rolling_drawing_loop(
        scene, StructureState(1, "fixture", (40, 30), {}), adapter, include_draft=False,
        authoritative_tasks=[task], target_darkness=target,
        reference_evidence={"line": target, "shade": np.zeros_like(target), "highlights": protected},
        reference_m2_primitives=[{
            "stroke_id": "rim_heavy", "object_id": "eye_left", "role": "primary_contour",
            "points_xy": [[4.0, 13.5], [35.0, 13.5]], "darkness": [0.98, 0.98], "widths_px": [3.8, 3.8],
        }],
    )
    assert any(evt.get("reason") == "REGRESSING_BATCH_RESTORED" for evt in result["feedback_events"])
    assert task.status == "COMPLETED"
    assert result["reference_drawn_count"] == 1
    actual = adapter.current_darkness()
    assert actual[:, :17].max() > 0.12 and actual[:, 23:].max() > 0.12
    assert actual[protected].max() < 0.01


def test_ke_application_counts_only_actions_retained_after_restore():
    from src.arch_v2.contracts import StrokePlan
    from src.v2.v2_production_runner import _reconcile_ke_execution

    adapter = CpuPurePencilAdapter(32, 32)
    adapter.checkpoint("initial", state_revision=1, pending_task_ids=["test"])

    def plan(action, model, y):
        return StrokePlan(
            action, "test", "hair", "lineart", "main_lineart", "fixture", 1,
            [{"x": 4., "y": y, "pressure": .6, "t_ms": 0.}, {"x": 26., "y": y, "pressure": .5, "t_ms": 40.}],
            "pencil_hb_calibrated", 2., [24, 24, 24], 40.,
            provenance_params={"ke_parameter_sources": {model: ["param:exit_taper"]}},
        )

    adapter.execute_bounded_batch([plan("lost", "rolled_back", 8.)])
    adapter.restore("initial")
    adapter.execute_bounded_batch([plan("kept", "acknowledged", 20.)])
    telemetry = {name: {"applied_strokes": 0, "applied_params": [], "consumed": False, "status": "SYNTHESIZED"}
                 for name in ("filtered_before_dispatch", "rolled_back", "acknowledged")}
    _reconcile_ke_execution(telemetry, {
        "batch_generation_log": [
            {"ke_dispatched_strokes": {"rolled_back": 1}},
            {"ke_dispatched_strokes": {"acknowledged": 1}},
        ],
        "executed_actions": adapter.executed_actions_log,
    })
    assert "dispatched_strokes" not in telemetry["filtered_before_dispatch"]
    assert telemetry["rolled_back"]["dispatched_strokes"] == 1
    assert telemetry["rolled_back"]["applied_strokes"] == 0
    assert telemetry["rolled_back"]["consumed"] is False
    assert telemetry["acknowledged"]["applied_strokes"] == 1
    assert telemetry["acknowledged"]["applied_params"] == ["param:exit_taper"]
    assert telemetry["acknowledged"]["consumed"] is True


@pytest.mark.parametrize(("erase_entire_contour", "native"), [
    (True, False), (False, False),
    pytest.param(True, True, id="real_krita", marks=pytest.mark.skipif(
        not (shutil.which("krita") and shutil.which("xvfb-run")), reason="requires native Krita/Xvfb",
    )),
])
def test_reopens_only_missing_committed_contour_before_declaring_failure(erase_entire_contour, native, tmp_path):
    target = np.zeros((64, 88), dtype=np.float32)
    target[18:21, 12:73] = .5
    target[41:44, 12:73] = .5
    target[55:58, 25:66] = .5
    bbox = [7, 11, 72, 42]
    detail_bbox = [20, 53, 51, 10]
    scene = SceneGraph("fixture", "fixture", CoordinateFrame(88, 64), [
        SceneObject("outline", "head", bbox, {}, {}, .9, bbox),
        SceneObject("detail", "eye", detail_bbox, {}, {}, .9, detail_bbox),
    ], [])
    task = DrawingTask("frame", "restored outline", "outline", "head", "lineart", [], [],
                       {"min_coverage": .82, "max_residual_mae": .35}, max_batch_strokes=1,
                       max_retries=1, pdl={"authority": "REQUIRED"})
    detail = DrawingTask("following_detail", "dependent contour", "detail", "eye", "lineart", ["frame"], [],
                         {"min_coverage": .35, "max_residual_mae": .35}, pdl={"authority": "REQUIRED"})
    if native:
        from src.v2.v2_production_runner import KritaLiveCanvasAdapter
        adapter = KritaLiveCanvasAdapter(88, 64, out_dir=tmp_path, target_darkness=target, session_id="retry_contour")
    else:
        adapter = CpuPurePencilAdapter(88, 64, target_darkness=target)
    primitives = [
        {"stroke_id": sid, "object_id": "outline", "role": "primary_contour",
         "points_xy": [[float(x), float(y)] for x in range(12, 73, 5)],
         "darkness": [.50] * 13, "widths_px": [2.4] * 13}
        for sid, y in (("upper", 19), ("lower", 42))
    ]
    primitives.append({
        "stroke_id": "detail_line", "object_id": "detail", "role": "primary_contour",
        "points_xy": [[float(x), 56.] for x in range(25, 66, 5)],
        "darkness": [.5] * 9, "widths_px": [2.4] * 9,
    })
    erased = []

    def erase_after_first_stroke(_, canvas, _state, _tasks, _observation):
        if erased or len(canvas.executed_actions_log) != 1:
            return False
        action = canvas.executed_actions_log[0]
        y = action["points"][0]["y"]
        erased.append(action["provenance_params"]["reference_geometry_id"])
        canvas.inject_external_perturbation("erase_region", [9., y - 4., 67. if erase_entire_contour else 43., 9.])
        return True

    try:
        result = run_rolling_drawing_loop(
            scene, StructureState(1, "fixture", (88, 64), {}), adapter,
            authoritative_tasks=[task, detail], include_draft=False, target_darkness=target,
            reference_m2_primitives=primitives, mid_run_hook=erase_after_first_stroke,
            reference_evidence={"line": target, "shade": np.zeros_like(target), "highlights": target < -1},
        )
        if native:
            receipt_ids = {aid for receipt in adapter.krita_receipts for aid in receipt["stylus_timing"]}
            assert {action["action_id"] for action in result["executed_actions"]} <= receipt_ids
            assert adapter.close()["status"] == "OK"
    finally:
        if native:
            adapter.session.abort()
    assert erased
    reopened = [e for e in result["feedback_events"] if e.get("reason") == "MISSING_COMMITTED_REFERENCE_REOPENED"]
    if erase_entire_contour:
        assert len(reopened) == 1 and erased[0] in reopened[0]["reference_ids"]
        assert len(result["executed_actions"]) == 4 and task.retries_used == 1
        assert detail.status == "COMPLETED" and result["executed_actions"][-1]["task_id"] == "following_detail"
        assert result["terminal_status"] == "QUALITY_PASS"
    else:
        assert not reopened and len(result["executed_actions"]) == 2
        assert task.status == "FAILED" and detail.status == "BLOCKED"


def test_added_ink_density_uses_remaining_canvas_transmittance():
    from src.arch_v2.rolling_planner import _relative_ink_density

    before = np.array([0., .3, .6, .8])
    density = .72
    landed = 1. - (1. - before) * np.exp(-density)
    target = 1. - (1. - before) * np.exp(-.45 * density)
    assert _relative_ink_density(before, landed) == pytest.approx(density)
    assert _relative_ink_density(before, target) / _relative_ink_density(before, landed) == pytest.approx(.45)
    assert _relative_ink_density(before, np.maximum(0., before - .05)) == 0.
    assert np.isfinite(_relative_ink_density(before, np.ones_like(before)))


@pytest.mark.parametrize("observed_darkness", [.4, .85])
@pytest.mark.parametrize("object_type", ["eye", "residual_cluster"])
def test_empty_shading_checks_tone_even_when_contour_matches(observed_darkness, object_type):
    target = np.zeros((44, 56), dtype=np.float32)
    target[14:21, 8:48] = .4
    box = [5, 8, 46, 20]
    scene = SceneGraph("fixture", "fixture", CoordinateFrame(56, 44), [
        SceneObject("region", object_type, box, {}, {}, .9, box),
    ], [])
    shade = DrawingTask("shade", "shade", "region", object_type, "shading_wash", [], [],
                        {"min_coverage": .7, "max_residual_mae": .22})
    seed = np.where(target > 0, observed_darkness, 0).astype(np.float32)
    adapter = CpuPurePencilAdapter(56, 44, target_darkness=seed)
    adapter.inject_external_perturbation("precomplete_region", box)
    result = run_rolling_drawing_loop(
        scene, StructureState(1, "fixture", (56, 44), {}), adapter,
        authoritative_tasks=[shade], target_darkness=target, include_draft=False,
        reference_evidence={"line": np.zeros_like(target), "shade": target, "highlights": target < -1},
        reference_m2_primitives=[
            {"stroke_id": "line", "object_id": "region", "role": "primary_contour",
             "points_xy": [[8., 16.], [47., 16.]], "darkness": [.4, .4], "widths_px": [2., 2.]}
        ],
    )
    quality = result["final_task_quality"]["shade"]
    assert quality["contour_f1"] == 1.
    assert result["executed_actions"] == []
    if observed_darkness == .4:
        assert quality["pass"] and shade.status == "SKIPPED"
        assert shade.pdl["skip_reason"] == "VERIFIED_COVERED_ON_CANVAS"
    else:
        assert quality["foreground_mae"] > .22
        assert shade.status == "FAILED"
        assert shade.pdl["skip_reason"] == (
            "CORE_FACIAL_UNCOVERED_BLOCK_SILENT_SKIP" if object_type == "eye" else "UNEXECUTED_TASK_FAILED"
        )


@pytest.mark.parametrize("prerequisite", ["no_shadow", "present", "erased"])
def test_only_current_canvas_evidence_can_release_a_skipped_prerequisite(prerequisite):
    target = np.zeros((44, 56), dtype=np.float32)
    ys = {"anchor": 9, "dependent": 23, "independent": 37}
    boxes = {rid: [5, y - 4, 46, 9] for rid, y in ys.items()}
    for y in ys.values():
        target[y - 1:y + 2, 8:48] = .5
    scene = SceneGraph("fixture", "fixture", CoordinateFrame(56, 44), [
        SceneObject(rid, "head", box, {}, {}, .9, box) for rid, box in boxes.items()
    ], [])
    anchor = DrawingTask("anchor", "anchor", "anchor", "head",
                         "shading_wash" if prerequisite == "no_shadow" else "lineart",
                         [], [], {"min_coverage": .65})
    tasks = [anchor, *[
        DrawingTask(rid, rid, rid, "head", "lineart", deps, [], {"min_coverage": .35},
                    pdl={"authority": "REQUIRED"})
        for rid, deps in (("dependent", ["anchor"]), ("independent", []))
    ]]
    adapter = CpuPurePencilAdapter(56, 44, target_darkness=target)
    if prerequisite != "no_shadow":
        adapter.inject_external_perturbation("precomplete_region", boxes["anchor"])
    erased = []

    def erase_anchor(_, canvas, _state, _tasks, _observation):
        if prerequisite == "erased" and anchor.status == "SKIPPED" and canvas.current_darkness()[9, 12] > .05:
            canvas.inject_external_perturbation("erase_region", boxes["anchor"])
            erased.append(True)
            return True
        return False

    result = run_rolling_drawing_loop(
        scene, StructureState(1, "fixture", (56, 44), {}), adapter,
        authoritative_tasks=tasks, target_darkness=target, include_draft=False, mid_run_hook=erase_anchor,
        reference_evidence={"line": target, "shade": np.zeros_like(target), "highlights": target < -1},
        reference_m2_primitives=[
            {"stroke_id": rid, "object_id": rid, "role": "primary_contour",
             "points_xy": [[float(x), float(ys[rid])] for x in range(8, 48, 3)],
             "darkness": [.5] * 14, "widths_px": [2.4] * 14}
            for rid in ("dependent", "independent")
        ],
    )
    assert anchor.status == "SKIPPED"
    assert anchor.pdl["skip_reason"] == (
        "NO_SHADOW_EVIDENCE" if prerequisite == "no_shadow" else "VERIFIED_COVERED_ON_CANVAS"
    )
    assert bool(erased) == (prerequisite == "erased")
    if prerequisite != "no_shadow":
        assert result["final_task_quality"]["anchor"]["skip_proof_valid"] is (prerequisite == "present")
    executed = {action["task_id"] for action in result["executed_actions"]}
    if prerequisite == "present":
        assert executed == {"independent", "dependent"}
        assert result["terminal_status"] == "QUALITY_PASS"
    else:
        assert executed == {"independent"}
        assert tasks[1].status == "BLOCKED"
        blocked, = [e for e in result["feedback_events"] if e.get("reason") == "TASK_BLOCKED_BY_DEPENDENCIES"]
        assert blocked["dependencies"] == {"anchor": "SKIPPED"}
        assert blocked["unverified_skips"] == ["anchor"]


@pytest.mark.parametrize("decision", [None, "KEEP", "PATCH", "unsafe", "stale", "damaged"])
def test_phase_review_uses_new_real_contour_before_shading_actions(decision):
    from dataclasses import replace

    target = np.zeros((30, 52), dtype=np.float32)
    target[9:12, 8:44] = .50
    target[18:21, 8:44] = .42
    line = target.copy()
    line[16:] = 0.
    bbox = [5, 6, 42, 18]
    scene = SceneGraph("fixture", "fixture", CoordinateFrame(52, 30), [
        SceneObject("patch", "head", bbox, {}, {}, .9, bbox),
    ], [])
    binding = [{"id": "test-region", "revision": 1}]
    contour = DrawingTask("contour", "contour", "patch", "head", "lineart", [], [],
                          {"min_coverage": .4}, pdl={"authority": "REQUIRED"})
    shade_contract = {"id": "shade", "region_refs": binding, "authority": "REQUIRED",
                      "stage": "shading_wash", "depends_on": ["contour"],
                      "constraints": {"hard": [{"op": "cap_relative_darkness"}], "soft": []}}
    shade = DrawingTask("shade", "shade", "patch", "head", "shading_wash", ["contour"], [],
                        {"min_coverage": .35}, pdl=shade_contract)
    adapter = CpuPurePencilAdapter(52, 30, target_darkness=target)
    reviewed = []

    def review(task, feedback, canvas):
        assert task.task_id == "shade" and feedback["shade_deficit_px"] > 0
        assert feedback["phase_transition"]["task_id"] == "contour"
        assert feedback["previous_frame_hash"] != feedback["canvas_frame_hash"]
        assert [a["task_id"] for a in canvas.executed_actions_log] == ["contour"]
        reviewed.append(feedback)
        if decision == "KEEP":
            return {"ok": True, "decision": "KEEP"}
        if decision == "stale":
            canvas.inject_external_perturbation("darken_region", [0, 0, 1, 1], intensity=.2)
        if decision == "damaged":
            canvas.inject_external_perturbation("erase_region", bbox)
        patch = {**task.pdl, "skills": [
            {"id": "test_opacity", "params": {"scale": .8}},
            {"id": "DRAW_HATCHING_PATCH", "params": {"hatch_angle_deg": 0., "hatch_burst_count": 2}},
            {"id": "VOLUMETRIC_HATCHING", "params": {"spacing_px": 3.}},
        ]}
        if decision == "unsafe":
            patch["constraints"] = {"hard": [], "soft": []}
        return {"ok": True, "decision": "PATCH", "revised_task": patch}

    def synthesize(strokes, task, _knowledge, _hints):
        if not task.pdl.get("_phase_reviewed"):
            return strokes
        assert _knowledge["hatch_angle_deg"] == _hints["hatch_angle_deg"] == 0.
        assert _knowledge["hatch_burst_count"] == _hints["burst_size"] == 2
        assert _hints["spacing_px"] == 3.
        scale = _hints["skills"]["test_opacity"]["scale"]
        return [replace(stroke, opacity=stroke.opacity * scale) for stroke in strokes]

    primitives = [
        {"stroke_id": sid, "object_id": "patch", "role": role,
         "points_xy": [[float(x), float(y)] for x in range(8, 44, 3)],
         "darkness": [dark] * 12, "widths_px": [2.4] * 12}
        for sid, role, y, dark in (("edge", "primary_contour", 10, .50), ("tone", "hatching_shade", 19, .42))
    ]
    result = run_rolling_drawing_loop(
        scene, StructureState(1, "fixture", (52, 30), {}), adapter,
        authoritative_tasks=[contour, shade], include_draft=False, target_darkness=target,
        reference_m2_primitives=primitives, phase_review_callback=review if decision else None,
        stroke_synthesizer=synthesize, reference_evidence={"line": line, "shade": target, "highlights": target < -1},
    )
    assert [a["task_id"] for a in result["executed_actions"]] == (
        ["contour"] if decision == "damaged" else ["contour", "shade"]
    )
    phases = [e for e in result["feedback_events"] if e.get("reason") == "L1_PHASE_REVIEW"]
    assert len(phases) == len(reviewed) == int(decision is not None)
    if decision:
        assert phases[0]["decision"] == {
            "KEEP": "KEEP", "PATCH": "PATCH", "unsafe": "REMOVED_HARD_CONSTRAINT", "stale": "STALE_CANVAS",
            "damaged": "STALE_CANVAS_PREREQUISITE_LOST",
        }[decision]
    assert bool(shade.pdl.get("_phase_reviewed")) == (decision == "PATCH")
    if decision == "damaged":
        assert shade.status == "BLOCKED" and adapter.current_darkness()[19, 25] < .01
    else:
        shade_ink = adapter.current_darkness()[19, 25]
        assert shade_ink > .08
        assert result["executed_actions"][-1]["opacity"] == pytest.approx(.8 if decision == "PATCH" else 1.)


@pytest.mark.parametrize("window", [None, 4.])
def test_production_arbitration_controls_motor_split_and_dark_accent(tmp_path, monkeypatch, window):
    from dataclasses import replace

    import cv2
    from src.arch_v2.contracts import StrokePlan
    from src.v2 import v2_production_runner as runner

    image = np.full((80, 110, 3), 255, np.uint8)
    cv2.rectangle(image, (10, 10), (97, 65), (0, 0, 0), 3)
    reference = tmp_path / "dark_outline.png"
    assert cv2.imwrite(str(reference), image)
    loop = runner.run_rolling_drawing_loop
    outputs = {}

    def probe(*args, **kwargs):
        task = next(t for t in kwargs["authoritative_tasks"] if t.stage == "lineart")
        task = replace(task, pdl={})  # Isolate the exact threshold from soft curvature offsets.
        motor = kwargs["stroke_synthesizer"]
        hint = kwargs["ir_task_hints"][task.task_id]
        points = [{"x": x, "y": y, "pressure": .6, "t_ms": 10. * i}
                  for i, (x, y) in enumerate([(10, 10), (20, 10), (30, 10), (40, 10), (40, 10), (40, 20), (40, 30)])]
        if window is None:
            points.pop(4)
        stroke = StrokePlan("probe", task.task_id, task.region_id, "lineart", "main_lineart",
                            "m2_reference_fallback", 1, points, "pencil_hb_calibrated", 2., [20]*3, 50.)
        for authority in ("REQUIRED", "PREFERRED"):
            attempt = {}
            outputs[authority] = motor([stroke], task, {"mean_darkness": .95},
                                       {**hint, "_attempt": attempt, "authority": authority, "accent_passes": 1,
                                        "skills": {"MOTOR_BIOMECHANICS": {}}, "corner_split_deg": 90.})
            assert attempt["accent"]["reason"] == "HARD_SAFETY_OR_FIDELITY_VETO"
            assert attempt["accent"]["generated"] == 0
        if window is None:
            shade = replace(task, stage="shading_wash")
            near = replace(stroke, stroke_id="near", layer="shading_wash", stage=shade.stage)
            far = replace(near, stroke_id="far", points=[{**p, "x": p["x"] + 40, "y": p["y"] + 20}
                                                       for p in near.points])
            for angle, expected in ((0., ["near", "far"]), (90., ["far", "near"])):
                skills = [{"id": "DRAW_HATCHING_PATCH", "params": {"hatch_angle_deg": angle}}]
                params = runner._extract_ir_task_hints({"tasks": [
                    {"id": task.task_id, "skills": skills, "authority": "REQUIRED"}
                ]})[task.task_id]
                ordered = motor([near, far], shade, {}, params)
                assert [s.stroke_id for s in ordered] == expected
                assert all(s.points == original.points for s, original in zip(ordered, [near, far] if not angle else [far, near]))
        motor([stroke] * 65, task, {"mean_darkness": .95},
              {**hint, "authority": "REQUIRED", "skills": {"MOTOR_BIOMECHANICS": {}}, "corner_split_deg": 90.})
        return loop(*args, **kwargs)

    monkeypatch.setattr(runner, "run_rolling_drawing_loop", probe)
    summary = runner.run_v2_llm_guided_production(
        image_path=reference, out_dir=tmp_path / "out", reference_scope="eye_crop",
        strategy_override="direct_contour_focal_first", use_cognitive_knowledge=False,
        use_execution_knowledge=False, local_curvature_window_px=window,
    )["summary"]
    assert summary["hda_arbitration_count"] >= 69
    assert len(summary["hda_arbitration_log"]) == 64
    assert summary["hda_arbitration_log_omitted"] == summary["hda_arbitration_count"] - 64
    assert len(outputs["REQUIRED"]) == 1
    assert len(outputs["REQUIRED"][0].points) == (6 if window is None else 7)
    assert len(outputs["PREFERRED"]) == 2


@pytest.mark.parametrize("target,expected", [(0., .8), (.95, 1.2)])
def test_pressure_search_matches_single_replay_and_respects_selection(target, expected):
    from src.arch_v2.contracts import StrokePlan

    goal = np.full((40, 68), target, np.float32)
    adapter = CpuPurePencilAdapter(68, 40, target_darkness=goal, local_pressure_search=True)
    control = CpuPurePencilAdapter(68, 40)
    protected = np.zeros_like(goal, dtype=bool)
    protected[:, 31:36] = True
    stroke = StrokePlan(
        "s", "task", "eye", "lineart", "main_lineart", "m2_reference_fallback", 1,
        [dict(x=x, y=21., pressure=.55, t_ms=x * 5.) for x in (15., 55.)],
        "pencil_hb_calibrated", 3., [24] * 3, 200.,
    )
    before = adapter.render_rgb_u8().copy()
    adapter.execute_protected_batch([stroke], protected)
    action, = adapter.executed_actions_log
    search = action["provenance_params"]["local_pressure_search"]
    assert search["scale"] == expected and search["chosen_loss"] < search["base_loss"]
    assert "local_pressure_search" not in stroke.provenance_params
    for original, applied in zip(stroke.points, action["points"]):
        assert original["pressure"] == .55
        assert applied == dict(original, pressure=.55 * expected)
    control.execute_protected_batch([action], protected)
    assert np.array_equal(before[protected], adapter.render_rgb_u8()[protected])
    assert np.array_equal(control.render_rgb_u8(), adapter.render_rgb_u8())
    assert adapter.execute_bounded_batch([stroke])["executed_count"] == 0
    assert len(adapter.executed_actions_log) == 1


def test_pressure_search_rejects_missing_observation_and_native_backend(tmp_path):
    from src.v2.v2_production_runner import run_v2_llm_guided_production

    with pytest.raises(ValueError, match="finite target"):
        CpuPurePencilAdapter(32, 32, local_pressure_search=True)
    with pytest.raises(ValueError, match="only for CPU"):
        run_v2_llm_guided_production(image_path="unused", out_dir=tmp_path, backend="krita",
                                     local_pressure_search=True)


def test_empty_shading_cannot_inherit_initial_overink_allowance():
    target = np.zeros((44, 56), np.float32)
    target[14:21, 8:48] = .4
    seed = target.copy()
    seed[14:21, 8:28] = .72
    box = [5, 8, 46, 20]
    scene = SceneGraph("fixture", "fixture", CoordinateFrame(56, 44), [
        SceneObject("region", "residual_cluster", box, {}, {}, .9, box),
    ], [])
    shade = DrawingTask("shade", "shade", "region", "residual_cluster", "shading_wash", [], [],
                        {"min_coverage": .25, "max_residual_mae": .22})
    adapter = CpuPurePencilAdapter(56, 44, target_darkness=seed)
    adapter.inject_external_perturbation("precomplete_region", box)
    result = run_rolling_drawing_loop(
        scene, StructureState(1, "fixture", (56, 44), {}), adapter,
        authoritative_tasks=[shade], target_darkness=target, include_draft=False,
        reference_evidence={"line": np.zeros_like(target), "shade": target, "highlights": target < -1},
        reference_m2_primitives=[
            {"stroke_id": "line", "object_id": "region", "role": "primary_contour",
             "points_xy": [[8., 16.], [47., 16.]], "darkness": [.4, .4], "widths_px": [2., 2.]}
        ],
    )
    quality = result["final_task_quality"]["shade"]
    assert quality["foreground_mae"] < .2 and quality["overink_ratio"] > .30
    assert not quality["pass"] and shade.status == "FAILED"
    assert shade.pdl["coverage_rejection"] == "UNEXECUTED_OVERINK_LIMIT_EXCEEDED"
    assert result["terminal_status"] == "PARTIAL_WITH_FAILURES"


def test_draft_clipping_interpolates_pressure_and_time_and_preserves_lifts():
    from src.arch_v2.candidate_arbitrator import clip_draft_to_canvas
    from src.arch_v2.contracts import StrokePlan

    stroke = StrokePlan("d", "task", "head", "structure_draft", "sketch_guides", "test", 1,
                        [dict(x=x, y=y, pressure=p, t_ms=t) for x, y, p, t in [
                            (5., 5., .3, 0.), (5., 15., .7, 100.), (9., 15., .7, 120.), (9., 5., .3, 220.)]],
                        "pencil_hb_calibrated", 2., [25] * 3, 220.)
    first, second = clip_draft_to_canvas(stroke, 12, 11)
    assert first.stroke_id != second.stroke_id
    assert first.points[-1] == dict(x=5., y=10., pressure=.5, t_ms=50.)
    assert second.points[0] == dict(x=9., y=10., pressure=.5, t_ms=0.)
    assert first.planned_duration_ms == second.planned_duration_ms == 50.
    assert stroke.points[1]["y"] == 15.
    assert not clip_draft_to_canvas(stroke, 4, 11)
    assert clip_draft_to_canvas(stroke, 12, 16)[0] is stroke


@pytest.mark.parametrize("pressure", [False, True])
def test_width_search_respects_mask_and_replays_actual_brush(pressure):
    shape = (40, 68)
    target = np.full(shape, .9, np.float32)
    adapter = CpuPurePencilAdapter(68, 40, target_darkness=target, local_pressure_search=pressure,
                                   local_width_search=True)
    mask = np.zeros(shape, bool)
    mask[:, 30:36] = True
    stroke = dict(action_id="s", stage="lineart", layer="main_lineart", geometry_source="m2_reference_fallback",
                  points=[dict(x=x, y=21., pressure=.7, t_ms=x * 5.) for x in (15., 55.)],
                  brush_ref="pencil_hb_calibrated", size_px=3., color_srgb_u8=[24] * 3)
    before = adapter.render_rgb_u8().copy()
    adapter.execute_protected_batch([stroke], mask)
    action, = adapter.executed_actions_log
    search = action["provenance_params"]["local_width_search"]
    assert search["scale"] > 1 and search["chosen_loss"] < search["base_loss"]
    assert action["size_px"] == 3. * search["scale"] and stroke["size_px"] == 3.
    assert ("local_pressure_search" in action["provenance_params"]) == pressure
    control = CpuPurePencilAdapter(68, 40)
    control.execute_protected_batch([action], mask)
    assert np.array_equal(adapter.render_rgb_u8(), control.render_rgb_u8())
    assert np.array_equal(before[mask], adapter.render_rgb_u8()[mask])


def test_arbitration_budget_cannot_credit_future_geometry_or_mutate_direction():
    from src.arch_v2.rolling_planner import _scoring_prefix
    from src.arch_v2.candidate_arbitrator import candidate_pixel_gain
    from src.arch_v2.contracts import StrokePlan

    def line(sid, y):
        return StrokePlan(sid, "t", "o", "lineart", "main_lineart", "m2_reference_fallback", 1,
                          [dict(x=20., y=y, pressure=.7, t_ms=0.), dict(x=2., y=y, pressure=.3, t_ms=80.)],
                          "pencil_hb_calibrated", 1., [24]*3, 80.)
    proposals = [line("near", 2.), line("far", 12.)]
    original = [s.to_dict() for s in proposals]
    prefix = _scoring_prefix(proposals, (0., 0.), 1)
    assert len(prefix) == 1 and prefix[0].points[0]["x"] == 2.
    assert original == [s.to_dict() for s in proposals]
    assert not _scoring_prefix(proposals[:1], None, 0)
    current = np.zeros((16, 24), np.float32)
    target = current.copy()
    target[[2, 12], 2:21] = .6
    assert candidate_pixel_gain(proposals, target, current, [0, 0, 24, 16])["coverage_gain"] == 1.
    assert candidate_pixel_gain(prefix, target, current, [0, 0, 24, 16])["coverage_gain"] == .5
    assert not candidate_pixel_gain(prefix, target, current, [80, 80, 2, 2])["valid"]


@pytest.mark.parametrize("bbox", [[-12, 0, 8, 8], [0, -12, 8, 8], [22, 0, 4, 8], [.5, .5, 0., 5.]])
def test_off_canvas_boxes_never_measure_or_erase_unrelated_ink(bbox):
    from src.arch_v2.rolling_planner import _production_quality, _eraser_improves_canvas, _canvas_roi
    target = np.full((20, 20), .4, np.float32)
    mask = np.zeros_like(target, dtype=bool)
    assert not target[_canvas_roi(target.shape, bbox)].size
    assert target[_canvas_roi(target.shape, [-2., -3., 4., 6.])].shape == (3, 2)
    task = DrawingTask("line", "line", "frame", "eyewear_glasses", "lineart", [], [], {})
    ok, scores = _production_quality(task, bbox, target, target, {"line": target, "highlights": mask})
    assert not ok and scores["coverage_ratio"] is None
    assert not _eraser_improves_canvas(target + .4, target, target, target, bbox, ~mask,
                                       dict(scores, overink_ratio=.9), scores)


@pytest.mark.parametrize("reverse", [False, True])
def test_tilted_eye_lids_obey_supplied_corners_and_keep_upper_side(reverse):
    from src.arch_v2.structure_solver import initialize_structure_state, generate_semantic_curves
    left, right = [12., 14.], [36., 20.]
    a, b = (right, left) if reverse else (left, right)
    box = [8., 5., 32., 24.]
    eye = SceneObject("eye", "eye", box, {"eye_center": [24., 18.], "inner_corner": a, "outer_corner": b},
                      {}, .9, box)
    scene = SceneGraph("fixture", "fixture", CoordinateFrame(52, 44), [eye], [])
    state = initialize_structure_state(scene)
    assert state.models["eye"].local_axis_deg == pytest.approx(14.036, abs=.001)
    strokes, error = generate_semantic_curves(state, "eye", task_id="t")
    assert error is None
    for stroke, sign in zip(strokes[:2], (-1, 1)):
        assert [[p["x"], p["y"]] for p in (stroke.points[0], stroke.points[-1])] == [a, b]
        assert all(sign * (p["y"] - 14 - .25 * (p["x"] - 12)) > 0 for p in stroke.points[1:-1])
    eye.keypoints["outer_corner"] = a
    model = initialize_structure_state(scene).models["eye"]
    assert model.params["corner_source"] == "center_width_prior"
    assert model.local_axis_deg == 0.


def test_cache_ownership_understands_eye_slot_includes_direct_iris_child():
    from src.m2_vectorizer_py import _build_structured_slots
    from src.v2.v2_production_runner import _validate_cached_ownership
    objects = [
        dict(object_id="eye", object_type="eye", bbox_xywh=[0, 0, 20, 10]),
        dict(object_id="iris", object_type="iris_pupil", parent_id="eye", bbox_xywh=[6, 3, 5, 5]),
    ]
    paths = [dict(stroke_id=sid, object_id=oid, primitive_type="CurveStroke", role="primary_contour",
                  points_xy=[[6., 4.], [10., 5.]]) for sid, oid in (("a", "eye"), ("b", "iris"))]
    slots, _ = _build_structured_slots({"objects": objects}, paths)
    for obj in objects:
        obj["stroke_ids"] = slots[obj["object_id"]]["all_strokes"]
    assert objects[0]["stroke_ids"] == ["a", "b"] and objects[1]["stroke_ids"] == ["b"]
    _validate_cached_ownership(objects, paths)
    for invalid in (["a", "a"], ["a"], ["a", "b", "b"]):
        with pytest.raises(ValueError, match="ownership mismatch"):
            _validate_cached_ownership([{**objects[0], "stroke_ids": invalid}, objects[1]], paths)


def test_m2_long_crossing_stroke_cannot_be_owned_by_small_centroid_region():
    from src.m2_vectorizer_py import _assign_object_id
    parent = dict(object_id="eye", object_type="eye", bbox_xywh=[0., 0., 100., 60.])
    child = dict(object_id="iris", parent_id="eye", object_type="iris_pupil", bbox_xywh=[40., 20., 20., 20.])
    for objects in ([parent, child], [child, parent]):
        assert _assign_object_id([[1., 30.], [99., 30.]], objects) == "eye"
        assert _assign_object_id([[1., 30.]] + [[50., 30.]] * 100, objects) == "eye"
        assert _assign_object_id([[42., 29.], [53., 30.]], objects) == "iris"


@pytest.mark.parametrize("kind", ["nose", "mouth"])
def test_supported_face_prior_excludes_unrelated_paths_without_dropping_them(kind):
    from src.arch_v2.coverage_conserver import conserve_reference_geometry
    from src.arch_v2.scene_parser import bind_measured_facial_features

    box = [0, 0, 80, 70]
    large = [10, 10, 60, 50]
    small = [30, 25, 20, 10]
    head = SceneObject("head", "head", box, {}, {}, .9, box)
    face = SceneObject("part", kind, large, {}, {}, .75, large, parent_id="head")
    scene = SceneGraph("img", "hash", CoordinateFrame(80, 70), [head, face], [])
    paths = [dict(object_id="part", stroke_id=str(i), points_xy=[[34, 27+i], [47, 28+i]],
                  role="primary_contour") for i in range(3)]
    paths.append(dict(object_id="collar", stroke_id="extra", points_xy=[[32, 29], [38, 30]]))
    source = dict(object_id="part", object_type=kind, bbox_xywh=small, confidence=.9,
                  evidence_kind="measured", parent_id="head", stroke_ids=["0", "1", "2"])
    for changes in ({"stroke_ids": ["0", "1", "alien"]}, {"bbox_xywh": box}, {"parent_id": None}):
        bind_measured_facial_features(scene, [{**source, **changes}], paths)
        assert scene.objects[1] is face
    bind_measured_facial_features(scene, [source], paths)
    bound = scene.objects[1]
    assert bound.bbox_xywh == small and bound.source == "m1_supported_prior" and bound.confidence == .75
    by_region = conserve_reference_geometry(scene, paths, require_contained_geometry=True)["by_region"]
    assert by_region["part"] == paths[:3] and by_region["head"] == paths[3:]


def test_conflicting_ownership_can_abstain_without_dropping_a_stroke():
    from src.arch_v2.coverage_conserver import conserve_reference_geometry
    box = [0, 0, 80, 70]
    head = SceneObject("head", "head", box, {}, {}, .9, box)
    scene = SceneGraph("img", "hash", CoordinateFrame(80, 70), [head], [])
    source = [dict(object_id="c", object_type="attire_collar", parent_id="body", bbox_xywh=[10, 40, 50, 30],
                   confidence=.9, evidence_kind="measured")]
    path = dict(object_id="c", stroke_id="edge", points_xy=[[18., 46.], [32., 52.]])
    kwargs = dict(artwork_objects=source, require_contained_geometry=True)
    logged = conserve_reference_geometry(scene, [path], **kwargs)
    assert logged["by_region"]["head"] == [path]
    assert logged["ownership_conflicts"] == {"edge": {"source": "c", "candidate": "head"}}
    result = conserve_reference_geometry(scene, [path], defer_conflicts=True, **kwargs)
    assert result["conservation_verified"] and not result["by_region"]["head"]
    assert list(result["residual_clusters"].values()) == [[path]]
    with pytest.raises(ValueError, match="Duplicate"):
        conserve_reference_geometry(scene, [path, path], **kwargs)


def test_required_ink_parameters_reach_cpu_without_false_ke_credit(tmp_path, monkeypatch):
    """An explicit zero is binding. An omitted taper remains available to K-E."""
    import cv2
    from src.arch_v2.contracts import StrokePlan
    from src.v2 import v2_production_runner as runner

    image = np.full((80, 110, 3), 255, np.uint8)
    cv2.rectangle(image, (10, 10), (97, 65), (0, 0, 0), 3)
    reference = tmp_path / "outline.png"
    assert cv2.imwrite(str(reference), image)
    model = dict(rule=dict(object_types={"any"}, stages={"lineart"}, operator="EXPRESSIVE_STROKE"),
                 entry_taper=.6, exit_taper=.5)
    info = dict(status="NOT_APPLICABLE", triggered_count=0, applied_strokes=0,
                applied_params=[], consumed=False, loaded=True, bound=True)
    monkeypatch.setattr(runner, "_load_dkh_ke_profiles", lambda *a, **kw: ({"probe": model}, {"probe": info}))
    loop = runner.run_rolling_drawing_loop

    def probe(*args, **kwargs):
        task = next(t for t in kwargs["authoritative_tasks"] if t.stage == "lineart")
        motor = kwargs["stroke_synthesizer"]
        points = [dict(x=x, y=20, pressure=.8, t_ms=x - 10) for x in range(10, 91, 2)]
        stroke = StrokePlan("controlled", task.task_id, task.region_id, "lineart", "main_lineart",
                            "m2_reference_fallback", 1, points, "pencil_hb_calibrated", 2., [20]*3, 80.)

        def render(authority, **params):
            task_ir = dict(id=task.task_id, authority=authority,
                           skills=[dict(id="EXPRESSIVE_STROKE", params=params)])
            hint = runner._extract_ir_task_hints({"tasks": [task_ir]})[task.task_id]
            result, = motor([stroke], task, {}, hint)
            adapter = CpuPurePencilAdapter(110, 80)
            assert adapter.execute_bounded_batch([result])["executed_ids"] == ["controlled"]
            return result, adapter.current_darkness()

        flat, base = render("REQUIRED", entry_taper=0., exit_taper=0.)
        tapered, changed = render("REQUIRED", entry_taper=.6, exit_taper=0.)
        assert flat.points[0]["pressure"] > tapered.points[0]["pressure"]
        assert base[:, :18].sum() > changed[:, :18].sum()
        # Dab spacing carries phase along the stroke even after pressures converge.
        assert flat.points[15:] == tapered.points[15:]
        np.testing.assert_array_equal(base[30:], changed[30:])
        assert not flat.provenance_params.get("ke_parameter_sources")
        partial, _ = render("REQUIRED", entry_taper=0.)
        assert partial.provenance_params["ke_parameter_sources"]["probe"] == ["declared_skill_param:exit_taper"]
        preferred, _ = render("PREFERRED", entry_taper=0.)
        assert len(preferred.provenance_params["ke_parameter_sources"]["probe"]) == 2
        assert model["entry_taper"] == .6
        return loop(*args, **kwargs)

    monkeypatch.setattr(runner, "run_rolling_drawing_loop", probe)
    runner.run_v2_llm_guided_production(
        image_path=reference, out_dir=tmp_path / "out", reference_scope="eye_crop",
        strategy_override="direct_contour_focal_first", use_cognitive_knowledge=False)


def test_required_ir_only_locks_explicit_parameters_and_hatching_aliases():
    from src.v2.v2_production_runner import _required_ke_locks, _extract_ir_task_hints

    ir = {"tasks": [dict(id="task", authority="REQUIRED", skills=[
        dict(id="DRAW_CURVE", params={"entry_taper": 0., "apex_slowdown": 1.}),
        dict(id="MOTOR_BIOMECHANICS", params={"corner_split_deg": 60.}),
        dict(id="DRAW_HATCHING_PATCH", params={"hatch_angle_deg": 0., "hatch_burst_count": 3}),
        dict(id="CONTOUR_REFINEMENT", params={"accent_passes": 0}),
    ])]}
    hint = _extract_ir_task_hints(ir)["task"]
    assert hint["exit_taper"] == .20
    assert _required_ke_locks(hint) == {
        "EXPRESSIVE_STROKE": {"entry_taper"},
        "MOTOR_BIOMECHANICS": {"apex_slowdown", "corner_split_deg"},
        "VOLUMETRIC_HATCHING": {"dominant_angle_deg", "burst_size"},
        "CONTOUR_REFINEMENT": {"accent_passes"},
    }
    assert not _required_ke_locks({**hint, "authority": "PREFERRED"})


def _arc_plan(tmp_path):
    import cv2
    from src.v2.v2_production_runner import run_v2_llm_guided_production as run

    image = np.full((96, 144, 3), 255, np.uint8)
    for y in (22, 47, 72):
        cv2.ellipse(image, (72, y), (52, 10), 0, 180, 360, (110,)*3, 2, cv2.LINE_AA)
    reference = tmp_path / "arcs.png"
    assert cv2.imwrite(str(reference), image)
    common = dict(image_path=reference, reference_scope="eye_crop", use_cognitive_knowledge=False,
                  use_execution_knowledge=False, strategy_override="direct_contour_focal_first")
    plan = run(**common, out_dir=tmp_path / "plan", planner_mode="plan_only")["plan_result"]["contract"]
    return common, plan


def _arc_contract(tmp_path, plan, count):
    import copy
    contract = copy.deepcopy(plan)
    for task in contract["tasks"]:
        if task["stage"] == "lineart":
            task["authority"] = "REQUIRED"
            task["skills"] = [{"id": "CONTOUR_REFINEMENT", "params": {"accent_passes": count}}]
    cached = tmp_path / f"choice{count}.json"
    cached.write_text(json.dumps(contract))
    return cached


@pytest.mark.skipif(not (shutil.which("krita") and shutil.which("xvfb-run")), reason="requires native Krita/Xvfb")
@pytest.mark.parametrize("count, cap, feedback, separate", [
    pytest.param(2, 1, False, False, id="deferred"),
    pytest.param(0, 1, True, False, id="medial-control"),
    pytest.param(2, 1, True, False, id="medial-accent"),
    pytest.param(2, 12, True, False, id="mixed"),
    pytest.param(2, 12, True, True, id="separate"),
])
def test_native_ink_pass_receipts(tmp_path, count, cap, feedback, separate):
    """Check trace integrity independently of the measured quality outcome."""
    from tools.verify_v4_native_run import verify_run
    from src.v2.v2_production_runner import run_v2_llm_guided_production as run

    common, plan = _arc_plan(tmp_path)
    out = tmp_path / "render"
    summary = run(**common, out_dir=out, analysis_dir=tmp_path / "plan" / "analysis",
                  planner_mode="cached_plan", cached_plan_path=_arc_contract(tmp_path, plan, count),
                  backend="krita", max_batch_strokes=cap, ribbon_feedback=feedback,
                  separate_ink_passes=separate)["summary"]
    verified = verify_run(out, common["image_path"])
    evidence = verified["decision_evidence"]
    print(json.dumps(dict(cap=cap, requested=count, ribbon_feedback=feedback, separate=separate,
                          status=verified["terminal_status"], scores=verified["reference_fidelity"],
                          tasks=summary["final_task_quality"], decisions=evidence)))
    assert verified["terminal_status"] == summary["terminal_status"]
    assert evidence["retained_actions"] == verified["post_restore_strokes"] > 0
    effects = evidence.get("accent_frame_effects", [])
    assert sum(x["retained_segments"] for x in effects) == evidence["retained_accent_segments"]
    if cap == 1:
        assert evidence["retained_accent_segments"] == count
        assert all(x["scope"] == "SINGLE_SEGMENT" for x in effects)
    if not count:
        assert not effects
    if separate:
        assert all("rgb_l1_u8_delta" not in x for x in effects if x["scope"] != "SINGLE_SEGMENT")
        assert summary["separate_ink_passes"] and summary["ribbon_feedback"]


@pytest.mark.parametrize("batch_cap, separate", [(1, False), (12, True)])
def test_pdl_accent_budget_is_shared_across_deferred_batches(tmp_path, batch_cap, separate):
    import hashlib
    import cv2
    from src.v2.v2_production_runner import run_v2_llm_guided_production as run

    common, plan = _arc_plan(tmp_path)
    reference = common["image_path"]
    graph_path = tmp_path / "plan" / "analysis" / "stroke_graph.json"
    graph = json.loads(graph_path.read_text())
    medial = {p["stroke_id"] for p in graph["primitives"] if p.get("ribbon_kind") == "medial"}
    ribbons = [p for p in graph["primitives"] if p.get("ribbon_kind") == "restroke_ribbon"]
    assert ribbons and all(p["ribbon_parent_id"] in medial for p in ribbons)
    outputs = []
    for count in (0, 2):
        cached = _arc_contract(tmp_path, plan, count)
        out = tmp_path / f"run{count}"
        result = run(**common, out_dir=out, analysis_dir=tmp_path / "plan" / "analysis",
                     planner_mode="cached_plan", cached_plan_path=cached, max_batch_strokes=batch_cap,
                     separate_ink_passes=separate)
        assert result["summary"]["terminal_status"] == "QUALITY_PASS"
        report = json.loads((out / "v2_execution_report.json").read_text())
        context = report["decision_context"]
        assert context["plan_hash"] == result["summary"]["plan_hash"]
        assert context["ribbon_feedback"] is separate
        assert context["separate_ink_passes"] is separate
        assert context["knowledge_release"] is None
        assert not context["cognitive_knowledge_enabled"] and not context["execution_knowledge_enabled"]
        observations = [b["decision_evidence"]["wash_observation"] for b in report["batch_generation_log"]
                        if "wash_observation" in b["decision_evidence"]]
        assert observations and observations[0]["before"]["overink_ratio"] == 0
        last = observations[-1]
        assert last["after_dispatch"]["overink_ratio"] == result["summary"]["final_task_quality"][last["task_id"]]["overink_ratio"]
        batches = report["batch_generation_log"]
        if separate:
            assert result["summary"]["separate_ink_passes"]
            assert any(b["decision_evidence"]["waiting_for_ink_feedback"] for b in batches
                       if b["task_id"].startswith("T_line"))
            assert sum(len(b["decision_evidence"].get("ribbon_headroom", {}))
                       for b in batches) == len(ribbons)
        retained = []
        for batch in batches:
            ev = batch["decision_evidence"]
            snapshot = report["decision_contracts"][ev["decision_ref"]]
            assert hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest() == ev["decision_ref"]
            for accent in ev["retained_accents"]:
                assert accent["synthesis_step"] < batch["step_seq"]
                assert accent["action_id"] in ev["retained_ids"]
                assert ev["observation"] == "BATCH_CHANGED_CANVAS"
                retained.append(accent["parent_id"])
        if separate:
            # The two selected medial bands have no remaining centreline
            # deficit. No synthetic action or execution credit is warranted.
            blocked = {aid for b in batches for aid, value in
                       b["decision_evidence"].get("accent_headroom", {}).items() if value == 0}
            assert len(blocked) == count and not retained
            assert not blocked.intersection(aid for b in batches
                                            for aid in b["decision_evidence"]["acknowledged_ids"])
        else:
            assert len(retained) == len(set(retained)) == count
        outputs.append(cv2.imread(str(out / "rendered_final.png")))
    if separate:
        assert np.array_equal(outputs[0], outputs[1])
    else:
        assert np.count_nonzero(outputs[0] != outputs[1]) > 0
    from src.v2.v2_production_runner import _load_reference_geometry
    ribbons[0]["ribbon_parent_id"] = ribbons[0]["stroke_id"]
    graph_path.write_text(json.dumps(graph))
    with pytest.raises(ValueError, match="Invalid M2 ribbon parent"):
        _load_reference_geometry(reference, graph_path.parent, image_size=(144, 96),
                                 generate=False, reference_scope="eye_crop")


def test_accent_budget_counts_split_parents_and_releases_restored_attempts():
    from src.arch_v2.rolling_planner import _retained_accent_count
    def action(step, task="eye"):
        return dict(task_id=task, provenance_params=dict(accent_parent_id="band", synthesis_step=step))
    history = [action(1), action(1), action(2, "hair")]
    assert _retained_accent_count(history, "eye") == 1
    assert _retained_accent_count(history[2:], "eye") == 0


def test_accent_headroom_uses_remaining_transmittance_and_unique_pixels():
    from src.arch_v2.rolling_planner import _accent_headroom

    target = np.full((1, 3), .75, dtype=np.float32)
    current = np.array([[0., .5, 1.]], dtype=np.float32)
    path = [dict(x=0, y=0), dict(x=2, y=0)]
    # Required alpha = .75, .5 and 0, against original .75 on each pixel.
    for points in (path, path[::-1], path + path[::-1]):
        assert _accent_headroom(points, target, current) == pytest.approx(1.25 / 2.25)
    assert _accent_headroom(path, target, target) == 0
    assert _accent_headroom(path, target, np.zeros_like(target)) == 1
    assert _accent_headroom(path, np.zeros_like(target), current) == 0


def test_medial_precedes_only_its_own_ribbons_even_after_fusion():
    from src.arch_v2.rolling_planner import _m2_prim_to_stroke_plan, _order_strokes_nearest_neighbor

    def plan(sid, x, **extra):
        return _m2_prim_to_stroke_plan(
            dict(stroke_id=sid, points_xy=[[x, 1], [x + 1, 1]], **extra),
            task_id="line", region_id="R", stage="lineart", state_revision=0,
            target_dark_default=.5, knowledge_refs=[])
    ribbon = plan("edge", 0, ribbon_parent_id="medial")
    parent = plan("chain", 10, merged_stroke_ids=["chain", "medial"])
    other = plan("other", 3)
    def order(plans, cap=None):
        return [p.provenance_params["reference_geometry_id"]
                for p in _order_strokes_nearest_neighbor(plans, (0, 1), max_take=cap)[0]]
    assert order([ribbon, parent, other]) == ["other", "chain", "edge"]
    assert order([ribbon, parent], 1) == ["chain"]
    assert order([ribbon, other]) == ["edge", "other"]


def test_ink_passes_preserve_all_fragments_and_parallel_families():
    from types import SimpleNamespace
    from src.arch_v2.rolling_planner import _separate_ink_passes

    def path(sid, parent=None, accent=None):
        return SimpleNamespace(provenance_params=dict(
            reference_geometry_id=sid, merged_reference_ids=[sid],
            ribbon_parent_id=parent, accent_parent_id=accent))
    base, other = path("mid"), path("independent")
    a, a2, b = path("a", "mid"), path("a", "mid"), path("b", "mid")
    accent = path("a", "mid", "base-a")
    ready, pending = _separate_ink_passes([base, a, a2, b, other, accent])
    assert ready == [base, other]
    ready, pending = _separate_ink_passes(pending)
    assert ready == [a, a2] and pending == [b, accent]
    assert _separate_ink_passes(pending) == ([b], [accent])
    assert _separate_ink_passes([accent]) == ([accent], [])
    with pytest.raises(ValueError, match="Cyclic"):
        _separate_ink_passes([path("a", "b"), path("b", "a")])


@pytest.mark.parametrize("kwargs", [
    dict(l1_request_limit=40, planner_mode="cached_plan"),
    dict(l1_request_limit=6, http_attempt_limit=5), dict(http_attempt_limit=3.0),
    dict(l1_request_limit=3.0), dict(l1_request_limit=60),
    dict(l1_rescue_limit=-1), dict(reserved_replan_requests=1, runtime_rescue=False),
    dict(l1_rescue_limit=2, reserved_replan_requests=3, l1_request_limit=10),
    dict(l1_request_limit=3, reserved_replan_requests=2, phase_review=True),
])
def test_live_limits_fail_before_analysis(tmp_path, kwargs):
    from src.v2.v2_production_runner import run_v2_llm_guided_production as run
    with pytest.raises(ValueError, match="limit|quota|reserve|reservations"):
        run(image_path=tmp_path / "missing", out_dir=tmp_path / "out", **kwargs)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("total", [3, 6, 10, 20, 40])
def test_live_quota_cannot_amplify_invalid_initial_requests(tmp_path, monkeypatch, total):
    import cv2
    from src.v2 import llm_planner
    from src.v2.v2_production_runner import run_v2_llm_guided_production as run
    image = np.full((96, 144, 3), 255, np.uint8)
    cv2.line(image, (10, 20), (120, 70), (60,)*3, 3)
    ref = tmp_path / "test.png"
    assert cv2.imwrite(str(ref), image)
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://fixture.invalid")
    monkeypatch.setattr(llm_planner, "load_local_env", lambda: None)
    calls = []

    def relay(prompt, **kwargs):
        calls.append(prompt)
        return {}, {"model": "fixture", "status": "OK", "http_attempts": 1}

    monkeypatch.setattr(llm_planner, "call_multimodal_relay_planner", relay)
    result = run(image_path=ref, out_dir=tmp_path / "out", reference_scope="eye_crop",
                 use_execution_knowledge=False, use_cognitive_knowledge=False,
                 l1_request_limit=total, http_attempt_limit=total, l1_rescue_limit=5,
                 reserved_replan_requests=min(4, total - 2),
                 phase_review=True, strict_api=True)
    assert not result["ok"]
    budget = result["plan_result"]["l1_request_budget"]
    assert budget["initial_requests_used"] == budget["initial_limit"] == (3 if total >= 10 else 1)
    assert budget["grounding_requests_used"] == int(total >= 10)
    assert len(calls) == budget["total_used"] == (4 if total >= 10 else 1)
    assert budget["remaining_requests"] == total - len(calls)
    assert budget["http_attempts_used"] == len(calls)
    assert budget["http_attempts_remaining"] == total - len(calls)
    assert budget["rescue_attempt_limit"] == 5 and budget["reserved_replan_requests"] == min(4, total - 2)
    assert budget["phase_review_limit"] == 1


def test_citation_without_an_executable_binding_cannot_change_motor_output(tmp_path):
    from src.v2.v2_production_runner import run_v2_llm_guided_production as run

    common, contract = _arc_plan(tmp_path)
    results = []
    for label, refs in [("none", []), ("citation", ["provenance_only"])]:
        for task in contract["tasks"]:
            task["strategy"]["knowledge_refs"] = refs
        contract["retrieved_kc_ids"] = refs
        cached = tmp_path / (label + ".json")
        cached.write_text(json.dumps(contract))
        out = tmp_path / label
        result = run(**common, out_dir=out, analysis_dir=tmp_path / "plan/analysis",
                     planner_mode="cached_plan", cached_plan_path=cached)
        assert result["executed_actions"]
        results.append((result["summary"]["plan_hash"], (out / "rendered_final.png").read_bytes(),
                        [a["points"] for a in result["executed_actions"]]))
    assert results[0][0] != results[1][0]
    assert results[0][2] == results[1][2]
    assert results[0][1] == results[1][1]


@pytest.mark.parametrize("bad", [None, 'prefix {"tasks":[]}', '{"tasks":[],"tasks":[1]}',
                                 '{"x":1e999}', '{"x":NaN}', '{"x":1} extra'])
def test_relay_rejects_malformed_plan_and_preserves_safe_metadata(monkeypatch, bad):
    import io
    import urllib.request
    from src.v2 import llm_planner

    def urlopen(req, **kwargs):
        payload = [] if bad is None else {
            "choices": [{"message": {"content": bad}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 2, "comment": "sensitive-text"},
        }
        response = io.BytesIO(json.dumps(payload).encode())
        response.headers = {"Content-Type": "application/json", "X-Request-ID": "req-example"}
        response.status = 200
        return response

    monkeypatch.setenv("OPENAI_API_KEY", "sensitive-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://fixture.invalid")
    monkeypatch.setattr(llm_planner, "load_local_env", lambda: None)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    plan, meta = llm_planner.call_multimodal_relay_planner("sensitive-body")
    assert plan is None and meta["status"] == "RELAY_ERROR"
    assert meta["http_status"] == 200 and meta["http_attempts"] == 1
    assert meta["provider_request_id"] == "req-example"
    assert len(meta["request_sha256"]) == 64 and "sensitive" not in json.dumps(meta)
    if bad is not None:
        assert meta["usage"] == {"total_tokens": 2}


def test_http_attempts_protect_reserved_calls_even_after_transient_failures(monkeypatch):
    from src.v2 import llm_planner
    import urllib.request
    import urllib.error

    calls = []

    def unavailable(request, **kwargs):
        calls.append(request)
        raise urllib.error.HTTPError(request.full_url, 503, "busy", None, None)

    monkeypatch.setattr(urllib.request, "urlopen", unavailable)
    monkeypatch.setattr(llm_planner.time, "sleep", lambda duration: None)
    monkeypatch.setattr(llm_planner, "load_local_env", lambda: None)
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://fixture.invalid")
    budget = llm_planner.RelayAttemptBudget(4, 5)
    with pytest.raises(ValueError):
        budget.call("bad", max_retries=-1)
    for task, expected in [("ground", 2), ("plan", 1), ("review", 1), ("rescue", 1)]:
        _, meta = budget.call(task)
        assert meta["http_attempts"] == expected
    assert budget.call("extra")[1]["status"] == "HTTP_BUDGET_EXHAUSTED"
    assert budget.snapshot()["http_attempts_used"] == len(calls) == 5


def test_uncertain_http_usage_never_refunds_ambiguous_attempts(monkeypatch):
    from src.v2 import llm_planner
    budget = llm_planner.RelayAttemptBudget(2, 3)
    monkeypatch.setattr(llm_planner, "call_multimodal_relay_planner",
                        lambda *args, **kwargs: (None, {"status": "RELAY_ERROR"}))
    budget.call("ambiguous")
    assert budget.snapshot()["http_attempts_used"] is None
    assert budget.snapshot()["http_attempts_remaining"] == 1
    budget.call("rescue")
    assert budget.snapshot()["http_attempts_remaining"] == 0
