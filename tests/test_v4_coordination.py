"""Two disjoint motifs with opposing L1 orders, using real CPU observations."""
import shutil

import numpy as np
import pytest

from src.arch_v2.canvas_adapter import CpuPurePencilAdapter
from src.arch_v2.contracts import CoordinateFrame, SceneGraph, SceneObject, StructureState
from src.arch_v2.coverage_conserver import conserve_reference_geometry
from src.arch_v2.rolling_planner import run_rolling_drawing_loop
from src.v2.pdl_compiler import compile_drawing_contract
from src.v2.v2_production_runner import _build_authoritative_tasks_from_ir
from src.v2.vam import build_visual_anchor_map


def fixture():
    target = np.zeros((30, 112), np.float32)
    objects, paths = [], []
    for name, offset in (("left", 0), ("right", 60)):
        bbox = [5 + offset, 6, 42, 18]
        objects.append(SceneObject(name, "head", bbox, {}, {}, .9, bbox))
        for role, y, dark in (("primary_contour", 10, .5), ("hatching_shade", 19, .42)):
            target[y-1:y+2, 8+offset:44+offset] = dark
            paths.append(dict(stroke_id=name+role, object_id=name, role=role,
                              points_xy=[[float(x+offset), float(y)] for x in range(8, 44, 3)],
                              darkness=[dark]*12, widths_px=[2.4]*12))
    scene = SceneGraph("fixture", "test", CoordinateFrame(112, 30), objects, [])
    coverage = conserve_reference_geometry(scene, paths)
    image = np.repeat(((1-target)*255).astype(np.uint8)[:, :, None], 3, axis=2)
    vam, _ = build_visual_anchor_map(image, scene=scene, coverage=coverage)
    tasks = []
    for rid, region in vam.regions.items():
        for stage in ("lineart", "shading_wash"):
            tasks.append(dict(id=region.source_object_id + stage, stage=stage, authority="REQUIRED",
                              region_refs=[dict(id=rid, revision=region.revision)], depends_on=[],
                              skills=[{"id": "DRAW_CURVE"}]))
    contract = dict(schema_version="2.0", plan_id="pair", reference_hash=vam.manifest.image_hash,
                    vam_revision=vam.revision, priority_region_ids=list(vam.regions), tasks=tasks)
    return contract, vam, target, scene, coverage


def draw(mode, first, *, damage=False, auto=False, adapter_factory=CpuPurePencilAdapter):
    contract, vam, target, scene, coverage = fixture()
    if mode:
        order = [first, "left" if first == "right" else "right"]
        contract["coordination"] = dict(mode=mode, anchor_task_ids=[name+"lineart" for name in order])
    if auto:
        contract["tasks"] = [t for t in contract["tasks"] if t["stage"] == "lineart"]
    comp = compile_drawing_contract(contract, vam)
    assert comp["ok"], comp["diagnostics"]
    ir = comp["ir"]
    state = StructureState(1, "fixture", (112, 30), {})
    tasks = _build_authoritative_tasks_from_ir(ir, vam.to_dict(), scene, state,
                                               max_batch_strokes=8, coverage=coverage)
    adapter = adapter_factory(112, 30, target_darkness=target)
    line = target.copy()
    line[16:] = 0.
    reviews = []
    def review(task, feedback, canvas):
        reviews.append(feedback)
        return {"ok": True, "decision": "KEEP"}
    if auto:
        assert all(set(t.dependencies) == set(ir["coordination"]["anchor_task_ids"])
                   for t in tasks if t.stage == "shading_wash")

    # Damage arrives between physical batches, without a planner callback.
    observe = adapter.observe
    def observed(*args, **kwargs):
        nonlocal damage
        if damage and len(adapter.executed_actions_log) == 2 and reviews == []:
            damage = False
            adapter.inject_external_perturbation("erase_region", [5, 6, 42, 18])
        return observe(*args, **kwargs)
    adapter.observe = observed
    result = run_rolling_drawing_loop(
        scene, state, adapter, authoritative_tasks=tasks, include_draft=False,
        coordination=ir.get("coordination"), target_darkness=target,
        phase_review_callback=review, reference_coverage=coverage, knowledge_release_id="fixture",
        reference_evidence={"line": line, "shade": target, "highlights": target < -1})
    return result, reviews, ir["plan_hash"]


@pytest.mark.parametrize("first,second", [("right", "left"), ("left", "right")])
def test_opposing_orders_and_revalidated_return(first, second):
    coarse, reviews, h1 = draw("anchors_first", first)
    cycle, _, h2 = draw("focal_cycle", first)
    assert h1 != h2
    assert [a["task_id"] for a in coarse["executed_actions"]] == [
        first+"lineart", second+"lineart", first+"shading_wash", second+"shading_wash"]
    assert [a["task_id"] for a in cycle["executed_actions"]] == [
        first+"lineart", first+"shading_wash", second+"lineart", second+"shading_wash"]
    assert reviews[0]["phase_transition"]["revalidated_frame"] == reviews[0]["canvas_frame_hash"]
    assert reviews[0]["phase_transition"]["quality"]["coverage_ratio"] > 0
    assert "original_quality" in reviews[0]["phase_transition"]
    intent = reviews[0]["phase_transition"]["intent"]
    assert intent["current_frame"] == reviews[0]["canvas_frame_hash"]
    assert intent["local_quality"] == reviews[0]["phase_transition"]["quality"]
    assert intent["dispatch_changed_canvas"] == intent["local_gate"] == "TRUE"
    assert intent["knowledge_release_id"] == "fixture" and intent["causal_contribution"] == "UNVERIFIED"
    assert intent["decision_ref"] == coarse["batch_generation_log"][0]["decision_evidence"]["decision_ref"]
    assert coarse["terminal_status"] == cycle["terminal_status"] == "QUALITY_PASS"


def test_unknown_duplicate_and_cyclic_anchors_fail_closed():
    contract, vam, *_ = fixture()
    for ids in (["missing", "leftlineart"], ["leftlineart"]*2, ["leftshading_wash", "rightlineart"]):
        contract["coordination"] = dict(mode="anchors_first", anchor_task_ids=ids)
        assert not compile_drawing_contract(contract, vam)["ok"]
    contract["coordination"]["anchor_task_ids"] = ["leftlineart", "rightlineart"]
    contract["tasks"][0]["depends_on"] = ["rightshading_wash"]
    assert not compile_drawing_contract(contract, vam)["ok"]


def test_generated_washes_keep_coordination_dependencies():
    result, _, _ = draw("anchors_first", "right", auto=True)
    assert [a["stage"] for a in result["executed_actions"]] == [
        "lineart", "lineart", "shading_wash", "shading_wash"]


def test_erased_anchor_blocks_washes_without_claiming_completion():
    result, reviews, _ = draw("anchors_first", "left", damage=True)
    assert not reviews
    assert result["terminal_status"] == "BLOCKED_DEPENDENCIES"
    assert all(a["stage"] == "lineart" for a in result["executed_actions"])
    assert any(e.get("reason") == "ANCHOR_EVIDENCE_LOST" for e in result["feedback_events"])


def test_relay_coordination_is_compiled_without_reordering_the_template(monkeypatch, tmp_path):
    from src.v2 import llm_planner

    contract, vam, *_ = fixture()
    ref = tmp_path / "ref.png"
    ref.touch()
    for task in contract["tasks"]:
        task["strategy"] = {"id": "test", "knowledge_refs": []}
    spec = dict(mode="anchors_first", anchor_task_ids=["rightlineart", "leftlineart"])
    def relay(prompt, **kwargs):
        assert "anchor_task_ids" in prompt
        return {**contract, "strategy_selected": "direct_contour_focal_first",
                "coordination": spec}, {"status": "OK", "model": "fixture"}
    monkeypatch.setattr(llm_planner, "load_local_env", lambda: None)
    monkeypatch.setattr(llm_planner, "call_multimodal_relay_planner", relay)
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://fixture.invalid")
    planner = llm_planner.CognitiveDrawingPlanner(mode="economy", use_cognitive_knowledge=False)
    result = planner.generate_and_compile_plan(vam, image_path=ref, strict_api=True)
    assert result["ir"]["coordination"] == spec
    assert result["ir"]["tasks"][1]["depends_on"] == spec["anchor_task_ids"]
    assert contract["tasks"][1]["depends_on"] == []


def test_stage_objectives_require_applicable_stage_and_citation(tmp_path):
    from src.v2.dkh import DrawingKnowledgeHub
    hub = DrawingKnowledgeHub(root=tmp_path / "knowledge")
    hub.add_cognitive_card(dict(id="K1", version="1.0.0", concept="Separate silhouettes",
                                status="PROMOTED", intent_status="OBSERVED", applicable_objects=["head"],
                                applicable_stages=["lineart"]), "Keep separate silhouettes")
    hub.publish_release("rel_test")
    contract, vam, *_ = fixture()
    task = contract["tasks"][0]
    task.update(stage_objective="preserve_separation", strategy={"knowledge_refs": ["K1"]})
    assert not compile_drawing_contract(contract, vam)["ok"]
    contract["retrieved_kc_ids"] = ["K1"]
    contract["knowledge_release_id"] = "rel_test"
    assert not compile_drawing_contract(contract, vam)["ok"]
    opts = dict(objective_hub=hub, objective_release="rel_test")
    compiled = compile_drawing_contract(contract, vam, **opts)
    assert compiled["ok"], compiled["diagnostics"]
    assert len(compiled["ir"]["tasks"][0]["objective_evidence"][0]["sha256"]) == 64
    task["stage_objective"] = "balance_tone"
    task["stage"] = "shading_wash"
    assert not compile_drawing_contract(contract, vam, **opts)["ok"]
    assert not compile_drawing_contract(contract, vam)["ok"]


def test_tone_guard_uses_fixed_shade_support_and_preserves_improving_wash():
    from src.arch_v2.rolling_planner import _stage_guard
    target = np.full((8, 8), .45, np.float32)
    evidence = {"shade": target}
    for value, veto in [(.42, False), (.90, True)]:
        result = _stage_guard("balance_tone", [0, 0, 8, 8], evidence, target,
                              target * .85, np.full_like(target, value))
        assert result["veto"] is veto
        assert result["support_px"] == 64


def test_separation_veto_restores_an_actual_bridge_despite_improved_pixel_error():
    from src.arch_v2.contracts import DrawingTask
    target = np.zeros((30, 60), np.float32)
    target[9:12, 8:52] = .55
    target[:, 28:31] = 0.
    box = [5, 6, 50, 10]
    scene = SceneGraph("fixture", "test", CoordinateFrame(60, 30), [
        SceneObject("left", "head", box, {}, {}, .9, box)], [])
    adapter = CpuPurePencilAdapter(60, 30, target_darkness=target)
    task = DrawingTask("line", "separate", "left", "head", "lineart", [], [],
                       {"min_coverage": .4}, max_retries=0, pdl={"authority": "REQUIRED",
                       "stage_objective": "preserve_separation", "strategy": {"knowledge_refs": ["K1"]}})
    path = dict(stroke_id="bridge", object_id="left", role="primary_contour",
                points_xy=[[x, 10.] for x in range(8, 52)], darkness=[.55]*44, widths_px=[2.4]*44)
    result = run_rolling_drawing_loop(
        scene, StructureState(1, "fixture", (60, 30), {}), adapter,
        authoritative_tasks=[task], include_draft=False, reference_m2_primitives=[path],
        target_darkness=target, reference_evidence={"line": target, "shade": target, "highlights": target < -1})
    conflict = next(e for e in result["feedback_events"] if e.get("reason") == "STAGE_OBJECTIVE_CONFLICT")
    assert conflict["raw_gain"] > 0 and conflict["guard"]["new_joins"] == 1
    assert result["batch_generation_log"][0]["decision_evidence"]["observation"] == "RESTORED"
    assert not result["executed_actions"] and result["terminal_status"] != "QUALITY_PASS"


@pytest.mark.skipif(not (shutil.which("krita") and shutil.which("xvfb-run")), reason="requires native Krita/Xvfb")
def test_native_coordination(tmp_path):
    from src.v2.v2_production_runner import KritaLiveCanvasAdapter
    adapter = None

    def make_adapter(w, h, **kwargs):
        nonlocal adapter
        adapter = KritaLiveCanvasAdapter(w, h, out_dir=tmp_path, session_id="anchors", **kwargs)
        return adapter

    try:
        result, reviews, _ = draw("anchors_first", "right", adapter_factory=make_adapter)
        adapter.close()
        actions = result["executed_actions"]
        assert [a["task_id"] for a in actions][:2] == ["rightlineart", "leftlineart"]
        receipts = {aid for batch in adapter.krita_receipts for aid in batch["stylus_timing"]}
        assert adapter.committed_action_ids and adapter.committed_action_ids <= receipts
        assert reviews[0]["phase_transition"]["revalidated_frame"] == reviews[0]["canvas_frame_hash"]
        assert result["terminal_status"] == "QUALITY_PASS"
    finally:
        if adapter is not None:
            adapter.session.abort()


def priority_fixture(tmp_path, rule=None):
    from src.v2.dkh import DrawingKnowledgeHub
    hub = DrawingKnowledgeHub(root=tmp_path / "hub")
    shared = dict(version="1.0.0", status="PROMOTED", medium="pencil",
                  applicable_objects=["head"], applicable_stages=["lineart"])
    hub.add_cognitive_card(dict(**shared, id="coarse", concept="envelope", intent_status="OBSERVED",
                                execution_refs=["order"]), "Draw the envelope early")
    rule = rule or dict(op="stroke_priority", roles=["primary_contour"], direction="earlier", min_arc_fraction=.3)
    hub.add_execution_skill(dict(**shared, id="order", operator=rule["op"], planner_weight=.8,
                                 observability={"source": "book_axiom"}, params=rule))
    hub.publish_release("rel_test")
    contract, vam, target, scene, coverage = fixture()
    contract.update(retrieved_kc_ids=["coarse"], knowledge_release_id="rel_test")
    task = contract["tasks"][0]
    task.update(strategy={"knowledge_refs": ["coarse"]}, priority_card_id="coarse")
    return contract, vam, target, scene, coverage, dict(
        objective_hub=hub, objective_release="rel_test", enable_priority_rules=True)


def test_priority_binding_requires_two_verified_documents(tmp_path):
    contract, vam, *_, opts = priority_fixture(tmp_path)
    task = contract["tasks"][0]
    ir = compile_drawing_contract(contract, vam, **opts)["ir"]
    binding = ir["tasks"][0]["priority_binding"]
    assert binding["ke"]["id"] == "order" and binding["kc"]["id"] == "coarse"
    for key in ("kc", "ke"):
        assert len(binding[key]["sha256"]) == 64
    for override in [dict(enable_priority_rules=False), dict(objective_release="other")]:
        assert not compile_drawing_contract(contract, vam, **{**opts, **override})["ok"]
    for override in [dict(stage="shading_wash"), dict(priority_binding=binding),
                     dict(priority_card_id="other"), dict(strategy={"knowledge_refs": []})]:
        probe = {**contract, "tasks": [{**task, **override}]}
        assert not compile_drawing_contract(probe, vam, **opts)["ok"]
    doc = tmp_path / "hub/execution/techniques/order__1.0.0.json"
    doc.write_bytes(doc.read_bytes() + b" ")
    assert not compile_drawing_contract(contract, vam, **opts)["ok"]


@pytest.mark.parametrize("backend", [
    "cpu", pytest.param("krita", marks=pytest.mark.skipif(
        not (shutil.which("krita") and shutil.which("xvfb-run")), reason="requires native Krita/Xvfb")),
])
def test_book_priority_reorders_only_supported_reference_parents(tmp_path, backend):
    from src.v2.v2_production_runner import KritaLiveCanvasAdapter
    contract, vam, target, scene, coverage, opts = priority_fixture(tmp_path)
    line = target.copy()
    line[16:] = 0
    target[13:16, 8:44] = .5
    line[13:16, 8:44] = .5
    original = coverage["by_region"]["left"][0]
    detail = dict(original, stroke_id="near", role="secondary_detail",
                  points_xy=[[float(x), 14.] for x in range(8, 44, 3)])
    coverage["by_region"]["left"].insert(0, detail)
    # This is a scheduler fixture. Rebuild the VAM after adding the detail.
    image = np.repeat(((1-target)*255).astype(np.uint8)[:, :, None], 3, axis=2)
    coverage = conserve_reference_geometry(scene, [p for paths in coverage["by_region"].values() for p in paths])
    vam, _ = build_visual_anchor_map(image, scene=scene, coverage=coverage)
    contract["reference_hash"] = vam.manifest.image_hash
    for active in [True, False]:
        if not active:
            contract["tasks"][0].pop("priority_card_id")
        ir = compile_drawing_contract(contract, vam, backend=backend, **opts)["ir"]
        state = StructureState(1, "fixture", (112, 30), {})
        tasks = _build_authoritative_tasks_from_ir(ir, vam.to_dict(), scene, state,
                                                   max_batch_strokes=8, coverage=coverage)
        adapter = (KritaLiveCanvasAdapter(112, 30, out_dir=tmp_path / str(active), session_id="priority",
                                          target_darkness=target) if backend == "krita"
                   else CpuPurePencilAdapter(112, 30, target_darkness=target))
        try:
            result = run_rolling_drawing_loop(
                scene, state, adapter, authoritative_tasks=tasks, include_draft=False, target_darkness=target,
                reference_coverage=coverage, knowledge_release_id="rel_test",
                reference_evidence={"line": line, "shade": target, "highlights": target < -1})
            if backend == "krita":
                adapter.close()
                receipts = {aid for batch in adapter.krita_receipts for aid in batch["stylus_timing"]}
                assert result["executed_actions"][0]["action_id"] in receipts
        finally:
            if backend == "krita":
                adapter.session.abort()
        ev = result["batch_generation_log"][0]["decision_evidence"]
        actions = result["executed_actions"]
        assert actions[0]["provenance_params"]["reference_geometry_id"] == ("leftprimary_contour" if active else "near")
        if active:
            assert ev["priority_order"]["changed"]
            assert ev["retained_priority_matches"][0]["action_id"] == actions[0]["action_id"]
        else:
            assert "priority_order" not in ev


@pytest.mark.parametrize("mode,points", [
    ("gravity_downward", [[5., 30.], [5., 20.], [5., 10.]]),
    ("planar_diagonal", [[30., 30.], [20., 20.], [10., 10.]]),
    ("cross_contour_arc", [[30., 5.], [20., 4.], [10., 5.]]),
])
def test_book_flow_respects_open_path_pressure_and_time(tmp_path, mode, points):
    from src.arch_v2.rolling_planner import _priority_bias, _m2_prim_to_stroke_plan, _order_strokes_nearest_neighbor
    rule = dict(op="directional_flow", roles=["primary_contour"], flow_mode=mode)
    contract, vam, *_, opts = priority_fixture(tmp_path, rule)
    binding = compile_drawing_contract(contract, vam, **opts)["ir"]["tasks"][0]["priority_binding"]
    bbox = [0., 0., 40., 40.]
    path = dict(points_xy=points, role="primary_contour", stroke_id="line", darkness=[.4, .5, .6])
    match = _priority_bias(path, bbox, binding)
    assert np.linalg.norm(match["flow_unit"]) == pytest.approx(1.)
    assert _priority_bias(dict(path, points_xy=[*points, points[0]]), bbox, binding) is None
    assert _priority_bias(dict(path, role="hatching_shade"), bbox, binding) is None
    sp = _m2_prim_to_stroke_plan(path, task_id="draw", region_id="head", stage="lineart",
                                state_revision=1, target_dark_default=.5, knowledge_refs=[])
    sp.provenance_params["priority_match"] = match
    for count in (1, 2):
        ordered, _ = _order_strokes_nearest_neighbor([sp] * count, tuple(points[0]))
        for stroke in ordered:
            assert [(p["x"], p["y"], p["pressure"]) for p in stroke.points] == [
                (p["x"], p["y"], p["pressure"]) for p in reversed(sp.points)]
            assert stroke.points[0]["t_ms"] == 0 < stroke.points[1]["t_ms"] < stroke.points[-1]["t_ms"]
            assert stroke.points[-1]["t_ms"] == sp.points[-1]["t_ms"]


def test_occlusion_order_requires_unambiguous_observations(tmp_path):
    from src.arch_v2.rolling_planner import _priority_bias
    from src.arch_v2.structure_solver import reconstruct_topology_safe_curves
    rule = dict(op="occlusion_priority", roles=["primary_contour"], bar_boost=.35,
                stem_defer=.25, bar_accent_gain=1.03)
    contract, vam, *_, opts = priority_fixture(tmp_path, rule)
    binding = compile_drawing_contract(contract, vam, **opts)["ir"]["tasks"][0]["priority_binding"]
    bbox = [0., 0., 30., 40.]
    bar = dict(stroke_id="a", primitive_type="CurveStroke", role="primary_contour",
               points_xy=[[0, 10], [9, 10]], is_occluding_bar=True)
    stem = dict(stroke_id="b", primitive_type="CurveStroke", role="primary_contour",
                points_xy=[[10, 10], [19, 10]], is_occluded_stem=True)
    assert _priority_bias(bar, bbox, binding)["travel_bias_px"] == pytest.approx(-14.)
    assert _priority_bias(bar, bbox, binding)["pressure_gain"] == pytest.approx(1.024)
    assert _priority_bias(stem, bbox, binding)["travel_bias_px"] == pytest.approx(10.)
    assert _priority_bias(stem, bbox, binding)["pressure_gain"] == 1.
    assert _priority_bias(dict(stem, is_occluded_stem=False), bbox, binding) is None
    for pair in ([bar, stem], [stem, bar]):
        merged, = reconstruct_topology_safe_curves(pair)
        assert merged["is_occluding_bar"] and merged["is_occluded_stem"]
        assert _priority_bias(merged, bbox, binding) is None


def _matched_book_stroke(tmp_path, rule):
    from src.arch_v2.rolling_planner import _priority_bias, _m2_prim_to_stroke_plan, _apply_book_ink
    contract, vam, *_, opts = priority_fixture(tmp_path, rule)
    task = contract["tasks"][0]
    task["book_card_id"] = task.pop("priority_card_id")
    compiled = compile_drawing_contract(contract, vam, **opts)
    assert compiled["ok"], compiled["diagnostics"]
    binding = compiled["ir"]["tasks"][0]["priority_binding"]
    path = dict(role="primary_contour", primitive_type="CurveStroke", stroke_id="s",
                points_xy=[[0., 0.], [0., 10.], [5., 10.], [10., 10.], [10., 20.]], darkness=[.65]*5)
    match = _priority_bias(path, [0., 0., 20., 20.], binding)
    sp = _m2_prim_to_stroke_plan(path, task_id="draw", region_id="head", stage="lineart",
                                state_revision=1, target_dark_default=.5, knowledge_refs=[])
    return sp, _apply_book_ink(sp, match)


def test_bound_book_taper_preserves_explicit_and_learned_motor_ownership(tmp_path):
    from src.v2.v2_production_runner import _book_motor_inputs
    rule = dict(op="taper_profile", roles=["primary_contour"], entry_taper=.11, exit_taper=.27,
                apex_slowdown=.25, curvature_pressure_boost=.1)
    original, sp = _matched_book_stroke(tmp_path, rule)
    expression, motor = "EXPRESSIVE_STROKE", "MOTOR_BIOMECHANICS"
    enabled = {expression, motor}
    resolved, entry, exit_, apex = _book_motor_inputs(sp, .2, .3, 1.1, {}, {}, enabled)
    assert (entry, exit_, apex) == pytest.approx((.11, .27, 1.2))
    assert resolved.points[1]["pressure"] > original.points[1]["pressure"]
    assert resolved.points[2]["pressure"] < original.points[2]["pressure"]
    assert sp.points == original.points
    locked, entry, exit_, apex = _book_motor_inputs(
        sp, .2, .3, 1.1, {expression: {"entry_taper"}}, {(expression, "exit_taper"): "artist"}, {expression})
    assert (entry, exit_, apex) == (.2, .3, 1.1)
    assert locked.provenance_params["priority_match"]["motor_skipped"] == {
        "entry_taper": "REQUIRED", "exit_taper": "artist", "apex_slowdown": "DISABLED"}


def test_book_ink_bounded_top_gradient_and_brush_selection(tmp_path):
    rule = dict(op="tonal_hierarchy", roles=["primary_contour"], protect_highlights=True,
                top_dark_gradient=.1, prefer_light_brush_below_threshold=True, dark_threshold=.56)
    original, adjusted = _matched_book_stroke(tmp_path, rule)
    assert adjusted.brush_ref == "pencil_4b_dark"
    assert adjusted.provenance_params["priority_match"]["constraints"] == ["protect_highlights"]
    for i, scale in [(0, 1.04), (1, 1.), (-1, .96)]:
        assert adjusted.points[i]["pressure"] == pytest.approx(original.points[i]["pressure"] * scale)


def test_join_reverse_and_sanitize_all_vertex_profiles_together():
    from src.arch_v2.structure_solver import reconstruct_topology_safe_curves
    a = dict(primitive_type="CurveStroke", stroke_id="long", points_xy=[[10, 0], [30, 0]],
             estimated_pressure_prior=[.1, .3], darkness=[.25])
    b = dict(primitive_type="CurveStroke", stroke_id="short", points_xy=[[9, 0], [1, 0]],
             estimated_pressure_prior=[.09, .01], darkness=[.2, .1])
    path, = reconstruct_topology_safe_curves([a, b])
    assert path["estimated_pressure_prior"] == [x / 100 for x, _ in path["points_xy"]]
    assert path["darkness"] == [.1, .2, .25, .25]
    assert a["darkness"] == [.25]
    del b["estimated_pressure_prior"]
    assert len(reconstruct_topology_safe_curves([a, b])) == 2
    with pytest.raises(ValueError, match="Misaligned darkness"):
        reconstruct_topology_safe_curves([dict(a, darkness=[.1, .2, .3])])
    hairpin = dict(a, points_xy=[[0, 0], [10, 0], [8, 0], [20, 0]],
                   estimated_pressure_prior=[0., .1, .08, .2])
    path, = reconstruct_topology_safe_curves([hairpin])
    assert path["estimated_pressure_prior"] == [x / 100 for x, _ in path["points_xy"]]
