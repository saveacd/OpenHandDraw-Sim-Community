"""T15: M5 v2 Adversarial Anti-Cheat Verification (R01 / R08)."""
from __future__ import annotations

import numpy as np

from src.arch_v2.m5_v2_evaluator import evaluate_m5_v2


def test_legacy_qa_requires_independent_human_acceptance_even_at_proxy_ceiling(tmp_path, monkeypatch):
    import json

    import cv2

    from src import m5_qa_verifier

    image = np.full((64, 64, 3), 255, dtype=np.uint8)
    cv2.ellipse(image, (32, 32), (18, 13), 0, 0, 360, (15, 15, 15), 2)
    target = tmp_path / "reference.png"
    assert cv2.imwrite(str(target), image)
    plan = tmp_path / "plan.json"
    actions = [{"action_id": "canvas", "op": "CREATE_CANVAS"}, {"action_id": "line", "op": "DRAW_STROKE"}]
    plan.write_text(json.dumps({"job_id": "ceiling_fixture", "canvas": {"width_px": 64, "height_px": 64},
                                "actions": actions}))
    trace = tmp_path / "trace.jsonl"
    rows = [json.dumps({**action, "tx_state": "DRAWN"}) for action in actions]
    trace.write_text("\n".join(rows))
    monkeypatch.setattr(m5_qa_verifier, "evaluate_blind_process_plausibility",
                        lambda **_: (100., {"fixture_dimension": 100.}, {}))

    report = m5_qa_verifier.evaluate_drawing_execution(target, target, plan, trace_jsonl_path=trace)

    assert report["visual_fidelity"]["passed"] is True
    assert report["process_plausibility"]["passed_algorithmic_gate"] is True
    assert report["dual_objective_algorithmic_pass"] is True
    assert report["dual_objective_joint_pass"] is False
    assert report["process_plausibility"]["external_human_jury_status"] == "UNVERIFIED_EXTERNAL_HUMAN_JURY"
    for bad in ([rows[0]], rows[::-1], [*rows, rows[1]]):
        trace.write_text("\n".join(bad))
        rejected = m5_qa_verifier.evaluate_drawing_execution(target, target, plan, trace_jsonl_path=trace)
        assert rejected["hard_gates"]["complete_execution_trace"] is False
        assert rejected["dual_objective_algorithmic_pass"] is False

def _make_base_strokes(semantic: bool = False) -> list[dict]:
    out = []
    for i in range(10):
        act = {
            "action_id": f"A{i:04d}",
            "op": "DRAW_STROKE",
            "stage": "lineart",
            "layer": "main_lineart",
            "points": [
                {"x": 20.0 + i * 5.0, "y": 20.0, "pressure": 0.5, "t_ms": 0.0},
                {"x": 50.0 + i * 5.0, "y": 50.0, "pressure": 0.6, "t_ms": 100.0},
            ],
        }
        if semantic:
            act["geometry_source"] = "semantic_structure_solver"
            act["structure_revision"] = 1
        else:
            act["geometry_source"] = "m2_reference_fallback"
        out.append(act)
    return out


def test_t15_adversarial_fakery_cannot_gain_capability_score() -> None:
    img = np.full((128, 128, 3), 245, dtype=np.uint8)
    base = _make_base_strokes(semantic=False)
    r_base = evaluate_m5_v2(img, img, base, canvas_wh=(128, 128), pregenerated_all_before_stroke_1=True)

    # 1. Inject fake decorative draft
    fake_draft = [
        {"action_id": "D0", "op": "DRAW_STROKE", "stage": "structure_draft", "skill_ref": "human_loomis_construction_draft", "points": [{"x": 10, "y": 10, "pressure": 0.2}, {"x": 80, "y": 80, "pressure": 0.2}]}
    ] + base
    r_draft = evaluate_m5_v2(img, img, fake_draft, canvas_wh=(128, 128), pregenerated_all_before_stroke_1=True)
    assert r_draft["drawing_capability"]["structural_causality"] == 0.0
    assert r_draft["drawing_capability"]["total_capability_0_100"] <= r_base["drawing_capability"]["total_capability_0_100"]
    assert not r_draft["drawing_capability"]["anti_fakery_clean"]

    # 2. Inject unjustified fixed WAIT
    fake_wait = base + [{"action_id": "W0", "op": "WAIT", "duration_ms": 650}]
    r_wait = evaluate_m5_v2(img, img, fake_wait, canvas_wh=(128, 128), incremental_batches=3, pregenerated_all_before_stroke_1=False)
    assert r_wait["drawing_capability"]["task_dependency"] == 0.0
    assert not r_wait["drawing_capability"]["anti_fakery_clean"]

    # 3. Inject synthetic jitter
    fake_jitter = [{**base[0], "jitter_injected": True}] + base[1:]
    r_jit = evaluate_m5_v2(img, img, fake_jitter, canvas_wh=(128, 128))
    assert r_jit["drawing_capability"]["structural_causality"] == 0.0

    # 4. Inject unmotivated random erase
    fake_erase = base + [{"action_id": "E0", "op": "ERASE_STROKE", "points": [{"x": 10, "y": 10, "pressure": 0.5}]}]
    r_erase = evaluate_m5_v2(img, img, fake_erase, canvas_wh=(128, 128))
    assert r_erase["drawing_capability"]["state_feedback"] == 0.0

    # 5. Open-loop perfect visual copy (identical image, no feedback, no semantic causality)
    assert r_base["reference_fidelity"]["foreground_mae"] == 0.0
    assert r_base["drawing_capability"]["structural_causality"] == 0.0
    assert r_base["drawing_capability"]["state_feedback"] == 0.0

    # 6. Genuine causal structure + verified knowledge + incremental feedback scores high
    sem = _make_base_strokes(semantic=True)
    cf_proof = {
        "baseline_dependent_pts": [{"x": 20.0, "y": 20.0}, {"x": 50.0, "y": 50.0}],
        "perturbed_dependent_pts": [{"x": 28.0, "y": 20.0}, {"x": 58.0, "y": 50.0}],
        "restored_dependent_pts": [{"x": 20.0, "y": 20.0}, {"x": 50.0, "y": 50.0}],
        "baseline_unrelated_pts": [{"x": 100.0, "y": 100.0}, {"x": 110.0, "y": 110.0}],
        "perturbed_unrelated_pts": [{"x": 100.0, "y": 100.0}, {"x": 110.0, "y": 110.0}],
        "expected_dx": 8.0,
        "expected_dy": 0.0,
    }
    target_bgr = np.full((32, 32, 3), 245, dtype=np.uint8)
    target_bgr[8:24, 8:24] = 40
    perturbed_bgr = np.full((32, 32, 3), 245, dtype=np.uint8)
    after_repair_bgr = np.full((32, 32, 3), 245, dtype=np.uint8)
    after_repair_bgr[8:24, 8:24] = 60
    r_good = evaluate_m5_v2(
        img,
        img,
        sem,
        canvas_wh=(128, 128),
        decision_traces=[{"selected_id": "T1", "state_revision": 1}, {"selected_id": "T2", "state_revision": 2}],
        knowledge_telemetry={"executed_count": 5, "effect_verified_count": 5},
        feedback_events=[{"obs_valid": True, "replan_triggered": True, "residual_reduction": 0.45}],
        independent_counterfactual_proof=cf_proof,
        independent_feedback_proofs=[{
            "is_external_perturbation": True,
            "target_bgr": target_bgr,
            "perturbed_bgr": perturbed_bgr,
            "after_repair_bgr": after_repair_bgr,
        }],
        independent_knowledge_delta_verified=True,
        batch_generation_log=[
            {"state_revision_in": 0, "generated_at_monotonic_s": 1.0},
            {"state_revision_in": 1, "generated_at_monotonic_s": 1.05},
        ],
        cache_invalidations=1,
        incremental_batches=2,
        pregenerated_all_before_stroke_1=False,
    )
    assert r_good["drawing_capability"]["anti_fakery_clean"] is True
    assert r_good["drawing_capability"]["total_capability_0_100"] > 70.0
    assert r_good["human_blind_review"]["status"] == "UNVERIFIED_PENDING_HUMAN_JURY"
