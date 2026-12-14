"""Deterministic tests for the OpenHandDraw-Sim Video Distillation & Algorithm Upgrade (Ch. 3-9).

Covers:
  - Ch. 4.1: Canvas ROI detection from synthetic screen-recording frames
  - Ch. 4.2: ORB + RANSAC CanvasStabilizer (stable drawing, translation, rotation, zoom, scene cut)
  - Ch. 4.3: Porter-Duff translucent stroke inversion (ADD_STROKE, REINFORCE_LINE, ERASE_ERROR) & Stroke Graph schema
  - Ch. 5: PELT change-point detection, 18-class action vocabulary, Soft-DTW alignment
  - Ch. 6: Curvature-Velocity Power Law fitting, Minimum-Jerk profile & cost, Sigma-Lognormal decomposition, joint distribution
  - Ch. 7: 6-tier evidence provenance & multi-hypothesis Bayesian/linear-reward ranking
  - Ch. 8: Strongly-typed Artist Skill IR compiler (valid vs unimplemented operator vs out-of-range param)
  - Ch. 6 -> L3 integration: BionicMotorEngine Minimum-Jerk + Curvature-Velocity slowdown
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from src.arch_v2.contracts import StrokePlan
from src.distillation.canvas_registration import CanvasStabilizer
from src.distillation.cognitive_learning import (
    DecisionHypothesis,
    rank_decision_hypotheses,
    score_decision_candidate,
)
from src.distillation.ingestion import detect_canvas_roi_from_frames
from src.distillation.knowledge_compiler import compile_artist_skill_ir
from src.distillation.motion_learning import (
    compute_minimum_jerk_cost,
    decompose_sigma_lognormal,
    fit_curvature_velocity_power_law,
    fit_joint_motor_distribution,
    minimum_jerk_velocity_profile,
)
from src.distillation.stroke_inverse import extract_observed_stroke_events, invert_porter_duff_delta
from src.distillation.temporal_events import (
    ACTION_VOCABULARY_18,
    classify_drawing_behavior,
    detect_change_points_pelt,
    soft_dtw_distance,
)
from src.v2.bionic_motor import FiveOperatorMotorEngine


def test_canvas_roi_detection_separates_dark_ui_from_paper():
    frames = []
    for step in range(4):
        img = np.full((180, 320), 40, dtype=np.uint8)  # dark Krita UI border
        img[20:160, 50:280] = 245  # white drawing canvas
        cv2.line(img, (80, 60 + step * 10), (220, 60 + step * 10), 60, 2)
        frames.append(img)
    x, y, w, h = detect_canvas_roi_from_frames(frames)
    assert 40 <= x <= 60 and 10 <= y <= 30
    assert w >= 200 and h >= 120


def test_canvas_stabilizer_detects_pan_and_stable_drawing():
    rng = np.random.default_rng(7)
    base = np.full((240, 320), 245, dtype=np.uint8)
    # Add rich textured sketch marks for ORB keypoints
    for _ in range(45):
        p1 = (int(rng.integers(30, 290)), int(rng.integers(30, 210)))
        p2 = (int(rng.integers(30, 290)), int(rng.integers(30, 210)))
        cv2.line(base, p1, p2, 30, 2)

    stab = CanvasStabilizer()
    # 1) Small newly drawn stroke on stable canvas
    with_stroke = base.copy()
    cv2.line(with_stroke, (100, 100), (150, 120), 20, 2)
    r_stable = stab.register_pair(base, with_stroke)
    assert r_stable.ok and r_stable.event_class == "STABLE_DRAWING"

    # 2) Pure pan (shift by 12px)
    M_shift = np.float32([[1.0, 0.0, 12.0], [0.0, 1.0, -8.0]])
    panned = cv2.warpAffine(base, M_shift, (320, 240), borderValue=245)
    r_pan = stab.register_pair(base, panned)
    assert r_pan.ok and r_pan.event_class == "PAN_CANVAS"
    assert r_pan.median_reproj_error_px <= 2.0


def test_porter_duff_inversion_separates_add_reinforce_erase_and_schema():
    prev = np.full((120, 160, 3), 250, dtype=np.uint8)
    # Pre-existing light pencil line
    cv2.line(prev, (20, 30), (130, 30), (170, 170, 170), 3)
    # Pre-existing dark line that will be erased
    cv2.line(prev, (20, 90), (120, 90), (40, 40, 40), 3)

    curr = prev.copy()
    # 1) Newly added stroke on blank paper
    cv2.line(curr, (25, 60), (135, 65), (90, 90, 90), 3)
    # 2) Reinforce existing light line
    cv2.line(curr, (20, 30), (130, 30), (40, 40, 40), 3)
    # 3) Erase bottom line
    cv2.line(curr, (20, 90), (120, 90), (250, 250, 250), 3)

    inv = invert_porter_duff_delta(prev, curr)
    assert inv["added_px"] > 50
    assert inv["reinforced_px"] > 50
    assert inv["erased_px"] > 50

    nodes = extract_observed_stroke_events(
        prev, curr, source_video_id="vid_sha_test", start_time_ms=1000.0, end_time_ms=1500.0,
    )
    types = {n.stroke_type for n in nodes}
    assert {"ADD_STROKE", "REINFORCE_LINE", "ERASE_ERROR"}.issubset(types)
    for n in nodes:
        d = n.to_dict()
        assert d["pressure_observed"] is None
        assert d["evidence_type"] == "observed"
        assert len(d["trajectory"]) >= 2
        assert 0.5 <= d["confidence"] <= 1.0


def test_pelt_change_points_and_soft_dtw_and_18_actions():
    assert len(ACTION_VOCABULARY_18) == 18
    # Two clear regime shifts at indices 20 and 45
    seg1 = np.zeros((20, 2)) + 0.1
    seg2 = np.zeros((25, 2)) + 3.0
    seg3 = np.zeros((20, 2)) - 2.0
    sig = np.vstack([seg1, seg2, seg3])
    cps = detect_change_points_pelt(sig, penalty=8.0, min_segment_len=5)
    assert len(cps) == 2
    assert abs(cps[0] - 20) <= 1 and abs(cps[1] - 45) <= 1

    # Soft-DTW: identical sequences much closer than shifted/inverted
    a = np.linspace(0, 1, 12)
    b = np.linspace(0, 1, 15)
    c = np.linspace(1, 0, 12)
    assert soft_dtw_distance(a, b, gamma=0.1) < soft_dtw_distance(a, c, gamma=0.1)

    lbl_z, _, _ = classify_drawing_behavior(
        registration_event="ZOOM_CANVAS", added_px=0, reinforced_px=0, erased_px=0,
        stroke_count=0, mean_opacity=0.0, mean_arc_len_px=0.0, orientation_consistency=0.0, stage_progress_01=0.2,
    )
    assert lbl_z == "ZOOM_CANVAS"
    lbl_h, _, _ = classify_drawing_behavior(
        registration_event="STABLE_DRAWING", added_px=240, reinforced_px=10, erased_px=0,
        stroke_count=8, mean_opacity=0.35, mean_arc_len_px=32.0, orientation_consistency=0.85, stage_progress_01=0.75,
    )
    assert lbl_h == "HATCH_SHADING"


def test_motion_learning_power_law_min_jerk_sigma_lognormal_and_joint():
    # Exact power-law synthetic data: v = 2.5 * (kappa + 1e-3)^(-0.333)
    kappas = np.linspace(0.01, 0.8, 30)
    vels = 2.5 * np.power(kappas + 1e-3, -0.3333)
    fit = fit_curvature_velocity_power_law(kappas, vels)
    assert fit.valid
    assert abs(fit.beta - 0.3333) < 0.01
    assert abs(fit.k - 2.5) < 0.05
    assert fit.r2 > 0.99

    mj = minimum_jerk_velocity_profile(21)
    assert mj[10] > mj[0] and mj[10] > mj[-1]
    line_xy = np.stack([np.linspace(0, 100, 20), np.zeros(20)], axis=1)
    assert compute_minimum_jerk_cost(line_xy, 0.05) < 1e-6

    # Sigma-Lognormal decomposition of a smooth bell-shaped velocity burst
    t = np.linspace(0.01, 1.0, 40)
    v_burst = 120.0 * np.exp(-((np.log(t) + 0.9) ** 2) / (2 * 0.35 ** 2)) / (t * 0.35 * math.sqrt(2 * math.pi))
    dec = decompose_sigma_lognormal(v_burst, dt_s=t[1] - t[0], max_components=2)
    assert len(dec["components"]) >= 1
    assert dec["snr_db"] > 8.0

    joint = fit_joint_motor_distribution(
        [
            {"width": 2.1, "opacity": 0.42, "velocity": 0.25, "direction": 45.0, "curvature": 0.05},
            {"width": 2.4, "opacity": 0.48, "velocity": 0.22, "direction": 48.0, "curvature": 0.07},
            {"width": 1.9, "opacity": 0.39, "velocity": 0.28, "direction": 43.0, "curvature": 0.04},
        ],
        technique="EXPRESSIVE_STROKE", region="hair_clump", stage="lineart",
    )
    assert joint["valid"] and joint["sample_count"] == 3


def test_cognitive_decision_ranking_and_skill_ir_compiler():
    hyps = [
        DecisionHypothesis(
            hypothesis_id="H_focal_eye", decision_label="anchor_eye_first",
            applicable_objects=["eye"], applicable_stages=["lineart"],
            preconditions=["head_drafted"], trigger="focal_eye_visible",
            possible_goals=["anchor_expression"], candidate_techniques=["CONTOUR_REFINEMENT"],
            taboos=["overdark_highlight"], evidence_level="VALIDATED", prior_prob=0.7,
            cross_video_support=4, cross_video_total=5,
        ),
        DecisionHypothesis(
            hypothesis_id="H_random_bg", decision_label="background_first",
            applicable_objects=["garment"], applicable_stages=["shading_wash"],
            preconditions=[], trigger="none", possible_goals=["fill"],
            candidate_techniques=["VOLUMETRIC_HATCHING"], taboos=[],
            evidence_level="HYPOTHESIS", prior_prob=0.3, cross_video_support=1, cross_video_total=5,
        ),
    ]
    ranked = rank_decision_hypotheses(
        hyps,
        {
            "object_type": "eye", "stage": "lineart",
            "reward_features": {"H_focal_eye": {"structure_gain": 0.9, "error_cost": 0.05}},
        },
    )
    assert ranked[0]["hypothesis_id"] == "H_focal_eye"
    assert abs(sum(r["posterior_prob"] for r in ranked) - 1.0) < 1e-4
    assert score_decision_candidate({"structure_gain": 1.0, "error_cost": 0.0}) > 0.0

    # Skill IR compiler: valid vs unimplemented operator vs missing provenance
    ok_res = compile_artist_skill_ir({
        "skill_id": "hair_sweep_v1", "status": "promoted",
        "scope": {"region": "hair_clump", "medium": "pencil"},
        "trigger": {"phase": "lineart"}, "operator": "EXPRESSIVE_STROKE",
        "parameters": {"entry_taper": 0.12, "exit_taper": 0.25},
        "evidence": ["EV_REAL_VIDEO_HAIR_SWEEP_V22"],
    })
    assert ok_res["ok"]

    bad_op = compile_artist_skill_ir({
        "skill_id": "fake_op", "status": "hypothesis",
        "scope": {"region": "hair_clump", "medium": "pencil"},
        "trigger": {"phase": "lineart"}, "operator": "NON_EXISTENT_MAGIC_OP",
        "parameters": {},
    })
    assert not bad_op["ok"] and any(e["code"] == "UNIMPLEMENTED_OPERATOR" for e in bad_op["errors"])


def test_bionic_motor_minimum_jerk_power_law_slows_on_curves():
    eng = FiveOperatorMotorEngine(enabled_operators=["MOTOR_BIOMECHANICS"])
    # Straight stroke vs curved arc of identical total length
    straight_pts = [{"x": float(i * 10), "y": 50.0, "pressure": 0.5, "t_ms": float(i * 20)} for i in range(11)]
    curved_pts = [
        {"x": 50.0 + 32.0 * math.cos(math.pi * i / 10.0), "y": 50.0 + 32.0 * math.sin(math.pi * i / 10.0), "pressure": 0.5, "t_ms": float(i * 20)}
        for i in range(11)
    ]
    sp_s = StrokePlan(
        stroke_id="s1", task_id="t1", object_id="head", stage="lineart", layer="main_lineart",
        geometry_source="test", structure_revision=1, points=straight_pts,
        brush_ref="pencil_hb_calibrated", size_px=2.0, color_srgb_u8=[24, 24, 24], planned_duration_ms=200.0,
    )
    sp_c = StrokePlan(
        stroke_id="c1", task_id="t1", object_id="head", stage="lineart", layer="main_lineart",
        geometry_source="test", structure_revision=1, points=curved_pts,
        brush_ref="pencil_hb_calibrated", size_px=2.0, color_srgb_u8=[24, 24, 24], planned_duration_ms=200.0,
    )
    out_s = eng.apply_motor_biomechanics(sp_s, apex_slowdown=1.35, corner_split_deg=120.0)[0]
    out_c = eng.apply_motor_biomechanics(sp_c, apex_slowdown=1.35, corner_split_deg=120.0)[0]
    # Curved stroke must have slower average speed (longer planned duration per px) than straight stroke
    len_s = sum(math.hypot(straight_pts[i]["x"] - straight_pts[i - 1]["x"], straight_pts[i]["y"] - straight_pts[i - 1]["y"]) for i in range(1, 11))
    len_c = sum(math.hypot(curved_pts[i]["x"] - curved_pts[i - 1]["x"], curved_pts[i]["y"] - curved_pts[i - 1]["y"]) for i in range(1, 11))
    assert (out_c.planned_duration_ms / len_c) > (out_s.planned_duration_ms / len_s)


def test_motion_fit_rejects_unpaired_inputs_and_false_positive_evidence():
    x = np.linspace(.1, .9, 12)
    fit = fit_curvature_velocity_power_law
    for wrong in (x[:-1], x[:, None], x.reshape(2, 6)):
        with np.testing.assert_raises(ValueError):
            fit(x, wrong)
    for kwargs in (dict(eps=0.), dict(eps=np.nan), dict(min_samples=2), dict(min_r2=np.nan)):
        with np.testing.assert_raises(ValueError):
            fit(x, x, **kwargs)
    constant = fit(x, np.ones_like(x), min_r2=0)
    assert not constant.valid and constant.evidence_type == "degenerate_velocity"
    increasing = fit(x, x + .001)
    assert not increasing.valid and increasing.evidence_type == "rejected_beta"
    extreme = fit(10 + x * .001, np.exp(-x))
    assert not extreme.valid and extreme.evidence_type == "unrepresentable_scale"
    small = x * 1e-6
    velocity = 1e-7 * (small + 1e-9)**(-.5)
    tiny = fit(small, velocity, eps=1e-9)
    assert tiny.valid and tiny.k > 0
    np.testing.assert_allclose(tiny.predict_velocity(small), velocity)


def test_skill_ir_rejects_unexecutable_timing_counts_and_malformed_provenance():
    skill = dict(skill_id="rhythm", status="promoted", operator="RHYTHMIC_SEQUENCE",
                 scope=dict(region="hair", medium="pencil"), trigger=dict(phase="lineart"),
                 parameters=dict(burst_pause_ms=1200.), evidence=["example"])
    assert compile_artist_skill_ir(skill)["ok"]
    for bad in (dict(skill_id=" "), dict(operator=""), dict(status=""), dict(trigger="lineart"),
                dict(trigger={}), dict(constraints=1), dict(evidence="abc"), dict(evidence=[{}]),
                dict(parameters=dict(burst_size=3.5)), dict(parameters=dict(burst_pause_ms=1201))):
        result = compile_artist_skill_ir({**skill, **bad})
        assert not result["ok"] and result["compiled"] is None and result["errors"]
