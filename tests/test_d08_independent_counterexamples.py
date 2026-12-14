"""Tests for V3.1 Deep Distillation D08: Independent Counter-Examples Verification.

Explicitly tests all 5 mandatory D08 counter-examples:
  1. Fake strokes (blank / flicker noise video -> zero tip-tracked strokes, zero promoted skills)
  2. Bad registration (pure viewport pan/shake -> PAN_CANVAS / REGISTRATION_FAILED, no false strokes)
  3. Duplicate knowledge (duplicate K-C cards -> semantically merged)
  4. Fake motion statistics (timelapse video & tiny sample count -> UNTRUSTED_TIMELAPSE / INSUFFICIENT_SAMPLES_NO_MASTERY_CLAIM, device_pressure_observed=None)
  5. Broken knowledge-to-execution link (orphan card rejected at D06; valid V3.1 K-E dynamically bound by runner)
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.distillation.deep_budget_manager import deduplicate_and_merge_cards
from src.distillation.deep_knowledge_graph import compile_and_publish_deep_knowledge_graph
from src.distillation.deep_motion_inverter import invert_all_segments_motion
from src.distillation.deep_style_modeler import build_conditional_style_models
from src.distillation.deep_video_parser import parse_video_full_sequential
from src.distillation.deep_workflow_distiller import distill_semantic_workflow_graph
from src.v2.dkh import DrawingKnowledgeHub
from src.v2.v2_production_runner import _load_dkh_ke_profiles


def test_d08_counterexample_1_blank_and_flicker_produces_zero_promoted_skills(tmp_path: Path):
    vp = tmp_path / "blank_flicker.avi"
    vw = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (240, 180))
    for i in range(40):
        # Subtle global compression flicker (244..246) with zero real drawing strokes
        val = 245 + (1 if i % 2 == 0 else -1)
        vw.write(np.full((180, 240, 3), val, dtype=np.uint8))
    vw.release()

    d01 = parse_video_full_sequential(vp, roi_xywh=[0, 0, 240, 180], chunk_frames=40)
    d02 = invert_all_segments_motion(vp, d01_result=d01)
    d03 = distill_semantic_workflow_graph(vp, d01_result=d01, d02_result=d02)
    d05 = build_conditional_style_models(
        artist_id="ce_blank",
        source_sha256=d01["source_sha256"],
        d02_result=d02,
        d03_result=d03,
    )
    assert d02["tip_tracked_strokes_count"] == 0
    assert d05["promoted_models_count"] == 0


def test_d08_counterexample_2_pure_viewport_pan_not_misclassified_as_strokes(tmp_path: Path):
    vp = tmp_path / "pure_pan.avi"
    w, h = 280, 200
    vw = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (w, h))
    rng = np.random.default_rng(7)
    base = np.full((h, w, 3), 245, dtype=np.uint8)
    for _ in range(150):
        cv2.circle(base, (int(rng.integers(20, w - 20)), int(rng.integers(20, h - 20))), 3, (120, 120, 120), -1)
    for i in range(30):
        # Continuous camera pan without drawing any new ink
        M = np.float32([[1, 0, i * 6], [0, 1, 0]])
        shifted = cv2.warpAffine(base, M, (w, h), borderValue=(245, 245, 245))
        vw.write(shifted)
    vw.release()

    d01 = parse_video_full_sequential(vp, roi_xywh=[0, 0, w, h], chunk_frames=30)
    d02 = invert_all_segments_motion(vp, d01_result=d01)
    assert d01["event_counts"].get("PAN_CANVAS", 0) + d01["event_counts"].get("REGISTRATION_FAILED", 0) >= 10
    assert d02["tip_tracked_strokes_count"] == 0


def test_d08_counterexample_3_duplicate_knowledge_is_merged():
    cards = [
        {
            "concept": "Neck Shadow Blocking",
            "strategy": "Block shadow under chin early",
            "applicable_objects": ["head", "garment"],
            "applicable_stages": ["shading_wash"],
            "counter_examples": ["flat neck"],
            "confidence": 0.80,
        },
        {
            "concept": "  neck shadow blocking  ",
            "strategy": "Block shadow under chin early",
            "applicable_objects": ["garment", "head"],
            "applicable_stages": ["shading_wash"],
            "counter_examples": ["no chin AO"],
            "confidence": 0.82,
        },
    ]
    deduped, merged_n = deduplicate_and_merge_cards(cards)
    assert merged_n == 1
    assert len(deduped) == 1
    assert deduped[0]["merged_evidence_count"] == 2
    assert set(deduped[0]["counter_examples"]) == {"flat neck", "no chin AO"}


def test_d08_counterexample_4_timelapse_and_small_sample_never_claim_mastery(tmp_path: Path):
    vp = tmp_path / "timelapse_fake_motor.avi"
    vw = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (280, 200))
    canvas = np.full((200, 280, 3), 245, dtype=np.uint8)
    for i in range(40):
        y = 10 + (i * 4) % 180
        cv2.rectangle(canvas, (15, y), (265, y + 6), (20, 20, 20), -1)
        vw.write(canvas)
    vw.release()

    d01 = parse_video_full_sequential(vp, roi_xywh=[0, 0, 280, 200], chunk_frames=40)
    d02 = invert_all_segments_motion(vp, d01_result=d01)
    assert d01["speed_regime"] == "TIMELAPSE_OR_FAST_FORWARD"
    assert d02["kinematic_mastery_status"] == "UNTRUSTED_TIMELAPSE"
    assert d02["direct_observations"]["velocity_observed"] is False
    assert d02["unobservable_hardware_channels"]["device_pressure_observed"] is None
    assert d02["unobservable_hardware_channels"]["darkness_is_not_pressure"] is True


def test_d08_counterexample_5_broken_knowledge_execution_link_blocked_and_valid_bound(tmp_path: Path):
    d01 = {"source_sha256": "c" * 64, "fps": 30.0, "duration_s": 60.0, "frames_decoded": 1800, "speed_regime": "NORMAL_SPEED"}
    d02 = {
        "direct_observations": {"visible_width_px_median": 3.0, "visible_ink_darkness_median": 0.7, "burst_size_median": 4.0, "velocity_observed": True},
        "algorithmic_estimates": {"entry_taper_median": 0.1, "exit_taper_median": 0.05, "power_law_fit": {"valid": False}},
        "strokes_summary": [
            {"stroke_id": f"s{i}", "segment_id": "seg_1", "tip_tracked": True, "start_ms": float(i * 100), "end_ms": float(i * 100 + 80), "arc_length_px": 15.0, "direction_deg": 45.0, "mean_overdraw_ratio": 0.2}
            for i in range(30)
        ],
    }
    d03 = {
        "nodes_count": 1,
        "edges_count": 0,
        "drafting_order": ["head:lineart"],
        "inferred_l1_strategy": "direct_contour_focal_first",
        "nodes": [{"node_id": "wf_1", "segment_id": "seg_1", "stage": "lineart", "semantic_region": "head", "tool_ops": ["pen_draw"]}],
    }
    d04 = {
        "compiled_cards": [
            {"concept": "Unlinked Orphan Card", "strategy": "Do nothing", "runtime_purpose": "", "confidence": 0.9}
        ]
    }
    d05 = build_conditional_style_models(artist_id="ce_link", source_sha256=d01["source_sha256"], d02_result=d02, d03_result=d03)
    pub = compile_and_publish_deep_knowledge_graph(
        knowledge_root=tmp_path / "khub",
        release_id="rel_ce_link",
        version="3.1.0",
        artist_id="ce_link",
        video_path="/tmp/ce.mp4",
        d01_result=d01,
        d02_result=d02,
        d03_result=d03,
        d04_result=d04,
        d05_result=d05,
    )
    assert len(pub["rejected_items"]) == 1
    assert len(pub["registered_kc_ids"]) == 0
    hub = DrawingKnowledgeHub(tmp_path / "khub")
    profiles, telemetry = _load_dkh_ke_profiles(hub, tmp_path / "khub", release_id="rel_ce_link")
    assert len(profiles) >= 1
    assert all(v["bound"] for v in telemetry.values())
