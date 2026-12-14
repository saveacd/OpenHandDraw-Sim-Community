"""Tests for V3.1 Deep Distillation D05 (Conditional Style Modeler) & D06 (Knowledge Graph + DKH Compiler)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.distillation.deep_knowledge_graph import compile_and_publish_deep_knowledge_graph
from src.distillation.deep_style_modeler import build_conditional_style_models
from src.v2.dkh import DrawingKnowledgeHub
from src.v2.v2_production_runner import _load_dkh_ke_profiles


def _make_synthetic_d02_d03(stroke_count_per_seg: int = 30):
    strokes = []
    for seg_i, (seg_id, stage, region) in enumerate(
        [("seg_1", "structure_draft", "head"), ("seg_2", "lineart", "head"), ("seg_3", "shading_wash", "garment")]
    ):
        for k in range(stroke_count_per_seg):
            strokes.append({
                "stroke_id": f"s_{seg_i}_{k}",
                "segment_id": seg_id,
                "tip_tracked": True,
                "start_ms": float(k * 100),
                "end_ms": float(k * 100 + 80),
                "arc_length_px": 18.0 + (k % 5) * 2.0,
                "direction_deg": float((k * 15) % 180),
                "mean_overdraw_ratio": 0.6 if stage == "lineart" else 0.05,
            })
    d02 = {
        "direct_observations": {
            "visible_width_px_median": 3.2,
            "visible_ink_darkness_median": 0.72,
            "burst_size_median": 5.0,
            "velocity_observed": True,
        },
        "algorithmic_estimates": {
            "entry_taper_median": 0.12,
            "exit_taper_median": 0.08,
            "power_law_fit": {"valid": True, "beta": 0.334, "r2": 0.52, "sample_count": 120},
        },
        "strokes_summary": strokes,
    }
    d03 = {
        "nodes_count": 3,
        "edges_count": 3,
        "drafting_order": ["head:structure_draft", "head:lineart", "garment:shading_wash"],
        "inferred_l1_strategy": "structure_draft_first",
        "nodes": [
            {"node_id": "wf_1", "segment_id": "seg_1", "stage": "structure_draft", "semantic_region": "head", "tool_ops": ["pen_draw"]},
            {"node_id": "wf_2", "segment_id": "seg_2", "stage": "lineart", "semantic_region": "head", "tool_ops": ["pen_draw"]},
            {"node_id": "wf_3", "segment_id": "seg_3", "stage": "shading_wash", "semantic_region": "garment", "tool_ops": ["pen_draw", "fill_or_wash"]},
        ],
    }
    return d02, d03


def test_d05_sample_sufficiency_gate_prevents_small_sample_mastery_claim():
    d02_small, d03 = _make_synthetic_d02_d03(stroke_count_per_seg=4)
    res_small = build_conditional_style_models(
        artist_id="artist_a",
        source_sha256="a" * 64,
        d02_result=d02_small,
        d03_result=d03,
        min_samples_for_high_conf=25,
        min_samples_for_promotion=10,
    )
    assert res_small["unlimited_item_policy"] is True
    assert res_small["sufficient_models_count"] == 0
    assert res_small["promoted_models_count"] == 0
    for m in res_small["models"]:
        assert m.sample_sufficiency_status == "INSUFFICIENT_SAMPLES_NO_MASTERY_CLAIM"
        assert m.status == "CANDIDATE"
        assert m.confidence <= 0.55

    d02_large, _ = _make_synthetic_d02_d03(stroke_count_per_seg=30)
    res_large = build_conditional_style_models(
        artist_id="artist_a",
        source_sha256="a" * 64,
        d02_result=d02_large,
        d03_result=d03,
        min_samples_for_high_conf=25,
        min_samples_for_promotion=10,
    )
    assert res_large["sufficient_models_count"] == res_large["models_total"]
    assert res_large["promoted_models_count"] == res_large["models_total"]
    for m in res_large["models"]:
        assert m.conditional_distributions["arc_length_px"]["p50"] is not None
        assert m.epistemic_breakdown["device_pressure_tilt"] == "UNOBSERVABLE_NULL"


def test_d06_knowledge_graph_rejects_orphan_cards_and_binds_dynamically_to_runner(tmp_path: Path):
    d02, d03 = _make_synthetic_d02_d03(stroke_count_per_seg=30)
    d01 = {
        "source_sha256": "b" * 64,
        "fps": 30.0,
        "duration_s": 120.0,
        "frames_decoded": 3600,
        "speed_regime": "NORMAL_SPEED",
    }
    d04 = {
        "compiled_cards": [
            {
                "card_kind": "global_workflow",
                "concept": "Global Artist Workflow (structure_draft_first)",
                "theory_explanation": "Start with head structure before lineart and garment wash",
                "strategy": "Use structure_draft_first",
                "preferred_l1_strategy": "structure_draft_first",
                "applicable_objects": ["head", "garment"],
                "applicable_stages": ["structure_draft", "lineart", "shading_wash"],
                "preconditions": [],
                "dependencies": [],
                "conflicts": [],
                "counter_examples": ["skipping draft"],
                "runtime_purpose": "L1_GLOBAL_PLANNING_STRATEGY",
                "knowledge_scope": "ARTIST_PERSONAL_STYLE",
                "intent_status": "INFERRED",
                "epistemic_source": "AI_INFERENCE",
                "confidence": 0.90,
            },
            {
                # Must be rejected because runtime_purpose is invalid/missing!
                "card_kind": "cognitive_decision",
                "concept": "Decorative Unused Trivia",
                "strategy": "No runtime purpose",
                "runtime_purpose": "DECORATIVE_ONLY",
                "confidence": 0.90,
            },
        ]
    }
    for i, stroke in enumerate(d02["strokes_summary"]):
        if stroke["segment_id"] == "seg_3":
            stroke["visible_width_px_median"] = 1. + i % 5
            stroke["visible_ink_darkness_median"] = .1 * (i % 5)
        elif stroke["segment_id"] == "seg_1":
            stroke["visible_width_px_median"] = 7.
            stroke["visible_ink_darkness_median"] = 0.
            stroke["direction_deg"] = None
    d05 = build_conditional_style_models(
        artist_id="artist_b",
        source_sha256=d01["source_sha256"],
        d02_result=d02,
        d03_result=d03,
    )
    khub_dir = tmp_path / "khub_d06"
    pub = compile_and_publish_deep_knowledge_graph(
        knowledge_root=khub_dir,
        release_id="rel_v3_1_test",
        version="3.1.0",
        artist_id="artist_b",
        video_path="/tmp/fake.mp4",
        d01_result=d01,
        d02_result=d02,
        d03_result=d03,
        d04_result=d04,
        d05_result=d05,
    )

    assert len(pub["rejected_items"]) == 1
    assert pub["rejected_items"][0]["concept"] == "Decorative Unused Trivia"
    assert len(pub["registered_kc_ids"]) == 1
    assert len(pub["registered_ke_ids"]) == d05["models_total"]
    assert Path(pub["knowledge_graph_path"]).exists()

    # Verify runner dynamically loads & binds the newly published V3.1 K-E models with ZERO hardcoding!
    hub = DrawingKnowledgeHub(khub_dir)
    profiles, telemetry = _load_dkh_ke_profiles(
        hub,
        khub_dir,
        release_id="rel_v3_1_test",
    )
    assert len(profiles) >= 3
    assert any("KE_DEEP_" in k for k in telemetry.keys())
    assert all(v["loaded"] and v["bound"] for v in telemetry.values())

    assert {m["median_width"] for m in profiles.values()} == {None, 3., 7.}
    for m in profiles.values():
        obs = m["observability"]
        assert obs["quantile_unit"] == "per_stroke_median"
        with np.load(m["path"], allow_pickle=False) as arrays:
            if m["median_width"] == 3.:
                np.testing.assert_allclose(arrays["width_quantiles"], [1., 2., 3., 4., 5.])
                np.testing.assert_allclose(arrays["darkness_quantiles"], [0., .1, .2, .3, .4])
            elif m["median_width"] == 7.:
                assert m["median_darkness"] == 0. and m["dominant_angle_deg"] is None
                assert not obs["visible_orientation_observed"]
            else:
                assert not obs["visible_width_observed"] and not obs["visible_darkness_observed"]
                assert "width_quantiles" not in arrays and "darkness_quantiles" not in arrays

    # Verify DKH retrieves the new global workflow K-C card
    hits = hub.search(query="head structure workflow", release_id="rel_v3_1_test", limit=4)
    assert any("GLOBAL_WORKFLOW" in h["id"] for h in hits)


def test_d06_release_excludes_other_artists_and_unobserved_stage_objects(tmp_path):
    import pytest

    d02, d03 = _make_synthetic_d02_d03()
    source = "c" * 64

    def publish(artist, release, *, invalid=False):
        d05 = build_conditional_style_models(artist_id=artist, source_sha256=source, d02_result=d02, d03_result=d03)
        if invalid:
            d05["models"][0].derived_params["entry_taper"] = 42.
        return compile_and_publish_deep_knowledge_graph(
            knowledge_root=tmp_path, release_id=release, version="3.2.0", artist_id=artist, video_path="video.avi",
            d01_result={"source_sha256": source}, d02_result=d02, d03_result=d03, d04_result={"compiled_cards": []},
            d05_result=d05,
        )

    first = publish("artist_a", "a")
    graph_bytes = Path(first["knowledge_graph_path"]).read_bytes()
    second = publish("artist_b", "b", invalid=True)
    assert second["rejected_items"][0]["reason"] == "INVALID_SKILL_IR"
    for release, artist, result in [("a", "artist_a", first), ("b", "artist_b", second)]:
        manifest = json.loads((tmp_path / "releases" / f"{release}.json").read_text())
        assert {m["id"] for m in manifest["items"]} == set(result["registered_ke_ids"])
        for item in manifest["items"]:
            skill = json.loads((tmp_path / item["rel_path"]).read_text())
            assert skill["artist_id"] == artist
            assert skill["compiled_skill_ir"]["operator"] == skill["operator"]
            expected = ["garment"] if skill["applicable_stages"] == ["shading_wash"] else ["head"]
            assert skill["applicable_objects"] == expected
    with pytest.raises(ValueError, match="Immutable release"):
        publish("artist_b", "a")
    assert Path(first["knowledge_graph_path"]).read_bytes() == graph_bytes


def test_end_to_end_distillation_reports_no_promoted_members_without_claiming_gain(tmp_path):
    import cv2
    from tools.v2_deep_distiller_v3_1 import run_deep_distillation_v3_1

    video = tmp_path / "idle.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 20., (160, 120))
    assert writer.isOpened()
    for _ in range(40):
        writer.write(np.full((120, 160, 3), 240, dtype=np.uint8))
    writer.release()
    report = run_deep_distillation_v3_1(
        video_path=video, checkpoint_dir=tmp_path / "checkpoints", knowledge_root=tmp_path / "hub",
        artist_id="idle", use_vlm=False, frame_stride=3, max_scan_frames=5,
    )
    assert report["status"] == "COMPLETED"
    assert report["ledger"]["api_requests"] == 0
    publication = report["d06_summary"]
    assert publication["release_membership"] == "NO_PROMOTED_ITEMS"
    assert not publication["contribution_verified"]
    assert publication["coverage"]["native_frame_span"] == 16
    assert publication["coverage"]["scan_stop_reason"] == "FRAME_LIMIT"


def test_positive_ink_in_a_correction_window_keeps_its_sign_and_local_taper():
    d02, d03 = _make_synthetic_d02_d03()
    d03["nodes"][0]["semantic_region"] = "full_canvas"
    d03["nodes"][1].update(stage="refinement_correction", tool_ops=["pen_draw", "eraser_correct"])
    for stroke in d02["strokes_summary"]:
        if stroke["segment_id"] == "seg_2":
            stroke.update(ink_change="added", estimated_taper=[.27, .03])
    d02["strokes_summary"].extend([
        {"tip_tracked": True, "segment_id": "seg_2", "ink_change": "removed"},
        {"tip_tracked": True, "segment_id": "missing"},
    ])
    result = build_conditional_style_models(artist_id="a", source_sha256="a" * 64, d02_result=d02, d03_result=d03)
    assert result["excluded_trajectories"] == {"unlocalized": 30, "unbound_segment": 1, "unsupported_ink_change": 1}
    assert {m.dkh_stage for m in result["models"]} == {"repair", "shading_wash"}
    for model in result["models"]:
        if model.dkh_stage == "repair":
            assert model.tool_op == "pen_draw"
            assert model.sample_count == 30
            assert model.derived_params["entry_taper"] == .27
            assert model.derived_params["exit_taper"] == .03
        else:
            assert "entry_taper" not in model.derived_params
