"""Tests for V3.1 D04 (Sharded Visual-Grounded 5-Round Cognitive) & D07 (Budget/Ledger)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.distillation.deep_budget_manager import BudgetLimits, DeepBudgetManager
from src.distillation.deep_cognitive_distiller import (
    plan_dynamic_visual_shards,
    run_five_round_cognitive_distillation,
)
from src.distillation.deep_motion_inverter import invert_all_segments_motion
from src.distillation.deep_video_parser import parse_video_full_sequential
from src.distillation.deep_workflow_distiller import distill_semantic_workflow_graph


def _make_d04_test_video(out_path: Path) -> Path:
    w, h, fps = 320, 240, 20.0
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    canvas = np.full((h, w, 3), 245, dtype=np.uint8)
    for _ in range(4):
        vw.write(canvas)
    for i in range(15):
        cv2.line(canvas, (60 + i * 10, 80), (70 + i * 10, 80), (150, 150, 150), 3)
        vw.write(canvas)
    for _ in range(30):
        vw.write(canvas)
    # Erase correction
    cv2.rectangle(canvas, (90, 72), (150, 88), (245, 245, 245), -1)
    vw.write(canvas)
    for i in range(15):
        cv2.line(canvas, (60 + i * 10, 80), (70 + i * 10, 80), (20, 20, 20), 2)
        vw.write(canvas)
    for _ in range(30):
        vw.write(canvas)
    # Lower garment shading block
    for i in range(10):
        cv2.rectangle(canvas, (70 + i * 16, 175), (86 + i * 16, 220), (80, 80, 80), -1)
        vw.write(canvas)
    for _ in range(4):
        vw.write(canvas)
    vw.release()
    return out_path


def _make_mock_vlm(call_records: list[dict]):
    def _mock(prompt: str, img_paths: list[Path]):
        call_records.append({"prompt_head": prompt[:60], "num_images": len(img_paths)})
        meta = {"model": "mock-vlm", "usage": {"prompt_tokens": 1000, "completion_tokens": 300, "total_tokens": 1300}}
        if "GLOBAL FACTUAL STORYBOARD" in prompt:
            assert len(img_paths) == 1 and img_paths[0].exists()
            return (
                {
                    "global_progression": ["head draft", "erase jaw", "crisp lineart", "garment block"],
                    "observed_objects": ["face", "clothing"],
                    "observed_stages_order": ["structure_draft", "lineart", "shading_wash"],
                    "major_revisions": ["redrew misaligned jaw contour"],
                    "preferred_l1_strategy": "structure_draft_first",
                    "confidence": 0.90,
                },
                meta,
            )
        if "ROUND 1" in prompt:
            assert len(img_paths) == 1 and img_paths[0].exists()
            return (
                {
                    "factual_change": "refined contour and blocked shadow",
                    "affected_objects": ["jaw"],
                    "observed_stage": "lineart",
                    "correction_or_refinement": True,
                    "visible_stroke_traits": "smooth dark line",
                    "confidence": 0.88,
                },
                meta,
            )
        if "ROUND 2" in prompt:
            return (
                {
                    "techniques": [
                        {
                            "concept": "Jawline Contour Alignment",
                            "technique_description": "Verify chin-to-cheek continuity before dark inking",
                            "applicable_objects": ["jaw"],
                            "applicable_stages": ["lineart"],
                            "preconditions": ["head_structure_ready"],
                            "epistemic_basis": "OBSERVED_TECHNIQUE",
                            "confidence": 0.87,
                        }
                    ]
                },
                meta,
            )
        if "ROUND 3" in prompt:
            # MUST receive original visual clips (NOT text-only!)
            assert len(img_paths) >= 1 and all(p.exists() for p in img_paths)
            return (
                {
                    "candidate_cards": [
                        {
                            "concept": "Jawline Contour Alignment",
                            "theory_explanation": "Prevents broken facial silhouette",
                            "strategy": "Align chin and cheek lines continuously before heavy lineart",
                            "applicable_objects": ["jaw"],
                            "applicable_stages": ["lineart"],
                            "preconditions": ["head_structure_ready"],
                            "dependencies": [],
                            "conflicts": [],
                            "counter_examples": ["fragmented chin strokes"],
                            "runtime_purpose": "L1_PLANNING_CONSTRAINT",
                            "knowledge_scope": "GENERAL_THEORY",
                            "confidence": 0.86,
                        },
                        {
                            "concept": "Skip Structure Completely",
                            "theory_explanation": "Bad rule",
                            "strategy": "Never draft before inking",
                            "applicable_objects": ["head"],
                            "applicable_stages": ["structure_draft"],
                            "counter_examples": [],
                            "confidence": 0.4,
                        },
                    ]
                },
                meta,
            )
        if "ROUND 4" in prompt:
            # MUST receive original visual correction clips (NOT text-only!)
            assert len(img_paths) >= 1 and all(p.exists() for p in img_paths)
            return (
                {
                    "validations": [
                        {
                            "concept": "Jawline Contour Alignment",
                            "validation_status": "CONFIRMED_CROSS_VIDEO",
                            "adjusted_confidence": 0.91,
                            "added_counter_examples": ["overly thick isolated chin line"],
                            "conflict_notes": "",
                        },
                        {
                            "concept": "Skip Structure Completely",
                            "validation_status": "CONTRADICTED",
                            "adjusted_confidence": 0.1,
                            "added_counter_examples": [],
                            "conflict_notes": "Contradicts observed structure_draft_first workflow",
                        },
                    ]
                },
                meta,
            )
        return {}, meta

    return _mock


def test_d04_dynamic_shard_planner_exceeds_12_event_cap():
    # Synthetic 260k-frame video with 180 events across 3 stages and 4 regions -> must NOT cap at 12!
    d01 = {
        "frames_decoded": 260000,
        "fps": 30.0,
        "transitions": [
            {
                "event_id": f"tr_{i:04d}",
                "kind": "correction" if i % 3 == 0 else "layer_toggle",
                "frame_before": i * 1000,
                "frame_after": i * 1000 + 300,
                "t_before_s": round(i * 1000 / 30.0, 2),
                "t_after_s": round((i * 1000 + 300) / 30.0, 2),
                "added_px": 500,
                "erased_px": 400,
            }
            for i in range(180)
        ],
    }
    d03 = {
        "nodes": [
            {
                "node_id": f"wf_{i:04d}",
                "start_frame": i * 3000,
                "end_frame": i * 3000 + 2500,
                "start_s": round(i * 100.0, 2),
                "end_s": round(i * 100.0 + 83.3, 2),
                "semantic_region": ["head", "eye", "hair_clump", "garment"][i % 4],
                "stage": ["structure_draft", "lineart", "shading_wash"][i % 3],
                "stroke_count": 20,
            }
            for i in range(60)
        ]
    }
    plan = plan_dynamic_visual_shards(
        d01_result=d01,
        d03_result=d03,
        visual_frame_budget=12000,
        filmstrip_frames=8,
        events_per_shard=8,
        max_event_sequences=None,
    )
    assert plan["selected_events_count"] > 100
    assert plan["shards_count"] > 12
    assert set(plan["target_stages"]) == {"structure_draft", "lineart", "shading_wash"}
    assert set(plan["target_regions"]) == {"head", "eye", "hair_clump", "garment"}


def test_d04_sharded_five_rounds_visual_reinvocation_highres_and_cost_ledger(tmp_path: Path):
    vp = _make_d04_test_video(tmp_path / "d04_sharded.avi")
    d01 = parse_video_full_sequential(vp, cache_dir=tmp_path / "c", roi_xywh=[0, 0, 320, 240], chunk_frames=100)
    d02 = invert_all_segments_motion(vp, d01_result=d01, cache_dir=tmp_path / "c")
    d03 = distill_semantic_workflow_graph(vp, d01_result=d01, d02_result=d02, cache_dir=tmp_path / "c")

    bm = DeepBudgetManager(
        tmp_path / "ckpt",
        run_id="test_d04_sharded",
        source_sha256=d01["source_sha256"],
        limits=BudgetLimits(max_api_requests=100, max_total_tokens=200000, max_visual_frames=12000),
    )
    calls: list[dict] = []
    res = run_five_round_cognitive_distillation(
        vp,
        d01_result=d01,
        d02_result=d02,
        d03_result=d03,
        budget_manager=bm,
        artist_id="artist_demo",
        events_per_shard=2,
        storyboard_tiles=16,
        filmstrip_frames=8,
        vlm_callable=_make_mock_vlm(calls),
    )

    assert res["status"] == "COMPLETED"
    assert res["shards_completed"] >= 1
    assert res["round3_visual_reinvocations"] >= 1
    assert res["round4_visual_reinvocations"] >= 1
    assert res["storyboard_tile_resolution_px"][0] >= 512
    assert res["filmstrip_tile_resolution_px"][0] >= 640
    assert res["actual_unique_visual_frames_analyzed"] > 0
    assert res["visual_frame_exposures"] > res["actual_unique_visual_frames_analyzed"]
    assert res["coverage_report"]["coverage_gates_met"] is True
    assert Path(res["evidence_store_path"]).exists()
    assert res["ledger"]["estimated_cost_usd"] > 0.0
    concepts = [c["concept"] for c in res["compiled_cards"]]
    assert "Skip Structure Completely" not in concepts
    for c in res["compiled_cards"]:
        assert c["intent_status"] == "INFERRED"
        assert c["epistemic_source"] == "AI_INFERENCE"


def test_d07_budget_exhausted_checkpoints_and_resumes_skipping_completed_shards(tmp_path: Path):
    vp = _make_d04_test_video(tmp_path / "d07_sharded_resume.avi")
    d01 = parse_video_full_sequential(vp, cache_dir=tmp_path / "c", roi_xywh=[0, 0, 320, 240], chunk_frames=100)
    d02 = invert_all_segments_motion(vp, d01_result=d01, cache_dir=tmp_path / "c")
    d03 = distill_semantic_workflow_graph(vp, d01_result=d01, d02_result=d02, cache_dir=tmp_path / "c")

    # Exhaust budget after 3 API calls (storyboard + partial shard)
    bm1 = DeepBudgetManager(
        tmp_path / "ckpt_resume",
        run_id="test_d07_res",
        source_sha256=d01["source_sha256"],
        limits=BudgetLimits(max_api_requests=3, max_total_tokens=200000, max_visual_frames=12000),
    )
    calls1: list[dict] = []
    res1 = run_five_round_cognitive_distillation(
        vp,
        d01_result=d01,
        d02_result=d02,
        d03_result=d03,
        budget_manager=bm1,
        events_per_shard=2,
        vlm_callable=_make_mock_vlm(calls1),
    )
    assert res1["status"] == "BUDGET_EXHAUSTED_CHECKPOINTED"
    assert "d04_global_storyboard" in res1["rounds_completed"]

    # Resume with expanded budget -> skips already-completed global storyboard!
    bm2 = DeepBudgetManager(
        tmp_path / "ckpt_resume",
        run_id="test_d07_res",
        source_sha256=d01["source_sha256"],
        limits=BudgetLimits(max_api_requests=100, max_total_tokens=200000, max_visual_frames=12000),
    )
    calls2: list[dict] = []
    res2 = run_five_round_cognitive_distillation(
        vp,
        d01_result=d01,
        d02_result=d02,
        d03_result=d03,
        budget_manager=bm2,
        events_per_shard=2,
        vlm_callable=_make_mock_vlm(calls2),
    )
    assert res2["status"] == "COMPLETED"
    assert all("GLOBAL FACTUAL STORYBOARD" not in c["prompt_head"] for c in calls2)


def test_d07_retries_respect_request_token_and_frame_limits(tmp_path):
    import pytest
    from src.distillation.deep_budget_manager import BudgetExhaustedCheckpoint

    for name, limits in (("requests", BudgetLimits(max_api_requests=2)),
                         ("tokens", BudgetLimits(max_total_tokens=10))):
        bm = DeepBudgetManager(tmp_path / name, run_id=name, source_sha256="a" * 64, limits=limits)
        calls = []

        def fail():
            calls.append(True)
            return None, {"usage": {"total_tokens": 5}}

        with pytest.raises(BudgetExhaustedCheckpoint):
            bm.call_with_retry(fail, planned_frames=2, planned_frame_indices=[3, 7], backoff_s=0.)
        assert len(calls) == bm.ledger.api_requests == bm.ledger.api_failures == 2
        assert bm.ledger.visual_frame_exposures == 4
        assert bm.ledger.visual_frames_analyzed == 2
    bm = DeepBudgetManager(tmp_path / "frames", run_id="frames", source_sha256="a" * 64,
                           limits=BudgetLimits(max_visual_frames=100, max_visual_frames_hard_ceiling=0))
    assert bm.expand_visual_frame_budget(500) == 0
    with pytest.raises(BudgetExhaustedCheckpoint):
        bm.call_with_retry(fail, planned_frame_indices=[42])
    assert bm.ledger.api_requests == 0


def test_d04_rejects_failed_round_and_reuses_only_compatible_evidence(tmp_path):
    video = _make_d04_test_video(tmp_path / "scope.avi")
    d01 = parse_video_full_sequential(video, roi_xywh=[0, 0, 320, 240])
    d02 = invert_all_segments_motion(video, d01_result=d01)
    d03 = distill_semantic_workflow_graph(video, d01_result=d01, d02_result=d02)
    manager = DeepBudgetManager(tmp_path / "checkpoints", run_id="scope", source_sha256=d01["source_sha256"],
                                limits=BudgetLimits(max_retries_per_call=1))
    subtitles = tmp_path / "unrelated.srt"
    subtitles.write_text("1\n00:00:00,000 --> 00:00:00,200\nGood morning\n")
    calls = []
    mock = _make_mock_vlm(calls)
    mode = "fail"

    def relay(prompt, images):
        response, meta = mock(prompt, images)
        if "ROUND 4" in prompt:
            if mode == "fail":
                return None, meta
            if mode == "empty":
                return {"validations": []}, meta
        return response, meta

    def run(artist):
        return run_five_round_cognitive_distillation(
            video, d01_result=d01, d02_result=d02, d03_result=d03, artist_id=artist,
            budget_manager=manager, vlm_callable=relay, subtitle_path=subtitles, max_event_sequences=1,
        )

    failed = run("a")
    assert failed["status"] == "INVALID_VLM_RESPONSE" and not failed["compiled_cards"]
    calls.clear()
    mode = "valid"
    resumed = run("a")
    assert resumed["status"] == "COMPLETED"
    assert len(calls) == 1 and "ROUND 4" in calls[0]["prompt_head"]
    assert any(c["card_kind"] == "cognitive_decision" for c in resumed["compiled_cards"])
    assert all(c["intent_status"] == "INFERRED" and c["validation_status"] == "CONSISTENT_SINGLE_VIDEO"
               for c in resumed["compiled_cards"])
    calls.clear()
    assert run("a")["resumed_from_cache"] and not calls
    mode = "empty"
    other = run("b")
    assert calls and other["analysis_key"] != resumed["analysis_key"]
    assert all(c["artist_id"] == "b" and c["card_kind"] == "global_workflow" for c in other["compiled_cards"])
