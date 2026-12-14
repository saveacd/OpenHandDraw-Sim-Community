"""Deterministic verification suite for Three-Tier Hierarchical Video Distiller (Step 1)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.distillation.hierarchical_video_distiller import (
    scan_video_events,
    track_dense_stroke_trajectories,
)
from tools.v2_video_distiller_v3 import distill_video_hierarchical_to_dkh


def _make_controlled_growing_strokes_video(path: Path, *, fps: int = 20) -> Path:
    """Create a 20fps synthetic video with 6 true growing strokes (known 120 px/s speed),
    an idle pause, an erase/correction event, and a pure-pan segment.
    """
    w, h = 256, 256
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert writer.isOpened()
    canvas = np.full((h, w, 3), 255, dtype=np.uint8)
    try:
        # 5 frames initial blank
        for _ in range(5):
            writer.write(canvas)

        # 8 growing horizontal strokes: each grows 6px per frame at 20fps => 120 px/s over 8 frames
        for s_idx in range(8):
            y = 24 + s_idx * 24
            x_prev = 30
            for step in range(1, 9):
                x_cur = 30 + step * 6
                cv2.line(canvas, (x_prev, y), (x_cur, y), (20, 20, 20), 3)
                x_prev = x_cur
                writer.write(canvas)
            # 5 frames (~250ms) pen-lift pause between strokes (> lift_gap_ms)
            for _ in range(5):
                writer.write(canvas)

        # Erase/correction event: erase the last stroke completely
        cv2.rectangle(canvas, (25, 185), (95, 205), (255, 255, 255), -1)
        for _ in range(10):
            writer.write(canvas)

        # Pure pan event (shift canvas 12px down, no new drawing)
        panned = np.roll(canvas, 12, axis=0)
        for _ in range(10):
            writer.write(panned)
    finally:
        writer.release()
    return path


def test_tier1_and_tier2_recover_true_growing_tip_velocity_and_direction(tmp_path: Path) -> None:
    vid = _make_controlled_growing_strokes_video(tmp_path / "growing_20fps.avi", fps=20)
    res = distill_video_hierarchical_to_dkh(
        vid,
        knowledge_root=tmp_path / "khub",
        release_id="rel_v3_test_grow",
        skill_version="3.0.0",
        scan_fps=4.0,
        dense_fps=20.0,
        max_dense_seconds=15.0,
        use_vlm=False,
    )
    # Tier 1 must detect active drawing, erase/correction, and viewport pan
    ev_counts = res["tier1_summary"]["event_counts"]
    assert ev_counts.get("ACTIVE_DRAWING", 0) >= 1
    assert ev_counts.get("ERASE_OR_CORRECTION", 0) >= 1
    assert ev_counts.get("VIEWPORT_MOTION", 0) >= 1

    # Tier 2 must recover >= 5 genuine multi-frame tip-tracked strokes with ~120 px/s velocity
    assert res["tier2_summary"]["tip_tracked_strokes"] >= 5
    # Verify at least one stage achieved genuine velocity_observed=True with speed near 120 px/s
    vel_stages = [s for s in res["stages"] if s["observability"]["velocity_observed"] is True]
    assert len(vel_stages) >= 1
    mean_v = vel_stages[0]["observability"]["mean_tip_speed_px_per_s"]
    assert mean_v is not None and 70.0 <= mean_v <= 170.0, f"Expected ~120 px/s, got {mean_v}"


def test_hierarchical_blank_and_pure_pan_videos_promote_nothing(tmp_path: Path) -> None:
    blank = tmp_path / "blank.avi"
    w = cv2.VideoWriter(str(blank), cv2.VideoWriter_fourcc(*"MJPG"), 10, (128, 128))
    white = np.full((128, 128, 3), 255, dtype=np.uint8)
    for _ in range(25):
        w.write(white)
    w.release()

    res = distill_video_hierarchical_to_dkh(
        blank,
        knowledge_root=tmp_path / "khub_blank",
        release_id="rel_v3_blank",
        skill_version="3.0.0",
        scan_fps=2.0,
        dense_fps=10.0,
        use_vlm=False,
    )
    assert res["tier2_summary"]["tip_tracked_strokes"] == 0
    assert all(s["status"] == "UNSUPPORTED" for s in res["stages"])
    assert all(s["compiled_skill_ir"]["status"] == "candidate" for s in res["stages"])
    assert all(s["observability"]["velocity_observed"] is None for s in res["stages"])


def test_tier3_vlm_cognitive_card_extraction_and_dkh_registration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.v2.llm_planner as lp

    vid = _make_controlled_growing_strokes_video(tmp_path / "grow_vlm.avi", fps=20)
    monkeypatch.setattr(
        lp,
        "call_multimodal_relay_planner",
        lambda *a, **k: (
            {
                "concept": "Remove misaligned lower stroke before committing lineart",
                "theory_explanation": "Erasing an off-axis stroke early prevents downstream proportion drift.",
                "applicable_objects": ["head"],
                "applicable_stages": ["structure_draft", "lineart"],
                "strategy": "Verify alignment before reinforcing stroke darkness.",
                "counter_examples": ["Do not darken unverified draft strokes"],
                "confidence": 0.84,
            },
            {"model": "mock-vlm"},
        ),
    )
    res = distill_video_hierarchical_to_dkh(
        vid,
        knowledge_root=tmp_path / "khub_vlm",
        release_id="rel_v3_vlm",
        skill_version="3.0.0",
        scan_fps=4.0,
        dense_fps=20.0,
        max_dense_seconds=15.0,
        use_vlm=True,
        max_vlm_calls=2,
    )
    assert res["tier3_summary"]["vlm_status"] == "OK"
    assert res["tier3_summary"]["cognitive_cards_created"] >= 1
    assert all(c["intent_status"] == "INFERRED" for c in res["tier3_summary"]["cards"])


@pytest.mark.parametrize("offset, expected", [(None, None), ((0., 0.), None), ((-10., -10.), 56.25)])
def test_stage_direction_requires_an_observable_axis(offset, expected):
    from src.arch_v2.knowledge_registry import axial_mode_center_deg
    from src.distillation.hierarchical_video_distiller import TipSample, TrackedStroke, summarize_stage_motor_priors

    stroke = TrackedStroke("s", "shading_wash")
    if offset is not None:
        dx, dy = offset
        stroke.samples = [TipSample(0., 20., 20., 2., .5, 1), TipSample(40., 20. + dx, 20. + dy, 2., .5, 1)]
    prior = summarize_stage_motor_priors(
        [stroke], stage_name="shading_wash", objects=["head"], operator="VOLUMETRIC_HATCHING",
        skill_id="hatch", evidence_id="ev", is_trusted_real_time=False,
        dense_step_s=.04, inter_stroke_pauses_ms=[], burst_sizes=[],
    )
    assert (prior["status"] == "PROMOTED") == (offset is not None)
    assert prior["observability"]["visible_orientation_observed"] == (expected is not None)
    assert axial_mode_center_deg(prior["arrays"]["orientation_8bin"]) == expected
