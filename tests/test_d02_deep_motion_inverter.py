"""Tests for V3.1 Deep Distillation D02: High-Precision Multi-Candidate Motion Inverter."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.distillation.deep_motion_inverter import invert_all_segments_motion
from src.distillation.deep_video_parser import parse_video_full_sequential


def _make_multi_stroke_kinematics_video(out_path: Path, fps: float = 20.0) -> Path:
    w, h = 320, 240
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    vw = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    assert vw.isOpened()
    canvas = np.full((h, w, 3), 245, dtype=np.uint8)

    # 1) Frames 0..4: blank
    for _ in range(5):
        vw.write(canvas)

    # 2) Frames 5..24: TWO simultaneous parallel strokes growing at 120 px/s (6 px/frame @ 20fps)
    #    With a 2-frame occlusion dropout on stroke A at frames 14..15!
    for step in range(20):
        x0 = 40 + step * 6
        x1 = x0 + 6
        # Stroke A (top): drop frames 9 & 10 to simulate brief occlusion
        if step not in (9, 10):
            cv2.line(canvas, (x0, 70), (x1, 70), (40, 40, 40), 3)
        # Stroke B (bottom): continuous parallel stroke
        cv2.line(canvas, (x0, 170), (x1, 170), (35, 35, 35), 3)
        vw.write(canvas)

    # 3) Frames 25..34: pause (10 frames = 500ms)
    for _ in range(10):
        vw.write(canvas)

    # 4) Frames 35..50: Overdraw / retrace pass darkening Stroke B from gray (120) -> black (15)
    #    First draw a light gray guide stroke at y=120 on frame 34
    cv2.line(canvas, (50, 120), (170, 120), (175, 175, 175), 4)
    vw.write(canvas)
    for step in range(15):
        x0 = 50 + step * 8
        cv2.line(canvas, (x0, 120), (x0 + 8, 120), (20, 20, 20), 4)
        vw.write(canvas)

    for _ in range(5):
        vw.write(canvas)
    vw.release()
    return out_path


def test_d02_multi_candidate_occlusion_overdraw_and_honest_observability(tmp_path: Path):
    vp = _make_multi_stroke_kinematics_video(tmp_path / "d02_multi.avi", fps=20.0)
    d01 = parse_video_full_sequential(
        vp,
        cache_dir=tmp_path / "cache",
        roi_xywh=[0, 0, 320, 240],
        frame_stride=1,
        chunk_frames=100,
    )
    assert d01["active_segments_count"] >= 1

    d02 = invert_all_segments_motion(
        vp,
        d01_result=d01,
        cache_dir=tmp_path / "cache",
        max_dense_seconds=None,
        min_strokes_for_kinematic_claim=25,
    )

    assert d02["completed"] is True
    assert d02["max_dense_seconds"] is None
    # At least 3 distinct tip-tracked strokes (Stroke A, Stroke B, and Overdraw stroke C)
    assert d02["tip_tracked_strokes_count"] >= 3
    assert d02["topology_summary"]["occlusion_bridges"] >= 1
    assert d02["overdraw_retrace_strokes_count"] >= 1

    assert all(s["visible_width_px_median"] > 0 and 0 <= s["visible_ink_darkness_median"] <= 1
               for s in d02["strokes_summary"])
    # Speed recovery near 120-160 px/s
    mean_v = d02["algorithmic_estimates"]["mean_speed_px_s"]
    assert mean_v is not None and 80.0 <= mean_v <= 240.0
    assert d02["algorithmic_estimates"]["mean_abs_accel_px_s2"] is not None

    # Strict epistemic separation: NEVER mark darkness as device pressure!
    hw = d02["unobservable_hardware_channels"]
    assert hw["device_pressure_observed"] is None
    assert hw["device_tilt_observed"] is None
    assert hw["darkness_is_not_pressure"] is True

    # Honest sample-size gate: < 25 strokes must NOT claim mastery
    assert d02["kinematic_mastery_status"] == "INSUFFICIENT_SAMPLES"

    # Cache hit check
    d02_cached = invert_all_segments_motion(
        vp,
        d01_result=d01,
        cache_dir=tmp_path / "cache",
        max_dense_seconds=None,
        min_strokes_for_kinematic_claim=25,
    )
    assert d02_cached["resumed_from_cache"] is True
    assert d02_cached["tip_tracked_strokes_count"] == d02["tip_tracked_strokes_count"]

    changed = invert_all_segments_motion(
        vp, d01_result={**d01, "is_trusted_real_time": False}, cache_dir=tmp_path / "cache",
        min_strokes_for_kinematic_claim=1,
    )
    assert not changed["resumed_from_cache"]
    assert changed["kinematic_mastery_status"] == "UNTRUSTED_TIMELAPSE"
    assert changed["algorithmic_estimates"]["mean_speed_px_s"] is None
    assert invert_all_segments_motion(vp, d01_result=d01, cache_dir=tmp_path / "cache")["resumed_from_cache"]


def test_strided_video_preserves_first_motion_and_native_storyboard_range(tmp_path):
    import pytest
    from src.distillation.deep_cognitive_distiller import build_global_storyboard_grid, plan_dynamic_visual_shards

    video = _make_multi_stroke_kinematics_video(tmp_path / "stride.avi")
    scan = parse_video_full_sequential(video, roi_xywh=[0, 0, 320, 240], frame_stride=4)
    assert scan["active_segments"][0]["start_frame"] == 8
    motion = invert_all_segments_motion(video, d01_result=scan)
    assert min(s["start_frame"] for s in motion["strokes_summary"]) == 5
    assert motion["timestamp_fallbacks"] == 0
    plan = plan_dynamic_visual_shards(d01_result=scan, d03_result={"nodes": []},
                                      visual_frame_budget=100, filmstrip_frames=8, events_per_shard=2)
    total = plan["total_video_frames"]
    assert total == scan["total_frames_metadata"] > scan["frames_decoded"]
    cap = cv2.VideoCapture(str(video))
    try:
        sheet = build_global_storyboard_grid(cap, fps=scan["fps"], total_frames=total,
                                              roi_xywh=scan["roi_xywh"], out_path=tmp_path / "full.jpg")
        assert sheet["frame_indices"][-1] == total - 1
    finally:
        cap.release()
    with pytest.raises(ValueError, match="ROI"):
        parse_video_full_sequential(video, roi_xywh=[-1, 0, 100, 80])


def test_short_dense_budget_counts_real_comparisons(tmp_path):
    video = _make_multi_stroke_kinematics_video(tmp_path / "budget.avi")
    scan = parse_video_full_sequential(video, frame_stride=4, roi_xywh=[0, 0, 320, 240], max_scan_frames=6)
    assert scan["scan_stop_reason"] == "FRAME_LIMIT"
    assert scan["scan_end_s"] == 1.2
    assert scan["native_frame_span"] == 25
    for seconds, steps in [(0., 0), (.049, 0), (.05, 1), (.15, 3)]:
        result = invert_all_segments_motion(video, d01_result=scan, max_dense_seconds=seconds)
        assert result["dense_transitions"] == steps < result["dense_transitions_available"]
        assert result["frames_processed"] == steps + int(steps > 0)


def test_nonuniform_speed_and_tangential_acceleration_do_not_cross_gaps():
    from src.distillation.deep_motion_inverter import DeepTrackedStroke, DeepTipSample
    from src.distillation.hierarchical_video_distiller import TrackedStroke, TipSample

    # x(t) = 10 t + 20 t², v(t) = 10 + 40 t, a(t) = 40, with t in seconds.
    points = [(t, 10 * t + 20 * t * t) for t in (0., .1, .4, .6)]
    stroke = DeepTrackedStroke("s", "seg", [
        DeepTipSample(i, 1000 * t, x, 0., 2., .6, 4, 0.) for i, (t, x) in enumerate(points)
    ])
    kin = stroke.kinematics()
    np.testing.assert_allclose(kin["speeds"], [14., 26.])
    np.testing.assert_allclose(kin["accelerations"], [40., 40.])
    other = TrackedStroke("other", "lineart", [TipSample(t * 1000, x, 0., 2., .6, 4) for t, x in points])
    np.testing.assert_allclose(other.instantaneous_speeds_and_curvatures()[0], kin["speeds"])
    stroke.samples[2].observation_kind = "occlusion_bridged_estimate"
    assert not stroke.kinematics()["speeds"]
    stroke.samples[2].observation_kind = "direct_observation"
    stroke.samples[2].t_ms = stroke.samples[1].t_ms
    assert not stroke.kinematics()["accelerations"]


def test_directed_angles_wrap_and_antipodal_samples_do_not_invent_a_direction():
    from src.distillation.motion_learning import direction_statistics_deg

    angles = direction_statistics_deg([359., 1.])
    assert angles["mean"] == angles["p50"] == 0.
    assert angles["iqr"] == 1.
    assert direction_statistics_deg([90., 270.])["p50"] is None
    assert direction_statistics_deg([])["n"] == 0
