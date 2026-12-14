"""Tests for V3.1 Deep Distillation D01: Full-Video Sequential Parser."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from src.distillation.deep_video_parser import parse_video_full_sequential


def _make_synthetic_drawing_video(
    out_path: Path,
    *,
    num_frames: int = 850,
    fps: float = 20.0,
    w: int = 320,
    h: int = 240,
    inject_events: bool = True,
) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    vw = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    assert vw.isOpened()

    # Create a textured paper background so ORB registration can track pan/zoom
    rng = np.random.default_rng(42)
    base = np.full((h, w, 3), 245, dtype=np.uint8)
    for _ in range(120):
        cx = int(rng.integers(10, w - 10))
        cy = int(rng.integers(10, h - 10))
        cv2.circle(base, (cx, cy), 2, (215, 215, 215), -1)

    canvas = base.copy()
    for i in range(num_frames):
        frame = canvas.copy()
        if inject_events:
            # Frames 20..80: smooth growing stroke (ACTIVE_DRAWING)
            if 20 <= i <= 80:
                x0 = 60 + (i - 20) * 3
                cv2.line(canvas, (x0, 120), (x0 + 3, 120), (30, 30, 30), 2)
                frame = canvas.copy()
            # Frame 100: erase part of stroke (ERASE_OR_CORRECTION)
            elif i == 100:
                cv2.rectangle(canvas, (120, 110), (220, 130), (245, 245, 245), -1)
                frame = canvas.copy()
            # Frame 140: viewport pan by 18px (PAN_CANVAS)
            elif i == 140:
                M = np.float32([[1, 0, 18], [0, 1, 0]])
                canvas = cv2.warpAffine(canvas, M, (w, h), borderValue=(245, 245, 245))
                frame = canvas.copy()
            # Frame 200: sudden full-canvas layer toggle (disjoint ink across whole canvas)
            elif i == 200:
                cv2.rectangle(canvas, (30, 30), (90, 90), (40, 40, 40), -1)
                cv2.rectangle(canvas, (220, 160), (290, 220), (40, 40, 40), -1)
                frame = canvas.copy()
            # Frame 260: hard scene cut (dark slide)
            elif i == 260:
                frame = np.full((h, w, 3), 30, dtype=np.uint8)
            # Frames 300..360: second smooth stroke
            elif 300 <= i <= 360:
                y0 = 50 + (i - 300) * 2
                cv2.line(canvas, (160, y0), (160, y0 + 2), (25, 25, 25), 2)
                frame = canvas.copy()
        vw.write(frame)
    vw.release()
    return out_path


def test_d01_full_sequential_exceeds_720_frames_and_discriminates_events(tmp_path: Path):
    vp = _make_synthetic_drawing_video(tmp_path / "full_850.avi", num_frames=850, fps=20.0)
    cache_dir = tmp_path / "cache"

    res = parse_video_full_sequential(
        vp,
        cache_dir=cache_dir,
        roi_xywh=[0, 0, 320, 240],
        frame_stride=1,
        chunk_frames=200,
        max_scan_frames=None,
        max_duration_s=None,
    )

    assert res["completed"] is True
    assert res["frames_decoded"] == 850
    assert res["frames_analyzed"] == 849
    assert res["max_scan_frames"] is None
    assert len(res["source_sha256"]) == 64
    assert res["speed_regime"] == "NORMAL_SPEED"
    assert res["active_segments_count"] >= 2

    ev = res["event_counts"]
    assert ev.get("ACTIVE_DRAWING", 0) >= 80
    assert ev.get("ERASE_OR_CORRECTION", 0) >= 1
    assert ev.get("SCENE_CUT_OR_EDIT", 0) >= 1
    assert ev.get("PAN_CANVAS", 0) >= 1 or ev.get("LAYER_TOGGLE", 0) >= 1


def test_d01_chunked_cache_resume_reuses_completed_chunks(tmp_path: Path):
    vp = _make_synthetic_drawing_video(tmp_path / "resume_450.avi", num_frames=450, fps=20.0)
    cache_dir = tmp_path / "cache"

    res1 = parse_video_full_sequential(
        vp,
        cache_dir=cache_dir,
        roi_xywh=[0, 0, 320, 240],
        frame_stride=1,
        chunk_frames=150,
    )
    assert res1["chunks_total"] == 3
    assert res1["chunks_reused"] == 0
    assert res1["chunks_computed"] == 3

    # Full manifest cache hit
    res2 = parse_video_full_sequential(
        vp,
        cache_dir=cache_dir,
        roi_xywh=[0, 0, 320, 240],
        frame_stride=1,
        chunk_frames=150,
    )
    assert res2["resumed_from_cache"] is True
    assert res2["frames_decoded"] == res1["frames_decoded"]

    # Simulate interruption after chunk 1: delete manifest and chunk 2
    croot = Path(res1["cache_root"])
    (croot / "d01_manifest.json").unlink()
    (croot / "chunks" / "chunk_00002.json").unlink()

    res3 = parse_video_full_sequential(
        vp,
        cache_dir=cache_dir,
        roi_xywh=[0, 0, 320, 240],
        frame_stride=1,
        chunk_frames=150,
    )
    assert res3["resumed_from_cache"] is False
    assert res3["chunks_reused"] == 2
    assert res3["chunks_computed"] == 1
    assert res3["frames_decoded"] == 450


def test_d01_detects_timelapse_speed_regime(tmp_path: Path):
    vp = tmp_path / "timelapse_8x_demo.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    vw = cv2.VideoWriter(str(vp), fourcc, 20.0, (320, 240))
    canvas = np.full((240, 320, 3), 245, dtype=np.uint8)
    for i in range(60):
        # Huge ink jump every single frame (simulating speedpaint)
        y = 10 + (i * 3) % 210
        cv2.rectangle(canvas, (20, y), (300, y + 6), (20, 20, 20), -1)
        vw.write(canvas)
    vw.release()

    res = parse_video_full_sequential(
        vp,
        cache_dir=tmp_path / "cache",
        roi_xywh=[0, 0, 320, 240],
        frame_stride=1,
        chunk_frames=60,
    )
    assert res["speed_regime"] == "TIMELAPSE_OR_FAST_FORWARD"
    assert res["is_trusted_real_time"] is False


def test_d01_stride_resume_preserves_events_and_isolates_configuration(tmp_path):
    vp = _make_synthetic_drawing_video(tmp_path / "stride.avi", num_frames=180, fps=20.)
    opts = dict(cache_dir=tmp_path / "c", roi_xywh=[0, 0, 320, 240], frame_stride=4, chunk_frames=31)
    cold = parse_video_full_sequential(vp, **opts)
    root = Path(cold["cache_root"])
    (root / "d01_manifest.json").unlink()
    chunks = sorted((root / "chunks").glob("chunk_*.json"))
    for path in chunks[2:]:
        path.unlink()
    resumed = parse_video_full_sequential(vp, **opts)
    assert resumed["chunks_reused"] == 2
    for key in ("frames_analyzed", "frames_decoded", "event_counts", "active_segments", "transitions"):
        assert resumed[key] == cold[key], key
    short = parse_video_full_sequential(vp, **opts, max_duration_s=.8)
    assert short["chunks_reused"] == 0 and short["frames_decoded"] < cold["frames_decoded"]
    cropped = parse_video_full_sequential(vp, **{**opts, "roi_xywh": [0, 0, 160, 120]}, max_duration_s=.8)
    assert cropped["roi_xywh"] == [0, 0, 160, 120]
    assert len({x["cache_root"] for x in (cold, short, cropped)}) == 3
    assert parse_video_full_sequential(vp, **opts)["resumed_from_cache"]
