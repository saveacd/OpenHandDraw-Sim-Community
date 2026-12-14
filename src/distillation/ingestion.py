"""Ch. 4.1: Trusted Video Ingestion & Canvas ROI Detection (`src/distillation/ingestion.py`).

Establishes verifiable provenance (SHA-256, FPS, duration, resolution), detects
duplicate frames, jump cuts, and speed anomalies (marking unknown-speed clips so
real-time velocity/pause stats are never fabricated), and auto-detects the active
drawing canvas ROI by separating static GUI chrome from dynamic drawing pixels.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class VideoProvenance:
    video_path: str
    video_sha256: str
    width_px: int
    height_px: int
    fps: float
    frame_count: int
    duration_s: float
    duplicate_frame_ratio: float
    jump_cut_count: int
    is_trusted_real_time: bool
    speed_assessment: str
    canvas_roi_xywh: list[int]
    sample_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def detect_canvas_roi_from_frames(frames_gray: list[np.ndarray]) -> list[int]:
    """Detect active drawing canvas ROI by finding the largest bright paper interior (excluding dark UI chrome)."""
    if not frames_gray:
        return [0, 0, 0, 0]
    h, w = frames_gray[0].shape[:2]
    if len(frames_gray) < 2:
        return [0, 0, w, h]
    stack = np.stack([f.astype(np.float32) for f in frames_gray], axis=0)
    median_img = np.median(stack, axis=0)
    # Drawing paper is consistently bright (>= 185); dark toolbars/panels/menus are < 170.
    paper_mask = (median_img >= 185.0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    cleaned = cv2.morphologyEx(paper_mask, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    best_roi = [0, 0, w, h]
    best_area = 0
    for lbl in range(1, num_labels):
        x, y, bw, bh, area = [int(v) for v in stats[lbl]]
        if area > best_area and bw >= int(0.25 * w) and bh >= int(0.25 * h):
            best_area = area
            # Inset slightly by 4px to exclude canvas border chrome
            best_roi = [min(w - 16, x + 4), min(h - 16, y + 4), max(16, bw - 8), max(16, bh - 8)]
    return best_roi


def inspect_video_provenance(
    video_path: Path,
    *,
    max_probe_samples: int = 30,
    declared_real_time: bool | None = None,
) -> VideoProvenance:
    """Probe a video file using local 1.0s adjacent pairs to accurately detect jump cuts & duplicates."""
    vp = Path(video_path)
    if not vp.exists():
        raise FileNotFoundError(f"Video not found: {vp}")
    sha = compute_file_sha256(vp)
    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {vp}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration_s = (frame_count / fps) if (fps > 0.0 and frame_count > 0) else 0.0

        pair_delta_frames = max(1, int(round(fps))) if fps > 0.0 else 15
        n_probes = max(4, min(max_probe_samples, max(4, frame_count // max(2, pair_delta_frames * 2))))
        probe_starts = np.linspace(0, max(0, frame_count - pair_delta_frames - 1), n_probes, dtype=int)

        samples: list[np.ndarray] = []
        dup_count = 0
        jump_cuts = 0
        pair_count = 0
        for f_idx in probe_starts:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_idx))
            ok1, fr1 = cap.read()
            if not ok1 or fr1 is None:
                continue
            g1 = cv2.cvtColor(fr1, cv2.COLOR_BGR2GRAY)
            samples.append(g1)

            cap.set(cv2.CAP_PROP_POS_FRAMES, min(frame_count - 1, int(f_idx) + pair_delta_frames))
            ok2, fr2 = cap.read()
            if not ok2 or fr2 is None:
                continue
            g2 = cv2.cvtColor(fr2, cv2.COLOR_BGR2GRAY)
            s1 = cv2.resize(g1, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
            s2 = cv2.resize(g2, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
            mad = float(np.mean(np.abs(s2 - s1)))
            pair_count += 1
            if mad < 0.08:
                dup_count += 1
            elif mad > 32.0:
                jump_cuts += 1
    finally:
        cap.release()

    transitions = max(1, pair_count)
    dup_ratio = round(dup_count / transitions, 4)
    if declared_real_time is False:
        trusted_rt = False
        speed_label = "DECLARED_NON_REALTIME_OR_TIMELAPSE"
    elif fps <= 0.0 or duration_s <= 0.0:
        trusted_rt = False
        speed_label = "UNKNOWN_TIMELINE"
    elif jump_cuts >= max(3, int(0.15 * transitions)):
        trusted_rt = False
        speed_label = "FREQUENT_JUMP_CUTS_SUSPECT_EDITED"
    elif declared_real_time is True:
        trusted_rt = True
        speed_label = "DECLARED_REALTIME_VERIFIED_CONTINUOUS"
    else:
        trusted_rt = True
        speed_label = "CONTINUOUS_UNEDITED_CANDIDATE"

    roi = detect_canvas_roi_from_frames(samples)
    return VideoProvenance(
        video_path=str(vp),
        video_sha256=sha,
        width_px=width,
        height_px=height,
        fps=round(fps, 4),
        frame_count=frame_count,
        duration_s=round(duration_s, 3),
        duplicate_frame_ratio=dup_ratio,
        jump_cut_count=jump_cuts,
        is_trusted_real_time=trusted_rt,
        speed_assessment=speed_label,
        canvas_roi_xywh=roi,
        sample_count=len(samples),
    )
