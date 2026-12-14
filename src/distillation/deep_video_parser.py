"""D01: Full-Video Sequential Frame-Level Parser (`src/distillation/deep_video_parser.py`).

Implements V3.1 Deep Distillation Task D01:
- Parses 100% of frames sequentially without the lightweight 720-frame or 120s caps.
- Uses sequential streaming decode (`cap.read()`), chunked computation, and persistent
  disk caching so interrupted runs resume cleanly without random H.264 seeking.
- Preserves true timestamps (`pts_ms`, `t_s`), exact `frame_idx`, canvas affine transform
  (`warp_matrix_2x3`, `translation_px`, `rotation_deg`, `scale_factor`), and `source_sha256`.
- Distinguishes `NORMAL_SPEED`, `TIMELAPSE_OR_FAST_FORWARD`, `SCENE_CUT_OR_EDIT`,
  viewport motion (`PAN_CANVAS`, `ZOOM_CANVAS`, `ROTATE_CANVAS`), and `LAYER_TOGGLE`.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.distillation.canvas_registration import CanvasStabilizer
from src.distillation.deep_cache import analysis_key, publish_checkpoint, read_checkpoint
from src.distillation.ingestion import inspect_video_provenance
from src.distillation.stroke_inverse import invert_porter_duff_delta

D01_PARSER_VERSION = "v3.1-d01-full-sequential-parser-scan-extent"


@dataclass
class FrameEventRecord:
    frame_idx: int
    pts_ms: float
    t_s: float
    event_class: str  # STATIC_IDLE | ACTIVE_DRAWING | ERASE_OR_CORRECTION | PAN_CANVAS | ZOOM_CANVAS | ROTATE_CANVAS | LAYER_TOGGLE | SCENE_CUT_OR_EDIT | REGISTRATION_FAILED
    added_px: int
    erased_px: int
    translation_px: float
    rotation_deg: float
    scale_factor: float
    warp_matrix_2x3: list[list[float]]
    mean_luma_diff: float


@dataclass
class DeepActiveSegment:
    segment_id: str
    start_frame: int
    end_frame: int
    start_s: float
    end_s: float
    total_added_px: int
    total_erased_px: int
    active_frame_count: int
    speed_regime: str  # NORMAL_SPEED | TIMELAPSE_OR_FAST_FORWARD | UNKNOWN
    median_added_px_per_s: float = 0.0

    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)


@dataclass
class DeepTransitionEvent:
    event_id: str
    kind: str  # correction | layer_toggle | scene_cut | viewport_shift
    frame_before: int
    frame_after: int
    t_before_s: float
    t_after_s: float
    added_px: int
    erased_px: int
    mean_luma_diff: float


def _crop_and_scale(frame: np.ndarray, roi_xywh: list[int], max_width: int = 720) -> tuple[np.ndarray, float]:
    rx, ry, rw, rh = roi_xywh
    crop = frame[ry : ry + rh, rx : rx + rw]
    if crop.size == 0:
        crop = frame
    scale = 1.0
    if crop.shape[1] > max_width:
        scale = float(max_width) / float(crop.shape[1])
        crop = cv2.resize(
            crop,
            (max_width, max(64, int(round(crop.shape[0] * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    return crop, scale


def _border_mean_diff(gray_a: np.ndarray, gray_b: np.ndarray, margin_frac: float = 0.08) -> float:
    h, w = gray_a.shape[:2]
    mh = max(4, int(round(h * margin_frac)))
    mw = max(4, int(round(w * margin_frac)))
    diff = np.abs(gray_a.astype(np.float32) - gray_b.astype(np.float32))
    top = diff[:mh, :].mean()
    bot = diff[-mh:, :].mean()
    left = diff[:, :mw].mean()
    right = diff[:, -mw:].mean()
    return float(max(top, bot, left, right))


def _is_spatially_disjoint_jump(prev_gray: np.ndarray, crop_gray: np.ndarray, thresh: float = 14.0) -> bool:
    """Detect simultaneous multi-region canvas-wide changes indicative of a layer toggle."""
    h, w = prev_gray.shape[:2]
    combined = np.abs(crop_gray.astype(np.float32) - prev_gray.astype(np.float32)) >= thresh
    if int(combined.sum()) == 0:
        return False
    ys, xs = np.where(combined)
    span_x = float(xs.max() - xs.min()) / max(1.0, float(w))
    span_y = float(ys.max() - ys.min()) / max(1.0, float(h))
    # A single pen stroke in 1 frame cannot span > 55% width AND > 55% height simultaneously
    return span_x >= 0.55 and span_y >= 0.55


def _classify_speed_regime(
    *,
    is_trusted_real_time: bool,
    provenance_speed_type: str,
    active_added_rates: list[float],
    large_single_frame_jumps: int,
    total_active_frames: int,
) -> str:
    if not is_trusted_real_time or provenance_speed_type in ("SPEEDPAINT_OR_TIMELAPSE", "TIMELAPSE"):
        return "TIMELAPSE_OR_FAST_FORWARD"
    if total_active_frames >= 10:
        jump_ratio = large_single_frame_jumps / max(1, total_active_frames)
        med_rate = float(np.median(active_added_rates)) if active_added_rates else 0.0
        # Real-time drawing adds ink gradually per 33ms frame; timelapse jumps huge ink every frame
        if jump_ratio >= 0.35 or med_rate >= 35000.0:
            return "TIMELAPSE_OR_FAST_FORWARD"
    return "NORMAL_SPEED"


def parse_video_full_sequential(
    video_path: str | Path,
    *,
    cache_dir: str | Path | None = None,
    roi_xywh: list[int] | None = None,
    frame_stride: int = 1,
    chunk_frames: int = 1800,
    analysis_max_width: int = 720,
    static_max_diff_thresh: float = 3.0,
    border_motion_thresh: float = 2.5,
    layer_toggle_area_frac: float = 0.06,
    scene_cut_mean_diff_thresh: float = 28.0,
    min_active_px: int = 10,
    min_erase_px: int = 24,
    max_scan_frames: int | None = None,
    max_duration_s: float | None = None,
    resume_from_cache: bool = True,
) -> dict[str, Any]:
    """D01 Full-video sequential parser with chunked persistent cache and zero random seeking.

    In deep mode (`max_scan_frames=None, max_duration_s=None`), parses 100% of frames from
    frame 0 to EOF sequentially.
    """
    vp = Path(video_path)
    if not vp.exists():
        raise FileNotFoundError(f"Video not found: {vp}")

    prov = inspect_video_provenance(vp)
    source_sha256 = prov.video_sha256
    fps = float(prov.fps) if prov.fps > 0 else 30.0
    total_frames = int(prov.frame_count)
    duration_s = float(prov.duration_s)
    eff_roi = list(roi_xywh) if roi_xywh is not None else list(prov.canvas_roi_xywh)
    x, y, width, height = eff_roi
    if (x < 0 or y < 0 or width <= 0 or height <= 0
            or x + width > prov.width_px or y + height > prov.height_px):
        raise ValueError("Canvas ROI must be a nonempty rectangle inside the video frame")
    stride = max(1, int(frame_stride))
    chunk_sz = max(30, int(chunk_frames))

    key = analysis_key(
        parser=D01_PARSER_VERSION, source=source_sha256, roi=eff_roi, fps=fps,
        speed=prov.speed_assessment, trusted=prov.is_trusted_real_time, stride=stride,
        chunk=chunk_sz, width=analysis_max_width, static=static_max_diff_thresh,
        motion=border_motion_thresh, toggle=layer_toggle_area_frac, cut=scene_cut_mean_diff_thresh,
        active=min_active_px, erase=min_erase_px, frames=max_scan_frames, duration=max_duration_s,
    )
    # Persistent chunked cache directory keyed by source SHA-256 and parser params
    cache_root: Path | None = None
    chunks_dir: Path | None = None
    manifest_path: Path | None = None
    if cache_dir is not None:
        cache_root = Path(cache_dir) / f"d01_{source_sha256[:12]}_{key[:24]}"
        chunks_dir = cache_root / "chunks"
        chunks_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = cache_root / "d01_manifest.json"

    # Check if full completed manifest already exists
    completed_chunks: dict[int, dict[str, Any]] = {}
    start_frame_idx = 0
    if resume_from_cache and manifest_path is not None and chunks_dir is not None:
        cached = read_checkpoint(manifest_path, key)
        if cached is not None:
            return {**cached, "video_path": str(vp), "cache_root": str(cache_root), "resumed_from_cache": True}
        # Never combine a suffix beyond an interrupted or corrupt chunk.
        while True:
            index = len(completed_chunks)
            chunk = read_checkpoint(chunks_dir / f"chunk_{index:05d}.json", key)
            if not chunk or chunk.get("chunk_idx") != index or chunk.get("start_frame") != start_frame_idx:
                break
            completed_chunks[index] = chunk
            start_frame_idx = chunk["end_frame"] + 1

    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {vp}")

    stab = CanvasStabilizer(max_features=400, use_ecc_refine=False)
    identity_warp = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]

    resume_chunk_idx = len(completed_chunks)
    prev_bgr: np.ndarray | None = None
    prev_gray: np.ndarray | None = None
    prev_small: np.ndarray | None = None
    prev_frame_idx: int = -1
    prev_t_s: float = 0.0

    # Chunk lengths round up to the stride, and the final chunk may be shorter.
    if resume_chunk_idx:
        previous = completed_chunks[resume_chunk_idx - 1]
        prev_frame_idx = previous["last_sample_frame"]
        prev_t_s = previous["last_sample_time_s"]
        try:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, prev_frame_idx):
                raise RuntimeError("Cannot seek to checkpoint frame")
            ok_p, f_p = cap.read()
            if not ok_p or f_p is None:
                raise RuntimeError("Cannot decode checkpoint frame")
            prev_bgr, _ = _crop_and_scale(f_p, eff_roi, max_width=analysis_max_width)
            prev_gray = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)
            prev_small = cv2.resize(prev_gray, (160, 90), interpolation=cv2.INTER_AREA)
            for _ in range(prev_frame_idx + 1, start_frame_idx):
                if not cap.grab():
                    raise RuntimeError("Cannot restore checkpoint stride")
        except Exception:
            cap.release()
            raise

    cur_frame_idx = start_frame_idx
    frames_decoded = sum(int(completed_chunks[i]["frames_decoded"]) for i in range(resume_chunk_idx))
    frames_analyzed = sum(int(completed_chunks[i]["frames_analyzed"]) for i in range(resume_chunk_idx))
    chunks_reused = resume_chunk_idx
    chunks_computed = 0

    cur_chunk_idx = resume_chunk_idx
    chunk_events: list[dict[str, Any]] = []
    chunk_transitions: list[dict[str, Any]] = []
    chunk_event_counts: dict[str, int] = {}
    chunk_added_rates: list[float] = []
    chunk_large_jumps = 0
    chunk_active_frames = 0
    chunk_decoded = 0
    chunk_analyzed = 0

    def _flush_chunk(c_idx: int, c_start: int, c_end: int) -> dict[str, Any]:
        nonlocal chunks_computed
        cd = {
            "chunk_idx": c_idx,
            "analysis_key": key,
            "last_sample_frame": prev_frame_idx,
            "last_sample_time_s": prev_t_s,
            "source_sha256": source_sha256,
            "start_frame": c_start,
            "end_frame": c_end,
            "frames_decoded": chunk_decoded,
            "frames_analyzed": chunk_analyzed,
            "event_counts": dict(chunk_event_counts),
            "active_frame_count": chunk_active_frames,
            "large_single_frame_jumps": chunk_large_jumps,
            "median_added_px_per_s": round(float(np.median(chunk_added_rates)), 2) if chunk_added_rates else 0.0,
            "events": list(chunk_events),
            "transitions": list(chunk_transitions),
            "completed": True,
        }
        completed_chunks[c_idx] = cd
        chunks_computed += 1
        if chunks_dir is not None:
            publish_checkpoint(chunks_dir / f"chunk_{c_idx:05d}.json", cd)
        return cd

    scan_stop_reason = "END_OF_STREAM"
    chunk_start_frame = start_frame_idx
    try:
        while True:
            if max_scan_frames is not None and frames_analyzed >= max_scan_frames:
                scan_stop_reason = "FRAME_LIMIT"
                break
            t_s = cur_frame_idx / fps
            if max_duration_s is not None and t_s > max_duration_s:
                scan_stop_reason = "DURATION_LIMIT"
                break

            ok, frame = cap.read()
            if not ok or frame is None:
                if total_frames > cur_frame_idx:
                    scan_stop_reason = "EARLY_END_OR_METADATA_MISMATCH"
                break
            chunk_decoded += 1
            frames_decoded += 1

            pts_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            if pts_ms <= 0.0 and cur_frame_idx > 0:
                pts_ms = (cur_frame_idx / fps) * 1000.0
            t_s = pts_ms / 1000.0 if pts_ms > 0.0 else (cur_frame_idx / fps)

            crop_bgr, _ = _crop_and_scale(frame, eff_roi, max_width=analysis_max_width)
            crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
            crop_small = cv2.resize(crop_gray, (160, 90), interpolation=cv2.INTER_AREA)
            roi_area = max(1, crop_gray.shape[0] * crop_gray.shape[1])

            if prev_bgr is not None and prev_gray is not None and prev_small is not None:
                dt_s = max(1e-3, t_s - prev_t_s)
                small_diff = np.abs(crop_small.astype(np.float32) - prev_small.astype(np.float32))
                max_diff = float(small_diff.max())
                mean_diff = float(small_diff.mean())

                ev_class = "STATIC_IDLE"
                added_px = 0
                erased_px = 0
                trans_px = 0.0
                rot_deg = 0.0
                scale_f = 1.0
                warp_m = identity_warp

                if max_diff < static_max_diff_thresh:
                    ev_class = "STATIC_IDLE"
                elif mean_diff >= scene_cut_mean_diff_thresh:
                    ev_class = "SCENE_CUT_OR_EDIT"
                    chunk_transitions.append(
                        asdict(
                            DeepTransitionEvent(
                                event_id=f"tr_cut_{cur_frame_idx:07d}",
                                kind="scene_cut",
                                frame_before=prev_frame_idx,
                                frame_after=cur_frame_idx,
                                t_before_s=round(prev_t_s, 4),
                                t_after_s=round(t_s, 4),
                                added_px=0,
                                erased_px=0,
                                mean_luma_diff=round(mean_diff, 3),
                            )
                        )
                    )
                else:
                    border_d = _border_mean_diff(prev_gray, crop_gray)
                    changed_frac = float((small_diff >= 6.0).mean())
                    if border_d < border_motion_thresh and changed_frac < 0.15:
                        # Stationary canvas fast-path (no viewport transform)
                        inv = invert_porter_duff_delta(prev_bgr, crop_bgr)
                        darken_px = int(((prev_gray.astype(np.float32) - crop_gray.astype(np.float32)) >= 14.0).sum())
                        added_px = max(int(inv["added_px"]), darken_px)
                        erased_px = int(inv["erased_px"])
                        total_delta_frac = float(added_px + erased_px) / float(roi_area)
                        if total_delta_frac >= layer_toggle_area_frac and _is_spatially_disjoint_jump(prev_gray, crop_gray):
                            ev_class = "LAYER_TOGGLE"
                            chunk_transitions.append(
                                asdict(
                                    DeepTransitionEvent(
                                        event_id=f"tr_layer_{cur_frame_idx:07d}",
                                        kind="layer_toggle",
                                        frame_before=prev_frame_idx,
                                        frame_after=cur_frame_idx,
                                        t_before_s=round(prev_t_s, 4),
                                        t_after_s=round(t_s, 4),
                                        added_px=added_px,
                                        erased_px=erased_px,
                                        mean_luma_diff=round(mean_diff, 3),
                                    )
                                )
                            )
                        elif erased_px >= min_erase_px and erased_px >= 1.2 * max(1, added_px):
                            ev_class = "ERASE_OR_CORRECTION"
                            chunk_transitions.append(
                                asdict(
                                    DeepTransitionEvent(
                                        event_id=f"tr_corr_{cur_frame_idx:07d}",
                                        kind="correction",
                                        frame_before=prev_frame_idx,
                                        frame_after=cur_frame_idx,
                                        t_before_s=round(prev_t_s, 4),
                                        t_after_s=round(t_s, 4),
                                        added_px=added_px,
                                        erased_px=erased_px,
                                        mean_luma_diff=round(mean_diff, 3),
                                    )
                                )
                            )
                        elif added_px >= min_active_px:
                            ev_class = "ACTIVE_DRAWING"
                            chunk_active_frames += 1
                            rate = float(added_px) / dt_s
                            chunk_added_rates.append(rate)
                            if added_px >= max(1200, int(0.015 * roi_area)):
                                chunk_large_jumps += 1
                            if erased_px >= max(min_erase_px, 80):
                                chunk_transitions.append(
                                    asdict(
                                        DeepTransitionEvent(
                                            event_id=f"tr_corr_{cur_frame_idx:07d}",
                                            kind="correction",
                                            frame_before=prev_frame_idx,
                                            frame_after=cur_frame_idx,
                                            t_before_s=round(prev_t_s, 4),
                                            t_after_s=round(t_s, 4),
                                            added_px=added_px,
                                            erased_px=erased_px,
                                            mean_luma_diff=round(mean_diff, 3),
                                        )
                                    )
                                )
                        else:
                            ev_class = "STATIC_IDLE"
                    else:
                        # Global motion or large change -> run full CanvasStabilizer
                        reg = stab.register_pair(prev_gray, crop_gray)
                        trans_px = float(reg.translation_px)
                        rot_deg = float(reg.rotation_deg)
                        scale_f = float(reg.scale_factor)
                        warp_m = [[round(float(v), 5) for v in row] for row in reg.warp_matrix_2x3]
                        if reg.event_class in ("PAN_CANVAS", "ZOOM_CANVAS", "ROTATE_CANVAS"):
                            ev_class = reg.event_class
                            chunk_transitions.append(
                                asdict(
                                    DeepTransitionEvent(
                                        event_id=f"tr_vp_{cur_frame_idx:07d}",
                                        kind="viewport_shift",
                                        frame_before=prev_frame_idx,
                                        frame_after=cur_frame_idx,
                                        t_before_s=round(prev_t_s, 4),
                                        t_after_s=round(t_s, 4),
                                        added_px=0,
                                        erased_px=0,
                                        mean_luma_diff=round(mean_diff, 3),
                                    )
                                )
                            )
                        elif reg.event_class == "LAYER_TOGGLE_OR_SCENE_CUT":
                            ev_class = "LAYER_TOGGLE"
                            chunk_transitions.append(
                                asdict(
                                    DeepTransitionEvent(
                                        event_id=f"tr_layer_{cur_frame_idx:07d}",
                                        kind="layer_toggle",
                                        frame_before=prev_frame_idx,
                                        frame_after=cur_frame_idx,
                                        t_before_s=round(prev_t_s, 4),
                                        t_after_s=round(t_s, 4),
                                        added_px=0,
                                        erased_px=0,
                                        mean_luma_diff=round(mean_diff, 3),
                                    )
                                )
                            )
                        elif reg.ok and reg.event_class == "STABLE_DRAWING":
                            wm = np.asarray(reg.warp_matrix_2x3, dtype=np.float32)
                            aligned_bgr = cv2.warpAffine(
                                crop_bgr, wm, (prev_bgr.shape[1], prev_bgr.shape[0]),
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
                            )
                            inv = invert_porter_duff_delta(prev_bgr, aligned_bgr)
                            added_px = int(inv["added_px"])
                            erased_px = int(inv["erased_px"])
                            total_delta_frac = float(added_px + erased_px) / float(roi_area)
                            aligned_gray = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY)
                            if total_delta_frac >= layer_toggle_area_frac and _is_spatially_disjoint_jump(
                                prev_gray, aligned_gray
                            ):
                                ev_class = "LAYER_TOGGLE"
                                chunk_transitions.append(
                                    asdict(
                                        DeepTransitionEvent(
                                            event_id=f"tr_layer_{cur_frame_idx:07d}",
                                            kind="layer_toggle",
                                            frame_before=prev_frame_idx,
                                            frame_after=cur_frame_idx,
                                            t_before_s=round(prev_t_s, 4),
                                            t_after_s=round(t_s, 4),
                                            added_px=added_px,
                                            erased_px=erased_px,
                                            mean_luma_diff=round(mean_diff, 3),
                                        )
                                    )
                                )
                            elif erased_px >= min_erase_px and erased_px >= 1.2 * max(1, added_px):
                                ev_class = "ERASE_OR_CORRECTION"
                            elif added_px >= min_active_px:
                                ev_class = "ACTIVE_DRAWING"
                                chunk_active_frames += 1
                                chunk_added_rates.append(float(added_px) / dt_s)
                                if added_px >= max(1200, int(0.015 * roi_area)):
                                    chunk_large_jumps += 1
                            else:
                                ev_class = "STATIC_IDLE"
                        else:
                            ev_class = "REGISTRATION_FAILED"

                chunk_event_counts[ev_class] = chunk_event_counts.get(ev_class, 0) + 1
                # Store compact per-frame record for all non-static events (and every 30th static frame)
                if ev_class != "STATIC_IDLE" or (cur_frame_idx % 30 == 0):
                    chunk_events.append(
                        asdict(
                            FrameEventRecord(
                                frame_idx=cur_frame_idx,
                                pts_ms=round(pts_ms, 2),
                                t_s=round(t_s, 4),
                                event_class=ev_class,
                                added_px=added_px,
                                erased_px=erased_px,
                                translation_px=round(trans_px, 3),
                                rotation_deg=round(rot_deg, 3),
                                scale_factor=round(scale_f, 5),
                                warp_matrix_2x3=warp_m,
                                mean_luma_diff=round(mean_diff, 3),
                            )
                        )
                    )
                chunk_analyzed += 1
                frames_analyzed += 1

            prev_bgr = crop_bgr
            prev_gray = crop_gray
            prev_small = crop_small
            prev_frame_idx = cur_frame_idx
            prev_t_s = t_s

            # Advance sequentially via grab() when stride > 1
            cur_frame_idx += 1
            for _ in range(stride - 1):
                if not cap.grab():
                    break
                cur_frame_idx += 1

            # Flush chunk at boundary
            if (cur_frame_idx - chunk_start_frame) >= chunk_sz:
                _flush_chunk(cur_chunk_idx, chunk_start_frame, cur_frame_idx - 1)
                cur_chunk_idx += 1
                chunk_start_frame = cur_frame_idx
                chunk_events = []
                chunk_transitions = []
                chunk_event_counts = {}
                chunk_added_rates = []
                chunk_large_jumps = 0
                chunk_active_frames = 0
                chunk_decoded = 0
                chunk_analyzed = 0

        # Flush trailing partial chunk
        if chunk_decoded > 0:
            _flush_chunk(cur_chunk_idx, chunk_start_frame, cur_frame_idx - 1)
    finally:
        cap.release()

    # Aggregate across all ordered chunks
    ordered_chunks = [completed_chunks[k] for k in sorted(completed_chunks.keys())]
    total_event_counts: dict[str, int] = {}
    all_transitions: list[dict[str, Any]] = []
    all_added_rates: list[float] = []
    total_large_jumps = 0
    total_active_frames = 0

    # Rebuild contiguous DeepActiveSegment spans across chunks
    segments: list[DeepActiveSegment] = []
    cur_seg: DeepActiveSegment | None = None
    seg_seq = 0
    max_gap_s = max(1.5, 3.0 * (stride / fps))

    for cd in ordered_chunks:
        for k, v in (cd.get("event_counts") or {}).items():
            total_event_counts[k] = total_event_counts.get(k, 0) + int(v)
        all_transitions.extend(cd.get("transitions") or [])
        if cd.get("median_added_px_per_s", 0.0) > 0:
            all_added_rates.append(float(cd["median_added_px_per_s"]))
        total_large_jumps += int(cd.get("large_single_frame_jumps", 0))
        total_active_frames += int(cd.get("active_frame_count", 0))

        for ev in cd.get("events") or []:
            ec = ev["event_class"]
            if ec == "ACTIVE_DRAWING":
                if cur_seg is not None and (ev["t_s"] - cur_seg.end_s) <= max_gap_s:
                    cur_seg.end_frame = int(ev["frame_idx"])
                    cur_seg.end_s = float(ev["t_s"])
                    cur_seg.total_added_px += int(ev["added_px"])
                    cur_seg.total_erased_px += int(ev["erased_px"])
                    cur_seg.active_frame_count += 1
                else:
                    if cur_seg is not None:
                        segments.append(cur_seg)
                    seg_seq += 1
                    cur_seg = DeepActiveSegment(
                        segment_id=f"seg_{seg_seq:05d}",
                        start_frame=int(ev["frame_idx"]),
                        end_frame=int(ev["frame_idx"]),
                        start_s=float(ev["t_s"]),
                        end_s=float(ev["t_s"]),
                        total_added_px=int(ev["added_px"]),
                        total_erased_px=int(ev["erased_px"]),
                        active_frame_count=1,
                        speed_regime="UNKNOWN",
                    )
            elif ec in ("PAN_CANVAS", "ZOOM_CANVAS", "ROTATE_CANVAS", "LAYER_TOGGLE", "SCENE_CUT_OR_EDIT"):
                if cur_seg is not None:
                    segments.append(cur_seg)
                    cur_seg = None

    if cur_seg is not None:
        segments.append(cur_seg)

    global_speed_regime = _classify_speed_regime(
        is_trusted_real_time=bool(prov.is_trusted_real_time),
        provenance_speed_type=str(prov.speed_assessment),
        active_added_rates=all_added_rates,
        large_single_frame_jumps=total_large_jumps,
        total_active_frames=total_active_frames,
    )
    for seg in segments:
        seg.speed_regime = global_speed_regime
        dur = max(1.0 / fps, seg.duration_s())
        seg.median_added_px_per_s = round(seg.total_added_px / dur, 2)

    result = {
        "parser_version": D01_PARSER_VERSION,
        "analysis_key": key,
        "video_path": str(vp),
        "source_sha256": source_sha256,
        "fps": round(fps, 4),
        "total_frames_metadata": total_frames,
        "native_frame_span": (prev_frame_idx + 1 if scan_stop_reason in ("FRAME_LIMIT", "DURATION_LIMIT")
                              else cur_frame_idx),
        "scan_stop_reason": scan_stop_reason,
        "scan_end_s": round(prev_t_s, 6) if frames_decoded else None,
        "duration_s": round(duration_s, 3),
        "roi_xywh": eff_roi,
        "frame_stride": stride,
        "chunk_frames": chunk_sz,
        "max_scan_frames": max_scan_frames,
        "max_duration_s": max_duration_s,
        "frames_decoded": frames_decoded,
        "frames_analyzed": frames_analyzed,
        "chunks_total": len(ordered_chunks),
        "chunks_reused": chunks_reused,
        "chunks_computed": chunks_computed,
        "resumed_from_cache": False,
        "speed_regime": global_speed_regime,
        "is_trusted_real_time": bool(prov.is_trusted_real_time) and global_speed_regime == "NORMAL_SPEED",
        "event_counts": total_event_counts,
        "active_segments_count": len(segments),
        "active_segments": [asdict(s) for s in segments],
        "transitions_count": len(all_transitions),
        "transitions": all_transitions,
        "cache_root": str(cache_root) if cache_root is not None else None,
        "completed": True,
    }
    if manifest_path is not None:
        publish_checkpoint(manifest_path, result)
    return result
