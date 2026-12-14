"""D02: High-Precision Multi-Candidate Stroke Motion Inverter (`src/distillation/deep_motion_inverter.py`).

Implements V3.1 Deep Distillation Task D02:
- Tracks ALL valid active segments at native video FPS (no 120s cap in deep mode), preserving
  complete frame-indexed temporal trajectories with chunked/per-segment disk caching.
- Replaces single-largest-CC centroid tracking with multi-candidate connected-component
  association supporting:
    * multi-track simultaneous association (velocity-predicted cost matching)
    * stroke split & merge topology events
    * overdraw / retrace detection (new ink overlapping pre-existing ink)
    * brief occlusion bridging (1-3 frame dropout bridged along predicted velocity)
- Extracts velocity, acceleration, discrete curvature, direction, directional entry/exit taper,
  visible stroke width, visible ink darkness, inter-stroke pauses, and burst rhythm.
- Strictly separates `direct_observations` vs `algorithmic_estimates` and NEVER labels image
  darkness as real stylus pressure (`device_pressure_observed = None`, `device_tilt_observed = None`).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.distillation.deep_cache import analysis_key, publish_checkpoint, read_checkpoint
from src.distillation.ingestion import compute_file_sha256
from src.distillation.motion_learning import direction_statistics_deg, fit_curvature_velocity_power_law, sampled_path_kinematics

D02_INVERTER_VERSION = "v3.1.3-d02-validated-power-law"


@dataclass
class CandidateTip:
    cand_id: int
    x: float
    y: float
    area_px: int
    width_px: float
    ink_darkness_0_1: float  # Visible luminance darkness (NEVER device pressure!)
    overdraw_overlap_ratio: float


@dataclass
class DeepTipSample:
    frame_idx: int
    t_ms: float
    x: float
    y: float
    width_px: float
    ink_darkness_0_1: float
    added_px: int
    overdraw_overlap_ratio: float
    observation_kind: str = "direct_observation"  # direct_observation | occlusion_bridged_estimate


@dataclass
class DeepTrackedStroke:
    stroke_id: str
    segment_id: str
    samples: list[DeepTipSample] = field(default_factory=list)
    tip_tracked: bool = False
    parent_stroke_id: str | None = None
    merged_into_stroke_id: str | None = None
    topology_events: list[str] = field(default_factory=list)
    occlusion_bridges: int = 0
    is_overdraw_retrace: bool = False
    mean_overdraw_ratio: float = 0.0

    def duration_ms(self) -> float:
        if len(self.samples) < 2:
            return 0.0
        return max(0.0, self.samples[-1].t_ms - self.samples[0].t_ms)

    def arc_length_px(self) -> float:
        if len(self.samples) < 2:
            return 0.0
        return sum(
            math.hypot(self.samples[i].x - self.samples[i - 1].x, self.samples[i].y - self.samples[i - 1].y)
            for i in range(1, len(self.samples))
        )

    def direction_deg(self) -> float | None:
        if len(self.samples) < 2:
            return None
        dx = self.samples[-1].x - self.samples[0].x
        dy = self.samples[-1].y - self.samples[0].y
        if math.hypot(dx, dy) < 1.0:
            return None
        return round(math.degrees(math.atan2(dy, dx)) % 360.0, 2)

    def kinematics(self) -> dict[str, list[float]]:
        return sampled_path_kinematics(self.samples)

    def entry_exit_taper(self) -> tuple[float, float] | None:
        """Compute directional entry/exit taper from visible width & ink darkness (NOT pressure)."""
        if len(self.samples) < 4:
            return None
        n = len(self.samples)
        k = max(1, n // 4)
        w_all = [s.width_px * max(0.15, s.ink_darkness_0_1) for s in self.samples]
        w_mid = float(np.median(w_all[k : max(k + 1, n - k)]))
        if w_mid <= 1e-4:
            return None
        w_entry = float(np.mean(w_all[:k]))
        w_exit = float(np.mean(w_all[-k:]))
        e_taper = float(np.clip(1.0 - (w_entry / w_mid), 0.0, 0.45))
        x_taper = float(np.clip(1.0 - (w_exit / w_mid), 0.0, 0.45))
        return round(e_taper, 4), round(x_taper, 4)


def _crop_and_scale(frame: np.ndarray, roi_xywh: list[int], max_width: int = 960) -> tuple[np.ndarray, float]:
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


def _extract_candidate_tips(
    delta_ink: np.ndarray,
    prev_ink: np.ndarray,
    cur_ink: np.ndarray,
    *,
    ink_delta_thresh: float = 14.0,
    min_area_px: int = 3,
    max_candidates: int = 6,
    scale_r: float = 1.0,
) -> list[CandidateTip]:
    """Extract top-K connected-component candidate tips from frame-to-frame ink growth."""
    mask = (delta_ink >= ink_delta_thresh).astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return []

    raw: list[tuple[int, int]] = []
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area >= min_area_px:
            raw.append((area, lbl))
    raw.sort(key=lambda x: x[0], reverse=True)

    cands: list[CandidateTip] = []
    inv_s = 1.0 / max(1e-4, scale_r)
    for idx, (area, lbl) in enumerate(raw[:max_candidates]):
        comp_mask = labels == lbl
        bw = max(1, int(stats[lbl, cv2.CC_STAT_WIDTH]))
        bh = max(1, int(stats[lbl, cv2.CC_STAT_HEIGHT]))
        cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
        width_px = float(min(bw, bh)) * inv_s
        darkness = float(np.clip(float(cur_ink[comp_mask].mean()) / 255.0, 0.0, 1.0))
        # Overdraw/retrace ratio: fraction of newly darkened pixels where previous ink already existed
        overdraw_ratio = float((prev_ink[comp_mask] >= 22.0).mean())
        cands.append(
            CandidateTip(
                cand_id=idx,
                x=round(cx * inv_s, 2),
                y=round(cy * inv_s, 2),
                area_px=area,
                width_px=round(max(1.0, width_px), 3),
                ink_darkness_0_1=round(darkness, 4),
                overdraw_overlap_ratio=round(overdraw_ratio, 4),
            )
        )
    return cands


@dataclass
class _LiveTrack:
    stroke: DeepTrackedStroke
    missed_frames: int = 0

    def predict_pos(self, t_ms: float) -> tuple[float, float]:
        samples = self.stroke.samples
        if len(samples) < 2:
            return samples[-1].x, samples[-1].y
        p0, p1 = samples[-2], samples[-1]
        dt = max(1.0, p1.t_ms - p0.t_ms)
        vx = (p1.x - p0.x) / dt
        vy = (p1.y - p0.y) / dt
        dt_pred = min(150.0, max(0.0, t_ms - p1.t_ms))
        return p1.x + vx * dt_pred, p1.y + vy * dt_pred


def invert_segment_motion_native_fps(
    cap: cv2.VideoCapture,
    *,
    segment: dict[str, Any],
    fps: float,
    roi_xywh: list[int],
    max_width: int = 960,
    ink_delta_thresh: float = 14.0,
    max_candidates_per_frame: int = 6,
    max_tip_jump_px: float = 52.0,
    max_occlusion_frames: int = 3,
    lift_gap_ms: float = 200.0,
    min_tip_samples: int = 4,
    stroke_id_offset: int = 0,
) -> dict[str, Any]:
    """Invert all stroke trajectories within one active segment at native FPS."""
    seg_id = str(segment.get("segment_id", "seg_00001"))
    # D01 labels the frame after ink appeared. Decode the comparison frame
    # first, including all native frames skipped by a strided D01 scan.
    f_start = max(0, int(segment.get("baseline_frame", int(segment["start_frame"]) - 1)))
    f_end = int(segment["end_frame"])
    if f_end < f_start or not cap.set(cv2.CAP_PROP_POS_FRAMES, f_start):
        raise RuntimeError(f"Cannot seek to D02 segment {seg_id} at frame {f_start}")
    prev_ink: np.ndarray | None = None
    live_tracks: list[_LiveTrack] = []
    finished: list[DeepTrackedStroke] = []
    inter_stroke_pauses_ms: list[float] = []
    burst_sizes: list[int] = []
    last_stroke_end_ms: float | None = None
    cur_burst = 0
    stroke_seq = stroke_id_offset
    frames_processed = 0
    split_count = 0
    merge_count = 0
    occlusion_bridge_count = 0

    def _close_track(tr: _LiveTrack) -> None:
        nonlocal last_stroke_end_ms, cur_burst
        st = tr.stroke
        st.tip_tracked = len(st.samples) >= min_tip_samples
        if st.samples:
            ratios = [s.overdraw_overlap_ratio for s in st.samples]
            st.mean_overdraw_ratio = round(float(np.mean(ratios)), 4)
            st.is_overdraw_retrace = st.mean_overdraw_ratio >= 0.45
            end_ms = st.samples[-1].t_ms
            if last_stroke_end_ms is not None:
                gap = st.samples[0].t_ms - last_stroke_end_ms
                if gap > 0.0:
                    inter_stroke_pauses_ms.append(round(gap, 2))
                if gap >= 450.0 and cur_burst > 0:
                    burst_sizes.append(cur_burst)
                    cur_burst = 0
            last_stroke_end_ms = max(last_stroke_end_ms or 0.0, end_ms)
            cur_burst += 1
        finished.append(st)

    cur_f = f_start
    previous_ms = None
    timestamp_fallbacks = 0
    while cur_f <= f_end:
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Incomplete D02 segment {seg_id} at frame {cur_f}")
        frames_processed += 1
        pts_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
        if (not math.isfinite(pts_ms) or pts_ms < 0 or (pts_ms == 0 and cur_f > 0)
                or (previous_ms is not None and pts_ms <= previous_ms)):
            pts_ms = (cur_f * 1000. / fps if previous_ms is None else previous_ms + 1000. / fps)
            timestamp_fallbacks += 1
        previous_ms = pts_ms
        crop_bgr, scale_r = _crop_and_scale(frame, roi_xywh, max_width=max_width)
        crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        cur_ink = np.maximum(0.0, 255.0 - crop_gray.astype(np.float32))

        if prev_ink is not None:
            delta_ink = np.maximum(0.0, cur_ink - prev_ink)
            cands = _extract_candidate_tips(
                delta_ink,
                prev_ink,
                cur_ink,
                ink_delta_thresh=ink_delta_thresh,
                max_candidates=max_candidates_per_frame,
                scale_r=scale_r,
            )

            # Build pairwise distance matrix between live tracks (predicted pos) and candidates
            matched_tracks: set[int] = set()
            matched_cands: set[int] = set()
            pairs: list[tuple[float, int, int]] = []
            for ti, tr in enumerate(live_tracks):
                px, py = tr.predict_pos(pts_ms)
                dt_ms = pts_ms - tr.stroke.samples[-1].t_ms
                eff_jump = max_tip_jump_px * (1.0 + 0.35 * tr.missed_frames)
                if dt_ms > lift_gap_ms * (1.0 + 0.5 * tr.missed_frames):
                    continue
                for ci, c in enumerate(cands):
                    d = math.hypot(c.x - px, c.y - py)
                    if d <= eff_jump:
                        pairs.append((d, ti, ci))
            pairs.sort(key=lambda x: x[0])

            # Greedy minimum-cost primary association
            cand_to_track: dict[int, int] = {}
            for d, ti, ci in pairs:
                if ti in matched_tracks or ci in matched_cands:
                    continue
                matched_tracks.add(ti)
                matched_cands.add(ci)
                cand_to_track[ci] = ti
                tr = live_tracks[ti]
                c = cands[ci]
                obs_kind = "direct_observation"
                if tr.missed_frames > 0:
                    # Occlusion bridge: track survived 1..max_occlusion_frames dropout and reconnected
                    tr.stroke.occlusion_bridges += 1
                    tr.stroke.topology_events.append(f"occlusion_bridge@{cur_f}")
                    occlusion_bridge_count += 1
                    obs_kind = "occlusion_bridged_estimate"
                tr.missed_frames = 0
                tr.stroke.samples.append(
                    DeepTipSample(
                        frame_idx=cur_f,
                        t_ms=round(pts_ms, 2),
                        x=c.x,
                        y=c.y,
                        width_px=c.width_px,
                        ink_darkness_0_1=c.ink_darkness_0_1,
                        added_px=c.area_px,
                        overdraw_overlap_ratio=c.overdraw_overlap_ratio,
                        observation_kind=obs_kind,
                    )
                )

            # Merge detection: an unmatched live track whose predicted tip falls inside an already-matched candidate
            merged_track_indices: set[int] = set()
            for ti, tr in enumerate(live_tracks):
                if ti in matched_tracks:
                    continue
                px, py = tr.predict_pos(pts_ms)
                for ci, primary_ti in cand_to_track.items():
                    c = cands[ci]
                    if math.hypot(c.x - px, c.y - py) <= max_tip_jump_px * 0.85:
                        tr.stroke.merged_into_stroke_id = live_tracks[primary_ti].stroke.stroke_id
                        tr.stroke.topology_events.append(f"merge_into:{live_tracks[primary_ti].stroke.stroke_id}@{cur_f}")
                        live_tracks[primary_ti].stroke.topology_events.append(
                            f"merge_from:{tr.stroke.stroke_id}@{cur_f}"
                        )
                        merged_track_indices.add(ti)
                        merge_count += 1
                        break

            # Handle remaining unmatched live tracks (occlusion hold or close)
            next_live: list[_LiveTrack] = []
            for ti, tr in enumerate(live_tracks):
                if ti in merged_track_indices:
                    _close_track(tr)
                elif ti in matched_tracks:
                    next_live.append(tr)
                else:
                    tr.missed_frames += 1
                    dt_ms = pts_ms - tr.stroke.samples[-1].t_ms
                    if tr.missed_frames <= max_occlusion_frames and dt_ms <= lift_gap_ms:
                        next_live.append(tr)
                    else:
                        _close_track(tr)

            # Spawn new tracks for unmatched candidates; detect split if near an active track
            for ci, c in enumerate(cands):
                if ci in matched_cands:
                    continue
                parent_id: str | None = None
                for tr in next_live:
                    if not tr.stroke.samples:
                        continue
                    last = tr.stroke.samples[-1]
                    if math.hypot(c.x - last.x, c.y - last.y) <= max_tip_jump_px * 1.15:
                        parent_id = tr.stroke.stroke_id
                        tr.stroke.topology_events.append(f"split_child@{cur_f}")
                        split_count += 1
                        break
                stroke_seq += 1
                new_st = DeepTrackedStroke(
                    stroke_id=f"d02_{stroke_seq:06d}",
                    segment_id=seg_id,
                    samples=[
                        DeepTipSample(
                            frame_idx=cur_f,
                            t_ms=round(pts_ms, 2),
                            x=c.x,
                            y=c.y,
                            width_px=c.width_px,
                            ink_darkness_0_1=c.ink_darkness_0_1,
                            added_px=c.area_px,
                            overdraw_overlap_ratio=c.overdraw_overlap_ratio,
                            observation_kind="direct_observation",
                        )
                    ],
                    parent_stroke_id=parent_id,
                    topology_events=[f"split_from:{parent_id}@{cur_f}"] if parent_id else [],
                )
                next_live.append(_LiveTrack(stroke=new_st, missed_frames=0))

            live_tracks = next_live

        prev_ink = cur_ink
        cur_f += 1

    for tr in live_tracks:
        _close_track(tr)
    if cur_burst > 0:
        burst_sizes.append(cur_burst)

    return {
        "segment_id": seg_id,
        "frames_processed": frames_processed,
        "timestamp_fallbacks": timestamp_fallbacks,
        "strokes": finished,
        "inter_stroke_pauses_ms": inter_stroke_pauses_ms,
        "burst_sizes": burst_sizes,
        "split_events": split_count,
        "merge_events": merge_count,
        "occlusion_bridges": occlusion_bridge_count,
        "last_stroke_seq": stroke_seq,
    }


def invert_all_segments_motion(
    video_path: str | Path,
    *,
    d01_result: dict[str, Any],
    cache_dir: str | Path | None = None,
    max_dense_seconds: float | None = None,
    max_candidates_per_frame: int = 6,
    max_tip_jump_px: float = 52.0,
    max_occlusion_frames: int = 3,
    lift_gap_ms: float = 200.0,
    min_tip_samples: int = 4,
    min_strokes_for_kinematic_claim: int = 25,
    min_power_law_r2: float = 0.30,
    resume_from_cache: bool = True,
) -> dict[str, Any]:
    """D02: Run native-FPS multi-candidate motion inversion across ALL valid D01 active segments."""
    vp = Path(video_path)
    source_sha256 = str(d01_result["source_sha256"])
    fps = float(d01_result["fps"])
    roi_xywh = list(d01_result["roi_xywh"])
    is_trusted_real_time = bool(d01_result.get("is_trusted_real_time", False))
    stride = max(1, int(d01_result.get("frame_stride", 1)))
    segments = [{**seg, "baseline_frame": max(0, int(seg["start_frame"]) - stride)}
                for seg in d01_result.get("active_segments") or []]

    if compute_file_sha256(vp) != source_sha256:
        raise ValueError("D02 source video does not match D01 provenance")
    key = analysis_key(
        inverter=D02_INVERTER_VERSION, source=source_sha256, fps=fps, roi=roi_xywh,
        trusted=is_trusted_real_time, segments=segments, max_dense_seconds=max_dense_seconds,
        candidates=max_candidates_per_frame, jump=max_tip_jump_px, occlusion=max_occlusion_frames,
        lift=lift_gap_ms, samples=min_tip_samples, mastery=min_strokes_for_kinematic_claim, r2=min_power_law_r2,
    )
    manifest_path: Path | None = None
    if cache_dir is not None:
        cache_root = Path(cache_dir) / f"d02_{source_sha256[:12]}_{key[:24]}"
        cache_root.mkdir(parents=True, exist_ok=True)
        manifest_path = cache_root / "d02_manifest.json"
        if resume_from_cache:
            cached = read_checkpoint(manifest_path, key)
            if cached is not None:
                return {**cached, "resumed_from_cache": True}

    # Account for native transitions rather than endpoint differences in
    # sampled timestamps. A one-frame mark still costs a comparison.
    if fps <= 0 or not math.isfinite(fps):
        raise ValueError("D02 requires positive finite fps")
    if max_dense_seconds is not None and (not math.isfinite(max_dense_seconds) or max_dense_seconds < 0):
        raise ValueError("Dense time limit must be finite and nonnegative")
    available = sum(int(s["end_frame"]) - s["baseline_frame"] for s in segments)
    remaining = available if max_dense_seconds is None else math.floor(max_dense_seconds * fps + 1e-9)
    chosen = []
    for segment in segments:
        if remaining <= 0:
            break
        baseline = segment["baseline_frame"]
        count = min(remaining, int(segment["end_frame"]) - baseline)
        if count <= 0:
            raise ValueError("Invalid active segment interval")
        chosen.append({**segment, "end_frame": baseline + count})
        remaining -= count

    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {vp}")

    all_strokes: list[DeepTrackedStroke] = []
    all_pauses_ms: list[float] = []
    all_bursts: list[int] = []
    total_frames = 0
    total_fallbacks = 0
    total_splits = 0
    total_merges = 0
    total_bridges = 0
    stroke_seq = 0

    try:
        for seg in chosen:
            seg_res = invert_segment_motion_native_fps(
                cap,
                segment=seg,
                fps=fps,
                roi_xywh=roi_xywh,
                max_candidates_per_frame=max_candidates_per_frame,
                max_tip_jump_px=max_tip_jump_px,
                max_occlusion_frames=max_occlusion_frames,
                lift_gap_ms=lift_gap_ms,
                min_tip_samples=min_tip_samples,
                stroke_id_offset=stroke_seq,
            )
            all_strokes.extend(seg_res["strokes"])
            all_pauses_ms.extend(seg_res["inter_stroke_pauses_ms"])
            all_bursts.extend(seg_res["burst_sizes"])
            total_frames += int(seg_res["frames_processed"])
            total_fallbacks += seg_res["timestamp_fallbacks"]
            total_splits += int(seg_res["split_events"])
            total_merges += int(seg_res["merge_events"])
            total_bridges += int(seg_res["occlusion_bridges"])
            stroke_seq = int(seg_res["last_stroke_seq"])
    finally:
        cap.release()

    tip_strokes = [s for s in all_strokes if s.tip_tracked]
    overdraw_strokes = [s for s in tip_strokes if s.is_overdraw_retrace]

    all_speeds: list[float] = []
    all_accels: list[float] = []
    all_curvs: list[float] = []
    all_widths: list[float] = []
    all_darkness: list[float] = []
    all_dirs: list[float] = []
    taper_by_stroke: dict[str, tuple[float, float]] = {}
    entry_tapers: list[float] = []
    exit_tapers: list[float] = []

    timed_strokes = 0
    for st in tip_strokes:
        kin = st.kinematics()
        timed_strokes += int(bool(kin["speeds"]))
        all_speeds.extend(kin["speeds"])
        all_accels.extend(kin["accelerations"])
        all_curvs.extend(kin["curvatures"])
        all_widths.extend([smp.width_px for smp in st.samples])
        all_darkness.extend([smp.ink_darkness_0_1 for smp in st.samples])
        d_deg = st.direction_deg()
        if d_deg is not None:
            all_dirs.append(d_deg)
        tp = st.entry_exit_taper()
        if tp is not None:
            taper_by_stroke[st.stroke_id] = tp
            entry_tapers.append(tp[0])
            exit_tapers.append(tp[1])

    if is_trusted_real_time and len(all_speeds) >= 12:
        pl_obj = fit_curvature_velocity_power_law(all_curvs, all_speeds, min_r2=min_power_law_r2)
        power_law = asdict(pl_obj) if hasattr(pl_obj, "__dataclass_fields__") else dict(pl_obj)
    else:
        power_law = {"valid": False, "evidence_type": "insufficient_or_untrusted_time", "sample_count": len(all_speeds)}

    has_sufficient_samples = timed_strokes >= min_strokes_for_kinematic_claim and timed_strokes > 0
    kinematic_mastery_status = (
        "MEASURED_SUFFICIENT"
        if (is_trusted_real_time and has_sufficient_samples)
        else ("UNTRUSTED_TIMELAPSE" if not is_trusted_real_time else "INSUFFICIENT_SAMPLES")
    )

    result = {
        "inverter_version": D02_INVERTER_VERSION,
        "analysis_key": key,
        "source_sha256": source_sha256,
        "native_fps": round(fps, 4),
        "max_dense_seconds": max_dense_seconds,
        "segments_processed": len(chosen),
        "dense_transitions": total_frames - len(chosen),
        "dense_transitions_available": available,
        "frames_processed": total_frames,
        "timestamp_fallbacks": total_fallbacks,
        "total_tracked_strokes": len(all_strokes),
        "tip_tracked_strokes_count": len(tip_strokes),
        "overdraw_retrace_strokes_count": len(overdraw_strokes),
        "topology_summary": {
            "split_events": total_splits,
            "merge_events": total_merges,
            "occlusion_bridges": total_bridges,
        },
        # Strict epistemic separation: direct_observations vs algorithmic_estimates vs unobservable hardware
        "direct_observations": {
            "visible_width_px_median": round(float(np.median(all_widths)), 3) if all_widths else None,
            "visible_ink_darkness_median": round(float(np.median(all_darkness)), 4) if all_darkness else None,
            "dominant_direction_deg_median": direction_statistics_deg(all_dirs)["p50"],
            "inter_stroke_pause_ms_median": round(float(np.median(all_pauses_ms)), 2) if all_pauses_ms else None,
            "burst_size_median": round(float(np.median(all_bursts)), 2) if all_bursts else None,
            "velocity_observed": bool(is_trusted_real_time and timed_strokes >= 5),
            "velocity_source": "visible_ink_component_centroids",
            "timed_strokes": timed_strokes,
        },
        "algorithmic_estimates": {
            "mean_speed_px_s": round(float(np.mean(all_speeds)), 3) if (is_trusted_real_time and all_speeds) else None,
            "median_speed_px_s": round(float(np.median(all_speeds)), 3) if (is_trusted_real_time and all_speeds) else None,
            "mean_abs_accel_px_s2": round(float(np.mean(np.abs(all_accels))), 3) if (is_trusted_real_time and all_accels) else None,
            "median_curvature_inv_px": round(float(np.median(all_curvs)), 5) if all_curvs else None,
            "entry_taper_median": round(float(np.median(entry_tapers)), 4) if entry_tapers else None,
            "exit_taper_median": round(float(np.median(exit_tapers)), 4) if exit_tapers else None,
            "power_law_fit": power_law,
        },
        "unobservable_hardware_channels": {
            "device_pressure_observed": None,
            "device_tilt_observed": None,
            "darkness_is_not_pressure": True,
        },
        "kinematic_mastery_status": kinematic_mastery_status,
        "min_strokes_for_kinematic_claim": min_strokes_for_kinematic_claim,
        "strokes_summary": [
            {
                "stroke_id": s.stroke_id,
                "segment_id": s.segment_id,
                "tip_tracked": s.tip_tracked,
                "ink_change": "added",
                "estimated_taper": list(taper_by_stroke[s.stroke_id]) if s.stroke_id in taper_by_stroke else None,
                "sample_count": len(s.samples),
                "start_frame": s.samples[0].frame_idx if s.samples else None,
                "end_frame": s.samples[-1].frame_idx if s.samples else None,
                "start_ms": s.samples[0].t_ms if s.samples else None,
                "end_ms": s.samples[-1].t_ms if s.samples else None,
                "arc_length_px": round(s.arc_length_px(), 2),
                "direction_deg": s.direction_deg(),
                "visible_width_px_median": float(np.median([v.width_px for v in s.samples])) if s.samples else None,
                "visible_ink_darkness_median": float(np.median([v.ink_darkness_0_1 for v in s.samples])) if s.samples else None,
                "is_overdraw_retrace": s.is_overdraw_retrace,
                "mean_overdraw_ratio": s.mean_overdraw_ratio,
                "parent_stroke_id": s.parent_stroke_id,
                "merged_into_stroke_id": s.merged_into_stroke_id,
                "occlusion_bridges": s.occlusion_bridges,
                "topology_events": s.topology_events,
            }
            for s in tip_strokes
        ],
        "resumed_from_cache": False,
        "completed": True,
    }
    if manifest_path is not None:
        publish_checkpoint(manifest_path, result)
    return result
