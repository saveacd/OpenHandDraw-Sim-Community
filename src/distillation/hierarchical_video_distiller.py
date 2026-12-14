"""Three-Tier Hierarchical Video Distiller (`src/distillation/hierarchical_video_distiller.py`).

Replaces uniform coarse frame-delta sampling with a scientifically grounded 3-tier pipeline:
  - Tier 1 (Full-Video Event Scanner, 1-2 fps): segments active drawing bursts, idle pauses,
    viewport transforms (pan/zoom/rotate), and erase/correction transitions.
  - Tier 2 (Dense Growing-Tip Tracker, 15-30 fps on clean active bursts): tracks single-stroke
    growing ink fronts frame-by-frame to recover true stroke direction, instantaneous velocity v(t),
    curvature-velocity power-law beta, directional entry/exit taper, and burst/pause rhythm.
    Sets `velocity_observed = True` ONLY when real multi-frame growing-tip trajectories exist
    on trusted real-time video (never on coarse frame deltas or blank/pure-pan videos).
  - Tier 3 (Multimodal VLM Cognitive Distiller): inspects key before/after correction and stage
    transition frames (plus optional artist narration subtitles) to extract K-C cognitive cards
    with honest `INFERRED` / `EXPLICIT_ARTIST` provenance.
"""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.distillation.canvas_registration import CanvasStabilizer
from src.distillation.knowledge_compiler import compile_artist_skill_ir
from src.distillation.motion_learning import fit_curvature_velocity_power_law, sampled_path_kinematics
from src.distillation.stroke_inverse import invert_porter_duff_delta

HIERARCHICAL_DISTILLER_VERSION = "v3.0.2-hierarchical-tip-tracker"


@dataclass
class ActiveSegment:
    start_s: float
    end_s: float
    total_added_px: int
    total_erased_px: int
    frame_pairs: int
    stage_hint: str

    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)


@dataclass
class TransitionEvent:
    kind: str  # "correction" | "stage_transition"
    t_before_s: float
    t_after_s: float
    added_px: int
    erased_px: int
    stage_hint: str


@dataclass
class TipSample:
    t_ms: float
    x: float
    y: float
    width_px: float
    opacity: float
    added_px: int


@dataclass
class TrackedStroke:
    stroke_id: str
    stage_hint: str
    samples: list[TipSample] = field(default_factory=list)
    tip_tracked: bool = False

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

    def instantaneous_speeds_and_curvatures(self) -> tuple[list[float], list[float]]:
        values = sampled_path_kinematics(self.samples)
        return values["speeds"], values["curvatures"]

    def entry_exit_taper(self) -> tuple[float, float] | None:
        """Measure true directional entry/exit taper from first/mid/last width & opacity along stroke."""
        if len(self.samples) < 4:
            return None
        n = len(self.samples)
        k = max(1, n // 4)
        w_all = [s.width_px * max(0.15, s.opacity) for s in self.samples]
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


def _stage_hint_from_frac(frac: float) -> str:
    if frac < 0.25:
        return "structure_draft"
    if frac < 0.65:
        return "lineart"
    return "shading_wash"


def scan_video_events(
    cap: cv2.VideoCapture,
    *,
    fps: float,
    duration_s: float,
    roi_xywh: list[int],
    scan_fps: float = 1.0,
    max_scan_frames: int = 720,
    min_active_px: int = 12,
    min_erase_px: int = 24,
) -> dict[str, Any]:
    """Tier 1: Fast full-video scanner finding active bursts, pauses, viewport motion, and corrections."""
    step_s = max(1.0 / max(0.25, scan_fps), duration_s / max(10, max_scan_frames))
    stab = CanvasStabilizer(max_features=400, use_ecc_refine=False)

    prev_bgr: np.ndarray | None = None
    prev_gray: np.ndarray | None = None
    prev_t_s = 0.0

    event_counts: dict[str, int] = {}
    viewport_counts: dict[str, int] = {}
    active_segments: list[ActiveSegment] = []
    transitions: list[TransitionEvent] = []
    cur_seg: ActiveSegment | None = None

    t_s = 0.0
    while t_s <= duration_s + 1e-6:
        frame_idx = int(round(t_s * fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        crop_bgr, _ = _crop_and_scale(frame, roi_xywh, max_width=720)
        crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)

        if prev_bgr is not None and prev_gray is not None:
            reg = stab.register_pair(prev_gray, crop_gray)
            viewport_counts[reg.event_class] = viewport_counts.get(reg.event_class, 0) + 1
            frac = float(np.clip(t_s / max(1e-3, duration_s), 0.0, 1.0))
            stage_hint = _stage_hint_from_frac(frac)

            if reg.ok and reg.event_class == "STABLE_DRAWING":
                warp_mat = np.asarray(reg.warp_matrix_2x3, dtype=np.float32)
                if reg.translation_px > 0.0 or abs(reg.rotation_deg) > 0.0 or abs(reg.scale_factor - 1.0) > 1e-4:
                    aligned_bgr = cv2.warpAffine(
                        crop_bgr, warp_mat, (prev_bgr.shape[1], prev_bgr.shape[0]),
                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
                    )
                else:
                    aligned_bgr = crop_bgr
                inv = invert_porter_duff_delta(prev_bgr, aligned_bgr)
                added_px = int(inv["added_px"])
                erased_px = int(inv["erased_px"])

                if erased_px >= min_erase_px and erased_px >= 1.2 * max(1, added_px):
                    ev_kind = "ERASE_OR_CORRECTION"
                    transitions.append(
                        TransitionEvent(
                            kind="correction",
                            t_before_s=round(prev_t_s, 3),
                            t_after_s=round(t_s, 3),
                            added_px=added_px,
                            erased_px=erased_px,
                            stage_hint=stage_hint,
                        )
                    )
                    if cur_seg is not None:
                        active_segments.append(cur_seg)
                        cur_seg = None
                elif added_px >= min_active_px:
                    ev_kind = "ACTIVE_DRAWING"
                    if erased_px >= max(min_erase_px, 80):
                        transitions.append(
                            TransitionEvent(
                                kind="correction",
                                t_before_s=round(prev_t_s, 3),
                                t_after_s=round(t_s, 3),
                                added_px=added_px,
                                erased_px=erased_px,
                                stage_hint=stage_hint,
                            )
                        )
                    if cur_seg is None:
                        cur_seg = ActiveSegment(
                            start_s=round(prev_t_s, 3),
                            end_s=round(t_s, 3),
                            total_added_px=added_px,
                            total_erased_px=erased_px,
                            frame_pairs=1,
                            stage_hint=stage_hint,
                        )
                    else:
                        cur_seg.end_s = round(t_s, 3)
                        cur_seg.total_added_px += added_px
                        cur_seg.total_erased_px += erased_px
                        cur_seg.frame_pairs += 1
                else:
                    ev_kind = "IDLE_PAUSE"
                    if cur_seg is not None:
                        active_segments.append(cur_seg)
                        cur_seg = None
            elif reg.event_class in {"PAN_CANVAS", "ZOOM_CANVAS", "ROTATE_CANVAS"}:
                ev_kind = "VIEWPORT_MOTION"
                if cur_seg is not None:
                    active_segments.append(cur_seg)
                    cur_seg = None
            else:
                ev_kind = "SCENE_CUT_OR_LAYER_TOGGLE"
                if cur_seg is not None:
                    active_segments.append(cur_seg)
                    cur_seg = None
            event_counts[ev_kind] = event_counts.get(ev_kind, 0) + 1

        prev_bgr = crop_bgr
        prev_gray = crop_gray
        prev_t_s = t_s
        t_s += step_s

    if cur_seg is not None:
        active_segments.append(cur_seg)

    # Also add stage-boundary transitions if active segments exist across stages
    if active_segments:
        seen_stages: set[str] = set()
        for seg in active_segments:
            if seg.stage_hint not in seen_stages:
                seen_stages.add(seg.stage_hint)
                transitions.append(
                    TransitionEvent(
                        kind="stage_transition",
                        t_before_s=seg.start_s,
                        t_after_s=seg.end_s,
                        added_px=seg.total_added_px,
                        erased_px=seg.total_erased_px,
                        stage_hint=seg.stage_hint,
                    )
                )

    return {
        "scan_step_s": round(step_s, 4),
        "event_counts": event_counts,
        "viewport_counts": viewport_counts,
        "active_segments": active_segments,
        "transitions": transitions,
    }


def _select_dense_segments(
    segments: list[ActiveSegment],
    *,
    max_dense_seconds: float,
) -> list[ActiveSegment]:
    """Select highest-value active segments balanced across stages within dense time budget."""
    if not segments or max_dense_seconds <= 0.0:
        return []
    by_stage: dict[str, list[ActiveSegment]] = {}
    for seg in segments:
        by_stage.setdefault(seg.stage_hint, []).append(seg)
    for lst in by_stage.values():
        lst.sort(key=lambda s: (s.total_added_px, s.duration_s()), reverse=True)

    selected: list[ActiveSegment] = []
    used_s = 0.0
    stages = list(by_stage.keys())
    idx = 0
    while used_s < max_dense_seconds:
        added_any = False
        for st in stages:
            lst = by_stage[st]
            if idx < len(lst):
                seg = lst[idx]
                rem = max_dense_seconds - used_s
                if rem <= 0.15:
                    break
                dur = seg.duration_s()
                if dur <= rem:
                    selected.append(seg)
                    used_s += max(0.1, dur)
                else:
                    selected.append(
                        ActiveSegment(
                            start_s=seg.start_s,
                            end_s=round(seg.start_s + rem, 3),
                            total_added_px=seg.total_added_px,
                            total_erased_px=seg.total_erased_px,
                            frame_pairs=seg.frame_pairs,
                            stage_hint=seg.stage_hint,
                        )
                    )
                    used_s = max_dense_seconds
                added_any = True
        if not added_any:
            break
        idx += 1
    selected.sort(key=lambda s: s.start_s)
    return selected


def track_dense_stroke_trajectories(
    cap: cv2.VideoCapture,
    *,
    fps: float,
    roi_xywh: list[int],
    segments: list[ActiveSegment],
    dense_fps: float = 15.0,
    max_dense_seconds: float = 90.0,
    ink_delta_thresh: float = 16.0,
    max_tip_jump_px: float = 48.0,
    lift_gap_ms: float = 180.0,
) -> dict[str, Any]:
    """Tier 2: High-FPS growing-tip tracker on clean active segments."""
    chosen_segs = _select_dense_segments(segments, max_dense_seconds=max_dense_seconds)
    eff_dense_fps = min(max(5.0, dense_fps), max(5.0, fps))
    step_frames = max(1, int(round(fps / eff_dense_fps)))
    dense_step_s = step_frames / max(1.0, fps)

    stab = CanvasStabilizer(max_features=500, use_ecc_refine=False)
    tracked_strokes: list[TrackedStroke] = []
    inter_stroke_pauses_ms: list[float] = []
    burst_sizes: list[int] = []
    stroke_seq = 0
    dense_frames_processed = 0

    for seg in chosen_segs:
        f_start = max(0, int(math.floor(seg.start_s * fps)))
        f_end = max(f_start + 1, int(math.ceil(seg.end_s * fps)))
        prev_gray: np.ndarray | None = None
        prev_ink: np.ndarray | None = None
        active_stroke: TrackedStroke | None = None
        last_stroke_end_ms: float | None = None
        cur_burst = 0

        # Seek ONCE to segment start, then advance sequentially with cap.grab() to avoid
        # expensive H.264 GOP re-decoding on every dense frame.
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)
        cur_f = f_start
        while cur_f <= f_end:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            f_idx = cur_f
            cur_f += 1
            for _ in range(step_frames - 1):
                if cur_f > f_end or not cap.grab():
                    break
                cur_f += 1
            dense_frames_processed += 1
            pts_ms = (f_idx / max(1.0, fps)) * 1000.0
            crop_bgr, scale_r = _crop_and_scale(frame, roi_xywh, max_width=960)
            crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
            ink = np.maximum(0.0, 255.0 - crop_gray.astype(np.float32))

            if prev_gray is not None and prev_ink is not None:
                reg = stab.register_pair(prev_gray, crop_gray)
                if not (reg.ok and reg.event_class == "STABLE_DRAWING"):
                    # Viewport shift breaks pen-tip continuity
                    if active_stroke is not None:
                        active_stroke.tip_tracked = len(active_stroke.samples) >= 4
                        tracked_strokes.append(active_stroke)
                        last_stroke_end_ms = active_stroke.samples[-1].t_ms
                        cur_burst += 1
                        active_stroke = None
                    prev_gray = crop_gray
                    prev_ink = ink
                    continue

                if reg.translation_px > 0.0 or abs(reg.rotation_deg) > 0.0 or abs(reg.scale_factor - 1.0) > 1e-4:
                    warp_mat = np.asarray(reg.warp_matrix_2x3, dtype=np.float32)
                    aligned_gray = cv2.warpAffine(
                        crop_gray, warp_mat, (prev_gray.shape[1], prev_gray.shape[0]),
                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
                    )
                    aligned_ink = np.maximum(0.0, 255.0 - aligned_gray.astype(np.float32))
                else:
                    aligned_ink = ink

                delta = aligned_ink - prev_ink
                new_mask = (delta >= ink_delta_thresh).astype(np.uint8)
                added_total = int(new_mask.sum())

                if added_total >= 4:
                    num_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(new_mask, connectivity=8)
                    # Pick the strongest newly-grown ink component (tip front)
                    best_lbl = -1
                    best_area = 0
                    for lbl in range(1, num_lbl):
                        area = int(stats[lbl, cv2.CC_STAT_AREA])
                        if area >= 3 and area > best_area:
                            best_area = area
                            best_lbl = lbl

                    if best_lbl > 0:
                        cx = float(centroids[best_lbl][0]) / max(1e-4, scale_r)
                        cy = float(centroids[best_lbl][1]) / max(1e-4, scale_r)
                        bw = float(stats[best_lbl, cv2.CC_STAT_WIDTH]) / max(1e-4, scale_r)
                        bh = float(stats[best_lbl, cv2.CC_STAT_HEIGHT]) / max(1e-4, scale_r)
                        est_w = max(1.0, min(bw, bh))
                        comp_mask = labels == best_lbl
                        est_op = float(np.clip(np.median(delta[comp_mask]) / 255.0, 0.05, 1.0))
                        sample = TipSample(
                            t_ms=round(pts_ms, 2),
                            x=round(cx, 2),
                            y=round(cy, 2),
                            width_px=round(est_w, 3),
                            opacity=round(est_op, 4),
                            added_px=best_area,
                        )
                        if active_stroke is not None:
                            last = active_stroke.samples[-1]
                            jump = math.hypot(sample.x - last.x, sample.y - last.y)
                            dt_ms = sample.t_ms - last.t_ms
                            if jump <= max_tip_jump_px and dt_ms <= lift_gap_ms:
                                active_stroke.samples.append(sample)
                            else:
                                active_stroke.tip_tracked = len(active_stroke.samples) >= 4
                                tracked_strokes.append(active_stroke)
                                last_stroke_end_ms = active_stroke.samples[-1].t_ms
                                cur_burst += 1
                                stroke_seq += 1
                                active_stroke = TrackedStroke(
                                    stroke_id=f"tip_{stroke_seq:05d}",
                                    stage_hint=seg.stage_hint,
                                    samples=[sample],
                                )
                        else:
                            if last_stroke_end_ms is not None:
                                gap = pts_ms - last_stroke_end_ms
                                if gap > 0.0:
                                    inter_stroke_pauses_ms.append(round(gap, 2))
                                if gap >= 450.0 and cur_burst > 0:
                                    burst_sizes.append(cur_burst)
                                    cur_burst = 0
                            stroke_seq += 1
                            active_stroke = TrackedStroke(
                                stroke_id=f"tip_{stroke_seq:05d}",
                                stage_hint=seg.stage_hint,
                                samples=[sample],
                            )
                else:
                    # No new ink this frame: close stroke if pen lifted longer than lift_gap_ms
                    if active_stroke is not None and (pts_ms - active_stroke.samples[-1].t_ms) >= lift_gap_ms:
                        active_stroke.tip_tracked = len(active_stroke.samples) >= 4
                        tracked_strokes.append(active_stroke)
                        last_stroke_end_ms = active_stroke.samples[-1].t_ms
                        cur_burst += 1
                        active_stroke = None

            prev_gray = crop_gray
            prev_ink = ink

        if active_stroke is not None:
            active_stroke.tip_tracked = len(active_stroke.samples) >= 4
            tracked_strokes.append(active_stroke)
            cur_burst += 1
        if cur_burst > 0:
            burst_sizes.append(cur_burst)

    tip_tracked_list = [s for s in tracked_strokes if s.tip_tracked]
    return {
        "dense_step_s": round(dense_step_s, 4),
        "dense_frames_processed": dense_frames_processed,
        "segments_tracked": len(chosen_segs),
        "tracked_strokes": tracked_strokes,
        "tip_tracked_strokes": tip_tracked_list,
        "inter_stroke_pauses_ms": inter_stroke_pauses_ms,
        "burst_sizes": burst_sizes,
    }


def distill_cognitive_cards_from_transitions(
    cap: cv2.VideoCapture,
    *,
    fps: float,
    roi_xywh: list[int],
    transitions: list[TransitionEvent],
    video_name: str,
    use_vlm: bool = False,
    max_vlm_calls: int = 4,
    subtitle_snippets: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Tier 3: Extract K-C cognitive decision cards from key before/after transition frames via VLM."""
    if not use_vlm:
        return {"vlm_status": "SKIPPED_OFFLINE", "cards": []}
    if not transitions:
        return {"vlm_status": "NO_TRANSITIONS", "cards": []}

    from src.v2.llm_planner import call_multimodal_relay_planner, load_local_env

    load_local_env()
    # Prioritize correction events (richest artist cognitive signal), then stage transitions
    ranked = sorted(
        transitions,
        key=lambda tr: (1 if tr.kind == "correction" else 0, tr.erased_px + tr.added_px),
        reverse=True,
    )[: max(1, max_vlm_calls)]

    cards: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="ohd_v3_vlm_") as td:
        td_p = Path(td)
        for idx, tr in enumerate(ranked, 1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(tr.t_before_s * fps)))
            ok1, f_before = cap.read()
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(tr.t_after_s * fps)))
            ok2, f_after = cap.read()
            if not (ok1 and ok2 and f_before is not None and f_after is not None):
                continue
            b_crop, _ = _crop_and_scale(f_before, roi_xywh, max_width=768)
            a_crop, _ = _crop_and_scale(f_after, roi_xywh, max_width=768)
            p_before = td_p / f"tr_{idx:02d}_before.jpg"
            p_after = td_p / f"tr_{idx:02d}_after.jpg"
            cv2.imwrite(str(p_before), b_crop)
            cv2.imwrite(str(p_after), a_crop)

            sub_key = f"{tr.t_before_s:.1f}-{tr.t_after_s:.1f}"
            narration = (subtitle_snippets or {}).get(sub_key, "")
            prompt = (
                "You are analyzing a real artist drawing video transition (Image 1 = BEFORE, Image 2 = AFTER). "
                f"Transition type: {tr.kind}, stage hint: {tr.stage_hint}, "
                f"window: {tr.t_before_s:.1f}s -> {tr.t_after_s:.1f}s. "
                + (f"Artist narration: {narration}. " if narration else "No narration audio provided. ")
                + "Return JSON ONLY with keys: concept (short title), theory_explanation (why this change improves drawing), "
                "applicable_objects (list of strings like ['eye','head','hair_clump']), "
                "applicable_stages (list from ['structure_draft','lineart','shading_wash']), "
                "strategy (actionable rule), counter_examples (list of taboos/warnings), confidence (float 0..1)."
            )
            parsed, meta = call_multimodal_relay_planner(prompt, image_paths=[p_before, p_after], mode="economy")
            if isinstance(parsed, dict) and parsed.get("concept") and parsed.get("strategy"):
                cards.append({
                    "transition": asdict(tr),
                    "model": meta.get("model", "unknown"),
                    "intent_status": "EXPLICIT_ARTIST" if narration else "INFERRED",
                    "concept": str(parsed["concept"]),
                    "theory_explanation": str(parsed.get("theory_explanation") or ""),
                    "applicable_objects": [str(x) for x in (parsed.get("applicable_objects") or ["any"])],
                    "applicable_stages": [str(x) for x in (parsed.get("applicable_stages") or [tr.stage_hint])],
                    "strategy": str(parsed["strategy"]),
                    "counter_examples": [str(x) for x in (parsed.get("counter_examples") or [])],
                    "confidence": float(np.clip(float(parsed.get("confidence", 0.7)), 0.1, 0.95)),
                    "video_name": video_name,
                })
    return {"vlm_status": "OK" if cards else "NO_VALID_CARDS", "cards": cards}


def summarize_stage_motor_priors(
    tracked_strokes: list[TrackedStroke],
    *,
    stage_name: str,
    objects: list[str],
    operator: str,
    skill_id: str,
    evidence_id: str,
    is_trusted_real_time: bool,
    dense_step_s: float,
    inter_stroke_pauses_ms: list[float],
    burst_sizes: list[int],
) -> dict[str, Any]:
    """Aggregate Tier 2 tip-tracked strokes into verified K-E arrays, params, and honest observability."""
    stage_strokes = [s for s in tracked_strokes if s.stage_hint == stage_name and s.samples]
    tip_strokes = [s for s in stage_strokes if s.tip_tracked]

    widths: list[float] = []
    opacities: list[float] = []
    orient_bins = np.zeros(8, dtype=np.float64)
    speeds: list[float] = []
    kappas: list[float] = []
    entry_tapers: list[float] = []
    exit_tapers: list[float] = []

    for st in stage_strokes:
        for smp in st.samples:
            widths.append(smp.width_px)
            opacities.append(smp.opacity)
        ang = st.direction_deg()
        if ang is not None:
            b = int((ang % 180.0) / 22.5) % 8
            orient_bins[b] += max(1.0, st.arc_length_px())
        if st.tip_tracked:
            sp_list, kap_list = st.instantaneous_speeds_and_curvatures()
            speeds.extend(sp_list)
            kappas.extend(kap_list)
            tap = st.entry_exit_taper()
            if tap is not None:
                entry_tapers.append(tap[0])
                exit_tapers.append(tap[1])

    # True velocity_observed requires real-time video + dense tip-tracked multi-frame trajectories
    true_velocity_observed = bool(
        is_trusted_real_time and dense_step_s <= 0.1 and len(tip_strokes) >= 5 and len(speeds) >= 8
    )
    power_law = fit_curvature_velocity_power_law(kappas, speeds) if true_velocity_observed else fit_curvature_velocity_power_law([], [])

    w_arr = np.asarray(widths or [2.0], dtype=np.float32)
    o_arr = np.asarray(opacities or [0.35], dtype=np.float32)
    w_q = np.percentile(w_arr, [10, 25, 50, 75, 90]).astype(np.float32)
    d_q = np.percentile(o_arr, [10, 25, 50, 75, 90]).astype(np.float32)
    orient_norm = (
        (orient_bins / float(orient_bins.sum())).astype(np.float32)
        if float(orient_bins.sum()) > 0
        else np.full(8, 0.125, dtype=np.float32)
    )
    stage_dark = np.array(
        [float(np.percentile(o_arr, 25)), float(np.percentile(o_arr, 50)), float(np.percentile(o_arr, 80))],
        dtype=np.float32,
    )

    params: dict[str, Any] = {}
    if entry_tapers and exit_tapers:
        params["entry_taper"] = round(float(np.median(entry_tapers)), 4)
        params["exit_taper"] = round(float(np.median(exit_tapers)), 4)
    if true_velocity_observed and power_law.valid:
        params["power_law_beta"] = round(float(np.clip(power_law.beta, 0.05, 0.90)), 4)
    if burst_sizes:
        params["burst_size"] = int(np.clip(round(float(np.median(burst_sizes))), 1, 12))

    has_evidence = bool(widths)
    skill_ir = {
        "skill_id": f"{skill_id}__v3",
        "status": "promoted" if has_evidence else "candidate",
        "scope": {"region": objects[0], "medium": "pencil"},
        "trigger": {"phase": stage_name},
        "operator": operator,
        "parameters": params,
        "constraints": ["preserve_target_geometry"],
        "evidence": [evidence_id] if has_evidence else [],
        "confidence": round(min(0.95, 0.55 + 0.40 * min(1.0, len(tip_strokes) / 20.0)), 4) if has_evidence else 0.0,
    }
    comp = compile_artist_skill_ir(skill_ir)
    if not comp["ok"]:
        raise RuntimeError(f"Hierarchical Skill IR compilation failed for {skill_id}: {comp['errors']}")

    return {
        "skill_id": skill_id,
        "evidence_id": evidence_id,
        "operator": operator,
        "objects": objects,
        "stages": [stage_name],
        "status": "PROMOTED" if has_evidence else "UNSUPPORTED",
        "arrays": {
            "width_quantiles": w_q,
            "darkness_quantiles": d_q,
            "orientation_8bin": orient_norm,
            "stage_darkness": stage_dark,
        },
        "params": params,
        "compiled_skill_ir": comp["compiled"],
        "observability": {
            "distillation_method": "v3_hierarchical_event_scan_dense_tip_track",
            "algo_version": HIERARCHICAL_DISTILLER_VERSION,
            "dense_step_s": round(dense_step_s, 4),
            "source_events_total": len(stage_strokes),
            "tip_tracked_strokes_total": len(tip_strokes),
            "mean_tip_speed_px_per_s": round(float(np.mean(speeds)), 2) if true_velocity_observed else None,
            "median_inter_stroke_pause_ms": round(float(np.median(inter_stroke_pauses_ms)), 2) if (true_velocity_observed and inter_stroke_pauses_ms) else None,
            "power_law_fit": power_law.to_dict(),
            "visible_width_observed": has_evidence,
            "visible_darkness_observed": has_evidence,
            "visible_orientation_observed": bool(orient_bins.sum() > 0),
            "pressure_observed": None,
            "tilt_observed": None,
            "velocity_observed": True if true_velocity_observed else None,
        },
    }
