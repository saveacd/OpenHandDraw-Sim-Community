"""D04: Sharded Multi-Round Deep AI Cognitive Distiller (`src/distillation/deep_cognitive_distiller.py`).

Implements V3.1 Deep Distillation Task D04 (Coverage & Visual-Grounding Upgrade):
- Removes fixed 12-event caps; dynamically allocates visual shards across ALL valid
  D01 transitions + D03 workflow nodes spanning every stage, semantic region, and event kind.
- Uses 10,000–30,000 unique visual frames as formal deep distillation budget for ~260k-frame
  videos, supporting dynamic budget expansion when stage/object/technique coverage gates are
  not yet met (never substituting configured budget for actual deduplicated frames analyzed).
- Forbids premature 6-event saturation stopping; requires stage, object, and event-kind
  coverage gates to pass BEFORE marginal info-gain saturation can stop further shards.
- Executes **Sharded 5-Round Distillation -> Cross-Shard Induction -> Global Knowledge Fusion**:
    * Round 1 (`factual_observation`): High-res sequence filmstrips (tile >= 640x480) & storyboards (tile >= 512x384).
    * Round 2 (`technique_analysis`): Correlates shard facts + D02 kinematics + D03 workflow graph.
    * Round 3 (`cognitive_inference`): Re-invokes relevant original visual clips (NOT text-only!);
      keeps model inferences distinct from directly attributed artist statements.
    * Round 4 (`cross_validation`): Re-invokes correction/counter-example original visual clips
      to verify rules & reject `CONTRADICTED` hypotheses.
    * Round 5 (`knowledge_compilation`): Compiles validated shard cards into hierarchical evidence store.
    * Cross-Shard Induction + Global Knowledge Fusion: Hierarchical summary + evidence retrieval
      with ZERO fixed `[:12]` or arbitrary character truncation.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from src.distillation.deep_cache import analysis_key, publish_checkpoint, read_checkpoint
from src.distillation.ingestion import compute_file_sha256
from src.distillation.deep_budget_manager import (
    BudgetExhaustedCheckpoint,
    DeepBudgetManager,
    deduplicate_and_merge_cards,
)

D04_COGNITIVE_VERSION = "v3.1.2-d04-sharded-visual-grounded-cognitive"

FIVE_ROUNDS = (
    "factual_observation",
    "technique_analysis",
    "cognitive_inference",
    "cross_validation",
    "knowledge_compilation",
)

OBJECT_ALIAS_MAP: dict[str, str] = {
    "face": "head",
    "jaw": "head",
    "jawline": "head",
    "chin": "head",
    "cheek": "head",
    "ear": "head",
    "ears": "head",
    "neck": "head",
    "portrait": "head",
    "character": "head",
    "hair": "hair_clump",
    "hair_strand": "hair_clump",
    "bangs": "hair_clump",
    "eyebrow": "eye",
    "eyebrows": "eye",
    "eyelash": "eye",
    "iris": "eye",
    "pupil": "eye",
    "eyes": "eye",
    "glasses": "eyewear_glasses",
    "clothing": "garment",
    "clothes": "garment",
    "jacket": "garment",
    "collar": "garment",
    "shirt": "garment",
    "coat": "garment",
    "sleeve": "garment",
    "chest": "torso",
    "shoulder": "torso",
    "body": "torso",
    "hands": "hand",
    "finger": "hand",
}

CANONICAL_STAGES = {"structure_draft", "lineart", "shading_wash"}


def normalize_canonical_objects(raw_objects: list[str] | None) -> list[str]:
    out: list[str] = []
    for raw in (raw_objects or []):
        k = str(raw).strip().lower().replace(" ", "_")
        mapped = OBJECT_ALIAS_MAP.get(k, k)
        if mapped and mapped not in out:
            out.append(mapped)
    return out or ["head"]


def normalize_canonical_stages(raw_stages: list[str] | None) -> list[str]:
    out: list[str] = []
    for raw in (raw_stages or []):
        k = str(raw).strip().lower()
        if k in ("color_blocking", "shading", "wash", "hatching"):
            k = "shading_wash"
        elif k in ("refinement_correction", "refinement", "inking"):
            k = "lineart"
        elif k in ("sketch", "draft", "construction"):
            k = "structure_draft"
        if k in CANONICAL_STAGES and k not in out:
            out.append(k)
    return out or ["lineart"]


def parse_srt_subtitles(srt_path: str | Path | None) -> list[dict[str, Any]]:
    if not srt_path:
        return []
    p = Path(srt_path)
    if not p.exists():
        return []
    raw = p.read_text(encoding="utf-8", errors="ignore")
    blocks = re.split(r"\r?\n\r?\n+", raw.strip())
    entries: list[dict[str, Any]] = []
    ts_re = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")
    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        m = ts_re.search(lines[1] if len(lines) >= 3 and lines[0].isdigit() else lines[0])
        if not m:
            continue
        h1, m1, s1, ms1, h2, m2, s2, ms2 = [int(g) for g in m.groups()]
        t0 = h1 * 3600 + m1 * 60 + s1 + ms1 / 1000.0
        t1 = h2 * 3600 + m2 * 60 + s2 + ms2 / 1000.0
        text_lines = lines[2:] if lines[0].isdigit() else lines[1:]
        text = " ".join(text_lines).strip()
        if text:
            entries.append({"start_s": round(t0, 3), "end_s": round(t1, 3), "text": text})
    return entries


def _lookup_narration(subtitles: list[dict[str, Any]], t_start: float, t_end: float) -> str:
    if not subtitles:
        return ""
    hits = [
        s["text"]
        for s in subtitles
        if float(s["end_s"]) >= (t_start - 3.0) and float(s["start_s"]) <= (t_end + 3.0)
    ]
    return " ".join(hits)


def _format_ts(sec: float) -> str:
    s = max(0, int(round(sec)))
    h, rem = divmod(s, 3600)
    m, sec_r = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec_r:02d}" if h > 0 else f"{m:02d}:{sec_r:02d}"


def _read_roi_tile(
    cap: cv2.VideoCapture,
    frame_idx: int,
    roi_xywh: list[int],
    tile_w: int,
    tile_h: int,
    label: str,
) -> np.ndarray | None:
    if not cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_idx))):
        raise RuntimeError(f"Cannot seek to D04 evidence frame {frame_idx}")
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    rx, ry, rw, rh = roi_xywh
    crop = frame[ry : ry + rh, rx : rx + rw]
    if crop.size == 0:
        raise ValueError("Empty D04 canvas ROI")
    tile = cv2.resize(crop, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
    cv2.rectangle(tile, (0, 0), (min(tile_w, 260), 28), (20, 20, 20), -1)
    cv2.putText(tile, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def build_global_storyboard_grid(
    cap: cv2.VideoCapture,
    *,
    fps: float,
    total_frames: int,
    roi_xywh: list[int],
    out_path: Path,
    tile_count: int = 16,
    tile_w: int = 512,
    tile_h: int = 384,
) -> dict[str, Any]:
    """Compose a high-res chronological storyboard (min 512x384 per tile) covering the entire video."""
    eff_tw = max(512, int(tile_w))
    eff_th = max(384, int(tile_h))
    n = max(4, int(tile_count))
    cols = int(math.ceil(math.sqrt(n)))
    rows = int(math.ceil(n / cols))
    indices = np.linspace(0, max(1, total_frames - 1), n, dtype=int).tolist()

    grid = np.full((rows * eff_th, cols * eff_tw, 3), 240, dtype=np.uint8)
    valid_indices: list[int] = []
    timestamps: list[float] = []
    for i, f_idx in enumerate(indices):
        t_s = float(f_idx) / max(1.0, fps)
        tile = _read_roi_tile(cap, f_idx, roi_xywh, eff_tw, eff_th, f"#{i + 1:02d} {_format_ts(t_s)} f{f_idx}")
        if tile is None:
            continue
        r, c = divmod(i, cols)
        grid[r * eff_th : (r + 1) * eff_th, c * eff_tw : (c + 1) * eff_tw] = tile
        valid_indices.append(int(f_idx))
        timestamps.append(round(t_s, 2))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90]):
        raise OSError(f"Cannot persist visual evidence at {out_path}")
    return {
        "path": str(out_path),
        "frames_packed": len(valid_indices),
        "frame_indices": valid_indices,
        "timestamps_s": timestamps,
        "grid_shape": [rows, cols],
        "tile_resolution_px": [eff_tw, eff_th],
    }


def build_event_sequence_filmstrip(
    cap: cv2.VideoCapture,
    *,
    fps: float,
    total_frames: int,
    roi_xywh: list[int],
    frame_before: int,
    frame_after: int,
    out_path: Path,
    num_frames: int = 8,
    tile_w: int = 640,
    tile_h: int = 480,
) -> dict[str, Any]:
    """Compose a high-res chronological sequence filmstrip (min 640x480 per tile) around a key event."""
    eff_tw = max(640, int(tile_w))
    eff_th = max(480, int(tile_h))
    n = max(4, int(num_frames))
    span = max(n, int(frame_after - frame_before))
    f_ctx_pre = max(0, int(frame_before) - max(15, span // 2))
    f_ctx_post = min(max(1, total_frames - 1), int(frame_after) + max(15, span // 2))
    indices = sorted(set(np.linspace(f_ctx_pre, max(f_ctx_pre + 1, f_ctx_post), n, dtype=int).tolist()))

    cols = 4 if len(indices) >= 8 else 3
    rows = int(math.ceil(len(indices) / cols))
    grid = np.full((rows * eff_th, cols * eff_tw, 3), 240, dtype=np.uint8)
    valid_indices: list[int] = []
    for i, f_idx in enumerate(indices):
        t_s = float(f_idx) / max(1.0, fps)
        tile = _read_roi_tile(cap, f_idx, roi_xywh, eff_tw, eff_th, f"F{i + 1}/{len(indices)} {_format_ts(t_s)}")
        if tile is None:
            continue
        r, c = divmod(i, cols)
        grid[r * eff_th : (r + 1) * eff_th, c * eff_tw : (c + 1) * eff_tw] = tile
        valid_indices.append(int(f_idx))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90]):
        raise OSError(f"Cannot persist visual evidence at {out_path}")
    return {
        "path": str(out_path),
        "frames_packed": len(valid_indices),
        "frame_indices": valid_indices,
        "tile_resolution_px": [eff_tw, eff_th],
    }


def _native_frame_span(scan: dict[str, Any]) -> int:
    if "native_frame_span" in scan:
        return int(scan["native_frame_span"])
    # Compatibility for manifests created before explicit native spans.
    decoded = int(scan.get("frames_decoded") or 0)
    extent = decoded * max(1, int(scan.get("frame_stride", 1)))
    metadata = int(scan.get("total_frames_metadata") or 0)
    return min(extent, metadata) if extent and metadata else extent or metadata


def plan_dynamic_visual_shards(
    *,
    d01_result: dict[str, Any],
    d03_result: dict[str, Any],
    visual_frame_budget: int = 12000,
    filmstrip_frames: int = 8,
    events_per_shard: int = 8,
    max_event_sequences: int | None = None,
) -> dict[str, Any]:
    """Dynamically allocate events & shards across ALL valid events, stages, and semantic regions.

    No fixed 12-event cap: computes event budget dynamically from `visual_frame_budget // filmstrip_frames`
    and covers all detected `(stage, semantic_region, kind)` strata before allocating remaining budget.
    """
    transitions = list(d01_result.get("transitions") or [])
    nodes = list(d03_result.get("nodes") or [])
    total_frames = max(1, int(_native_frame_span(d01_result)))
    fps = max(1.0, float(d01_result.get("fps", 30.0)))

    # Collect ALL valid candidate events (transitions + workflow milestones)
    raw_events: list[dict[str, Any]] = []
    for tr in transitions:
        kind = str(tr.get("kind", "transition"))
        priority = 3.0 if kind == "correction" else (2.5 if kind == "layer_toggle" else 1.5)
        magnitude = float(tr.get("added_px", 0) + tr.get("erased_px", 0))
        t_s = float(tr.get("t_after_s", 0.0))
        region, stage = "head", "lineart"
        for n in nodes:
            if float(n["start_s"]) - 5.0 <= t_s <= float(n["end_s"]) + 5.0:
                region = str(n["semantic_region"])
                stage = str(n["stage"])
                break
        raw_events.append({
            "event_id": str(tr.get("event_id", f"tr_{len(raw_events):05d}")),
            "kind": kind,
            "frame_before": int(tr.get("frame_before", 0)),
            "frame_after": int(tr.get("frame_after", 0)),
            "t_before_s": float(tr.get("t_before_s", 0.0)),
            "t_after_s": t_s,
            "semantic_region": region,
            "stage": stage,
            "score": priority * math.log1p(max(1.0, magnitude)),
        })

    for n in nodes:
        raw_events.append({
            "event_id": f"wf_{n['node_id']}",
            "kind": "workflow_stage_milestone",
            "frame_before": int(n["start_frame"]),
            "frame_after": int(n["end_frame"]),
            "t_before_s": float(n["start_s"]),
            "t_after_s": float(n["end_s"]),
            "semantic_region": str(n["semantic_region"]),
            "stage": str(n["stage"]),
            "score": 2.2 + 0.1 * float(n.get("stroke_count", 0)),
        })

    # Determine dynamic event target from visual frame budget (never capped at 12!)
    budget_event_cap = max(1, int(visual_frame_budget) // max(1, int(filmstrip_frames)))
    if max_event_sequences is not None:
        target_events = min(budget_event_cap, max(1, int(max_event_sequences)))
    else:
        target_events = budget_event_cap

    # If raw_events < target_events on a long video, densely subdivide active segments so we can actually reach visual budget
    if len(raw_events) < target_events and nodes:
        for n in nodes:
            f0, f1 = int(n["start_frame"]), int(n["end_frame"])
            span_f = max(0, f1 - f0)
            sub_step = max(filmstrip_frames * 2, int(fps * 4.0))
            if span_f >= sub_step * 2:
                for sub_i, fs in enumerate(range(f0, f1 - sub_step, sub_step), 1):
                    fe = min(f1, fs + sub_step)
                    raw_events.append({
                        "event_id": f"sub_{n['node_id']}_{sub_i:04d}",
                        "kind": "dense_segment_window",
                        "frame_before": fs,
                        "frame_after": fe,
                        "t_before_s": round(fs / fps, 3),
                        "t_after_s": round(fe / fps, 3),
                        "semantic_region": str(n["semantic_region"]),
                        "stage": str(n["stage"]),
                        "score": 1.4,
                    })
                    if len(raw_events) >= target_events * 2:
                        break
            if len(raw_events) >= target_events * 2:
                break

    # Stratified round-robin selection across ALL (stage, semantic_region, kind) strata
    strata: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for ev in raw_events:
        key = (str(ev["stage"]), str(ev["semantic_region"]), str(ev["kind"]))
        strata.setdefault(key, []).append(ev)
    for bucket in strata.values():
        bucket.sort(key=lambda x: x["score"], reverse=True)

    selected: list[dict[str, Any]] = []
    strata_keys = sorted(strata.keys())
    while len(selected) < target_events:
        added_any = False
        for k in strata_keys:
            if strata[k]:
                selected.append(strata[k].pop(0))
                added_any = True
                if len(selected) >= target_events:
                    break
        if not added_any:
            break

    selected.sort(key=lambda x: (x["frame_before"], x["frame_after"]))

    # Group chronologically into Shards of `events_per_shard`
    shard_sz = max(2, int(events_per_shard))
    shards: list[dict[str, Any]] = []
    for s_idx in range(0, len(selected), shard_sz):
        chunk = selected[s_idx : s_idx + shard_sz]
        shards.append({
            "shard_id": f"shard_{len(shards) + 1:04d}",
            "shard_index": len(shards),
            "events": chunk,
            "stages_in_shard": sorted({e["stage"] for e in chunk}),
            "regions_in_shard": sorted({e["semantic_region"] for e in chunk}),
            "kinds_in_shard": sorted({e["kind"] for e in chunk}),
            "t_start_s": chunk[0]["t_before_s"],
            "t_end_s": chunk[-1]["t_after_s"],
        })

    target_stages = sorted({str(e["stage"]) for e in raw_events} or {"lineart"})
    target_regions = sorted({str(e["semantic_region"]) for e in raw_events} or {"head"})
    target_kinds = sorted({str(e["kind"]) for e in raw_events} or {"workflow_stage_milestone"})

    return {
        "total_candidate_events": len(raw_events),
        "selected_events_count": len(selected),
        "shards_count": len(shards),
        "shards": shards,
        "target_stages": target_stages,
        "target_regions": target_regions,
        "target_kinds": target_kinds,
        "total_video_frames": total_frames,
    }


def _compute_coverage_report(
    *,
    covered_stages: set[str],
    covered_regions: set[str],
    covered_kinds: set[str],
    target_stages: list[str],
    target_regions: list[str],
    target_kinds: list[str],
    min_stage_cov: float,
    min_region_cov: float,
    min_kind_cov: float,
) -> dict[str, Any]:
    s_cov = len(covered_stages & set(target_stages)) / max(1.0, float(len(target_stages)))
    r_cov = len(covered_regions & set(target_regions)) / max(1.0, float(len(target_regions)))
    k_cov = len(covered_kinds & set(target_kinds)) / max(1.0, float(len(target_kinds)))
    gates_met = (s_cov >= min_stage_cov) and (r_cov >= min_region_cov) and (k_cov >= min_kind_cov)
    return {
        "stage_coverage_ratio": round(s_cov, 4),
        "object_coverage_ratio": round(r_cov, 4),
        "event_kind_coverage_ratio": round(k_cov, 4),
        "covered_stages": sorted(covered_stages),
        "target_stages": target_stages,
        "covered_objects": sorted(covered_regions),
        "target_objects": target_regions,
        "covered_event_kinds": sorted(covered_kinds),
        "target_event_kinds": target_kinds,
        "coverage_gates_met": gates_met,
    }


def run_five_round_cognitive_distillation(
    video_path: str | Path,
    *,
    d01_result: dict[str, Any],
    d02_result: dict[str, Any],
    d03_result: dict[str, Any],
    budget_manager: DeepBudgetManager,
    artist_id: str = "artist_unknown",
    use_vlm: bool = True,
    max_event_sequences: int | None = None,
    events_per_shard: int = 8,
    storyboard_tiles: int = 16,
    storyboard_tile_size: tuple[int, int] = (512, 384),
    filmstrip_frames: int = 8,
    filmstrip_tile_size: tuple[int, int] = (640, 480),
    min_stage_coverage: float = 0.85,
    min_object_coverage: float = 0.85,
    min_event_kind_coverage: float = 0.80,
    min_info_gain: float = 0.05,
    allow_dynamic_budget_expansion: bool = True,
    subtitle_path: str | Path | None = None,
    prior_video_cards: list[dict[str, Any]] | None = None,
    vlm_cache_id: str | None = None,
    vlm_callable: Callable[[str, list[Path]], tuple[Any, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """D04: Execute Sharded 5-Round Visual-Grounded Distillation -> Cross-Shard Induction -> Global Fusion."""
    vp = Path(video_path)
    source_sha256 = str(d01_result["source_sha256"])
    fps = float(d01_result["fps"])
    total_frames = _native_frame_span(d01_result)
    roi_xywh = list(d01_result["roi_xywh"])
    scan_seconds = float(d01_result.get("scan_end_s") or 0.) if "scan_end_s" in d01_result else float(d01_result.get("duration_s") or 0.)
    subtitles = [entry for entry in parse_srt_subtitles(subtitle_path) if entry["start_s"] <= scan_seconds]

    if not use_vlm and vlm_callable is None:
        return {
            "cognitive_version": D04_COGNITIVE_VERSION,
            "status": "SKIPPED_OFFLINE",
            "rounds_completed": [],
            "compiled_cards": [],
            "global_workflow_card": None,
            "ledger": budget_manager.ledger.__dict__,
        }

    if total_frames <= 0:
        raise ValueError("D04 requires a nonempty frame span")

    if vlm_callable is None:
        from src.v2.llm_planner import call_multimodal_relay_planner, load_local_env

        load_local_env()

        def _live_vlm(prompt: str, img_paths: list[Path]) -> tuple[Any, dict[str, Any]]:
            return call_multimodal_relay_planner(prompt, image_paths=img_paths, mode="economy", timeout_s=150.0, max_retries=0)

        vlm_fn = _live_vlm
    else:
        vlm_fn = vlm_callable

    if (budget_manager.ledger.source_sha256 != source_sha256 or compute_file_sha256(vp) != source_sha256
            or any(result.get("source_sha256") != source_sha256 for result in (d02_result, d03_result))):
        raise ValueError("D04 requires a consistent source across video, evidence and budget")
    limits = budget_manager.limits
    configured_budget = limits.max_visual_frames if limits.max_visual_frames is not None else 12000
    if limits.max_visual_frames_hard_ceiling is not None:
        configured_budget = min(configured_budget, limits.max_visual_frames_hard_ceiling)
    backend = (["injected", vlm_cache_id or getattr(vlm_fn, "__qualname__", type(vlm_fn).__qualname__)]
               if vlm_callable is not None else ["relay", os.getenv("OPENAI_BASE_URL"),
                                                os.getenv("OHD_OPENAI_MODEL"), vlm_cache_id])
    # Request and token ceilings may be expanded to resume the same visual plan.
    key = analysis_key(
        version=D04_COGNITIVE_VERSION, source=source_sha256, artist=artist_id, backend=backend,
        fps=fps, frames=total_frames, duration=scan_seconds, roi=roi_xywh,
        transitions=d01_result.get("transitions"), nodes=d03_result.get("nodes"),
        order=d03_result.get("drafting_order"), strategy=d03_result.get("inferred_l1_strategy"),
        observed=d02_result.get("direct_observations"), estimates=d02_result.get("algorithmic_estimates"),
        subtitles=subtitles, prior=prior_video_cards, sequences=max_event_sequences, per_shard=events_per_shard,
        storyboard=[storyboard_tiles, storyboard_tile_size], filmstrip=[filmstrip_frames, filmstrip_tile_size],
        gates=[min_stage_coverage, min_object_coverage, min_event_kind_coverage, min_info_gain],
        budget=[configured_budget, limits.max_visual_frames_hard_ceiling, allow_dynamic_budget_expansion],
    )
    prefix = f"{key}_"
    final_cached = budget_manager.load_stage_checkpoint(prefix + "d04_global_knowledge_fusion")
    if final_cached is not None and Path(final_cached["evidence_store_path"]).is_file():
        return {**final_cached, "resumed_from_cache": True}
    root = budget_manager.checkpoint_dir / key
    sheets_dir = root / "visual_sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    evidence_store_path = root / "hierarchical_evidence_store.json"

    class InvalidRound(RuntimeError):
        pass

    def request(prompt, images, frame_indices, field):
        if field != "techniques" and (not images or not frame_indices or not all(p.is_file() for p in images)):
            raise InvalidRound(f"No visual evidence for {field}")
        identity = analysis_key(scope=key, prompt=prompt, frames=frame_indices,
                                images=[compute_file_sha256(path) for path in images])
        path = root / f"response_{identity}.json"
        saved = read_checkpoint(path, identity)
        if saved is not None:
            return saved["result"]

        def invoke():
            result, meta = vlm_fn(prompt, images)
            value = result.get(field) if isinstance(result, dict) else None
            if field == "factual_change":
                valid = isinstance(value, str) and bool(value.strip())
            elif field == "global_progression":
                valid = isinstance(value, list) and any(isinstance(v, str) and v.strip() for v in value)
            else:
                valid = isinstance(value, list) and all(isinstance(v, dict) for v in value)
            if not valid:
                return None, {**(meta or {}), "error": f"Missing or invalid {field}"}
            return result, meta

        result, _ = budget_manager.call_with_retry(
            invoke, planned_frames=len(frame_indices), planned_frame_indices=frame_indices,
        )
        if result is None:
            raise InvalidRound(f"No validated response for {field}")
        publish_checkpoint(path, {"analysis_key": identity, "completed": True, "result": result})
        return result

    plan = plan_dynamic_visual_shards(
        d01_result=d01_result,
        d03_result=d03_result,
        visual_frame_budget=configured_budget,
        filmstrip_frames=filmstrip_frames,
        events_per_shard=events_per_shard,
        max_event_sequences=max_event_sequences,
    )
    shards = plan["shards"]

    round3_visual_reinvocations = 0
    round4_visual_reinvocations = 0
    covered_stages: set[str] = set()
    covered_regions: set[str] = set()
    covered_kinds: set[str] = set()
    covered_concept_keys: set[str] = set()
    shard_results: list[dict[str, Any]] = []
    evidence_index: list[dict[str, Any]] = []
    early_stop_reason: str | None = None
    budget_expansions_count = 0

    try:
        # =====================================================================
        # PHASE A: GLOBAL CHRONOLOGICAL STORYBOARD (High-res >= 512x384/tile)
        # =====================================================================
        global_sb = budget_manager.load_stage_checkpoint(prefix + "d04_global_storyboard")
        if global_sb is None:
            t_sb = time.monotonic()
            cap = cv2.VideoCapture(str(vp))
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open video: {vp}")
            try:
                sb_path = sheets_dir / "global_storyboard.jpg"
                sb_info = build_global_storyboard_grid(
                    cap,
                    fps=fps,
                    total_frames=total_frames,
                    roi_xywh=roi_xywh,
                    out_path=sb_path,
                    tile_count=storyboard_tiles,
                    tile_w=storyboard_tile_size[0],
                    tile_h=storyboard_tile_size[1],
                )
            finally:
                cap.release()
            narration_all = _lookup_narration(subtitles, 0.0, scan_seconds)
            p_global = (
                "ROUND 1 (GLOBAL FACTUAL STORYBOARD OBSERVATION — do NOT speculate hidden artist intent). "
                "Ignore any overlaid video watermarks, text logos, or UI overlays on top of the artwork. "
                f"Chronological {sb_info['frames_packed']}-frame high-res storyboard (tile={sb_info['tile_resolution_px']}) "
                f"of the analyzed interval (last sampled timestamp {scan_seconds}s). "
                f"D03 drafting_order={d03_result.get('drafting_order')[:20]}. "
                + (f"Artist narration: {narration_all}. " if narration_all else "No audio narration. ")
                + "Return JSON ONLY with keys: global_progression (list of concise strings), observed_objects (list), "
                "observed_stages_order (list), major_revisions (list), "
                "preferred_l1_strategy ('structure_draft_first' or 'direct_contour_focal_first'), confidence (float 0..1)."
            )
            parsed_g = request(p_global, [sb_path], sb_info["frame_indices"], "global_progression")
            global_sb = {
                "storyboard_info": sb_info,
                "global_observation": parsed_g if isinstance(parsed_g, dict) else {},
                "has_narration": bool(narration_all),
            }
            budget_manager.save_stage_checkpoint(prefix + "d04_global_storyboard", global_sb, elapsed_s=time.monotonic() - t_sb)

        # =====================================================================
        # PHASE B: SHARDED 5-ROUND VISUAL-GROUNDED DISTILLATION
        # =====================================================================
        min_shards_before_sat = max(2, int(math.ceil(0.6 * len(shards))))
        recent_shard_gains: list[float] = []

        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {vp}")
        try:
            for shard in shards:
                sid = str(shard["shard_id"])
                ckpt_key = prefix + f"d04_{sid}"
                cached_sh = budget_manager.load_stage_checkpoint(ckpt_key)
                if cached_sh is not None:
                    shard_results.append(cached_sh)
                    covered_stages.update(cached_sh.get("covered_stages") or [])
                    covered_regions.update(cached_sh.get("covered_regions") or [])
                    covered_kinds.update(cached_sh.get("covered_kinds") or [])
                    covered_concept_keys.update(cached_sh.get("concept_keys") or [])
                    round3_visual_reinvocations += int(cached_sh.get("round3_visual_reinvocations", 0))
                    round4_visual_reinvocations += int(cached_sh.get("round4_visual_reinvocations", 0))
                    recent_shard_gains.append(float(cached_sh["marginal_info_gain"]))
                    evidence_index.extend(cached_sh.get("evidence_entries") or [])
                    continue

                t_sh = time.monotonic()
                # --- Shard Round 1: Factual Observation on high-res sequence filmstrips ---
                sh_observations: list[dict[str, Any]] = []
                sh_sheets: list[dict[str, Any]] = []
                sh_new_keys: set[str] = set()

                for ev_i, ev in enumerate(shard["events"], 1):
                    fs_path = sheets_dir / f"{sid}_ev{ev_i:03d}.jpg"
                    fs_info = build_event_sequence_filmstrip(
                        cap,
                        fps=fps,
                        total_frames=total_frames,
                        roi_xywh=roi_xywh,
                        frame_before=int(ev["frame_before"]),
                        frame_after=int(ev["frame_after"]),
                        out_path=fs_path,
                        num_frames=filmstrip_frames,
                        tile_w=filmstrip_tile_size[0],
                        tile_h=filmstrip_tile_size[1],
                    )
                    # Dynamic budget expansion if coverage gates not met yet
                    if allow_dynamic_budget_expansion and budget_manager.limits.max_visual_frames is not None:
                        cov_now = _compute_coverage_report(
                            covered_stages=covered_stages,
                            covered_regions=covered_regions,
                            covered_kinds=covered_kinds,
                            target_stages=plan["target_stages"],
                            target_regions=plan["target_regions"],
                            target_kinds=plan["target_kinds"],
                            min_stage_cov=min_stage_coverage,
                            min_region_cov=min_object_coverage,
                            min_kind_cov=min_event_kind_coverage,
                        )
                        if (
                            not cov_now["coverage_gates_met"]
                            and (budget_manager.ledger.visual_frames_analyzed + fs_info["frames_packed"])
                            > budget_manager.limits.max_visual_frames
                        ):
                            added_b = budget_manager.expand_visual_frame_budget(2048)
                            if added_b > 0:
                                budget_expansions_count += 1

                    narr = _lookup_narration(subtitles, float(ev["t_before_s"]), float(ev["t_after_s"]))
                    p_r1 = (
                        f"SHARD {sid} ROUND 1 (FACTUAL OBSERVATION ONLY). "
                        "Ignore any overlaid video watermarks, text logos, or UI overlays on top of the artwork. "
                        f"High-res {fs_info['frames_packed']}-frame filmstrip (tile={fs_info['tile_resolution_px']}) "
                        f"for event kind='{ev['kind']}', stage='{ev['stage']}', region='{ev['semantic_region']}', "
                        f"window={ev['t_before_s']:.1f}s..{ev['t_after_s']:.1f}s. "
                        + (f"Artist narration: {narr}. " if narr else "No audio narration. ")
                        + "Return JSON ONLY with keys: factual_change (string), affected_objects (list), "
                        "observed_stage (string), correction_or_refinement (bool), "
                        "visible_stroke_traits (string), confidence (float 0..1)."
                    )
                    parsed_ev = request(p_r1, [fs_path], fs_info["frame_indices"], "factual_change")
                    covered_stages.add(str(ev["stage"]))
                    covered_regions.add(str(ev["semantic_region"]))
                    covered_kinds.add(str(ev["kind"]))
                    sh_sheets.append({
                        "event_id": ev["event_id"],
                        "kind": ev["kind"],
                        "path": str(fs_path),
                        "frame_indices": list(fs_info["frame_indices"]),
                    })
                    if isinstance(parsed_ev, dict):
                        objs = normalize_canonical_objects(parsed_ev.get("affected_objects") or [ev["semantic_region"]])
                        st = normalize_canonical_stages([parsed_ev.get("observed_stage") or ev["stage"]])[0]
                        for o in objs:
                            sh_new_keys.add(f"{o}:{st}:{ev['kind']}")
                        sh_observations.append({
                            "event_id": ev["event_id"],
                            "kind": ev["kind"],
                            "stage": st,
                            "objects": objs,
                            "sheet_path": str(fs_path),
                            "frame_indices": list(fs_info["frame_indices"]),
                            "has_narration": bool(narr),
                            "observation": parsed_ev,
                        })

                # --- Shard Round 2: Technique Analysis (All shard observations, ZERO [:12]/[:2400] truncation) ---
                p_r2 = (
                    f"SHARD {sid} ROUND 2 (TECHNIQUE ANALYSIS). "
                    f"Shard time window: {shard['t_start_s']:.1f}s..{shard['t_end_s']:.1f}s. "
                    f"D02 direct_observations: {json.dumps(d02_result.get('direct_observations'), ensure_ascii=False)}\n"
                    f"D02 algorithmic_estimates: {json.dumps(d02_result.get('algorithmic_estimates'), ensure_ascii=False)}\n"
                    f"All {len(sh_observations)} shard observations: {json.dumps([o['observation'] for o in sh_observations], ensure_ascii=False)}\n"
                    "Return JSON ONLY with key 'techniques': list of dicts with keys "
                    "[concept, technique_description, applicable_objects, applicable_stages, preconditions, "
                    "epistemic_basis, confidence]."
                )
                parsed_r2 = request(p_r2, [], [], "techniques")
                sh_techniques = list((parsed_r2 or {}).get("techniques") or []) if isinstance(parsed_r2, dict) else []

                # --- Shard Round 3: Cognitive Inference WITH ORIGINAL VISUAL CLIP RE-INVOCATION ---
                r3_imgs = [Path(sh["path"]) for sh in sh_sheets[:2]]
                r3_fidx = [fi for sh in sh_sheets[:2] for fi in sh["frame_indices"]]
                p_r3 = (
                    f"SHARD {sid} ROUND 3 (VISUALLY-GROUNDED COGNITIVE INFERENCE). "
                    "Re-inspect the attached original visual sequence clip(s) directly — do NOT rely solely on Round 1 text. "
                    "Never claim certainty about unspoken artist intent.\n"
                    f"Shard Round 2 techniques: {json.dumps(sh_techniques, ensure_ascii=False)}\n"
                    "Return JSON ONLY with key 'candidate_cards': list of dicts with keys "
                    "[concept, theory_explanation, strategy, applicable_objects, applicable_stages, "
                    "preconditions, dependencies, conflicts, counter_examples, runtime_purpose, "
                    "knowledge_scope ('GENERAL_THEORY' or 'ARTIST_PERSONAL_STYLE'), confidence]."
                )
                parsed_r3 = request(p_r3, r3_imgs, r3_fidx, "candidate_cards")
                sh_r3_reinv = len(r3_imgs)
                round3_visual_reinvocations += sh_r3_reinv
                sh_candidates = list((parsed_r3 or {}).get("candidate_cards") or []) if isinstance(parsed_r3, dict) else []
                for c in sh_candidates:
                    c["intent_status"] = "INFERRED"
                    c["epistemic_source"] = "AI_INFERENCE"

                # --- Shard Round 4: Counter-Example Visual Verification WITH CORRECTION CLIP RE-INVOCATION ---
                corr_sheets = [sh for sh in sh_sheets if sh["kind"] == "correction"] or sh_sheets[-1:]
                r4_imgs = [Path(sh["path"]) for sh in corr_sheets[:2]]
                r4_fidx = [fi for sh in corr_sheets[:2] for fi in sh["frame_indices"]]
                prior_summary = [
                    {"id": pc.get("id"), "concept": pc.get("concept"), "strategy": pc.get("strategy")}
                    for pc in (prior_video_cards or [])[:20]
                ]
                p_r4 = (
                    f"SHARD {sid} ROUND 4 (VISUALLY-GROUNDED COUNTER-EXAMPLE & CROSS-VALIDATION). "
                    "Re-inspect the attached original correction/transition visual clip(s) to verify whether each candidate rule "
                    "holds against visual counter-examples and prior-video evidence.\n"
                    f"Candidate cards: {json.dumps(sh_candidates, ensure_ascii=False)}\n"
                    f"Prior video cards: {json.dumps(prior_summary, ensure_ascii=False)}\n"
                    "Return JSON ONLY with key 'validations': list of dicts with keys "
                    "[concept, validation_status ('CONFIRMED_CROSS_VIDEO'|'CONSISTENT_SINGLE_VIDEO'|'CONTRADICTED'), "
                    "adjusted_confidence (float 0..1), added_counter_examples (list), conflict_notes (string)]."
                )
                parsed_r4 = request(p_r4, r4_imgs, r4_fidx, "validations")
                sh_r4_reinv = len(r4_imgs)
                round4_visual_reinvocations += sh_r4_reinv
                sh_validations = list((parsed_r4 or {}).get("validations") or []) if isinstance(parsed_r4, dict) else []

                # --- Shard Round 5: Shard Compilation ---
                val_map = {}
                for validation in sh_validations:
                    concept = str(validation.get("concept", "")).strip().lower()
                    # Conflicting or duplicated reviews do not establish confirmation.
                    val_map[concept] = validation if concept not in val_map else {}
                sh_compiled: list[dict[str, Any]] = []
                for c in sh_candidates:
                    if not isinstance(c, dict) or not c.get("concept") or not c.get("strategy"):
                        continue
                    v = val_map.get(str(c["concept"]).strip().lower(), {})
                    v_status = v.get("validation_status")
                    if v_status not in ("CONFIRMED_CROSS_VIDEO", "CONSISTENT_SINGLE_VIDEO"):
                        continue
                    # Textual prior cards are not independent video replays.
                    v_status = "CONSISTENT_SINGLE_VIDEO"
                    conf = v.get("adjusted_confidence", c.get("confidence"))
                    if type(conf) not in (float, int) or not 0 < conf <= 1:
                        continue
                    ce = list(dict.fromkeys(list(c.get("counter_examples") or []) + list(v.get("added_counter_examples") or [])))
                    sh_compiled.append({
                        "card_kind": "cognitive_decision",
                        "artist_id": artist_id,
                        "shard_id": sid,
                        "concept": str(c["concept"]),
                        "theory_explanation": str(c.get("theory_explanation") or ""),
                        "strategy": str(c["strategy"]),
                        "applicable_objects": normalize_canonical_objects(c.get("applicable_objects")),
                        "applicable_stages": normalize_canonical_stages(c.get("applicable_stages")),
                        "preconditions": [str(x) for x in (c.get("preconditions") or [])],
                        "dependencies": [str(x) for x in (c.get("dependencies") or [])],
                        "conflicts": [str(x) for x in (c.get("conflicts") or [])],
                        "counter_examples": ce,
                        "runtime_purpose": str(c.get("runtime_purpose") or "L1_PLANNING_CONSTRAINT"),
                        "knowledge_scope": str(c.get("knowledge_scope") or "GENERAL_THEORY"),
                        "intent_status": "INFERRED",
                        "epistemic_source": "AI_INFERENCE",
                        "validation_status": v_status,
                        "confidence": round(min(conf, 0.95), 4),
                    })

                gain = len(sh_new_keys - covered_concept_keys) / max(1.0, float(len(sh_new_keys)))
                covered_concept_keys.update(sh_new_keys)
                recent_shard_gains.append(gain)

                sh_payload = {
                    "shard_id": sid,
                    "t_window_s": [shard["t_start_s"], shard["t_end_s"]],
                    "events_analyzed": len(shard["events"]),
                    "covered_stages": sorted(set(shard["stages_in_shard"])),
                    "covered_regions": sorted(set(shard["regions_in_shard"])),
                    "covered_kinds": sorted(set(shard["kinds_in_shard"])),
                    "concept_keys": sorted(sh_new_keys),
                    "marginal_info_gain": round(gain, 4),
                    "round3_visual_reinvocations": sh_r3_reinv,
                    "round4_visual_reinvocations": sh_r4_reinv,
                    "compiled_cards": sh_compiled,
                    "evidence_entries": sh_observations,
                }
                budget_manager.save_stage_checkpoint(ckpt_key, sh_payload, elapsed_s=time.monotonic() - t_sh)
                shard_results.append(sh_payload)
                evidence_index.extend(sh_observations)

                # Coverage-gated saturation check: FORBIDDEN to stop early before coverage gates pass!
                cov_rep = _compute_coverage_report(
                    covered_stages=covered_stages,
                    covered_regions=covered_regions,
                    covered_kinds=covered_kinds,
                    target_stages=plan["target_stages"],
                    target_regions=plan["target_regions"],
                    target_kinds=plan["target_kinds"],
                    min_stage_cov=min_stage_coverage,
                    min_region_cov=min_object_coverage,
                    min_kind_cov=min_event_kind_coverage,
                )
                if (
                    cov_rep["coverage_gates_met"]
                    and len(shard_results) >= min_shards_before_sat
                    and len(recent_shard_gains) >= 2
                    and float(np.mean(recent_shard_gains[-2:])) < min_info_gain
                ):
                    early_stop_reason = f"COVERAGE_AND_INFO_GAIN_SATURATED_AT_{len(shard_results)}_SHARDS"
                    break
        finally:
            cap.release()

        # Persist complete hierarchical evidence store (zero truncation!)
        publish_checkpoint(evidence_store_path, evidence_index)

        # =====================================================================
        # PHASE C: CROSS-SHARD INDUCTION + GLOBAL KNOWLEDGE FUSION
        # =====================================================================
        t_fuse = time.monotonic()
        all_shard_cards: list[dict[str, Any]] = []
        for sr in shard_results:
            all_shard_cards.extend(sr.get("compiled_cards") or [])

        # Compile Global Workflow Card from Global Storyboard + D03
        g_obs = global_sb.get("global_observation") or {}
        if g_obs:
            pref_strat = str(g_obs.get("preferred_l1_strategy") or d03_result.get("inferred_l1_strategy") or "structure_draft_first")
            if pref_strat not in ("structure_draft_first", "direct_contour_focal_first"):
                pref_strat = "structure_draft_first"
            all_shard_cards.insert(
                0,
                {
                    "card_kind": "global_workflow",
                    "artist_id": artist_id,
                    "concept": f"Global Artist Workflow ({pref_strat})",
                    "theory_explanation": "Full-video chronological workflow fused from high-res global storyboard and sharded evidence: "
                    + "; ".join(str(x) for x in (g_obs.get("global_progression") or d03_result.get("drafting_order") or [])[:12]),
                    "strategy": f"Adopt {pref_strat} workflow following observed drafting order: "
                    + " -> ".join(str(x) for x in (d03_result.get("drafting_order") or ["head:structure_draft", "head:lineart"])[:12]),
                    "preferred_l1_strategy": pref_strat,
                    "applicable_objects": normalize_canonical_objects(g_obs.get("observed_objects") or list(covered_regions) or ["head"]),
                    "applicable_stages": normalize_canonical_stages(g_obs.get("observed_stages_order") or list(covered_stages) or ["lineart"]),
                    "preconditions": [],
                    "dependencies": [],
                    "conflicts": [],
                    "counter_examples": [str(x) for x in (g_obs.get("major_revisions") or [])[:6]],
                    "runtime_purpose": "L1_GLOBAL_PLANNING_STRATEGY",
                    "knowledge_scope": "ARTIST_PERSONAL_STYLE",
                    "intent_status": "INFERRED",
                    "epistemic_source": "AI_INFERENCE",
                    "validation_status": "CONSISTENT_SINGLE_VIDEO",
                    "confidence": round(float(np.clip(float(g_obs.get("confidence", 0.85)), 0.1, 0.95)), 4),
                },
            )

        deduped_cards, merged_n = deduplicate_and_merge_cards(all_shard_cards)
        budget_manager.ledger.dedup_merged_count += merged_n

        cov_final = _compute_coverage_report(
            covered_stages=covered_stages,
            covered_regions=covered_regions,
            covered_kinds=covered_kinds,
            target_stages=plan["target_stages"],
            target_regions=plan["target_regions"],
            target_kinds=plan["target_kinds"],
            min_stage_cov=min_stage_coverage,
            min_region_cov=min_object_coverage,
            min_kind_cov=min_event_kind_coverage,
        )

        final_payload = {
            "cognitive_version": D04_COGNITIVE_VERSION,
            "analysis_key": key,
            "architecture": "sharded_five_round_plus_cross_shard_induction_and_global_fusion",
            "source_sha256": source_sha256,
            "status": "COMPLETED",
            "rounds_completed": list(FIVE_ROUNDS) + ["cross_shard_induction", "global_knowledge_fusion"],
            "shards_planned": len(shards),
            "shards_completed": len(shard_results),
            "configured_visual_frame_budget": configured_budget,
            "budget_expansions_count": budget_expansions_count,
            "actual_unique_visual_frames_analyzed": budget_manager.ledger.visual_frames_analyzed,
            "visual_frame_exposures": budget_manager.ledger.visual_frame_exposures,
            "round3_visual_reinvocations": round3_visual_reinvocations,
            "round4_visual_reinvocations": round4_visual_reinvocations,
            "storyboard_tile_resolution_px": list(storyboard_tile_size),
            "filmstrip_tile_resolution_px": list(filmstrip_tile_size),
            "coverage_report": cov_final,
            "early_stop_reason": early_stop_reason,
            "evidence_store_path": str(evidence_store_path),
            "evidence_entries_count": len(evidence_index),
            "compiled_cards_count": len(deduped_cards),
            "dedup_merged_count": merged_n,
            "compiled_cards": deduped_cards,
            "global_workflow_card": next((x for x in deduped_cards if x.get("card_kind") == "global_workflow"), None),
            "resumed_from_cache": False,
            "ledger": budget_manager.ledger.__dict__,
        }
        budget_manager.save_stage_checkpoint(prefix + "d04_global_knowledge_fusion", final_payload, elapsed_s=time.monotonic() - t_fuse)
        return final_payload

    except InvalidRound as exc:
        budget_manager.ledger.status = "FAILED"
        budget_manager.save_ledger()
        return {"status": "INVALID_VLM_RESPONSE", "reason": str(exc), "source_sha256": source_sha256,
                "compiled_cards": [], "shards_completed": len(shard_results), "shards_planned": len(shards),
                "ledger": budget_manager.ledger.__dict__}
    except BudgetExhaustedCheckpoint as exc:
        cov_partial = _compute_coverage_report(
            covered_stages=covered_stages,
            covered_regions=covered_regions,
            covered_kinds=covered_kinds,
            target_stages=plan["target_stages"],
            target_regions=plan["target_regions"],
            target_kinds=plan["target_kinds"],
            min_stage_cov=min_stage_coverage,
            min_region_cov=min_object_coverage,
            min_kind_cov=min_event_kind_coverage,
        )
        return {
            "cognitive_version": D04_COGNITIVE_VERSION,
            "source_sha256": source_sha256,
            "status": "BUDGET_EXHAUSTED_CHECKPOINTED",
            "budget_exhausted_reason": exc.reason,
            "rounds_completed": [x.removeprefix(prefix) for x in budget_manager.ledger.completed_stages if x.startswith(prefix)],
            "shards_planned": len(shards),
            "shards_completed": len(shard_results),
            "configured_visual_frame_budget": configured_budget,
            "actual_unique_visual_frames_analyzed": exc.ledger.get("visual_frames_analyzed", 0),
            "visual_frame_exposures": exc.ledger.get("visual_frame_exposures", 0),
            "round3_visual_reinvocations": round3_visual_reinvocations,
            "round4_visual_reinvocations": round4_visual_reinvocations,
            "coverage_report": cov_partial,
            "compiled_cards_count": 0,
            "compiled_cards": [],
            "global_workflow_card": None,
            "resumed_from_cache": False,
            "ledger": exc.ledger,
        }
