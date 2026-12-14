#!/usr/bin/env python3
"""OpenHandDraw-Sim V3.1 Deep Distillation CLI (`tools/v2_deep_distiller_v3_1.py`).

Executes the full D01 -> D02 -> D03 -> D04 -> D05 -> D06 pipeline under D07 persistent
checkpointing and budget management:
  - D01: Full-video sequential frame-level parser (zero 720-frame / 120s cap in deep mode)
  - D02: Native-FPS multi-candidate stroke motion inversion (split/merge/overdraw/occlusion)
  - D03: Visual+behavioral semantic stage classification & directed artist workflow graph
  - D04: 5-round multi-frame AI cognitive distillation (16-frame storyboard + 6-frame filmstrips)
  - D05: Conditional technique & artist style modeling with sample-sufficiency gates
  - D06: Linked Knowledge Graph + DKH/Skill-IR compilation & immutable release publishing
  - D07: Persistent stage checkpoints, token/frame/API ledger, retry, deduplication, strict budget stop

Lightweight debugging mode remains separately preserved in `tools/v2_video_distiller_v3.py`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from src.distillation.deep_budget_manager import BudgetLimits, DeepBudgetManager
from src.distillation.deep_cognitive_distiller import run_five_round_cognitive_distillation
from src.distillation.deep_knowledge_graph import compile_and_publish_deep_knowledge_graph
from src.distillation.deep_motion_inverter import invert_all_segments_motion
from src.distillation.deep_style_modeler import build_conditional_style_models
from src.distillation.deep_video_parser import parse_video_full_sequential
from src.distillation.deep_workflow_distiller import distill_semantic_workflow_graph


def run_deep_distillation_v3_1(
    *,
    video_path: str | Path,
    knowledge_root: str | Path = "knowledge",
    checkpoint_dir: str | Path,
    artist_id: str = "artist_unknown",
    version: str = "3.1.0",
    release_id: str = "rel_v3_1_deep_distilled",
    frame_stride: int = 1,
    chunk_frames: int = 1800,
    max_scan_frames: int | None = None,
    max_dense_seconds: float | None = None,
    use_vlm: bool = True,
    max_event_sequences: int | None = None,
    events_per_shard: int = 8,
    storyboard_tiles: int = 16,
    filmstrip_frames: int = 8,
    visual_frame_budget: int = 12000,
    visual_frame_budget_ceiling: int = 30000,
    max_api_requests: int | None = None,
    max_total_tokens: int | None = None,
    subtitle_path: str | Path | None = None,
    min_samples_for_high_conf: int = 25,
    min_samples_for_promotion: int = 10,
    report_out: str | Path | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    vp = Path(video_path)
    ckpt = Path(checkpoint_dir)
    ckpt.mkdir(parents=True, exist_ok=True)

    # D01: Full-video sequential parse
    t_d01 = time.monotonic()
    d01 = parse_video_full_sequential(
        vp,
        cache_dir=ckpt,
        frame_stride=frame_stride,
        chunk_frames=chunk_frames,
        max_scan_frames=max_scan_frames,
        max_duration_s=None,
        resume_from_cache=True,
    )
    bm = DeepBudgetManager(
        ckpt / f"run_{d01['source_sha256'][:12]}",
        run_id=release_id,
        source_sha256=d01["source_sha256"],
        limits=BudgetLimits(
            max_api_requests=max_api_requests,
            max_total_tokens=max_total_tokens,
            max_visual_frames=visual_frame_budget,
            max_visual_frames_hard_ceiling=visual_frame_budget_ceiling,
        ),
        mode="deep",
    )
    bm.ledger.stage_timings_s["d01_full_video_parser"] = round(time.monotonic() - t_d01, 3)
    if "d01_full_video_parser" not in bm.ledger.completed_stages:
        bm.ledger.completed_stages.append("d01_full_video_parser")
    bm.save_ledger()

    # D02: Native-FPS multi-candidate motion inversion
    t_d02 = time.monotonic()
    d02 = invert_all_segments_motion(
        vp,
        d01_result=d01,
        cache_dir=ckpt,
        max_dense_seconds=max_dense_seconds,
        min_strokes_for_kinematic_claim=min_samples_for_high_conf,
        resume_from_cache=True,
    )
    bm.ledger.stage_timings_s["d02_motion_inversion"] = round(time.monotonic() - t_d02, 3)
    if "d02_motion_inversion" not in bm.ledger.completed_stages:
        bm.ledger.completed_stages.append("d02_motion_inversion")
    bm.save_ledger()

    # D03: Semantic stage & directed workflow graph
    t_d03 = time.monotonic()
    d03 = distill_semantic_workflow_graph(
        vp,
        d01_result=d01,
        d02_result=d02,
        cache_dir=ckpt,
        resume_from_cache=True,
    )
    bm.ledger.stage_timings_s["d03_semantic_workflow"] = round(time.monotonic() - t_d03, 3)
    if "d03_semantic_workflow" not in bm.ledger.completed_stages:
        bm.ledger.completed_stages.append("d03_semantic_workflow")
    bm.save_ledger()

    # D04: Sharded 5-round visual-grounded AI cognitive distillation
    d04 = run_five_round_cognitive_distillation(
        vp,
        d01_result=d01,
        d02_result=d02,
        d03_result=d03,
        budget_manager=bm,
        artist_id=artist_id,
        use_vlm=use_vlm,
        max_event_sequences=max_event_sequences,
        events_per_shard=events_per_shard,
        storyboard_tiles=storyboard_tiles,
        filmstrip_frames=filmstrip_frames,
        subtitle_path=subtitle_path,
    )
    if d04.get("status") not in ("COMPLETED", "SKIPPED_OFFLINE"):
        report = {
            "status": d04["status"],
            "release_id": release_id,
            "artist_id": artist_id,
            "d01_summary": {k: d01[k] for k in ("source_sha256", "fps", "duration_s", "frames_decoded", "speed_regime", "active_segments_count", "transitions_count")},
            "d02_summary": {k: d02[k] for k in ("segments_processed", "frames_processed", "tip_tracked_strokes_count", "kinematic_mastery_status")},
            "d03_summary": {k: d03[k] for k in ("nodes_count", "edges_count", "stage_counts", "inferred_l1_strategy")},
            "d04_summary": d04,
            "ledger": bm.ledger.__dict__,
            "wall_time_s": round(time.monotonic() - t0, 3),
        }
        if report_out:
            Path(report_out).parent.mkdir(parents=True, exist_ok=True)
            Path(report_out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return report

    # D05: Conditional technique & artist style modeling
    t_d05 = time.monotonic()
    d05 = build_conditional_style_models(
        artist_id=artist_id,
        source_sha256=d01["source_sha256"],
        d02_result=d02,
        d03_result=d03,
        min_samples_for_high_conf=min_samples_for_high_conf,
        min_samples_for_promotion=min_samples_for_promotion,
    )
    bm.ledger.stage_timings_s["d05_style_modeling"] = round(time.monotonic() - t_d05, 3)
    if "d05_style_modeling" not in bm.ledger.completed_stages:
        bm.ledger.completed_stages.append("d05_style_modeling")
    bm.save_ledger()

    # D06: Linked Knowledge Graph & DKH immutable release publication
    t_d06 = time.monotonic()
    d06 = compile_and_publish_deep_knowledge_graph(
        knowledge_root=knowledge_root,
        release_id=release_id,
        version=version,
        artist_id=artist_id,
        video_path=vp,
        d01_result=d01,
        d02_result=d02,
        d03_result=d03,
        d04_result=d04,
        d05_result=d05,
    )
    bm.ledger.stage_timings_s["d06_knowledge_graph"] = round(time.monotonic() - t_d06, 3)
    if "d06_knowledge_graph" not in bm.ledger.completed_stages:
        bm.ledger.completed_stages.append("d06_knowledge_graph")
    final_ledger = bm.mark_completed()

    report = {
        "status": "COMPLETED",
        "release_id": release_id,
        "artist_id": artist_id,
        "video_path": str(vp),
        "d01_summary": {
            "source_sha256": d01["source_sha256"],
            "fps": d01["fps"],
            "duration_s": d01["duration_s"],
            "frames_decoded": d01["frames_decoded"],
            "frames_analyzed": d01["frames_analyzed"],
            "native_frame_span": d01["native_frame_span"],
            "total_frames_metadata": d01["total_frames_metadata"],
            "scan_stop_reason": d01["scan_stop_reason"],
            "scan_end_s": d01["scan_end_s"],
            "frame_stride": d01["frame_stride"],
            "speed_regime": d01["speed_regime"],
            "event_counts": d01["event_counts"],
            "active_segments_count": d01["active_segments_count"],
            "transitions_count": d01["transitions_count"],
        },
        "d02_summary": {
            "segments_processed": d02["segments_processed"],
            "frames_processed": d02["frames_processed"],
            "dense_transitions": d02["dense_transitions"],
            "dense_transitions_available": d02["dense_transitions_available"],
            "timestamp_fallbacks": d02["timestamp_fallbacks"],
            "total_tracked_strokes": d02["total_tracked_strokes"],
            "tip_tracked_strokes_count": d02["tip_tracked_strokes_count"],
            "overdraw_retrace_strokes_count": d02["overdraw_retrace_strokes_count"],
            "topology_summary": d02["topology_summary"],
            "direct_observations": d02["direct_observations"],
            "algorithmic_estimates": d02["algorithmic_estimates"],
            "unobservable_hardware_channels": d02["unobservable_hardware_channels"],
            "kinematic_mastery_status": d02["kinematic_mastery_status"],
        },
        "d03_summary": {
            "nodes_count": d03["nodes_count"],
            "edges_count": d03["edges_count"],
            "stage_counts": d03["stage_counts"],
            "drafting_order": d03["drafting_order"][:16],
            "inferred_l1_strategy": d03["inferred_l1_strategy"],
            "region_switches_count": d03["region_switches_count"],
            "observation_correction_loops_count": d03["observation_correction_loops_count"],
        },
        "d04_summary": {
            "status": d04.get("status"),
            "architecture": d04.get("architecture"),
            "shards_planned": d04.get("shards_planned"),
            "shards_completed": d04.get("shards_completed"),
            "configured_visual_frame_budget": d04.get("configured_visual_frame_budget"),
            "actual_unique_visual_frames_analyzed": d04.get("actual_unique_visual_frames_analyzed"),
            "visual_frame_exposures": d04.get("visual_frame_exposures"),
            "round3_visual_reinvocations": d04.get("round3_visual_reinvocations"),
            "round4_visual_reinvocations": d04.get("round4_visual_reinvocations"),
            "coverage_report": d04.get("coverage_report"),
            "compiled_cards_count": d04.get("compiled_cards_count"),
            "dedup_merged_count": d04.get("dedup_merged_count"),
            "global_workflow_card": d04.get("global_workflow_card"),
        },
        "d05_summary": {
            "excluded_trajectories": d05["excluded_trajectories"],
            "models_total": d05["models_total"],
            "promoted_models_count": d05["promoted_models_count"],
            "sufficient_models_count": d05["sufficient_models_count"],
            "models": d05["models_serializable"],
        },
        "d06_summary": d06,
        "ledger": final_ledger,
        "wall_time_s": round(time.monotonic() - t0, 3),
    }
    if report_out:
        Path(report_out).parent.mkdir(parents=True, exist_ok=True)
        Path(report_out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenHandDraw-Sim V3.1 Deep Distillation CLI (D01-D07)")
    ap.add_argument("--video", required=True, help="Input real artist video path")
    ap.add_argument("--knowledge-root", default="knowledge")
    ap.add_argument("--checkpoint-dir", default="outputs/tmp/deep_distill_ckpt")
    ap.add_argument("--artist-id", default="artist_01")
    ap.add_argument("--version", default="3.1.0")
    ap.add_argument("--release-id", default="rel_v3_1_deep_distilled")
    ap.add_argument("--frame-stride", type=int, default=1, help="1 = full every-frame sequential parse")
    ap.add_argument("--chunk-frames", type=int, default=1800)
    ap.add_argument("--max-scan-frames", type=int, default=None, help="None = unlimited full video")
    ap.add_argument("--max-dense-s", type=float, default=None, help="None = ALL valid active segments")
    ap.add_argument("--use-vlm", action="store_true", help="Enable sharded 5-round live multimodal VLM distillation")
    ap.add_argument("--max-event-sequences", type=int, default=None, help="None = dynamic allocation from visual budget (no 12-event cap)")
    ap.add_argument("--events-per-shard", type=int, default=8)
    ap.add_argument("--storyboard-tiles", type=int, default=16)
    ap.add_argument("--filmstrip-frames", type=int, default=8)
    ap.add_argument("--visual-frame-budget", type=int, default=12000)
    ap.add_argument("--visual-frame-budget-ceiling", type=int, default=30000)
    ap.add_argument("--max-api-requests", type=int, default=None)
    ap.add_argument("--max-total-tokens", type=int, default=None)
    ap.add_argument("--subtitle", default=None, help="Optional .srt artist commentary path")
    ap.add_argument("--report-out", default=None)
    args = ap.parse_args()

    rep = run_deep_distillation_v3_1(
        video_path=args.video,
        knowledge_root=args.knowledge_root,
        checkpoint_dir=args.checkpoint_dir,
        artist_id=args.artist_id,
        version=args.version,
        release_id=args.release_id,
        frame_stride=args.frame_stride,
        chunk_frames=args.chunk_frames,
        max_scan_frames=args.max_scan_frames,
        max_dense_seconds=args.max_dense_s,
        use_vlm=args.use_vlm,
        max_event_sequences=args.max_event_sequences,
        events_per_shard=args.events_per_shard,
        storyboard_tiles=args.storyboard_tiles,
        filmstrip_frames=args.filmstrip_frames,
        visual_frame_budget=args.visual_frame_budget,
        visual_frame_budget_ceiling=args.visual_frame_budget_ceiling,
        max_api_requests=args.max_api_requests,
        max_total_tokens=args.max_total_tokens,
        subtitle_path=args.subtitle,
        report_out=args.report_out,
    )
    d04s = rep.get("d04_summary") or {}
    print(
        f"[{rep['status']}] V3.1 Deep Distillation: release={rep['release_id']} "
        f"frames={rep['d01_summary']['frames_decoded']} "
        f"tip_strokes={rep['d02_summary']['tip_tracked_strokes_count']} "
        f"wf_nodes={rep['d03_summary']['nodes_count']} "
        f"unique_vlm_frames={d04s.get('actual_unique_visual_frames_analyzed', 0)} "
        f"shards={d04s.get('shards_completed', 0)}/{d04s.get('shards_planned', 0)} "
        f"cost_usd={rep.get('ledger', {}).get('estimated_cost_usd', 0.0)} "
        f"release_membership={rep.get('d06_summary', {}).get('release_membership', 'NOT_PUBLISHED')} "
        f"wall={rep['wall_time_s']}s"
    )
    return 0 if rep["status"] == "COMPLETED" else 1


if __name__ == "__main__":
    sys.exit(main())
