"""OpenHandDraw-Sim V3 Three-Tier Hierarchical Video Distiller CLI (`tools/v2_video_distiller_v3.py`).

Usage:
  PYTHONPATH=. .venv/bin/python tools/v2_video_distiller_v3.py \
      --video /path/to/real_artist_video.mp4 \
      --version 3.0.0 \
      --release-id rel_v3_0_hierarchical \
      --scan-fps 1.0 \
      --dense-fps 15.0 \
      --max-dense-s 120 \
      [--use-vlm]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2

from src.distillation.hierarchical_video_distiller import (
    HIERARCHICAL_DISTILLER_VERSION,
    distill_cognitive_cards_from_transitions,
    scan_video_events,
    summarize_stage_motor_priors,
    track_dense_stroke_trajectories,
)
from src.distillation.ingestion import inspect_video_provenance
from src.v2.dkh import DrawingKnowledgeHub

V3_STAGE_TARGETS: list[dict[str, Any]] = [
    {
        "skill_id": "KE_HIER_STRUCTURE_DRAFT_V3",
        "evidence_id": "EV_HIER_V3_DRAFT",
        "stage_name": "structure_draft",
        "operator": "MOTOR_BIOMECHANICS",
        "objects": ["head", "hair_clump", "garment", "hand"],
    },
    {
        "skill_id": "KE_HIER_LINEART_MOTOR_V3",
        "evidence_id": "EV_HIER_V3_LINEART",
        "stage_name": "lineart",
        "operator": "MOTOR_BIOMECHANICS",
        "objects": ["head", "eye", "eyewear_glasses", "hair_clump", "garment", "hand"],
    },
    {
        "skill_id": "KE_HIER_LINEART_EXPRESSION_V3",
        "evidence_id": "EV_HIER_V3_EXPRESSION",
        "stage_name": "lineart",
        "operator": "EXPRESSIVE_STROKE",
        "objects": ["head", "eye", "eyewear_glasses", "hair_clump", "garment", "hand"],
    },
    {
        "skill_id": "KE_HIER_SHADING_HATCH_V3",
        "evidence_id": "EV_HIER_V3_SHADING",
        "stage_name": "shading_wash",
        "operator": "VOLUMETRIC_HATCHING",
        "objects": ["head", "eye", "hair_clump", "garment", "hand"],
    },
]


def distill_video_hierarchical_to_dkh(
    video_path: Path,
    *,
    knowledge_root: Path = Path("knowledge"),
    release_id: str = "rel_v3_0_hierarchical",
    skill_version: str = "3.0.0",
    declared_real_time: bool = True,
    scan_fps: float = 1.0,
    dense_fps: float = 15.0,
    max_dense_seconds: float = 120.0,
    use_vlm: bool = False,
    max_vlm_calls: int = 4,
    report_out: Path | None = None,
) -> dict[str, Any]:
    """Run Tier 1 (Event Scan) + Tier 2 (Dense Tip Tracking) + Tier 3 (VLM K-C) and publish immutable DKH release."""
    prov = inspect_video_provenance(video_path, declared_real_time=declared_real_time)
    hub = DrawingKnowledgeHub(root=knowledge_root)
    config_hash = hashlib.sha256(
        json.dumps(
            {
                "algo": HIERARCHICAL_DISTILLER_VERSION,
                "ver": skill_version,
                "scan_fps": scan_fps,
                "dense_fps": dense_fps,
                "max_dense_s": max_dense_seconds,
                "use_vlm": use_vlm,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:16]

    source_id = f"real_video_{prov.video_sha256[:12]}"
    hub.register_source(
        source_id=source_id,
        source_hash=prov.video_sha256,
        rights="USER_PROVIDED_RESEARCH_VIDEO",
        locator=str(video_path.name),
        kind="video",
        title=f"Hierarchical Distilled Artist Video ({prov.duration_s:.1f}s, {prov.width_px}x{prov.height_px}@{prov.fps:.1f}fps)",
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    try:
        # Tier 1: Full-video lightweight event scan
        tier1 = scan_video_events(
            cap,
            fps=max(1.0, prov.fps),
            duration_s=prov.duration_s,
            roi_xywh=prov.canvas_roi_xywh,
            scan_fps=scan_fps,
        )
        # Tier 2: Dense growing-tip tracking on selected clean active segments
        tier2 = track_dense_stroke_trajectories(
            cap,
            fps=max(1.0, prov.fps),
            roi_xywh=prov.canvas_roi_xywh,
            segments=tier1["active_segments"],
            dense_fps=dense_fps,
            max_dense_seconds=max_dense_seconds,
        )
        # Tier 3: Optional multimodal VLM cognitive distillation on key transitions/corrections
        tier3 = distill_cognitive_cards_from_transitions(
            cap,
            fps=max(1.0, prov.fps),
            roi_xywh=prov.canvas_roi_xywh,
            transitions=tier1["transitions"],
            video_name=video_path.name,
            use_vlm=use_vlm,
            max_vlm_calls=max_vlm_calls,
        )
    finally:
        cap.release()

    # Register Tier 2 K-E execution skills
    stage_reports: list[dict[str, Any]] = []
    for spec in V3_STAGE_TARGETS:
        ev_id = f"{spec['evidence_id']}_{skill_version.replace('.', '_')}"
        agg = summarize_stage_motor_priors(
            tier2["tracked_strokes"],
            stage_name=spec["stage_name"],
            objects=spec["objects"],
            operator=spec["operator"],
            skill_id=spec["skill_id"],
            evidence_id=ev_id,
            is_trusted_real_time=prov.is_trusted_real_time,
            dense_step_s=tier2["dense_step_s"],
            inter_stroke_pauses_ms=tier2["inter_stroke_pauses_ms"],
            burst_sizes=tier2["burst_sizes"],
        )
        ev_count = int(agg["observability"]["source_events_total"])
        hub.register_evidence(
            evidence_id=ev_id,
            source_id=source_id,
            span=f"stage={spec['stage_name']},dense_segs={tier2['segments_tracked']}",
            observation=(
                f"v3 hierarchical tip-tracking on {video_path.name}: "
                f"strokes={ev_count}, tip_tracked={agg['observability']['tip_tracked_strokes_total']}, "
                f"velocity_observed={agg['observability']['velocity_observed']}"
            ),
            intent_status="OBSERVED" if ev_count > 0 else "UNKNOWN",
            quality=0.95 if agg["observability"]["velocity_observed"] is True else (0.75 if ev_count > 0 else 0.0),
            extra={
                "algo_version": HIERARCHICAL_DISTILLER_VERSION,
                "config_hash": config_hash,
                "video_sha256": prov.video_sha256,
            },
        )
        skill_doc = {
            "id": agg["skill_id"],
            "version": skill_version,
            "status": agg["status"],
            "medium": "pencil",
            "operator": agg["operator"],
            "applicable_objects": agg["objects"],
            "applicable_stages": agg["stages"],
            "evidence_ids": [ev_id],
            "params": agg["params"],
            "observability": agg["observability"],
        }
        reg = hub.add_execution_skill(skill_doc, npz_arrays=agg["arrays"])
        saved_doc = json.loads((knowledge_root / reg["rel_path"]).read_text(encoding="utf-8"))
        stage_reports.append({
            "skill_id": agg["skill_id"],
            "version": skill_version,
            "status": agg["status"],
            "operator": agg["operator"],
            "npz_sha256": saved_doc["npz_manifest"]["sha256"],
            "params": agg["params"],
            "observability": agg["observability"],
            "compiled_skill_ir": agg["compiled_skill_ir"],
        })

    # Register Tier 3 K-C cognitive cards (honest INFERRED / EXPLICIT_ARTIST provenance)
    _obj_alias = {
        "face": "head", "jaw": "head", "jawline": "head", "chin": "head", "ear": "head", "neck": "head",
        "hair": "hair_clump", "bangs": "hair_clump",
        "eyebrow": "eye", "eyelash": "eye", "iris": "eye",
        "glasses": "eyewear_glasses", "spectacles": "eyewear_glasses",
        "clothing": "garment", "clothes": "garment", "jacket": "garment", "collar": "garment", "shirt": "garment",
    }
    kc_reports: list[dict[str, Any]] = []
    for idx, c in enumerate(tier3.get("cards") or [], 1):
        tr = c["transition"]
        kc_ev_id = f"EV_HIER_V3_KC_{idx:02d}_{skill_version.replace('.', '_')}"
        hub.register_evidence(
            evidence_id=kc_ev_id,
            source_id=source_id,
            span=f"t={tr['t_before_s']:.1f}s..{tr['t_after_s']:.1f}s ({tr['kind']})",
            observation=f"Multimodal transition observation ({c['model']}): {c['concept']}",
            intent_status=c["intent_status"],
            quality=c["confidence"],
            extra={"transition": tr, "video_sha256": prov.video_sha256},
        )
        kc_id = f"KC_HIER_{prov.video_sha256[:8].upper()}_{idx:02d}"
        norm_objs = sorted({
            _obj_alias.get(str(o).strip().lower(), str(o).strip().lower())
            for o in (c.get("applicable_objects") or ["any"])
            if str(o).strip()
        }) or ["any"]
        card_doc = {
            "id": kc_id,
            "version": skill_version,
            "status": "PROMOTED" if float(c.get("confidence", 0.0)) >= 0.75 else "EVIDENCE_SUPPORTED",
            "evidence_ids": [kc_ev_id],
            "concept": c["concept"],
            "theory_explanation": c["theory_explanation"],
            "intent_status": c["intent_status"],
            "applicable_objects": norm_objs,
            "applicable_stages": c["applicable_stages"],
            "medium": "pencil",
            "strategy": c["strategy"],
            "counter_examples": c["counter_examples"],
            "confidence": c["confidence"],
        }
        md_body = (
            f"# {c['concept']}\n\n"
            f"- **Source**: `{video_path.name}` (`t={tr['t_before_s']:.1f}s..{tr['t_after_s']:.1f}s`, `{tr['kind']}`)\n"
            f"- **Intent Status**: `{c['intent_status']}`\n"
            f"- **Explanation**: {c['theory_explanation']}\n"
            f"- **Strategy**: {c['strategy']}\n"
            f"- **Counter-Examples**: {'; '.join(c['counter_examples'])}\n"
        )
        kc_reg = hub.add_cognitive_card(card_doc, md_body, subdir="cognitive/artist_cases")
        kc_reports.append({"id": kc_id, "version": skill_version, "rel_path": kc_reg["rel_path"], "intent_status": c["intent_status"]})

    rel_manifest = hub.publish_release(release_id, include_only_promoted=True, latest_version_per_id=True)
    summary = {
        "algo_version": HIERARCHICAL_DISTILLER_VERSION,
        "skill_version": skill_version,
        "config_hash": config_hash,
        "release_id": release_id,
        "release_manifest_sha256": rel_manifest.get("manifest_sha256"),
        "release_item_count": rel_manifest.get("item_count", 0),
        "provenance": prov.to_dict(),
        "tier1_summary": {
            "scan_step_s": tier1["scan_step_s"],
            "event_counts": tier1["event_counts"],
            "viewport_counts": tier1["viewport_counts"],
            "active_segments_count": len(tier1["active_segments"]),
            "transitions_count": len(tier1["transitions"]),
        },
        "tier2_summary": {
            "dense_step_s": tier2["dense_step_s"],
            "dense_frames_processed": tier2["dense_frames_processed"],
            "segments_tracked": tier2["segments_tracked"],
            "total_tracked_strokes": len(tier2["tracked_strokes"]),
            "tip_tracked_strokes": len(tier2["tip_tracked_strokes"]),
        },
        "tier3_summary": {
            "vlm_status": tier3["vlm_status"],
            "cognitive_cards_created": len(kc_reports),
            "cards": kc_reports,
        },
        "stages": stage_reports,
    }
    if report_out is not None:
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="OpenHandDraw-Sim V3 Three-Tier Hierarchical Video Distiller")
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--release-id", default="rel_v3_0_hierarchical")
    ap.add_argument("--version", default="3.0.0")
    ap.add_argument("--scan-fps", type=float, default=1.0)
    ap.add_argument("--dense-fps", type=float, default=15.0)
    ap.add_argument("--max-dense-s", type=float, default=120.0)
    ap.add_argument("--use-vlm", action="store_true", help="Enable Tier 3 multimodal VLM cognitive card distillation")
    ap.add_argument("--max-vlm-calls", type=int, default=4)
    ap.add_argument("--knowledge-root", type=Path, default=Path("knowledge"))
    ap.add_argument("--report-out", type=Path, default=None)
    args = ap.parse_args()

    res = distill_video_hierarchical_to_dkh(
        args.video,
        knowledge_root=args.knowledge_root,
        release_id=args.release_id,
        skill_version=args.version,
        scan_fps=args.scan_fps,
        dense_fps=args.dense_fps,
        max_dense_seconds=args.max_dense_s,
        use_vlm=args.use_vlm,
        max_vlm_calls=args.max_vlm_calls,
        report_out=args.report_out,
    )
    print(
        f"[OK] Hierarchical v3 distillation: release={res['release_id']} "
        f"items={res['release_item_count']} tip_tracked={res['tier2_summary']['tip_tracked_strokes']} "
        f"kc_cards={res['tier3_summary']['cognitive_cards_created']}"
    )


if __name__ == "__main__":
    main()
