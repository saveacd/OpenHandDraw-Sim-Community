"""M6 Top-Level Artist Knowledge Distiller, 4-Layer Store & Coverage Matrix Manager (Spec Section 7).

Orchestrates:
1. License & SHA-256 deduplication check
2. Video frame-delta & viewport stabilization (`artist_events.jsonl`)
3. Mergeable t-digest motor statistics & 3x3 Markov modeling (supporting both pen logs and video-only fallback)
4. 5-round event-driven Skill DSL program induction + Art Theory Prior grounding + Offline Exchange Bundle
5. Contract validation, capability-gap separation, snapshot versioning & coverage matrix generation
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.contracts import validate_and_partition_artist_skills
from src.m6_distillation.five_round_llm import (
    export_offline_exchange_bundle,
    run_local_five_round_distillation,
)
from src.m6_distillation.motor_stats import MergeableCentroidDigest, learn_motor_and_markov_statistics
from src.m6_distillation.video_events import parse_video_to_events
from src.skill_dsl.theory_prior_interface import TheoryPriorEngine


def distill_artist_session(
    session_dir: str | Path,
    out_dir: str | Path,
    provider: str = "local",
    ignore_pen_log: bool = False,
    theory_prior_path: str | Path | None = None,
    sample_stride: int = 1,
) -> dict[str, Any]:
    if provider not in {"local", "offline_bundle"}:
        raise ValueError("Only local observation and offline exchange are supported")
    sdir = Path(session_dir)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((sdir / "session_manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("license"):
        raise PermissionError(f"Session {sdir} lacks explicit license declaration; refusing distillation.")

    theory_engine = TheoryPriorEngine()
    if theory_prior_path and Path(theory_prior_path).exists():
        theory_engine.mount_textbook_corpus(theory_prior_path)

    mp4_path = sdir / "teaching_clip.mp4"
    with mp4_path.open("rb") as media:
        if hashlib.file_digest(media, "sha256").hexdigest() != manifest.get("mp4_sha256"):
            raise ValueError("Teaching video SHA-256 differs from its session manifest")
    video_events = parse_video_to_events(
        mp4_path,
        frames_out_dir=out_p / "stabilized_frames",
        object_type_hint=manifest["object_type"],
        sample_stride=max(1, int(sample_stride)),
    )

    pen_events: list[dict[str, Any]] = []
    pen_jsonl = sdir / "pen_events.jsonl"
    if not ignore_pen_log and pen_jsonl.exists():
        for line in pen_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                pen_events.append(json.loads(line))

    transcript: list[dict[str, Any]] = []
    tr_file = sdir / "transcript.json"
    if tr_file.exists():
        transcript = json.loads(tr_file.read_text(encoding="utf-8"))

    # Persist Artist Event IR JSONL (video observations + pen logs kept with explicit evidence_kind!)
    events_jsonl = out_p / "artist_events.jsonl"
    with events_jsonl.open("w", encoding="utf-8") as ef:
        for ev in video_events + pen_events:
            ef.write(json.dumps(ev, ensure_ascii=False) + "\n")

    # Learn streaming motor quantiles & 3x3 Markov matrix BEFORE Skill DSL compilation so motor bindings transfer!
    motor_stats = learn_motor_and_markov_statistics(pen_events, video_events=video_events)
    (out_p / "motor_profile.json").write_text(
        json.dumps(motor_stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Always export Offline Exchange Bundle so 5-round prompts & evidence are inspectable/portable
    exchange_meta = export_offline_exchange_bundle(
        out_p / "offline_exchange_bundle",
        manifest,
        video_events,
        pen_events,
        transcript,
        theory_engine=theory_engine,
    )

    if provider == "offline_bundle":
        return {
            "session_id": manifest["session_id"],
            "provider_used": "offline_exchange",
            "video_events_count": len(video_events),
            "pen_events_count": len(pen_events),
            "artist_skills_doc": {"schema_version": "1.0", "library_version": "1.1.0", "skills": [], "capability_gaps": []},
            "motor_stats": motor_stats,
            "offline_exchange_bundle": exchange_meta,
            "paths": {"artist_events_jsonl": str(events_jsonl), "motor_profile_json": str(out_p / "motor_profile.json"),
                      "exchange_manifest_json": str(out_p / "offline_exchange_bundle" / "exchange_manifest.json")},
        }

    distill_res = run_local_five_round_distillation(
        manifest, video_events, pen_events, transcript, motor_stats=motor_stats, theory_engine=theory_engine
    )
    (out_p / "five_round_trace.json").write_text(
        json.dumps(distill_res, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    skill_doc_raw = {
        "schema_version": "1.0",
        "library_version": "1.1.0",
        "skills": [distill_res["compiled_skill"]],
        "capability_gaps": [],
    }
    validated_doc = validate_and_partition_artist_skills(skill_doc_raw)
    (out_p / "artist_skills.json").write_text(
        json.dumps(validated_doc, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return {
        "session_id": manifest["session_id"],
        "provider_used": distill_res["provider"],
        "video_events_count": len(video_events),
        "pen_events_count": len(pen_events),
        "artist_skills_doc": validated_doc,
        "motor_stats": motor_stats,
        "offline_exchange_bundle": exchange_meta,
        "paths": {
            "artist_events_jsonl": str(events_jsonl),
            "artist_skills_json": str(out_p / "artist_skills.json"),
            "motor_profile_json": str(out_p / "motor_profile.json"),
            "five_round_trace_json": str(out_p / "five_round_trace.json"),
        },
    }


def merge_sessions_into_knowledge_store(
    session_results: list[dict[str, Any]],
    store_dir: str | Path,
) -> dict[str, Any]:
    """Deduplicate by source SHA-256, merge t-digest motor quantiles, and build 4-layer skill store + coverage matrix."""
    store_p = Path(store_dir)
    store_p.mkdir(parents=True, exist_ok=True)

    seen_hashes: set[str] = set()
    seen_sessions: set[str] = set()
    duplicate_sessions = 0
    merged_skills: dict[str, dict[str, Any]] = {}
    all_gaps: list[dict[str, Any]] = []
    global_speed_digest = MergeableCentroidDigest()
    global_pressure_digest = MergeableCentroidDigest()

    for res in session_results:
        sdoc = res["artist_skills_doc"]
        session_hash = (res.get("offline_exchange_bundle") or {}).get("source_mp4_sha256")
        evidence_hashes = {e["source_sha256"] for sk in sdoc["skills"] for e in sk.get("evidence", [])}
        if not session_hash and len(evidence_hashes) == 1:
            session_hash = next(iter(evidence_hashes))
        if session_hash in seen_sessions:
            duplicate_sessions += 1
            continue
        if session_hash:
            seen_sessions.add(session_hash)
        all_gaps.extend(sdoc.get("capability_gaps", []))
        for sk in sdoc["skills"]:
            ev_hashes = {e["source_sha256"] for e in sk.get("evidence", [])}
            if ev_hashes and ev_hashes.issubset(seen_hashes):
                continue  # Deduplicate identical source media!
            seen_hashes.update(ev_hashes)

            merged_skills[sk["skill_id"]] = dict(sk)

        mstats = res.get("motor_stats", {})
        for c_mean, c_w in mstats.get("speed_px_s_tdigest", {}).get("centroids", []):
            global_speed_digest.add(float(c_mean), float(c_w))
        for c_mean, c_w in mstats.get("pressure_tdigest", {}).get("centroids", []):
            global_pressure_digest.add(float(c_mean), float(c_w))

    by_layer: dict[str, list[str]] = {
        "general_art_fundamentals": [],
        "style_specific": [],
        "artist_personal_preference": [],
        "scene_specific": [],
    }
    coverage_matrix: list[dict[str, Any]] = []
    for sid, sk in sorted(merged_skills.items()):
        by_layer[sk["knowledge_layer"]].append(sid)
        coverage_matrix.append(
            {
                "skill_id": sid,
                "object_type": sk["scope"]["object_type"],
                "stage": sk["scope"]["stage"],
                "artist_id": sk["scope"].get("artist_id"),
                "knowledge_layer": sk["knowledge_layer"],
                "lifecycle_state": sk["lifecycle_state"],
                "evidence_count": len(sk["evidence"]),
                "step_signature": [s["op"] + ":" + s.get("target", "") for s in sk["steps"]],
                "backend_verification": "UNVERIFIED",
            }
        )

    final_doc = validate_and_partition_artist_skills(
        {
            "schema_version": "1.0",
            "library_version": f"1.1.{len(merged_skills)}",
            "skills": list(merged_skills.values()),
            "capability_gaps": all_gaps,
        }
    )

    (store_p / "candidate_artist_skills.json").write_text(
        json.dumps(final_doc, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    summary = {
        "schema_version": "1.0",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_skills": len(final_doc["skills"]),
        "duplicate_sessions_skipped": duplicate_sessions,
        "four_layer_index": by_layer,
        "coverage_matrix": coverage_matrix,
        "merged_speed_tdigest": global_speed_digest.to_dict(),
        "merged_pressure_tdigest": global_pressure_digest.to_dict(),
        "capability_gaps": final_doc["capability_gaps"],
    }
    (store_p / "knowledge_store_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
