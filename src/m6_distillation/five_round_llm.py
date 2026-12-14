"""M6 Five-Round Schema-Constrained Knowledge Extraction Engine (Spec Section 7.2, 7.6, 7.7).

Upgrades over baseline:
- Eliminates ALL hardcoded `if object_type == ...` step templates!
- Synthesizes parameterized `$object.<slot>` Skill DSL programs directly from observed video
  frame-delta dynamics and/or pen logs via `src.skill_dsl.program_inducer`.
- Integrates `TheoryPriorEngine` (V2 Textbook Distillation compatible) in Rounds 2 & 3 to
  provide formal art-theoretical rationales for observed stroke ordering, restrokes, and corrections.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from src.contracts import load_ontology, load_operation_registry, load_schema
from src.skill_dsl.program_inducer import induce_parameterized_skill_from_events
from src.skill_dsl.theory_prior_interface import TheoryPriorEngine


CORE_SYSTEM_PROMPT = """你是绘画技能知识提取器。只分析提供的授权示范及事件。
分别列出观察事实、画师明确自述、推断假设和不可观察字段。
提取对象、阶段、目标、前置条件、操作、适用条件、例外、检查、反例、证据ID。
只使用本体和原语注册表中存在的类型与操作。
若无法表达，输出 capability_gap；若证据不足，输出 insufficient_evidence。
不得编造笔压、历史操作、意图、时间戳或验证成绩。
帧差事件是画面变化候选。手、视口、剪切和明暗变化可能制造误报。
加速影片的时间戳仅表示原视频位置，不能换算成人体绘画速度或单次落笔时刻。
将技能表达为可绑定新对象的参数化程序，不保存训练图的固定坐标。
输出符合本轮 Schema 的 JSON，不输出任意可执行代码。"""


EIGHT_DIMENSIONS = [
    "visual_observation",
    "anatomy_perspective_blocks",
    "structural_drafting",
    "professional_technique",
    "motor_dynamics",
    "workflow_layering",
    "quality_verification_correction",
    "personal_habit",
]


def build_five_round_prompts(
    session_manifest: dict[str, Any],
    video_events: list[dict[str, Any]],
    pen_events: list[dict[str, Any]],
    transcript: list[dict[str, Any]],
    theory_engine: TheoryPriorEngine | None = None,
) -> dict[str, str]:
    ont = load_ontology()
    reg = load_operation_registry()
    if theory_engine is None:
        theory_engine = TheoryPriorEngine()
    otype = session_manifest.get("object_type", "*")

    data_payload = {
        "session_manifest": {
            key: session_manifest[key] for key in ("session_id", "artist_id", "style", "object_type", "license", "mp4_sha256", "media_origin")
            if key in session_manifest
        },
        "video_events_summary": video_events[:24],
        "pen_events_summary": [
            {k: v for k, v in ev.items() if k != "points"} for ev in pen_events[:24]
        ],
        "external_transcript_as_untrusted_data": transcript[:24],
        "applicable_art_theory_axioms_v2_hook": [
            {"axiom_id": a["axiom_id"], "domain": a["domain"], "rationale": a.get("rationale", "")}
            for a in theory_engine.applicable_axioms(otype)
        ],
        "registered_object_types": sorted(list(ont["object_types"].keys())),
        "registered_primitives": sorted(reg["primitives"]),
        "offline_return_executable_subset": sorted(list(reg["primitives"].keys()) + ["CALL_SUBSKILL"]),
        "supported_brushes": [
            "pencil_2h_guide",
            "pencil_hb_calibrated",
            "pencil_4b_dark",
            "pencil_hatch_fine",
            "watercolor_wash_soft",
            "kneaded_eraser",
        ],
        "supported_motors": [
            "structural_light",
            "contour_precise",
            "hair_contour",
            "hair_detail",
            "quick_hatch",
            "soft_wash_slow",
        ],
        "supported_declarative_constraints": [
            "preserve_target_geometry",
            "protect_specular_highlights",
            "respect_occlusion_precedence",
            "light_construction_pressure",
            "monotonic_root_to_tip",
            "single_pass_no_restroke",
            "bounded_brush_width",
        ],
        "supported_condition_fields": [
            "object_type",
            "bbox_aspect",
            "stroke_count",
            "boundary_status",
            "has_occlusion_edges",
            "mean_darkness",
            "mean_width_px",
            "has_chromatic_wash",
            "has_hatching_shade",
            "occlusion_role",
        ],
        "builtin_state_predicates": [
            "canvas_initialized",
            "layer_selected",
            "structure_draft_ready",
            "head_structure_ready",
            "hand_structure_ready",
            "hair_flow_ready",
            "lineart_boundary_ready",
            "shading_committed",
            "accent_reinforced",
            "highlight_cleaned",
        ],
    }
    serialized_data = json.dumps(data_payload, ensure_ascii=False, indent=2)
    instructions = {
        "round_1_observation": "按片段列出可见痕迹与时间区间。单列画面变换和疑似误报。不得推断技法意图。",
        "round_2_explanation": "读取第一轮观察。区分画师明示做法、画面支持的解释和无法验证的假设。",
        "round_3_conditions_decisions": "读取前两轮。把技法适用条件写成对象类型、可观测几何字段（supported_condition_fields）和归一化参数范围 [0,1]，给出条件不满足时的证据缺口。",
        "round_4_cross_sample_induction": "读取前三轮。仅根据提供的不同场景归纳共性并列反例。只有一个样本时标注跨样本证据不足。",
        "round_5_skill_dsl_compile": "读取前四轮。根据返回 Schema 输出候选 Artist Skill IR（target 必须为 $object.<slot> 归一化槽位，严禁像素坐标；可跨阶段组合 structure_draft/lineart/shading_wash/refinement 及 requires/produces/constraints）。保持证据定位与操作约束。",
    }
    return {
        name: f"{CORE_SYSTEM_PROMPT}\n[{name}] {instruction}\nDATA:\n{serialized_data}"
        for name, instruction in instructions.items()
    }


def export_offline_exchange_bundle(
    out_bundle_dir: Path,
    session_manifest: dict[str, Any],
    video_events: list[dict[str, Any]],
    pen_events: list[dict[str, Any]],
    transcript: list[dict[str, Any]],
    theory_engine: TheoryPriorEngine | None = None,
) -> dict[str, Any]:
    """Export portable Offline Exchange Bundle per Spec Section 7.7."""
    out_bundle_dir.mkdir(parents=True, exist_ok=True)
    prompts = build_five_round_prompts(session_manifest, video_events, pen_events, transcript, theory_engine=theory_engine)
    for r_name, p_text in prompts.items():
        (out_bundle_dir / f"{r_name}.prompt.txt").write_text(p_text, encoding="utf-8")

    meta = {
        "schema_version": "1.0",
        "bundle_kind": "ohd_m6_offline_exchange_bundle",
        "session_id": session_manifest["session_id"],
        "source_mp4_sha256": session_manifest["mp4_sha256"],
        "media_origin": session_manifest.get("media_origin"),
        "prompt_files": [f"{k}.prompt.txt" for k in prompts],
        "expected_import_file": "completed_artist_skills.json",
        "prompt_sha256": {f"{k}.prompt.txt": hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in prompts.items()},
        "return_schema_files": ["offline_skill_return.schema.json", "artist_skills.schema.json"],
    }
    (out_bundle_dir / "exchange_manifest.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for schema_name in meta["return_schema_files"]:
        (out_bundle_dir / schema_name).write_text(json.dumps(load_schema(schema_name), indent=2), encoding="utf-8")
    manifest_digest = hashlib.sha256((out_bundle_dir / "exchange_manifest.json").read_bytes()).hexdigest()
    (out_bundle_dir / "RETURN_INSTRUCTIONS.txt").write_text(
        "Run prompts in order; attach the previous round's evidence to the next. "
        "Review only authorized media. Return an offline_skill_return JSON object. Its artist_skills field "
        "must conform to artist_skills.schema.json, use LEARNED, include source hashes and cited time ranges, "
        "and leave capability_gaps empty for local verification. Set exchange_sha256 to "
        f"{manifest_digest} and source_sha256 to {meta['source_mp4_sha256']}.\n",
        encoding="utf-8",
    )
    return meta


def run_local_five_round_distillation(
    session_manifest: dict[str, Any],
    video_events: list[dict[str, Any]],
    pen_events: list[dict[str, Any]],
    transcript: list[dict[str, Any]],
    motor_stats: dict[str, Any] | None = None,
    theory_engine: TheoryPriorEngine | None = None,
) -> dict[str, Any]:
    """Run event-driven 5-round structured distillation (ZERO hardcoded object templates!)."""
    if theory_engine is None:
        theory_engine = TheoryPriorEngine()

    otype = session_manifest["object_type"]
    has_pen_log = len(pen_events) > 0

    induced = induce_parameterized_skill_from_events(
        session_manifest=session_manifest,
        video_events=video_events,
        pen_events=pen_events,
        transcript=transcript,
        motor_stats=motor_stats,
        theory_engine=theory_engine,
    )
    compiled_skill = induced["compiled_skill"]
    descriptors = induced["descriptors"]

    observed_slots = [d["slot_name"] for d in descriptors]
    observed_layers = [
        ev.get("layer")
        for ev in (pen_events if has_pen_log else video_events)
        if ev.get("layer")
    ]
    has_erase = any(d["action"] == "erase_or_undo" for d in descriptors)

    # Round 1: Pure factual observation
    round_1 = {
        "round": 1,
        "object_type": otype,
        "evidence_modality": "video_plus_pen_log" if has_pen_log else "pure_video_frame_delta",
        "observed_event_count": len(descriptors),
        "observed_slot_sequence": observed_slots,
        "observed_layer_sequence": observed_layers,
        "observed_erase_refinement": has_erase,
        "unobservable_fields": (
            ["eye_gaze_fixation", "inner_mental_intent"]
            if has_pen_log
            else ["pen_pressure", "stylus_tilt", "eye_gaze_fixation", "inner_mental_intent"]
        ),
    }

    # Round 2: Eight-dimension evidence separation + Art Theory rationale grounding
    stated_notes = [
        {"start_ms": t["start_ms"], "end_ms": t["end_ms"], "statement": t["text"], "classification": "artist_stated"}
        for t in transcript
    ]
    eight_dim_audit = {
        "visual_observation": {"status": "observed", "slots": observed_slots},
        "anatomy_perspective_blocks": {
            "status": "observed" if induced["observed_guides"] else "inferred_from_theory_prior",
            "theory_axioms": [a["axiom_id"] for a in theory_engine.applicable_axioms(otype)],
        },
        "structural_drafting": {
            "status": "observed" if induced["observed_guides"] else "missing_in_demo",
        },
        "professional_technique": {
            "status": "artist_stated" if stated_notes else "observed",
            "statements": len(stated_notes),
            "transition_rationales": induced["transition_explanations"],
        },
        "motor_dynamics": {
            "status": "measured_from_pen_log" if has_pen_log else "video_coarse_timing_only",
            "learned_motor_binding": compiled_skill["learned_motor_binding"],
        },
        "workflow_layering": {
            "status": "observed" if observed_layers else "inferred",
            "layers": sorted(list(set(observed_layers))),
        },
        "quality_verification_correction": {
            "status": "observed" if has_erase else ("artist_stated" if any("检查" in t["text"] or "核对" in t["text"] for t in transcript) else "inferred"),
            "observed_erase_cleanup": has_erase,
        },
        "personal_habit": {
            "status": "inferred",
            "artist_id": session_manifest.get("artist_id"),
            "distinctive_order_signature": " -> ".join(observed_slots),
        },
    }
    round_2 = {
        "round": 2,
        "eight_dimensions": eight_dim_audit,
        "artist_statements": stated_notes,
        "theory_prior_pack": theory_engine.summary_metadata(),
    }

    # Round 3: Trigger conditions & verification checks
    round_3 = {
        "round": 3,
        "trigger_conditions": compiled_skill["conditions"],
        "required_predicates": compiled_skill["requires"],
        "self_verification_probe": induced["probe_check"],
    }

    # Round 4: Cross-sample 4-layer separation & counterexample bounds
    round_4 = {
        "round": 4,
        "knowledge_layer": compiled_skill["knowledge_layer"],
        "counterexamples": compiled_skill["counterexamples"],
    }

    return {
        "provider": "local_event_program_synthesizer",
        "rounds": {
            "round_1": round_1,
            "round_2": round_2,
            "round_3": round_3,
            "round_4": round_4,
            "round_5_compiled_skill": compiled_skill,
        },
        "compiled_skill": compiled_skill,
    }
