"""D06: Knowledge Graph & Runtime Execution Compiler (`src/distillation/deep_knowledge_graph.py`).

Implements V3.1 Deep Distillation Task D06:
- Compiles D04 cognitive cards + D05 conditional K-E models + D03 workflow graph into an
  interconnected Knowledge Graph (`preconditions`, `dependencies`, `conflicts`,
  `counter_examples`, `applicable_scope`, `provenance`) while strictly preserving the
  existing DKH (`DrawingKnowledgeHub`), K-C, K-E, Skill IR, and PDL architecture.
- Enforces that EVERY compiled item declares an explicit, valid `runtime_purpose`
  (retrieval, L1 planning, or L2/L3 execution) — rejecting orphan/decorative cards,
  while normalizing substantive VLM natural-language runtime purposes into canonical enums.
- Publishes an immutable DKH release plus a linked `knowledge_graph__<release_id>.json`
  artifact ready for L1/L2/L3 production consumption.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from src.distillation.deep_cache import analysis_key, publish_checkpoint
from src.distillation.knowledge_compiler import compile_artist_skill_ir
from src.v2.dkh import DrawingKnowledgeHub

D06_GRAPH_VERSION = "v3.1-d06-knowledge-graph-compiler-stroke-medians"

VALID_RUNTIME_PURPOSES = {
    "L1_GLOBAL_PLANNING_STRATEGY",
    "L1_PLANNING_CONSTRAINT",
    "L1_RETRIEVAL_CONTEXT",
    "L2_STROKE_MOTOR_PROFILE",
    "L2_HATCHING_PROFILE",
    "L2_EXPRESSION_PROFILE",
    "L3_CORRECTION_GUARD",
}

_REJECTED_PURPOSE_TOKENS = {
    "",
    "DECORATIVE",
    "DECORATIVE_ONLY",
    "NONE",
    "N/A",
    "NA",
    "NULL",
    "UNKNOWN",
    "UNUSED",
    "ORPHAN",
    "TRIVIA",
}


def _as_str_list(val: Any, default: list[str] | None = None) -> list[str]:
    """Safely coerce a VLM field into a list of non-empty strings without splitting strings into chars.

    Also repairs legacy D04 cached lists that were previously split into single-char lists via `list(str)`.
    """
    if val is None:
        return list(default) if default is not None else []
    if isinstance(val, str):
        s = val.strip()
        return [s] if s else (list(default) if default is not None else [])
    if isinstance(val, (list, tuple, set)):
        seq = list(val)
        if len(seq) >= 4 and all(isinstance(item, str) and len(item) == 1 for item in seq):
            rejoined = "".join(seq).strip()
            return [rejoined] if rejoined else (list(default) if default is not None else [])
        out = [str(item).strip() for item in seq if str(item).strip()]
        return out if out else (list(default) if default is not None else [])
    s = str(val).strip()
    return [s] if s else (list(default) if default is not None else [])


def _normalize_runtime_purpose(raw_purpose: str, card: dict[str, Any]) -> str | None:
    """Normalize a card's `runtime_purpose` into a canonical VALID_RUNTIME_PURPOSES enum.

    Explicitly rejects empty, decorative, or unrecognized enum sentinels (e.g. DECORATIVE_ONLY),
    while mapping substantive VLM natural-language runtime purpose sentences to their
    canonical execution/planning enum.
    """
    raw = str(raw_purpose or "").strip()
    if raw in VALID_RUNTIME_PURPOSES:
        return raw

    upper = raw.upper()
    if upper in _REJECTED_PURPOSE_TOKENS or "DECORATIVE" in upper or "NO RUNTIME PURPOSE" in upper:
        return None

    # Require substantive natural-language text (multi-word sentence) before normalizing;
    # reject arbitrary invalid uppercase enum tokens.
    if " " not in raw or len(raw) < 12:
        return None

    low = f"{raw} {card.get('concept', '')} {card.get('strategy', '')}".lower()
    stages = {s.lower() for s in _as_str_list(card.get("applicable_stages"))}

    if card.get("card_kind") == "global_workflow":
        return "L1_GLOBAL_PLANNING_STRATEGY"

    if any(
        k in low
        for k in (
            "eras",
            "undo",
            "cleanup",
            "clean up",
            "clutter",
            "stray",
            "flip",
            "mirror",
            "asymmetr",
            "verif",
            "audit",
            "inspect",
            "visibility",
            "toggle",
            "correct",
            "repair",
            "realign",
            "reposition",
            "prevent",
            "distort",
            "bleed",
            "gap",
            "flaw",
        )
    ):
        return "L3_CORRECTION_GUARD"

    if stages.intersection({"shading_wash", "color_blocking"}) or any(
        k in low
        for k in (
            "hatch",
            "shad",
            "shadow",
            "wash",
            "gradient",
            "airbrush",
            "color",
            "fill",
            "tone",
            "tonal",
            "value",
            "tint",
            "specular",
            "highlight",
            "blend",
            "lighting",
            "occlusion",
            "cel-shad",
            "cel shad",
        )
    ):
        return "L2_HATCHING_PROFILE"

    if any(
        k in low
        for k in (
            "weight",
            "taper",
            "accent",
            "contrast",
            "flick",
            "eyelash",
            "eyelid",
            "eyeliner",
            "expression",
            "gaze",
            "catchlight",
            "focal",
            "strand",
            "ink",
            "lineart",
            "line art",
            "linework",
            "contour",
            "silhouette",
            "crisp",
            "sharp",
        )
    ):
        return "L2_EXPRESSION_PROFILE"

    if any(
        k in low
        for k in (
            "proportion",
            "anatom",
            "structur",
            "construct",
            "block-in",
            "blocking",
            "guideline",
            "guide",
            "alignment",
            "symmetry",
            "perspective",
            "boundar",
            "hierarchy",
            "order",
            "balance",
            "compos",
            "prior to",
            "before ",
        )
    ):
        return "L1_PLANNING_CONSTRAINT"

    if any(
        k in low
        for k in (
            "stroke",
            "speed",
            "velocity",
            "rhythm",
            "ergonom",
            "wrist",
            "rotat",
            "zoom",
            "viewport",
            "pan",
            "navig",
            "motor",
            "curvature",
            "draft",
        )
    ):
        return "L2_STROKE_MOTOR_PROFILE"

    return "L1_RETRIEVAL_CONTEXT"


def _runtime_purpose_for_operator(operator: str) -> str:
    if operator == "VOLUMETRIC_HATCHING":
        return "L2_HATCHING_PROFILE"
    if operator == "EXPRESSIVE_STROKE":
        return "L2_EXPRESSION_PROFILE"
    return "L2_STROKE_MOTOR_PROFILE"


def compile_and_publish_deep_knowledge_graph(
    *,
    knowledge_root: str | Path,
    release_id: str,
    version: str,
    artist_id: str,
    video_path: str | Path,
    d01_result: dict[str, Any],
    d02_result: dict[str, Any],
    d03_result: dict[str, Any],
    d04_result: dict[str, Any],
    d05_result: dict[str, Any],
) -> dict[str, Any]:
    """D06: Compile linked knowledge graph + register K-C/K-E into DKH + publish immutable release."""
    source_sha256 = str(d01_result["source_sha256"])
    for stage in (d02_result, d03_result, d04_result, d05_result):
        if stage.get("source_sha256", source_sha256) != source_sha256:
            raise ValueError("Mixed source videos in D06 publication")
    if (d05_result.get("artist_id", artist_id) != artist_id
            or any(m.artist_id != artist_id for m in d05_result.get("models") or [])
            or any(c.get("artist_id", artist_id) != artist_id for c in d04_result.get("compiled_cards") or [])):
        raise ValueError("Mixed artists in D06 publication")
    if d04_result.get("status") not in (None, "COMPLETED", "SKIPPED_OFFLINE"):
        raise ValueError("Cannot publish unfinished D04 results")
    kg_path = Path(knowledge_root) / "releases" / f"knowledge_graph__{release_id}.json"
    if kg_path.exists():
        frozen = json.loads(kg_path.read_text(encoding="utf-8"))
        if frozen.get("artist_id") != artist_id or frozen.get("source_sha256") != source_sha256:
            raise ValueError("Immutable release violation: graph belongs to another source or artist")
    hub = DrawingKnowledgeHub(knowledge_root)
    short_h = hashlib.sha256(f"{artist_id}:{source_sha256}".encode()).hexdigest()[:16].upper()
    evidence_scope = analysis_key(source=source_sha256, artist=artist_id, version=version)[:16].upper()
    source_id = f"SRC_DEEP_V31_{short_h}"
    coverage = {
        "source_frames": d01_result.get("total_frames_metadata"),
        "sampled_frames": d01_result.get("frames_decoded"),
        "native_frame_span": d01_result.get("native_frame_span"),
        "frame_stride": d01_result.get("frame_stride"),
        "scan_stop_reason": d01_result.get("scan_stop_reason"),
        "dense_transitions": d02_result.get("dense_transitions"),
        "dense_transitions_available": d02_result.get("dense_transitions_available"),
        "cognitive_status": d04_result.get("status"),
        "analysis_keys": [stage.get("analysis_key") for stage in (d01_result, d02_result, d03_result, d04_result)],
    }
    evidence_scope = analysis_key(scope=evidence_scope, coverage=coverage)[:16].upper()

    hub.register_source(
        source_id=source_id,
        source_hash=source_sha256,
        rights="USER_PROVIDED_RESEARCH_VIDEO",
        locator=Path(video_path).name,
        kind="video",
        title=f"Deep V3.1 Artist Video ({artist_id})",
    )

    graph_nodes: list[dict[str, Any]] = []
    graph_edges: list[dict[str, Any]] = []
    registered_kc_ids: list[str] = []
    registered_ke_ids: list[str] = []
    rejected_items: list[dict[str, Any]] = []

    # 1. Register D04 K-C cognitive cards (unlimited count, mandatory valid runtime_purpose)
    for idx, card in enumerate(d04_result.get("compiled_cards") or [], 1):
        raw_purpose = str(card.get("runtime_purpose") or "").strip()
        purpose = _normalize_runtime_purpose(raw_purpose, card)
        if purpose is None:
            rejected_items.append({"concept": card.get("concept"), "reason": f"INVALID_RUNTIME_PURPOSE:{raw_purpose}"})
            continue

        is_global = card.get("card_kind") == "global_workflow"
        cid = f"KC_DEEP_{short_h}_GLOBAL_WORKFLOW" if is_global else f"KC_DEEP_{short_h}_{idx:03d}"
        evidence_tag = analysis_key(card=card)[:16]
        ev_id = f"EV_DEEP_V31_KC_{evidence_scope}_{idx:03d}_{evidence_tag}"
        hub.register_evidence(
            evidence_id=ev_id,
            source_id=source_id,
            span=f"artist={artist_id},purpose={purpose}",
            observation=(
                f"{card.get('concept')} ({card.get('intent_status')}, {card.get('validation_status')}, "
                f"conf={card.get('confidence')})"
            ),
        )

        conf = float(card.get("confidence", 0.75))
        status = "PROMOTED" if conf >= 0.70 else "EVIDENCE_SUPPORTED"
        card_doc: dict[str, Any] = {
            "id": cid,
            "version": version,
            "artist_id": artist_id,
            "card_kind": card.get("card_kind", "cognitive_decision"),
            "medium": "pencil",
            "status": status,
            "intent_status": card.get("intent_status", "INFERRED"),
            "epistemic_source": card.get("epistemic_source", "AI_INFERENCE"),
            "knowledge_scope": card.get("knowledge_scope", "GENERAL_THEORY"),
            "runtime_purpose": purpose,
            "concept": str(card["concept"]),
            "theory_explanation": str(card.get("theory_explanation") or ""),
            "strategy": str(card["strategy"]),
            "applicable_objects": _as_str_list(card.get("applicable_objects"), default=["head"]),
            "applicable_stages": _as_str_list(card.get("applicable_stages"), default=["lineart"]),
            "preconditions": _as_str_list(card.get("preconditions")),
            "dependencies": _as_str_list(card.get("dependencies")),
            "conflicts": _as_str_list(card.get("conflicts")),
            "counter_examples": _as_str_list(card.get("counter_examples")),
            "validation_status": card.get("validation_status", "CONSISTENT_SINGLE_VIDEO"),
            "confidence": conf,
            "evidence_ids": [ev_id],
        }
        if raw_purpose and raw_purpose != purpose:
            card_doc["runtime_purpose_rationale"] = raw_purpose
        if is_global and card.get("preferred_l1_strategy"):
            card_doc["preferred_l1_strategy"] = card["preferred_l1_strategy"]
            card_doc["drafting_order"] = list(d03_result.get("drafting_order") or [])[:16]

        md_body = (
            f"# {card_doc['concept']}\n\n"
            f"- **Artist**: `{artist_id}` | **Scope**: `{card_doc['knowledge_scope']}`\n"
            f"- **Intent**: `{card_doc['intent_status']}` | **Purpose**: `{purpose}`\n"
            f"- **Objects**: `{card_doc['applicable_objects']}` | **Stages**: `{card_doc['applicable_stages']}`\n"
            f"- **Preconditions**: `{card_doc['preconditions']}`\n\n"
            f"## Strategy\n{card_doc['strategy']}\n\n"
            f"## Theory Explanation\n{card_doc['theory_explanation']}\n"
        )
        hub.add_cognitive_card(card_doc, md_body, subdir="cognitive/artist_cases")
        registered_kc_ids.append(cid)

        graph_nodes.append({
            "id": cid,
            "kind": "K-C",
            "status": status,
            "runtime_purpose": purpose,
            "artist_id": artist_id,
            "applicable_objects": card_doc["applicable_objects"],
            "applicable_stages": card_doc["applicable_stages"],
            "preconditions": card_doc["preconditions"],
            "conflicts": card_doc["conflicts"],
            "counter_examples_count": len(card_doc["counter_examples"]),
            "epistemic_source": card_doc["epistemic_source"],
            "intent_status": card_doc["intent_status"],
            "confidence": conf,
        })
        for dep in card_doc["dependencies"]:
            graph_edges.append({"src": cid, "dst": str(dep), "relation": "depends_on"})
        for pre in card_doc["preconditions"]:
            graph_edges.append({"src": cid, "dst": str(pre), "relation": "requires_precondition"})
        for conf_ref in card_doc["conflicts"]:
            graph_edges.append({"src": cid, "dst": str(conf_ref), "relation": "conflicts_with"})

    # 2. Register D05 conditional K-E execution skills + compiled Skill IR
    for idx, m in enumerate(d05_result.get("models") or [], 1):
        purpose = _runtime_purpose_for_operator(m.operator)
        ke_status = "PROMOTED" if m.status == "PROMOTED" else "EXTRACTED"
        evidence_tag = analysis_key(model=m.model_id, samples=m.sample_count, confidence=m.confidence,
                                    uncertainty=m.uncertainty_0_1, status=m.sample_sufficiency_status,
                                    distributions=m.conditional_distributions)[:16]
        ev_id = f"EV_DEEP_V31_KE_{evidence_scope}_{idx:03d}_{evidence_tag}"
        hub.register_evidence(
            evidence_id=ev_id,
            source_id=source_id,
            span=f"artist={artist_id},stage={m.dkh_stage},obj={m.object_type}",
            observation=(
                f"{m.model_id} (n={m.sample_count}, {m.sample_sufficiency_status}, "
                f"uncertainty={m.uncertainty_0_1}, conf={m.confidence})"
            ),
        )
        obs = {
            "distillation_method": "v3_1_deep_full_seq_multi_cand_conditional",
            "algo_version": D06_GRAPH_VERSION,
            "artist_id": artist_id,
            "sample_count": m.sample_count,
            "sample_sufficiency_status": m.sample_sufficiency_status,
            "uncertainty_0_1": m.uncertainty_0_1,
            "epistemic_breakdown": m.epistemic_breakdown,
            "quantile_unit": "per_stroke_median",
            "quantile_levels": [10, 25, 50, 75, 90],
            "visible_width_observed": "width_quantiles" in m.npz_arrays,
            "visible_darkness_observed": "darkness_quantiles" in m.npz_arrays,
            "visible_orientation_observed": bool(m.conditional_distributions["direction_deg"]["n"]),
            "velocity_observed": bool((d02_result.get("direct_observations") or {}).get("velocity_observed", False)),
            "pressure_observed": None,
            "tilt_observed": None,
            "darkness_is_not_pressure": True,
            "power_law_fit": (d02_result.get("algorithmic_estimates") or {}).get("power_law_fit"),
        }
        applicable_objs = list(m.applicable_objects)
        ir_res = compile_artist_skill_ir({
            "skill_id": f"{m.model_id}__v31",
            "status": "promoted" if m.status == "PROMOTED" else "candidate",
            "operator": m.operator,
            "scope": {"region": applicable_objs[0], "medium": "pencil"},
            "trigger": {"phase": m.dkh_stage},
            "parameters": dict(m.derived_params),
            "constraints": ["preserve_target_geometry"],
            "correction_triggers": [],
            "evidence": [
                {
                    "evidence_id": ev_id,
                    "source_id": source_id,
                    "artist_id": artist_id,
                    "sample_count": m.sample_count,
                }
            ],
            "evidence_count": m.sample_count,
            "confidence": m.confidence,
        })
        if not ir_res["ok"]:
            rejected_items.append({"id": m.model_id, "reason": "INVALID_SKILL_IR", "errors": ir_res["errors"]})
            continue
        skill_ir = ir_res["compiled"]
        skill_doc = {
            "id": m.model_id,
            "version": version,
            "artist_id": artist_id,
            "medium": "pencil",
            "status": ke_status,
            "operator": m.operator,
            "runtime_purpose": purpose,
            "knowledge_scope": m.knowledge_scope,
            "applicable_objects": applicable_objs,
            "applicable_stages": [m.dkh_stage],
            "context": m.context,
            "params": dict(m.derived_params),
            "conditional_distributions": m.conditional_distributions,
            "observability": obs,
            "compiled_skill_ir": skill_ir,
            "evidence_ids": [ev_id],
        }
        hub.add_execution_skill(skill_doc, npz_arrays=m.npz_arrays)
        registered_ke_ids.append(m.model_id)

        graph_nodes.append({
            "id": m.model_id,
            "kind": "K-E",
            "status": ke_status,
            "operator": m.operator,
            "runtime_purpose": purpose,
            "artist_id": artist_id,
            "applicable_objects": applicable_objs,
            "applicable_stages": [m.dkh_stage],
            "sample_count": m.sample_count,
            "sample_sufficiency_status": m.sample_sufficiency_status,
            "uncertainty_0_1": m.uncertainty_0_1,
            "confidence": m.confidence,
        })
        # Link K-E execution skill to global workflow K-C card if present
        global_kc = f"KC_DEEP_{short_h}_GLOBAL_WORKFLOW"
        if global_kc in registered_kc_ids:
            graph_edges.append({"src": m.model_id, "dst": global_kc, "relation": "executes_under_workflow"})

    # 3. Publish immutable DKH Release (preserving all prior releases!)
    rel_manifest = hub.publish_release(
        release_id,
        include_only_promoted=True,
        members={(node["id"], version) for node in graph_nodes
                 if node.get("status") == "PROMOTED" and node["kind"] in ("K-C", "K-E")},
    )

    # 4. Save linked Knowledge Graph manifest beside release
    kg_manifest = {
        "graph_version": D06_GRAPH_VERSION,
        "coverage": coverage,
        "release_id": release_id,
        "artist_id": artist_id,
        "source_sha256": source_sha256,
        "registered_kc_count": len(registered_kc_ids),
        "registered_ke_count": len(registered_ke_ids),
        "rejected_items_count": len(rejected_items),
        "rejected_items": rejected_items,
        "nodes_count": len(graph_nodes),
        "edges_count": len(graph_edges),
        "nodes": graph_nodes,
        "edges": graph_edges,
        "workflow_graph_summary": {
            "nodes_count": d03_result.get("nodes_count", 0),
            "edges_count": d03_result.get("edges_count", 0),
            "drafting_order": d03_result.get("drafting_order", []),
            "inferred_l1_strategy": d03_result.get("inferred_l1_strategy"),
        },
    }
    if kg_path.exists():
        if json.loads(kg_path.read_text(encoding="utf-8")) != kg_manifest:
            raise ValueError("Immutable release violation: use a new graph release ID")
    else:
        publish_checkpoint(kg_path, kg_manifest)

    return {
        "release_id": release_id,
        "release_items_count": len(rel_manifest.get("items") or []),
        "release_membership": "HAS_PROMOTED_ITEMS" if rel_manifest["items"] else "NO_PROMOTED_ITEMS",
        "contribution_verified": False,
        "coverage": coverage,
        "registered_kc_ids": registered_kc_ids,
        "registered_ke_ids": registered_ke_ids,
        "rejected_items": rejected_items,
        "knowledge_graph_path": str(kg_path),
        "knowledge_graph_nodes_count": len(graph_nodes),
        "knowledge_graph_edges_count": len(graph_edges),
    }
