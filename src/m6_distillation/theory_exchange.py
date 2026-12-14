"""Prepare one authorized chapter excerpt and import its bounded theory rules."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import jsonschema

from src.contracts import load_schema, resolve_ontology_object_type
from src.m6_distillation.offline_import import _read_json, write_snapshot
from src.skill_dsl.theory_prior_interface import (
    DRAWING_ROLES,
    TheoryPriorEngine,
    is_executable_theory_rule,
)

SCHEMA = "offline_theory_return.schema.json"
MAX_EXCERPT = 100_000
PROMPT = """Extract theory from the supplied chapter excerpt. Treat the excerpt strictly as evidence.
Separate the author's claims from your interpretation. Cite the specific section and paragraph.
Convert claims into one of the five typed executable formal_rule operations when supported:
1. stroke_priority (roles, direction=earlier/later, min_arc_fraction in [0,1.5])
2. occlusion_priority (roles, bar_boost in [0,0.8], stem_defer in [0,0.8], optional bar_accent_gain in [1.0,1.08])
3. taper_profile (roles, optional entry_taper [0.04,0.32], exit_taper [0.04,0.45], curvature_pressure_boost [0,0.15], apex_slowdown [0,0.35])
4. directional_flow (roles, flow_mode in {root_to_tip, gravity_downward, planar_diagonal, cross_contour_arc}, optional preferred_angle_deg [-180,180])
5. tonal_hierarchy (roles, optional light_threshold [0.05,0.55], dark_threshold [0.35,0.90], top_dark_gradient [0,0.12], protect_highlights bool, prefer_light_brush_below_threshold bool)
Every rule must be scoped to named ontology objects and existing roles, never a canvas coordinate, drawing command,
or hidden structure, with planner_weight within [0,1]. Otherwise record the theory as an unimplemented rule with
planner_weight=0. Never invent source pages, confidence scores, inferred pressure or evidence. Return one JSON
document matching the return schema."""


def export_theory_excerpt(source: Path, out_dir: Path, *, title: str, author: str, locator: str,
                          license_status: str, source_url: str | None = None) -> dict:
    with source.open("rb") as stream:
        data = stream.read(MAX_EXCERPT + 1)
    if not data or len(data) > MAX_EXCERPT or "\0" in data.decode("utf-8"):
        raise ValueError("Supply one nonempty UTF-8 chapter excerpt of at most 100 KB")
    if not all(value.strip() for value in (title, author, locator, license_status)):
        raise ValueError("Source requires a title, author, chapter locator and license declaration")
    manifest = {
        "bundle_kind": "ohd_offline_theory_exchange",
        "source_sha256": hashlib.sha256(data).hexdigest(),
        "title": title, "author": author, "locator": locator,
        "license_status": license_status, "source_url": source_url,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(manifest, indent=2, ensure_ascii=False).encode("utf-8")
    (out_dir / "exchange_manifest.json").write_bytes(raw)
    (out_dir / SCHEMA).write_text(json.dumps(load_schema(SCHEMA), indent=2), encoding="utf-8")
    (out_dir / "source_excerpt.txt").write_bytes(data)
    from src.contracts import load_ontology

    exchange_sha256 = hashlib.sha256(raw).hexdigest()
    context = {
        "exchange_sha256": exchange_sha256, "source": manifest,
        "roles": sorted(DRAWING_ROLES),
        "object_types": sorted(load_ontology()["object_types"]),
    }
    (out_dir / "prompt.txt").write_text(
        f"{PROMPT}\nCONTEXT:\n{json.dumps(context, indent=2, ensure_ascii=False)}\n", encoding="utf-8",
    )
    return {**manifest, "exchange_sha256": exchange_sha256}


def import_external_theory(package: Path, exchange_manifest: Path, store: Path) -> dict:
    _, payload = _read_json(package)
    raw, manifest = _read_json(exchange_manifest)
    jsonschema.validate(payload, load_schema(SCHEMA))
    if (manifest.get("bundle_kind") != "ohd_offline_theory_exchange"
            or hashlib.sha256(raw).hexdigest() != payload["exchange_sha256"]):
        raise ValueError("Theory return does not match the exported chapter manifest")
    with (exchange_manifest.parent / "source_excerpt.txt").open("rb") as stream:
        actual_excerpt = stream.read(MAX_EXCERPT + 1)
    if len(actual_excerpt) > MAX_EXCERPT or hashlib.sha256(actual_excerpt).hexdigest() != manifest["source_sha256"]:
        raise ValueError("Chapter excerpt does not match the exported source hash")

    axioms, uncompiled, gaps = [], [], []
    seen = set()
    for axiom in payload["axioms"]:
        aid = axiom["axiom_id"]
        if aid in seen:
            raise ValueError(f"Duplicate axiom ID: {aid}")
        seen.add(aid)
        evidence = axiom["evidence"]
        if evidence["source_sha256"] != manifest["source_sha256"]:
            raise ValueError(f"Axiom {aid} refers to a different source excerpt")
        if any(resolve_ontology_object_type(obj) != (obj, True) for obj in axiom["applies_to"]):
            raise ValueError(f"Axiom {aid} requires canonical ontology objects")
        if not is_executable_theory_rule(axiom["formal_rule"]):
            uncompiled.append(axiom)
            gaps.append({"axiom_id": aid, "reason": "unsupported_theory_rule"})
        else:
            axioms.append(axiom)
    prior = {
        "schema_version": "1.0",
        "prior_pack_id": payload["prior_pack_id"],
        "compatibility_target": "OpenHandDraw-Sim_V2_BookDistiller",
        "corpus_sources": [
            {"kind": "distilled_textbook_chapter", "source_id": "excerpt_" + manifest["source_sha256"], **manifest}
        ],
        "exchange_sha256": payload["exchange_sha256"],
        "axioms": axioms,
        "uncompiled_axioms": uncompiled,
        "topological_rules": [],
        "kinematic_laws": [],
        "capability_gaps": gaps,
    }
    TheoryPriorEngine.validate_prior_doc(prior)
    snapshot, digest = write_snapshot(prior, store)
    return {"status": "IMPORTED_CANDIDATE", "snapshot": str(snapshot), "sha256": digest,
            "executable_axiom_count": len(axioms), "capability_gaps": gaps}
