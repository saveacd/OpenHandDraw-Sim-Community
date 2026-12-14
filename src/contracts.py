"""Unified Data Contract, Ontology & Semantic Validator (Spec Section 4, 4.1, 4.2, P2).

Enforces:
1. Draft 2020-12 JSON Schema validation for all IRs
2. Finite numerical check (rejects NaN / +/-Inf anywhere in JSON trees)
3. Ontology type & alias resolution; routes unknown labels into `unresolved_semantics`
4. Strict DAG acyclicity & reference existence on Drawing Plan, Artwork Scene Graph, and Skills
5. Whitelisted Operation Registry, declarative constraint, state predicate (`requires` / `produces`),
   and cross-stage subskill verification on Artist Skill IR (routes unsupported capabilities to `capability_gaps`)
6. Promotion guard: forbids promoting empty-evidence candidate skills to VALIDATED/PUBLISHED
"""

from __future__ import annotations

import json
import math
import re
import sys
import sysconfig
from functools import lru_cache
from pathlib import Path
from typing import Any

import jsonschema
import networkx as nx

REPO_ROOT = Path(__file__).resolve().parents[1]


def resolve_data_dir(subdir: str) -> Path:
    """Locate packaged data dirs (schemas/, configs/) in source checkouts, venv wheels, and pip --target installs."""
    candidates: list[Path] = [
        REPO_ROOT / subdir,
        REPO_ROOT / "share" / "openhanddraw-sim" / subdir,
        Path(sys.prefix) / "share" / "openhanddraw-sim" / subdir,
        Path(sysconfig.get_path("data") or sys.prefix) / "share" / "openhanddraw-sim" / subdir,
    ]
    for entry in sys.path:
        if entry:
            candidates.append(Path(entry) / "share" / "openhanddraw-sim" / subdir)
    for cand in candidates:
        try:
            if cand.is_dir():
                return cand
        except OSError:
            continue
    return REPO_ROOT / subdir


SCHEMAS_DIR = resolve_data_dir("schemas")
CONFIGS_DIR = resolve_data_dir("configs")

PREDICATE_ID_RE = re.compile(r"[a-z][a-z0-9_]{1,63}\Z")
VALID_SKILL_STAGES = {
    "structure_draft",
    "lineart",
    "shading_wash",
    "shading",
    "refinement",
    "multi_stage",
    "any",
}
BUILTIN_RUNTIME_PREDICATES = {
    "canvas_initialized",
    "layer_selected",
    "structure_draft_ready",
    "head_structure_ready",
    "hand_structure_ready",
    "hair_flow_ready",
    "lineart_boundary_ready",
    "stroke_committed",
    "group_committed",
    "shading_committed",
    "fill_committed",
    "wash_committed",
    "region_verified",
    "accent_reinforced",
    "highlight_cleaned",
}
RESERVED_POSTCONDITION_OP = {
    "head_structure_ready": "FIT_HEAD_ELLIPSOID_25D",
    "hand_structure_ready": "FIT_HAND_JOINT_BLOCKS",
    "hair_flow_ready": "BUILD_HAIR_FLOW_GUIDE",
    "highlight_cleaned": "CLEAN_HIGHLIGHT_OR_OVERSHOOT",
}


class ContractValidationError(ValueError):
    """Raised when an IR violates JSON Schema or semantic invariants."""


@lru_cache(maxsize=32)
def load_schema(schema_filename: str) -> dict[str, Any]:
    path = SCHEMAS_DIR / schema_filename
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=4)
def load_ontology() -> dict[str, Any]:
    return json.loads((CONFIGS_DIR / "painting_ontology.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=4)
def load_operation_registry() -> dict[str, Any]:
    return json.loads((CONFIGS_DIR / "operation_registry.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=4)
def load_skill_constraints() -> dict[str, Any]:
    return json.loads((CONFIGS_DIR / "skill_constraints.json").read_text(encoding="utf-8"))


def supported_declarative_constraints() -> set[str]:
    return set(load_skill_constraints().get("supported_declarative_constraints", []))


def assert_all_numbers_finite(node: Any, path: str = "$") -> None:
    if isinstance(node, float):
        if not math.isfinite(node):
            raise ContractValidationError(f"Non-finite float ({node}) at {path}")
    elif isinstance(node, dict):
        for k, v in node.items():
            assert_all_numbers_finite(v, f"{path}.{k}")
    elif isinstance(node, list):
        for idx, v in enumerate(node):
            assert_all_numbers_finite(v, f"{path}[{idx}]")


def resolve_ontology_object_type(raw_type: str) -> tuple[str | None, bool]:
    """Return (canonical_type, is_resolved). Unknown types return (None, False) instead of guessing."""
    ont = load_ontology()
    known = ont["object_types"]
    if raw_type in known:
        return raw_type, True
    mapped = ont.get("alias_map", {}).get(raw_type)
    if mapped and mapped in known:
        return mapped, True
    return None, False


def normalize_and_validate_artwork_ir(ir: dict[str, Any]) -> dict[str, Any]:
    assert_all_numbers_finite(ir)
    schema = load_schema("artwork_ir.schema.json")
    try:
        jsonschema.validate(instance=ir, schema=schema)
    except jsonschema.ValidationError as exc:
        raise ContractValidationError(f"Artwork IR schema error: {exc.message}") from exc

    cw = ir["canvas"]["width_px"]
    ch = ir["canvas"]["height_px"]
    resolved_objs: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = list(ir.get("unresolved_semantics", []))

    seen_ids: set[str] = set()
    for obj in ir["objects"]:
        oid = obj["object_id"]
        if oid in seen_ids:
            raise ContractValidationError(f"Duplicate object_id in Artwork IR: {oid}")
        seen_ids.add(oid)
        bx, by, bw, bh = obj["bbox_xywh"]
        if bw < 0 or bh < 0 or bx > cw or by > ch:
            raise ContractValidationError(f"Invalid bbox_xywh {obj['bbox_xywh']} for {oid}")

        canonical, ok = resolve_ontology_object_type(obj["object_type"])
        if not ok:
            unresolved.append(
                {
                    "object_id": oid,
                    "raw_object_type": obj["object_type"],
                    "bbox_xywh": obj["bbox_xywh"],
                    "reason": "unknown_ontology_type",
                }
            )
        else:
            updated = dict(obj)
            updated["object_type"] = canonical
            resolved_objs.append(updated)

    # Check parent & occlusion graph acyclicity and reference integrity
    valid_ids = {o["object_id"] for o in resolved_objs}
    parent_g = nx.DiGraph()
    occ_g = nx.DiGraph()
    for oid in valid_ids:
        parent_g.add_node(oid)
        occ_g.add_node(oid)

    for obj in resolved_objs:
        oid = obj["object_id"]
        pid = obj.get("parent_id")
        if pid is not None:
            if pid not in valid_ids:
                raise ContractValidationError(f"Missing parent_id '{pid}' referenced by '{oid}'")
            parent_g.add_edge(pid, oid)
        for occluder in obj.get("occluded_by", []):
            if occluder not in valid_ids:
                raise ContractValidationError(f"Missing occluder '{occluder}' referenced by '{oid}'")
            occ_g.add_edge(occluder, oid)

    if not nx.is_directed_acyclic_graph(parent_g):
        raise ContractValidationError("Artwork IR parent_id hierarchy contains a cycle")
    if not nx.is_directed_acyclic_graph(occ_g):
        raise ContractValidationError("Artwork IR occluded_by relation contains a cycle")

    out = dict(ir)
    out["objects"] = resolved_objs
    out["unresolved_semantics"] = unresolved
    return out


def validate_stroke_graph_ir(
    stroke_graph: dict[str, Any],
    artwork_ir: dict[str, Any] | None = None,
) -> None:
    assert_all_numbers_finite(stroke_graph)
    schema = load_schema("stroke_graph.schema.json")
    try:
        jsonschema.validate(instance=stroke_graph, schema=schema)
    except jsonschema.ValidationError as exc:
        raise ContractValidationError(f"Stroke Graph IR schema error: {exc.message}") from exc

    valid_obj_ids = (
        {o["object_id"] for o in artwork_ir["objects"]} if artwork_ir is not None else None
    )
    seen_strokes: set[str] = set()
    for prim in stroke_graph["primitives"]:
        sid = prim["stroke_id"]
        if sid in seen_strokes:
            raise ContractValidationError(f"Duplicate stroke_id: {sid}")
        seen_strokes.add(sid)
        if valid_obj_ids is not None and prim["object_id"] not in valid_obj_ids:
            raise ContractValidationError(
                f"Stroke '{sid}' references unknown object_id '{prim['object_id']}'"
            )
        pts = prim.get("points_xy", [])
        if prim["primitive_type"] in ("CurveStroke", "VariableWidthStroke") and len(pts) < 2:
            raise ContractValidationError(f"Stroke '{sid}' must contain at least 2 points")
        if "widths_px" in prim and pts and len(prim["widths_px"]) != len(pts):
            raise ContractValidationError(f"Stroke '{sid}' widths_px length mismatch")


def validate_drawing_plan_ir(plan: dict[str, Any]) -> None:
    assert_all_numbers_finite(plan)
    schema = load_schema("drawing_plan.schema.json")
    try:
        jsonschema.validate(instance=plan, schema=schema)
    except jsonschema.ValidationError as exc:
        raise ContractValidationError(f"Drawing Plan IR schema error: {exc.message}") from exc

    cw = plan["canvas"]["width_px"]
    ch = plan["canvas"]["height_px"]
    dep_g = nx.DiGraph()
    seen_ids: set[str] = set()

    for act in plan["actions"]:
        aid = act["action_id"]
        if aid in seen_ids:
            raise ContractValidationError(f"Duplicate action_id in Drawing Plan: {aid}")
        seen_ids.add(aid)
        dep_g.add_node(aid)

    for act in plan["actions"]:
        aid = act["action_id"]
        for req in act["requires"]:
            if req not in seen_ids:
                raise ContractValidationError(f"Action '{aid}' depends on non-existent action '{req}'")
            dep_g.add_edge(req, aid)

        pts = act.get("points") or []
        prev_t = -1.0
        for p in pts:
            if not (-32.0 <= p["x"] <= cw + 32.0 and -32.0 <= p["y"] <= ch + 32.0):
                raise ContractValidationError(
                    f"Action '{aid}' point ({p['x']}, {p['y']}) out of canvas bounds ({cw}x{ch})"
                )
            if p["t_ms"] < prev_t:
                raise ContractValidationError(f"Action '{aid}' has non-monotonic timestamp {p['t_ms']} < {prev_t}")
            prev_t = p["t_ms"]

    if not nx.is_directed_acyclic_graph(dep_g):
        raise ContractValidationError("Drawing Plan IR dependency graph contains a cycle")


def _transitive_ops_for_skill(sid: str, by_id: dict[str, dict[str, Any]], call_graph: nx.DiGraph) -> set[str]:
    ops: set[str] = set()
    visited = {sid} | nx.descendants(call_graph, sid)
    for node_id in visited:
        sk = by_id.get(node_id)
        if sk:
            ops.update(st["op"] for st in sk.get("steps", []))
    return ops


def validate_and_partition_artist_skills(skill_doc: dict[str, Any]) -> dict[str, Any]:
    """Validate Artist Skill IR; partition skills with unsupported ops, stages, constraints, or state deps into capability_gaps."""
    assert_all_numbers_finite(skill_doc)
    schema = load_schema("artist_skills.schema.json")
    try:
        jsonschema.validate(instance=skill_doc, schema=schema)
    except jsonschema.ValidationError as exc:
        raise ContractValidationError(f"Artist Skill IR schema error: {exc.message}") from exc

    reg_ops = set(load_operation_registry()["primitives"].keys()) | {"CALL_SUBSKILL"}
    allowed_constraints = supported_declarative_constraints()
    from src.skill_dsl.conditions import validate_condition

    depth_limit = load_skill_constraints()["security"]["max_subskill_call_depth"]
    seen_skill_ids: set[str] = set()

    valid_skills: list[dict[str, Any]] = []
    gaps: list[dict[str, Any]] = list(skill_doc.get("capability_gaps", []))
    call_graph = nx.DiGraph()

    for sk in skill_doc["skills"]:
        sid = sk["skill_id"]
        if sid in seen_skill_ids:
            raise ContractValidationError(f"Duplicate skill ID: {sid}")
        seen_skill_ids.add(sid)

        canonical_obj, ok = resolve_ontology_object_type(sk["scope"]["object_type"])
        if not ok:
            gaps.append(
                {
                    "skill_id": sid,
                    "reason": "unregistered_scope_object_type",
                    "missing_type": sk["scope"]["object_type"],
                }
            )
            continue

        stage_val = sk["scope"].get("stage", "")
        if stage_val not in VALID_SKILL_STAGES:
            gaps.append(
                {
                    "skill_id": sid,
                    "reason": "unsupported_skill_stage",
                    "stage": stage_val,
                }
            )
            continue

        # Enforce promotion evidence rule (Spec Section 7.3 & 7.8)
        if sk["lifecycle_state"] in ("VALIDATED", "PUBLISHED") and len(sk["evidence"]) == 0:
            raise ContractValidationError(
                f"Skill '{sid}' cannot be {sk['lifecycle_state']} with empty evidence"
            )

        for pred in list(sk.get("requires", [])) + list(sk.get("produces", [])):
            if not isinstance(pred, str) or not PREDICATE_ID_RE.fullmatch(pred):
                raise ContractValidationError(f"Skill {sid}: invalid state predicate identifier {pred!r}")

        if set(sk.get("requires", [])) & set(sk.get("produces", [])):
            gaps.append(
                {
                    "skill_id": sid,
                    "reason": "cyclic_predicate_dependency",
                    "predicates": sorted(set(sk.get("requires", [])) & set(sk.get("produces", []))),
                }
            )
            continue

        unsupported_c = sorted(set(sk.get("constraints", [])) - allowed_constraints)
        if unsupported_c:
            gaps.append(
                {
                    "skill_id": sid,
                    "reason": "unsupported_skill_constraint",
                    "unsupported_constraints": unsupported_c,
                }
            )
            continue

        try:
            for cond in sk.get("conditions", []):
                validate_condition(cond)
        except ValueError as exc:
            raise ContractValidationError(f"Skill {sid}: {exc}") from exc

        # Check all step operations against Operation Registry
        missing_ops = [step["op"] for step in sk["steps"] if step["op"] not in reg_ops]
        if missing_ops:
            gaps.append(
                {
                    "skill_id": sid,
                    "reason": "unregistered_primitive_operations",
                    "missing_ops": missing_ops,
                }
            )
            continue

        sk_clean = dict(sk)
        sk_clean["scope"] = dict(sk["scope"])
        sk_clean["scope"]["object_type"] = canonical_obj
        valid_skills.append(sk_clean)
        call_graph.add_node(sid)
        for step in sk_clean["steps"]:
            if step["op"] == "CALL_SUBSKILL":
                sub_target = step.get("target", "")
                call_graph.add_edge(sid, sub_target)

    if not nx.is_directed_acyclic_graph(call_graph):
        raise ContractValidationError("Artist Skill IR CALL_SUBSKILL graph contains recursive cycle")

    if call_graph.number_of_nodes() > 0 and nx.dag_longest_path_length(call_graph) > depth_limit:
        raise ContractValidationError("Artist Skill IR exceeds subskill call depth")

    by_id = {sk["skill_id"]: sk for sk in valid_skills}
    for sid in reversed(list(nx.topological_sort(call_graph))):
        parent = by_id.get(sid)
        if parent is None:
            continue
        missing = sorted(
            child
            for child in call_graph.successors(sid)
            if child not in by_id or by_id[child]["scope"]["object_type"] != parent["scope"]["object_type"]
        )
        if missing:
            gaps.append(
                {"skill_id": sid, "reason": "unavailable_or_incompatible_subskills", "subskill_ids": missing}
            )
            del by_id[sid]

    # Verify reserved postconditions in `produces` are backed by concrete primitive invocation
    for sid in list(by_id.keys()):
        sk = by_id[sid]
        trans_ops = _transitive_ops_for_skill(sid, by_id, call_graph)
        unbacked = [
            pred
            for pred in sk.get("produces", [])
            if pred in RESERVED_POSTCONDITION_OP and RESERVED_POSTCONDITION_OP[pred] not in trans_ops
        ]
        if unbacked:
            gaps.append(
                {
                    "skill_id": sid,
                    "reason": "unbacked_produced_predicate",
                    "unbacked_predicates": sorted(unbacked),
                }
            )
            del by_id[sid]

    # Verify cross-skill custom state dependency graph is acyclic
    pred_producers: dict[str, list[str]] = {}
    for sid, sk in by_id.items():
        for pred in sk.get("produces", []):
            pred_producers.setdefault(pred, []).append(sid)
    state_dep_g = nx.DiGraph()
    for sid, sk in by_id.items():
        state_dep_g.add_node(sid)
        for req in sk.get("requires", []):
            if req not in BUILTIN_RUNTIME_PREDICATES:
                for prod_sid in pred_producers.get(req, []):
                    state_dep_g.add_edge(prod_sid, sid)
    if not nx.is_directed_acyclic_graph(state_dep_g):
        cyclic_nodes = {n for comp in nx.strongly_connected_components(state_dep_g) if len(comp) > 1 for n in comp}
        for c_sid in sorted(cyclic_nodes):
            gaps.append({"skill_id": c_sid, "reason": "cyclic_predicate_dependency"})
            by_id.pop(c_sid, None)

    out = dict(skill_doc)
    out["skills"] = [sk for sk in valid_skills if sk["skill_id"] in by_id]
    out["capability_gaps"] = gaps
    return out


def validate_qa_report(report: dict[str, Any]) -> None:
    assert_all_numbers_finite(report)
    schema = load_schema("qa_report.schema.json")
    try:
        jsonschema.validate(instance=report, schema=schema)
    except jsonschema.ValidationError as exc:
        raise ContractValidationError(f"QA Report schema error: {exc.message}") from exc
