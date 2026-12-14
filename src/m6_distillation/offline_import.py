"""Validate external skill data, enforce full PDL execution capability contracts, and materialize immutable snapshots."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import jsonschema

from src.compiler.primitive_ops import MOTOR_PROFILES
from src.contracts import (
    BUILTIN_RUNTIME_PREDICATES,
    PREDICATE_ID_RE,
    load_operation_registry,
    load_schema,
    supported_declarative_constraints,
    validate_and_partition_artist_skills,
)
from src.m4_pure_pencil_renderer import DEFAULT_BRUSH_PRESETS
from src.skill_dsl.executor import cleanup_guard_bbox
from src.skill_dsl.theory_prior_interface import DRAWING_ROLES

DRAW_OPS = {
    "DRAW_CURVE",
    "DRAW_GROUP",
    "DRAW_HATCHING_PATCH",
    "APPLY_SOFT_WASH",
    "FILL_SOLID_SHAPE",
    "RESTROKE_WEIGHT_ACCENT",
}
STRUCTURE_OPS_OBJECT_MAP = {
    "FIT_HEAD_ELLIPSOID_25D": {"head"},
    "FIT_HAND_JOINT_BLOCKS": {"hand"},
    "BUILD_HAIR_FLOW_GUIDE": {"hair_group", "hair_clump", "hair_braid"},
}
VERIFY_OPS = {"VERIFY", "CLEAN_HIGHLIGHT_OR_OVERSHOOT"}
DRAW_STEP_KEYS = {"op", "target", "motor", "brush_ref", "slot_predicate_spec", "step_kinematics"}
STRUCT_STEP_KEYS = {"op", "target", "motor", "brush_ref", "step_kinematics"}
VERIFY_STEP_KEYS = {"op", "target", "check"}
FIXED_BRUSH_OPS = {"FILL_SOLID_SHAPE", "APPLY_SOFT_WASH"}
TARGET = re.compile(r"\$object\.[a-z][a-z0-9_]{0,63}\Z")
MAX_BYTES = 2_000_000


def _reject_nonfinite(value: str):
    raise ValueError(f"Illegal JSON constant: {value}")


def _read_json(path: Path) -> tuple[bytes, dict]:
    with path.open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("Offline exchange file exceeds size limit")

    def unique(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError(f"Duplicate JSON field: {key}")
            out[key] = value
        return out

    try:
        value = json.loads(data, object_pairs_hook=unique, parse_constant=_reject_nonfinite)
    except RecursionError as exc:
        raise ValueError("Offline exchange JSON nesting too deep") from exc
    stack = [(value, 0)]
    while stack:
        node, depth = stack.pop()
        if depth > 20:
            raise ValueError("Offline exchange JSON nesting too deep")
        if isinstance(node, dict):
            stack.extend((child, depth + 1) for child in node.values())
        elif isinstance(node, list):
            stack.extend((child, depth + 1) for child in node)
    if not isinstance(value, dict):
        raise ValueError("Offline exchange root must be an object")
    return data, value


def _valid_normalized_pair(pair: Any, lo: float = 0.0, hi: float = 1.0, ordered: bool = True) -> bool:
    if not isinstance(pair, list) or len(pair) != 2:
        return False
    a, b = pair
    if type(a) not in (int, float) or type(b) not in (int, float):
        return False
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    if not (lo <= float(a) <= hi and lo <= float(b) <= hi):
        return False
    return (float(a) <= float(b)) if ordered else True


def _valid_slot_predicate_spec(spec: Any) -> bool:
    """Enforce normalized object-bbox predicates and strictly forbid fixed pixel coordinates."""
    if not isinstance(spec, dict):
        return False
    allowed = {
        "kind",
        "u_range",
        "v_range",
        "roles",
        "min_span_u",
        "min_darkness",
        "aspect_v_over_u_min",
        "flow_vec",
        "legacy_alias",
        "preferred_angle_deg",
    }
    if spec.keys() - allowed:
        return False
    if "kind" in spec and (not isinstance(spec["kind"], str) or not PREDICATE_ID_RE.fullmatch(spec["kind"])):
        return False
    if "u_range" in spec and not _valid_normalized_pair(spec["u_range"], 0.0, 1.0, ordered=True):
        return False
    if "v_range" in spec and not _valid_normalized_pair(spec["v_range"], 0.0, 1.0, ordered=True):
        return False
    if "roles" in spec:
        roles = spec["roles"]
        if not isinstance(roles, list) or not all(isinstance(r, str) and r in DRAWING_ROLES for r in roles):
            return False
    for k_num, upper in (("min_span_u", 1.5), ("min_darkness", 1.0), ("aspect_v_over_u_min", 12.0)):
        if k_num in spec:
            v = spec[k_num]
            if type(v) not in (int, float) or not math.isfinite(v) or not (0.0 <= float(v) <= upper):
                return False
    if "preferred_angle_deg" in spec:
        v = spec["preferred_angle_deg"]
        if type(v) not in (int, float) or not math.isfinite(v) or not (-360.0 <= float(v) <= 360.0):
            return False
    if "flow_vec" in spec and not _valid_normalized_pair(spec["flow_vec"], -1.0, 1.0, ordered=False):
        return False
    if "legacy_alias" in spec:
        la = spec["legacy_alias"]
        if not isinstance(la, str) or not PREDICATE_ID_RE.fullmatch(la):
            return False
    return True


def _valid_step_kinematics(kin: Any) -> bool:
    if not isinstance(kin, dict):
        return False
    allowed_kin = {
        "preferred_direction_uv",
        "entry_taper",
        "exit_taper",
        "mean_darkness",
        "preferred_angle_deg",
        "hatch_angle_deg",
        "hatch_burst_count",
    }
    if kin.keys() - allowed_kin:
        return False
    if "preferred_direction_uv" in kin and not _valid_normalized_pair(
        kin["preferred_direction_uv"], -1.0, 1.0, ordered=False
    ):
        return False
    for tk in ("entry_taper", "exit_taper"):
        if tk in kin:
            v = kin[tk]
            if type(v) not in (int, float) or not math.isfinite(v) or not (0.02 <= float(v) <= 0.50):
                return False
    if "mean_darkness" in kin:
        v = kin["mean_darkness"]
        if type(v) not in (int, float) or not math.isfinite(v) or not (0.0 <= float(v) <= 1.0):
            return False
    for ak in ("preferred_angle_deg", "hatch_angle_deg"):
        if ak in kin:
            v = kin[ak]
            if type(v) not in (int, float) or not math.isfinite(v) or not (-360.0 <= float(v) <= 360.0):
                return False
    if "hatch_burst_count" in kin:
        v = kin["hatch_burst_count"]
        if type(v) is not int or not (1 <= v <= 64):
            return False
    return True


def _violates_fixed_brush_op(step: dict[str, Any]) -> bool:
    op = step["op"]
    if op == "FILL_SOLID_SHAPE":
        return bool({"motor", "brush_ref"} & step.keys())
    if op == "APPLY_SOFT_WASH":
        if "brush_ref" in step and step["brush_ref"] != "watercolor_wash_soft":
            return True
        if "motor" in step and step["motor"] != "soft_wash_slow":
            return True
    return False


def validate_skill_execution_capability(
    skill: dict[str, Any],
    by_id: dict[str, dict[str, Any]],
    producible_predicates: set[str],
) -> dict[str, Any] | None:
    """Verify step semantics, normalized targets, brushes, motors, constraints, and satisfiable state dependencies.

    Returns `None` if executable, or a structured `capability_gap` record explaining why execution is refused.
    """
    sid = skill["skill_id"]
    otype = skill["scope"]["object_type"]
    allowed_constraints = supported_declarative_constraints()

    bad_constraints = sorted(set(skill.get("constraints", [])) - allowed_constraints)
    if bad_constraints:
        return {
            "skill_id": sid,
            "reason": "unsupported_skill_constraint",
            "unsupported_constraints": bad_constraints,
        }

    missing_reqs = sorted(set(skill.get("requires", [])) - producible_predicates)
    if missing_reqs:
        return {
            "skill_id": sid,
            "reason": "unsatisfiable_precondition",
            "missing_predicates": missing_reqs,
        }

    invalid_steps: list[str] = []
    for step in skill["steps"]:
        op = step["op"]
        if op == "CALL_SUBSKILL":
            tgt = step.get("target", "")
            if set(step) != {"op", "target"} or not tgt or tgt not in by_id:
                invalid_steps.append(op)
        elif op in STRUCTURE_OPS_OBJECT_MAP:
            if (
                step.keys() - STRUCT_STEP_KEYS
                or otype not in STRUCTURE_OPS_OBJECT_MAP[op]
                or ("target" in step and step["target"] != "$object" and not TARGET.fullmatch(step["target"]))
                or ("brush_ref" in step and step["brush_ref"] not in DEFAULT_BRUSH_PRESETS)
                or ("motor" in step and step["motor"] not in MOTOR_PROFILES)
                or ("step_kinematics" in step and not _valid_step_kinematics(step["step_kinematics"]))
            ):
                invalid_steps.append(op)
        elif op in DRAW_OPS:
            if (
                step.keys() - DRAW_STEP_KEYS
                or not TARGET.fullmatch(step.get("target", ""))
                or _violates_fixed_brush_op(step)
                or ("brush_ref" in step and step["brush_ref"] not in DEFAULT_BRUSH_PRESETS)
                or ("motor" in step and step["motor"] not in MOTOR_PROFILES)
                or ("slot_predicate_spec" in step and not _valid_slot_predicate_spec(step["slot_predicate_spec"]))
                or ("step_kinematics" in step and not _valid_step_kinematics(step["step_kinematics"]))
            ):
                invalid_steps.append(op)
        elif op in VERIFY_OPS:
            allowed_keys = VERIFY_STEP_KEYS
            if op == "CLEAN_HIGHLIGHT_OR_OVERSHOOT":
                allowed_keys = VERIFY_STEP_KEYS | {"slot_predicate_spec"}
                try:
                    cleanup_guard_bbox(step, [0., 0., 1., 1.])
                except ValueError:
                    invalid_steps.append(op)
                    continue
            if (
                step.keys() - allowed_keys
                or ("target" in step and step["target"] != "$object" and not TARGET.fullmatch(step["target"]))
                or ("check" in step and not PREDICATE_ID_RE.fullmatch(str(step["check"])))
            ):
                invalid_steps.append(op)
        else:
            invalid_steps.append(op)

    if invalid_steps:
        return {
            "skill_id": sid,
            "reason": "unsupported_execution_contract",
            "missing_ops": sorted(set(invalid_steps)),
        }
    return None


def compute_producible_predicates(skills: list[dict[str, Any]]) -> set[str]:
    reg_prims = load_operation_registry()["primitives"]
    producible = set(BUILTIN_RUNTIME_PREDICATES)
    for sk in skills:
        producible.update(sk.get("produces", []))
        for st in sk.get("steps", []):
            op = st["op"]
            if op in reg_prims:
                producible.update(reg_prims[op].get("postconditions", []))
    return producible


def import_external_skills(package: Path, exchange_manifest: Path, store: Path) -> dict:
    """Import one bounded JSON return. Files are addressed by hash and stay in LEARNED candidate state."""
    _, payload = _read_json(package)
    raw_manifest, manifest = _read_json(exchange_manifest)
    jsonschema.validate(payload, load_schema("offline_skill_return.schema.json"))
    if (
        manifest.get("bundle_kind") != "ohd_m6_offline_exchange_bundle"
        or hashlib.sha256(raw_manifest).hexdigest() != payload["exchange_sha256"]
        or manifest.get("source_mp4_sha256") != payload["source_sha256"]
    ):
        raise ValueError("Return package does not match the exported exchange manifest")
    skills = payload["artist_skills"]
    jsonschema.validate(skills, load_schema("artist_skills.schema.json"))
    if skills.get("capability_gaps"):
        raise ValueError("Capability gaps are determined by the local compiler")
    if skills.keys() - {"schema_version", "library_version", "skills", "capability_gaps"}:
        raise ValueError("Unrecognized fields in returned skill collection")
    seen = set()
    allowed_skill_keys = {
        "schema_version",
        "skill_id",
        "knowledge_layer",
        "scope",
        "requires",
        "produces",
        "conditions",
        "steps",
        "constraints",
        "fallback",
        "evidence",
        "lifecycle_state",
        "counterexamples",
    }
    for skill in skills["skills"]:
        sid = skill["skill_id"]
        if skill.keys() - allowed_skill_keys:
            raise ValueError(f"Unrecognized fields in returned skill: {sid}")
        if sid in seen:
            raise ValueError(f"Duplicate skill ID in return: {sid}")
        seen.add(sid)
        if not skill["evidence"] or any(e["source_sha256"] != payload["source_sha256"] for e in skill["evidence"]):
            raise ValueError(f"Skill {sid} has missing or mismatched source evidence")
        if any(
            (start is not None and start < 0) or (end is not None and (end < 0 or start is None or end < start))
            for start, end in ((e.get("start_ms"), e.get("end_ms")) for e in skill["evidence"])
        ):
            raise ValueError(f"Skill {sid} has invalid evidence timestamps")
        skill["lifecycle_state"] = "LEARNED"

    validated = validate_and_partition_artist_skills(skills)

    # Iteratively prune skills failing execution capability or transitive state-dependency satisfiability
    active_skills = list(validated["skills"])
    changed = True
    while changed:
        changed = False
        by_id = {sk["skill_id"]: sk for sk in active_skills}
        producible = compute_producible_predicates(active_skills)
        next_active: list[dict[str, Any]] = []
        for sk in active_skills:
            gap = validate_skill_execution_capability(sk, by_id, producible)
            if gap is not None:
                validated["capability_gaps"].append(gap)
                changed = True
            else:
                next_active.append(sk)
        active_skills = next_active

    validated["skills"] = active_skills
    validated = validate_and_partition_artist_skills(validated)
    candidates = validated["skills"]
    validated["exchange_sha256"] = payload["exchange_sha256"]
    destination, digest = write_snapshot(validated, store)

    return {
        "status": "IMPORTED_CANDIDATE",
        "snapshot": str(destination),
        "sha256": digest,
        "candidate_count": len(candidates),
        "capability_gaps": validated["capability_gaps"],
    }


def write_snapshot(document: dict, store: Path) -> tuple[Path, str]:
    """Store one canonical JSON snapshot without overwriting another writer."""
    canonical = json.dumps(document, sort_keys=True, allow_nan=False, ensure_ascii=False).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    store.mkdir(parents=True, exist_ok=True)
    destination = store / f"{digest}.json"
    with tempfile.NamedTemporaryFile(dir=store, delete=False) as file:
        file.write(canonical)
        temp_path = Path(file.name)
    try:
        try:
            os.link(temp_path, destination)
        except FileExistsError:
            if destination.is_symlink() or destination.read_bytes() != canonical:
                raise ValueError("Content-addressed snapshot has been altered") from None
    finally:
        temp_path.unlink()
    return destination, digest
