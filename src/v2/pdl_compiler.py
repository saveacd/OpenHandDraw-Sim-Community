"""P04 & R2 Section 25: PDL Strict Semantic Compiler & HDA Authority/Conflict Arbiter (`src/v2/pdl_compiler.py`).

Enforces:
- Schema, type, unit, range, and code-injection rejection (INVALID_SCHEMA)
- VAM (region_id, revision, image_hash) strict binding (STALE_REGION / IMAGE_HASH_MISMATCH)
- Registered capability & live handler_active verification (CAPABILITY_GAP; zero silent fallback)
- Calibrated MetricSpec verification (no LLM-invented decimals)
- Acyclic DAG check + HDA authority conflict arbitration (ConflictRecord)
- Deterministic executable IR with 0 pre-generated final strokes
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from typing import Any

from src.v2.contracts_v2 import AUTHORITY_LEVELS, RISK_TO_CONTRACT_MAP, ConflictRecord, resolve_calibrated_metric
from src.v2.vam import VisualAnchorMap

FORBIDDEN_CODE_PATTERNS = re.compile(r"(__import__|eval\s*\(|exec\s*\(|os\.system|subprocess|rm\s+-rf|;\s*sh\b)", re.IGNORECASE)

DEFAULT_CAPABILITY_REGISTRY: dict[str, dict[str, Any]] = {
    "FIT_HEAD_ELLIPSOID_25D": {"version": "2.0", "handler_active": True, "backends": ["cpu", "krita"], "param_ranges": {"mean_darkness": [0.05, 0.6]}},
    "BUILD_HAIR_FLOW_GUIDE": {"version": "2.0", "handler_active": True, "backends": ["cpu", "krita"], "param_ranges": {"preferred_angle_deg": [-360.0, 360.0], "mean_darkness": [0.05, 0.6]}},
    "FIT_HAND_JOINT_BLOCKS": {"version": "2.0", "handler_active": True, "backends": ["cpu", "krita"], "param_ranges": {"mean_darkness": [0.05, 0.6]}},
    "DRAW_CURVE": {"version": "2.0", "handler_active": True, "backends": ["cpu", "krita"], "param_ranges": {"entry_taper": [0.0, 1.0], "exit_taper": [0.0, 1.0], "apex_slowdown": [0.5, 4.0]}},
    "DRAW_GROUP": {"version": "2.0", "handler_active": True, "backends": ["cpu", "krita"], "param_ranges": {"mean_darkness": [0.05, 1.0]}},
    "DRAW_HATCHING_PATCH": {"version": "2.0", "handler_active": True, "backends": ["cpu", "krita"], "param_ranges": {"hatch_burst_count": [1, 16], "hatch_angle_deg": [-360.0, 360.0]}},
    "RESTROKE_WEIGHT_ACCENT": {"version": "2.0", "handler_active": True, "backends": ["cpu", "krita"], "param_ranges": {"mean_darkness": [0.2, 1.0]}},
    "CLEAN_HIGHLIGHT_OR_OVERSHOOT": {"version": "2.0", "handler_active": True, "backends": ["cpu", "krita"], "param_ranges": {}},
    "MOTOR_BIOMECHANICS": {"version": "2.0", "handler_active": True, "backends": ["cpu", "krita"], "param_ranges": {"apex_slowdown": [0.5, 4.0], "corner_split_deg": [25.0, 120.0]}},
    "EXPRESSIVE_STROKE": {"version": "2.0", "handler_active": True, "backends": ["cpu", "krita"], "param_ranges": {"entry_taper": [0.0, 1.0], "exit_taper": [0.0, 1.0], "feibai_threshold": [0.0, 0.5]}},
    "CONTOUR_REFINEMENT": {"version": "2.0", "handler_active": True, "backends": ["cpu", "krita"], "param_ranges": {"accent_passes": [0, 3]}},
    "VOLUMETRIC_HATCHING": {"version": "2.0", "handler_active": True, "backends": ["cpu", "krita"], "param_ranges": {"burst_size": [2, 10], "spacing_px": [2.0, 16.0]}},
    "RHYTHMIC_SEQUENCE": {"version": "2.0", "handler_active": True, "backends": ["cpu", "krita"], "param_ranges": {"burst_pause_ms": [0.0, 1200.0]}},
}

AUTHORITY_RANK = {"FORBIDDEN": 5, "REQUIRED": 4, "CONSTRAINED": 3, "PREFERRED": 2, "DELEGATED": 1}


def _check_code_injection(obj: Any) -> str | None:
    if isinstance(obj, str):
        if FORBIDDEN_CODE_PATTERNS.search(obj):
            return f"FORBIDDEN_CODE_PATTERN:{obj[:60]}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            err = _check_code_injection(k) or _check_code_injection(v)
            if err:
                return err
    elif isinstance(obj, list):
        for item in obj:
            err = _check_code_injection(item)
            if err:
                return err
    return None


def arbitrate_runtime_conflict(
    *,
    conflict_id: str,
    task_id: str,
    region_id: str,
    plan_revision: int,
    state_revision: int,
    knowledge_release_id: str,
    decision_a: dict[str, Any],
    decision_b: dict[str, Any],
    conflicting_constraint: str,
) -> tuple[str, ConflictRecord]:
    """HDA conflict arbiter: hard safety/reference fidelity > REQUIRED > CONSTRAINED > PREFERRED > DELEGATED."""
    auth_a = str(decision_a.get("authority", "PREFERRED"))
    auth_b = str(decision_b.get("authority", "PREFERRED"))
    if auth_a not in AUTHORITY_LEVELS or auth_b not in AUTHORITY_LEVELS:
        rec = ConflictRecord(
            conflict_id=conflict_id, task_id=task_id, region_id=region_id,
            plan_revision=plan_revision, state_revision=state_revision, knowledge_release_id=knowledge_release_id,
            decision_a=decision_a, decision_b=decision_b, conflicting_constraint=conflicting_constraint,
            chosen="NONE", rejected="BOTH", reason="UNKNOWN_AUTHORITY_LEVEL", escalated_to_l1=True,
        )
        return "REJECT_UNKNOWN_AUTHORITY", rec

    # Hard safety / reference fidelity veto
    if decision_a.get("is_hard_safety_or_fidelity"):
        winner, loser, reason, esc = "A", "B", "HARD_SAFETY_OR_FIDELITY_VETO", False
    elif decision_b.get("is_hard_safety_or_fidelity"):
        winner, loser, reason, esc = "B", "A", "HARD_SAFETY_OR_FIDELITY_VETO", False
    elif {auth_a, auth_b} == {"REQUIRED", "FORBIDDEN"}:
        winner, loser, reason, esc = "CONFLICT_HALT", "BOTH", "UNSAT_REQUIRED_VS_FORBIDDEN", True
    elif AUTHORITY_RANK[auth_a] >= AUTHORITY_RANK[auth_b]:
        winner, loser, reason, esc = "A", "B", f"HIGHER_AUTHORITY:{auth_a}>={auth_b}", False
    else:
        winner, loser, reason, esc = "B", "A", f"HIGHER_AUTHORITY:{auth_b}>{auth_a}", False

    rec = ConflictRecord(
        conflict_id=conflict_id, task_id=task_id, region_id=region_id,
        plan_revision=plan_revision, state_revision=state_revision, knowledge_release_id=knowledge_release_id,
        decision_a=decision_a, decision_b=decision_b, conflicting_constraint=conflicting_constraint,
        chosen=winner, rejected=loser, reason=reason, escalated_to_l1=esc,
    )
    return winner, rec


def _bind_priority(task, contract, region, hub, release, backend):
    """Bind one explicit, release-pinned rule to the task and its measured geometry."""
    from src.skill_dsl.theory_prior_interface import is_executable_theory_rule

    key = task.get("book_card_id", task.get("priority_card_id"))
    stage = task.get("stage")
    roles = {"lineart": {"primary_contour", "secondary_detail"},
             "shading_wash": {"solid_fill", "hatching_shade", "color_wash"}}.get(stage)
    strategy = task.get("strategy")
    refs = strategy.get("knowledge_refs") if isinstance(strategy, dict) else None
    retrieved = contract.get("retrieved_kc_ids")
    if (not roles or not region or not hub or not release or contract.get("knowledge_release_id") != release
            or not isinstance(key, str) or not key or not isinstance(refs, list) or key not in refs
            or not isinstance(retrieved, list) or key not in retrieved or task.get("authority") == "FORBIDDEN"
            or backend not in ("cpu", "krita")):
        return None

    def resolve(channel, ident):
        hits = hub.search("", channel=channel, card_id=ident, release_id=release, limit=2)
        if len(hits) != 1:
            return None
        hit = hits[0]
        doc = hit["card"]
        if (doc.get("id") != ident or doc.get("version") != hit["version"]
                or doc.get("status") != "PROMOTED" or doc.get("medium") != "pencil"
                or not isinstance(doc.get("applicable_objects"), list)
                or region.semantic_type not in doc["applicable_objects"]
                or not isinstance(doc.get("applicable_stages"), list) or stage not in doc["applicable_stages"]):
            return None
        return doc, dict(id=ident, version=hit["version"], sha256=hit["content_hash"])

    kc = resolve("K-C", key)
    links = kc[0].get("execution_refs") if kc else None
    if not isinstance(links, list) or len(links) != 1 or not isinstance(links[0], str):
        return None
    ke = resolve("K-E", links[0])
    if not ke:
        return None
    doc, identity = ke
    rule, weight = doc.get("params"), doc.get("planner_weight")
    obs = doc.get("observability")
    if (not isinstance(rule, dict) or rule.get("op") != doc.get("operator")
            or not is_executable_theory_rule(rule)
            or not roles.intersection(rule["roles"]) or type(weight) not in (float, int) or not 0 < weight <= 1
            or not isinstance(obs, dict) or obs.get("source") != "book_axiom"
            or kc[0].get("artist_id") != doc.get("artist_id")):
        return None
    if "priority_card_id" in task and rule["op"] in {"taper_profile", "tonal_hierarchy"}:
        return None
    if rule["op"] == "taper_profile":
        skills = [s.get("id") for s in task["skills"]]
        if stage != "lineart" or not any(k in skills for k in ("DRAW_CURVE", "EXPRESSIVE_STROKE")):
            return None
        if "apex_slowdown" in rule and not any(k in skills for k in ("DRAW_CURVE", "MOTOR_BIOMECHANICS")):
            return None
    if rule["op"] == "tonal_hierarchy" and rule.get("light_threshold", .3) >= rule.get("dark_threshold", .56):
        return None
    return dict(kc=kc[1], ke=identity, release=release, medium="pencil", backend=backend,
                object_type=region.semantic_type, stage=stage, rule=rule, weight=weight)


def compile_drawing_contract(
    contract: dict[str, Any],
    vam: VisualAnchorMap,
    *,
    capability_registry: dict[str, dict[str, Any]] | None = None,
    backend: str = "cpu",
    objective_hub=None,
    enable_priority_rules: bool = False,
    objective_release: str | None = None,
) -> dict[str, Any]:
    """Compile L1 Drawing Contract into deterministic executable IR or return explicit structured diagnostics."""
    caps = capability_registry if capability_registry is not None else DEFAULT_CAPABILITY_REGISTRY
    diagnostics: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []

    def _fail(code: str, msg: str, *, task_id: str | None = None, region_id: str | None = None, missing_op: str | None = None, alts: list[str] | None = None) -> None:
        diagnostics.append({
            "code": code,
            "message": msg,
            "task_id": task_id,
            "region_id": region_id,
            "missing_operator": missing_op,
            "alternatives": alts or [],
            "retryable": code in ("CAPABILITY_GAP", "STALE_REGION", "UNSAT_CONSTRAINT"),
        })

    # 1. Code injection & top-level schema check
    inj = _check_code_injection(contract)
    if inj:
        _fail("INVALID_SCHEMA", inj)
        return {"ok": False, "diagnostics": diagnostics, "conflicts": conflicts, "ir": None}

    for req in ("schema_version", "plan_id", "reference_hash", "vam_revision", "tasks"):
        if req not in contract:
            _fail("INVALID_SCHEMA", f"Missing required field: {req}")
    if diagnostics:
        return {"ok": False, "diagnostics": diagnostics, "conflicts": conflicts, "ir": None}

    # 2. VAM hash & revision check
    if contract["reference_hash"] != vam.manifest.image_hash:
        _fail("IMAGE_HASH_MISMATCH", f"Expected {vam.manifest.image_hash}, got {contract['reference_hash']}")
    if contract["vam_revision"] != vam.revision:
        _fail("STALE_REGION", f"VAM revision mismatch: expected {vam.revision}, got {contract['vam_revision']}")

    binding_hash = contract.get("vam_binding_hash")
    if binding_hash is not None and binding_hash != vam.binding_hash():
        _fail("STALE_REGION", "VAM spatial binding hash differs from the drawing contract")
    priority = contract.get("priority_region_ids", [])
    if (not isinstance(priority, list) or any(not isinstance(rid, str) or rid not in vam.regions for rid in priority)
            or len(priority) != len(set(priority))):
        _fail("STALE_REGION", "Invalid VAM priority regions")
    tasks = contract.get("tasks") or []
    if not isinstance(tasks, list) or not tasks or any(not isinstance(t, dict) for t in tasks):
        _fail("INVALID_SCHEMA", "Contract must contain drawing task objects")
        return {"ok": False, "diagnostics": diagnostics, "conflicts": conflicts, "ir": None}

    task_ids = {str(t.get("id", "")) for t in tasks}
    if len(task_ids) != len(tasks):
        _fail("INVALID_SCHEMA", "Duplicate task IDs")
    compiled_tasks: list[dict[str, Any]] = []
    adj: dict[str, list[str]] = {}

    for t in tasks:
        tid = str(t.get("id") or "")
        if not tid:
            _fail("INVALID_SCHEMA", "Task missing id")
            continue
        if "pregenerated_strokes" in t and t["pregenerated_strokes"]:
            _fail("INVALID_SCHEMA", "Static pregenerated_strokes forbidden in V2 PDL", task_id=tid)
            continue

        # Authority check
        auth = str(t.get("authority", "PREFERRED"))
        if auth not in AUTHORITY_LEVELS:
            _fail("INVALID_SCHEMA", f"Unknown authority: {auth}", task_id=tid)

        # Region binding check
        rrefs = t.get("region_refs") or []
        if not isinstance(rrefs, list) or len(rrefs) != 1 or not isinstance(rrefs[0], dict):
            _fail("CAPABILITY_GAP", "Task requires exactly one region", task_id=tid)
            continue
        if t.get("stage") not in {"structure_draft", "lineart", "shading_wash", "repair"}:
            _fail("INVALID_SCHEMA", "Invalid task stage", task_id=tid)
        for rr in rrefs:
            rid = str(rr.get("id", ""))
            rrev = rr.get("revision")
            if rid not in vam.regions:
                _fail("STALE_REGION", f"Region {rid} not in VAM", task_id=tid, region_id=rid)
            elif rrev != vam.regions[rid].revision:
                _fail("STALE_REGION", f"Region {rid} revision {rrev} != {vam.regions[rid].revision}", task_id=tid, region_id=rid)
            elif vam.regions[rid].semantic_type == "UNKNOWN_RESIDUAL" and t.get("stage") not in {"lineart", "shading_wash"}:
                _fail("CAPABILITY_GAP", f"UNKNOWN_RESIDUAL region {rid} only supports lineart or shading_wash (not {t.get('stage')})", task_id=tid, region_id=rid)

        # Dependency validation
        deps = t.get("depends_on", [])
        if not isinstance(deps, list) or any(not isinstance(dep, str) for dep in deps):
            _fail("INVALID_SCHEMA", "Task dependencies must be a list of IDs", task_id=tid)
            continue
        for d in deps:
            if d not in task_ids:
                _fail("INVALID_SCHEMA", f"Unknown dependency {d}", task_id=tid)
        adj[tid] = deps

        # Skills / capability / handler_active / parameter range validation
        skills = t.get("skills") or []
        if not isinstance(skills, list) or not skills or any(not isinstance(sk, dict) for sk in skills):
            _fail("INVALID_SCHEMA", "Task must specify drawing skill objects", task_id=tid)
            continue
        if len({str(sk.get("id")) for sk in skills}) != len(skills):
            _fail("INVALID_SCHEMA", "Duplicate skill operators", task_id=tid)
        for sk in skills:
            op = str(sk.get("id", ""))
            cap = caps.get(op)
            if cap is None:
                _fail("CAPABILITY_GAP", f"Unknown operator: {op}", task_id=tid, missing_op=op, alts=["DRAW_CURVE", "DRAW_GROUP", "VOLUMETRIC_HATCHING"])
                continue
            if not cap.get("handler_active", False):
                _fail("CAPABILITY_GAP", f"Operator handler disabled: {op}", task_id=tid, missing_op=op, alts=["DRAW_CURVE"])
                continue
            if backend not in cap.get("backends", []):
                _fail("CAPABILITY_GAP", f"Operator {op} unsupported on backend {backend}", task_id=tid, missing_op=op)
                continue
            p_ranges = cap.get("param_ranges") or {}
            params = sk.get("params", {})
            if not isinstance(params, dict):
                _fail("INVALID_SCHEMA", f"Skill parameters must be an object for {op}", task_id=tid)
                continue
            for pk, pv in params.items():
                if pk not in p_ranges:
                    _fail("CAPABILITY_GAP", f"Unsupported parameter {pk} for {op}", task_id=tid)
                else:
                    lo, hi = p_ranges[pk]
                    if type(pv) not in (int, float):
                        _fail("INVALID_SCHEMA", f"Non-numeric param {pk} for {op}", task_id=tid)
                    elif not lo <= pv <= hi:
                        _fail("INVALID_SCHEMA", f"Param {pk} out of range [{lo}, {hi}] for {op}", task_id=tid)
                    elif pk in {"burst_size", "accent_passes", "hatch_burst_count"} and int(pv) != pv:
                        _fail("INVALID_SCHEMA", f"Param {pk} must be an integer for {op}", task_id=tid)

        priority_binding = None
        if "priority_binding" in t:
            _fail("INVALID_SCHEMA", "Priority evidence is compiler-owned", task_id=tid)
        if "priority_card_id" in t or "book_card_id" in t:
            if enable_priority_rules and not ("priority_card_id" in t and "book_card_id" in t):
                priority_binding = _bind_priority(t, contract, vam.regions.get(rid), objective_hub,
                                                  objective_release, backend)
            if not priority_binding:
                _fail("CAPABILITY_GAP", "Disabled or unsupported priority card binding", task_id=tid)

        objective_evidence = []
        if "objective_evidence" in t:
            _fail("INVALID_SCHEMA", "Objective evidence is compiler-owned", task_id=tid)
        if "stage_objective" in t:
            objective = t["stage_objective"]
            expected = {"lineart": "preserve_separation", "shading_wash": "balance_tone"}.get(str(t.get("stage")))
            strategy = t.get("strategy")
            refs = strategy.get("knowledge_refs") if isinstance(strategy, dict) else None
            retrieved = contract.get("retrieved_kc_ids")
            if not expected or objective != expected:
                _fail("INVALID_SCHEMA", "Unsupported objective for stage", task_id=tid)
            elif (not isinstance(refs, list) or not refs or not isinstance(retrieved, list)
                  or any(not isinstance(k, str) or not k or k not in retrieved for k in refs)):
                _fail("INVALID_SCHEMA", "Stage objective lacks retrieved knowledge references", task_id=tid)

            elif (not objective_release or objective_hub is None or
                  contract.get("knowledge_release_id") != objective_release or rid not in vam.regions):
                _fail("INVALID_SCHEMA", "Stage objective requires the active knowledge release", task_id=tid)
            else:
                for key in dict.fromkeys(refs):
                    hits = objective_hub.search("", card_id=key, channel="K-C", release_id=objective_release,
                                                object_type=vam.regions[rid].semantic_type, stage=t["stage"], limit=2)
                    if len(hits) != 1 or hits[0]["id"] != key:
                        _fail("INVALID_SCHEMA", "Missing, ambiguous or inapplicable stage evidence", task_id=tid)
                        break
                    hit = hits[0]
                    objective_evidence.append({"id": key, "version": hit["version"], "sha256": hit["content_hash"]})

        # Calibrated MetricSpec validation
        calibrated_metrics: list[dict[str, Any]] = []
        evaluation = t.get("local_evaluation", [])
        if not isinstance(evaluation, list) or any(not isinstance(le, dict) for le in evaluation):
            _fail("INVALID_SCHEMA", "Local evaluation must be a list of metric objects", task_id=tid)
            continue
        for le in evaluation:
            if "threshold" in le:
                _fail("INVALID_SCHEMA", "Arbitrary LLM numeric threshold forbidden; use calibrated profile", task_id=tid)
                continue
            m_spec, m_st = resolve_calibrated_metric(str(le.get("metric", "")), str(le.get("profile", "")))
            if m_spec is None:
                _fail("INVALID_SCHEMA", m_st, task_id=tid)
            else:
                calibrated_metrics.append(m_spec)

        # Static REQUIRED vs FORBIDDEN constraint conflict detection
        constraints = t.get("constraints", {})
        if not isinstance(constraints, dict):
            _fail("INVALID_SCHEMA", "Constraints must be an object", task_id=tid)
            continue
        hard_c = constraints.get("hard", [])
        soft_c = constraints.get("soft", [])
        if any(not isinstance(items, list) or any(not isinstance(c, dict) for c in items)
               for items in (hard_c, soft_c)):
            _fail("INVALID_SCHEMA", "Constraints must be lists of objects", task_id=tid)
            continue
        supported = {"protect_mask", "clip_by_verified_occluders", "cap_relative_darkness"}
        target_rid = str(rrefs[0]["id"]) if rrefs and isinstance(rrefs[0], dict) else ""
        target_reg = vam.regions.get(target_rid)
        for constraint in hard_c:
            op = constraint.get("op")
            if not isinstance(op, str):
                _fail("INVALID_SCHEMA", "Hard constraint must name an operator", task_id=tid)
            elif op not in supported:
                _fail("CAPABILITY_GAP", f"Unsupported hard constraint {op}", task_id=tid)
            if constraint.get("authority", "REQUIRED") not in ("REQUIRED", "FORBIDDEN"):
                _fail("INVALID_SCHEMA", "Hard constraint authority must be REQUIRED or FORBIDDEN", task_id=tid)
            elif constraint.get("authority") == "FORBIDDEN" and op in supported:
                _fail("HARD_CONFLICT", f"Safety hard constraint {op} cannot have FORBIDDEN authority", task_id=tid)
            bbox = constraint.get("bbox_xywh")
            if bbox is not None:
                if (op != "protect_mask" or not isinstance(bbox, list)
                        or len(bbox) != 4 or any(type(v) not in (int, float) for v in bbox)
                        or not (bbox[0] >= 0 and bbox[1] >= 0 and bbox[2] > 0 and bbox[3] > 0
                                and bbox[0] + bbox[2] <= vam.manifest.width
                                and bbox[1] + bbox[3] <= vam.manifest.height)):
                    _fail("INVALID_SCHEMA", "Invalid protected document rectangle", task_id=tid)
                elif target_reg is not None and constraint.get("authority", "REQUIRED") == "REQUIRED":
                    rx, ry, rw, rh = target_reg.bbox
                    ix0 = max(float(bbox[0]), float(rx))
                    iy0 = max(float(bbox[1]), float(ry))
                    ix1 = min(float(bbox[0]) + float(bbox[2]), float(rx) + float(rw))
                    iy1 = min(float(bbox[1]) + float(bbox[3]), float(ry) + float(rh))
                    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
                    reg_area = max(1.0, float(rw) * float(rh))
                    if inter / reg_area >= 0.85:
                        _fail(
                            "UNSAT_CONSTRAINT",
                            f"protect_mask covers {inter / reg_area:.0%} of task target region {target_rid}; restrict protect_mask to a sub-region highlight bbox",
                            task_id=tid,
                            region_id=target_rid,
                        )
        for constraint in soft_c:
            sop = constraint.get("op")
            if not isinstance(sop, str) or not sop.strip():
                _fail("INVALID_SCHEMA", "Soft constraint must name a non-empty operator", task_id=tid)
        registered_triggers = {(risk["trigger"]["predicate"], risk["trigger"]["action"]) for risk in RISK_TO_CONTRACT_MAP.values()}
        triggers = t.get("correction_triggers", [])
        if not isinstance(triggers, list):
            _fail("INVALID_SCHEMA", "Correction triggers must be a list", task_id=tid)
        else:
            for trigger in triggers:
                if (not isinstance(trigger, dict)
                        or (str(trigger.get("predicate")), str(trigger.get("action"))) not in registered_triggers
                        or type(trigger.get("max_retries")) is not int
                        or not 0 <= trigger["max_retries"] <= 3):
                    _fail("CAPABILITY_GAP", "Unknown or unbounded correction trigger", task_id=tid)
        ops_req = {str(c.get("op")) for c in hard_c if c.get("authority", "REQUIRED") == "REQUIRED"}
        ops_forb = {str(c.get("op")) for c in hard_c if c.get("authority") == "FORBIDDEN"}
        overlap = ops_req & ops_forb
        if overlap:
            for ov_op in sorted(overlap):
                _, crec = arbitrate_runtime_conflict(
                    conflict_id=f"CF_{tid}_{ov_op}",
                    task_id=tid,
                    region_id=str(rrefs[0]["id"]) if rrefs else "unknown",
                    plan_revision=int(contract.get("plan_revision", 1)),
                    state_revision=0,
                    knowledge_release_id=str(contract.get("knowledge_release_id", "none")),
                    decision_a={"op": ov_op, "authority": "REQUIRED"},
                    decision_b={"op": ov_op, "authority": "FORBIDDEN"},
                    conflicting_constraint=str(ov_op),
                )
                conflicts.append(crec.to_dict())
                _fail("UNSAT_CONSTRAINT", f"Conflicting REQUIRED & FORBIDDEN on {ov_op}", task_id=tid)

        compiled_tasks.append({
            **copy.deepcopy(t),
            "calibrated_metrics": calibrated_metrics,
            **({"priority_binding": priority_binding} if priority_binding else {}),
            **({"objective_evidence": objective_evidence} if objective_evidence else {}),
        })

    # Compile only explicit coordination. No inferred anatomical precedence.
    coordination = {}
    if "coordination" in contract and not diagnostics:
        spec = contract["coordination"]
        by_id = {str(t["id"]): t for t in compiled_tasks}
        ids = spec.get("anchor_task_ids") if isinstance(spec, dict) else None
        if (not isinstance(ids, list) or len(ids) < 2 or set(spec) != {"mode", "anchor_task_ids"}
                or spec["mode"] not in ("anchors_first", "focal_cycle")
                or any(not isinstance(i, str) or i not in by_id or by_id[i]["stage"] != "lineart"
                       or by_id[i].get("authority") == "FORBIDDEN" for i in ids)):
            _fail("INVALID_SCHEMA", "Coordination requires multiple usable lineart anchors and a known mode")
        else:
            anchors = {by_id[i]["region_refs"][0]["id"]: i for i in ids}
            if len(anchors) != len(ids):
                _fail("INVALID_SCHEMA", "Coordination anchors must bind distinct regions")
            else:
                coordination = {"coordination": copy.deepcopy(spec)}
                for task in compiled_tasks:
                    rid = task["region_refs"][0]["id"]
                    if task["stage"] == "shading_wash" and rid in anchors:
                        required = ids if spec["mode"] == "anchors_first" else [anchors[rid]]
                        tid = str(task["id"])
                        adj[tid] = list(dict.fromkeys([*adj[tid], *required]))
                        task["depends_on"] = list(adj[tid])

    # 5. DAG cycle detection
    vis: dict[str, int] = {}

    def _has_cycle(u: str) -> bool:
        vis[u] = 1
        for v in adj.get(u, []):
            if vis.get(v, 0) == 1:
                return True
            if vis.get(v, 0) == 0 and _has_cycle(v):
                return True
        vis[u] = 2
        return False

    for tid in sorted(adj.keys()):
        if vis.get(tid, 0) == 0 and _has_cycle(tid):
            _fail("UNSAT_CONSTRAINT", f"Dependency cycle involving {tid}", task_id=tid)
            break

    if diagnostics:
        return {"ok": False, "diagnostics": diagnostics, "conflicts": conflicts, "ir": None}

    ir_payload = {
        "schema_version": "2.0-ir",
        "plan_id": contract["plan_id"],
        "plan_revision": int(contract.get("plan_revision", 1)),
        "reference_hash": vam.manifest.image_hash,
        "vam_revision": vam.revision,
        "knowledge_release_id": contract.get("knowledge_release_id"),
        "strategy_selected": contract.get("strategy_selected", "structure_draft_first"),
        "priority_region_ids": priority,
        **coordination,
        "pregenerated_strokes": 0,
        "tasks": compiled_tasks,
    }
    plan_hash = hashlib.sha256(json.dumps(ir_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    ir_payload["plan_hash"] = plan_hash
    return {"ok": True, "diagnostics": [], "conflicts": conflicts, "ir": ir_payload}
