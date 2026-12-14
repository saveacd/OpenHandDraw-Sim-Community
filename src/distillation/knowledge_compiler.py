"""Ch. 8: Strongly-Typed Artist Skill IR Compiler (`src/distillation/knowledge_compiler.py`).

Validates Artist Skill IR objects before execution:
  - Required schema & types
  - Operator existence against real implemented R2 operators (never marks unimplemented ops OK!)
  - Parameter units & numeric bounds
  - Evidence provenance non-empty for promoted/validated skills
  - Explicit deterministic fallback & structured error reporting
"""
from __future__ import annotations

from typing import Any

IMPLEMENTED_R2_OPERATORS: frozenset[str] = frozenset({
    "MOTOR_BIOMECHANICS",
    "EXPRESSIVE_STROKE",
    "CONTOUR_REFINEMENT",
    "VOLUMETRIC_HATCHING",
    "RHYTHMIC_SEQUENCE",
    "DRAW_CURVE",
    "DRAW_HATCHING_PATCH",
    "ERASER_CORRECT",
})

VALID_SKILL_STATUSES: frozenset[str] = frozenset({
    "hypothesis",
    "candidate",
    "promoted",
    "deprecated",
    "rejected",
})

PARAMETER_BOUNDS: dict[str, tuple[float, float]] = {
    "entry_taper": (0.0, 0.45),
    "exit_taper": (0.0, 0.45),
    "apex_slowdown": (1.0, 1.8),
    "corner_split_deg": (35.0, 155.0),
    "burst_size": (1.0, 20.0),
    "burst_pause_ms": (0.0, 1200.0),
    "spacing_px": (1.5, 40.0),
    "accent_passes": (0.0, 3.0),
    "min_darkness_gate": (0.10, 0.90),
    "power_law_beta": (0.0, 1.2),
    "power_law_k": (0.01, 5000.0),
}


def compile_artist_skill_ir(skill_ir: dict[str, Any]) -> dict[str, Any]:
    """Strictly validate and compile an Artist Skill IR dictionary into executable L2/L3 bindings."""
    errors: list[dict[str, Any]] = []
    if not isinstance(skill_ir, dict):
        return {"ok": False, "errors": [{"code": "INVALID_TYPE", "message": "skill_ir must be a dict"}], "compiled": None}

    for req_key in ("skill_id", "status", "scope", "trigger", "operator", "parameters"):
        if req_key not in skill_ir:
            errors.append({"code": "MISSING_FIELD", "field": req_key, "message": f"Missing required field: {req_key}"})

    status = str(skill_ir.get("status", ""))
    if status not in VALID_SKILL_STATUSES:
        errors.append({"code": "INVALID_STATUS", "field": "status", "value": status})

    operator = str(skill_ir.get("operator", ""))
    if operator not in IMPLEMENTED_R2_OPERATORS:
        errors.append({
            "code": "UNIMPLEMENTED_OPERATOR",
            "field": "operator",
            "operator": operator,
            "supported_operators": sorted(IMPLEMENTED_R2_OPERATORS),
        })

    def nonempty(value: Any) -> bool:
        return isinstance(value, str) and bool(value.strip())

    if not nonempty(skill_ir.get("skill_id")):
        errors.append({"code": "INVALID_SKILL_ID", "field": "skill_id"})
    trigger = skill_ir.get("trigger")
    if not isinstance(trigger, dict) or not nonempty(trigger.get("phase")):
        errors.append({"code": "INVALID_TRIGGER", "field": "trigger"})
    for field in ("constraints", "correction_triggers"):
        if field in skill_ir and not isinstance(skill_ir[field], list):
            errors.append({"code": "INVALID_TYPE", "field": field})
    scope = skill_ir.get("scope")
    if not isinstance(scope, dict) or not nonempty(scope.get("region")) or not nonempty(scope.get("medium")):
        errors.append({"code": "INVALID_SCOPE", "field": "scope", "message": "scope must include region and medium"})

    params = skill_ir.get("parameters")
    compiled_params: dict[str, Any] = {}
    if not isinstance(params, dict):
        errors.append({"code": "INVALID_PARAMETERS", "field": "parameters"})
    else:
        for pk, pv in params.items():
            if pk in PARAMETER_BOUNDS:
                if not isinstance(pv, (int, float)) or isinstance(pv, bool):
                    errors.append({"code": "INVALID_PARAM_TYPE", "param": pk, "value": pv})
                    continue
                lo, hi = PARAMETER_BOUNDS[pk]
                if not (lo <= pv <= hi):
                    errors.append({"code": "PARAM_OUT_OF_RANGE", "param": pk, "value": pv, "bounds": [lo, hi]})
                    continue
                if pk in {"burst_size", "accent_passes"} and int(pv) != pv:
                    errors.append({"code": "INVALID_COUNT", "param": pk, "value": pv})
                    continue
            compiled_params[pk] = pv

    evidence = skill_ir.get("evidence", [])
    if not isinstance(evidence, list) or any(
        not (nonempty(item) or (isinstance(item, dict) and any(
            nonempty(item.get(key)) for key in ("source", "source_id", "evidence_id")
        ))) for item in evidence
    ):
        errors.append({"code": "INVALID_PROVENANCE", "field": "evidence"})
    if status == "promoted" and not evidence:
        errors.append({"code": "MISSING_PROVENANCE", "field": "evidence", "message": "Promoted skill requires evidence provenance"})

    if errors:
        return {"ok": False, "errors": errors, "compiled": None}

    return {
        "ok": True,
        "errors": [],
        "compiled": {
            "skill_id": str(skill_ir["skill_id"]),
            "status": status,
            "operator": operator,
            "scope": dict(scope),
            "trigger": dict(skill_ir.get("trigger") or {}),
            "parameters": compiled_params,
            "constraints": list(skill_ir.get("constraints") or []),
            "correction_triggers": list(skill_ir.get("correction_triggers") or []),
            "evidence_count": len(evidence),
            "confidence": skill_ir.get("confidence"),
        },
    }
