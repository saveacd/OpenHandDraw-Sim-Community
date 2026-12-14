"""Typed PDL guards over observations supplied by the current drawing job."""
from __future__ import annotations

import math

OBSERVATION_TYPES = {
    "object_type": str,
    "bbox_aspect": float,
    "stroke_count": int,
    "boundary_status": str,
    "has_occlusion_edges": bool,
    "mean_darkness": float,
    "mean_width_px": float,
    "has_chromatic_wash": bool,
    "has_hatching_shade": bool,
    "occlusion_role": str,
}
COMPARISONS = {"eq", "neq", "gt", "gte", "lt", "lte", "in", "exists", "range"}


def _valid_value(value, expected: type) -> bool:
    if expected in (int, float):
        return type(value) in (int, float) and math.isfinite(value)
    return type(value) is expected


def validate_condition(expr: dict, depth: int = 0) -> None:
    if depth >= 5 or not isinstance(expr, dict):
        raise ValueError("PDL condition exceeds nesting or has invalid form")
    op = expr.get("operator")
    if op in ("and", "or", "not"):
        args = expr.get("conditions")
        if (set(expr) != {"operator", "conditions"} or not isinstance(args, list)
                or not 1 <= len(args) <= (1 if op == "not" else 8)):
            raise ValueError("Invalid PDL logical operands")
        for item in args:
            validate_condition(item, depth + 1)
        return
    field = expr.get("field")
    if (not isinstance(op, str) or op not in COMPARISONS or not isinstance(field, str)
            or field not in OBSERVATION_TYPES):
        raise ValueError(f"Unsupported PDL observation or operator: {field!r}/{op!r}")
    expected = OBSERVATION_TYPES[field]
    if op == "exists" and set(expr) == {"operator", "field"}:
        return
    if set(expr) != {"operator", "field", "value"} or op == "exists":
        raise ValueError("Invalid PDL comparison fields")
    value = expr["value"]
    if op in ("in", "range"):
        if not isinstance(value, list) or not 1 <= len(value) <= 16 or not all(_valid_value(v, expected) for v in value):
            raise ValueError("Invalid PDL membership or range operands")
        if op == "range" and (expected not in (int, float) or len(value) != 2 or value[0] > value[1]):
            raise ValueError("PDL range must be an ordered numeric pair")
    elif not _valid_value(value, expected) or (op in ("gt", "gte", "lt", "lte") and expected not in (int, float)):
        raise ValueError("PDL comparison has incompatible observation type")


def evaluate_condition(expr: dict, observations: dict) -> bool | None:
    """Return None for missing evidence; negation preserves unknown values."""
    op = expr["operator"]
    if op in ("and", "or", "not"):
        results = [evaluate_condition(child, observations) for child in expr["conditions"]]
        if op == "not":
            return None if results[0] is None else not results[0]
        if op == "and":
            return False if False in results else None if None in results else True
        return True if True in results else None if None in results else False
    field = expr["field"]
    if op == "exists":
        return field in observations
    if field not in observations:
        return None
    left, right = observations[field], expr["value"]
    match op:
        case "eq": return left == right
        case "neq": return left != right
        case "gt": return left > right
        case "gte": return left >= right
        case "lt": return left < right
        case "lte": return left <= right
        case "in": return left in right
        case "range": return right[0] <= left <= right[1]
    raise ValueError(f"Invalid operator {op!r}")


def conditions_match(skill: dict, observations: dict) -> bool:
    return all(evaluate_condition(cond, observations) is True for cond in skill.get("conditions", []))
