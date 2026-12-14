"""P03 & R2 Section 25: Drawing Contract, Calibrated MetricSpec, PDL Type System & HDA Authority."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

AUTHORITY_LEVELS = {"REQUIRED", "CONSTRAINED", "PREFERRED", "DELEGATED", "FORBIDDEN"}

# Calibrated MetricSpec registry (LLM selects metric + profile; NEVER invents arbitrary decimals!)
METRIC_SPECS: dict[str, dict[str, Any]] = {
    "contour_f1": {
        "version": "1.0",
        "unit": "ratio_0_1",
        "direction": "higher_better",
        "empty_mask_policy": "UNKNOWN",
        "profiles": {
            "calibrated_eye": {"min_threshold": 0.72, "provenance": "dev_set_eye_calibration_v2"},
            "calibrated_hair": {"min_threshold": 0.68, "provenance": "dev_set_hair_calibration_v2"},
            "calibrated_general": {"min_threshold": 0.65, "provenance": "dev_set_general_calibration_v2"},
        },
    },
    "foreground_mae": {
        "version": "1.0",
        "unit": "darkness_l1_0_1",
        "direction": "lower_better",
        "empty_mask_policy": "UNKNOWN",
        "profiles": {
            "calibrated_eye": {"max_threshold": 0.16, "provenance": "dev_set_eye_calibration_v2"},
            "calibrated_hair": {"max_threshold": 0.18, "provenance": "dev_set_hair_calibration_v2"},
            "calibrated_general": {"max_threshold": 0.22, "provenance": "dev_set_general_calibration_v2"},
        },
    },
    "highlight_spill": {
        "version": "1.0",
        "unit": "ratio_0_1",
        "direction": "lower_better",
        "empty_mask_policy": "UNKNOWN",
        "profiles": {
            "strict_specular": {"max_threshold": 0.08, "provenance": "highlight_guard_calibration_v2"},
        },
    },
    "coverage_ratio": {
        "version": "1.0",
        "unit": "ratio_0_1",
        "direction": "higher_better",
        "empty_mask_policy": "UNKNOWN",
        "profiles": {
            "calibrated_draft": {"min_threshold": 0.05, "provenance": "draft_stage_calibration_v2"},
            "calibrated_lineart": {"min_threshold": 0.30, "provenance": "lineart_stage_calibration_v2"},
            "calibrated_shading": {"min_threshold": 0.20, "provenance": "shading_stage_calibration_v2"},
        },
    },
}

# Risk / cognitive intent -> registered constraint & correction trigger mapping
RISK_TO_CONTRACT_MAP: dict[str, dict[str, Any]] = {
    "preserve_eye_expression": {
        "constraint_op": "preserve_reference_curvature",
        "metric": ("contour_f1", "calibrated_eye"),
        "trigger": {"predicate": "low_contour_f1", "action": "LOCAL_STRUCTURE_REFIT", "max_retries": 2},
    },
    "protect_highlights": {
        "constraint_op": "protect_mask",
        "metric": ("highlight_spill", "strict_specular"),
        "trigger": {"predicate": "highlight_overflow", "action": "LOCAL_HIGHLIGHT_LIFT", "max_retries": 2},
    },
    "avoid_muddy_darks": {
        "constraint_op": "cap_relative_darkness",
        "metric": ("foreground_mae", "calibrated_general"),
        "trigger": {"predicate": "excess_darkness", "action": "LOCAL_TONE_CORRECTION", "max_retries": 2},
    },
    "respect_occlusion": {
        "constraint_op": "clip_by_verified_occluders",
        "metric": ("coverage_ratio", "calibrated_lineart"),
        "trigger": {"predicate": "occlusion_bleed", "action": "CLIP_AND_RECHECK", "max_retries": 1},
    },
    "avoid_fragmented_hatching": {
        "constraint_op": "enforce_grouped_hatching",
        "metric": ("coverage_ratio", "calibrated_shading"),
        "trigger": {"predicate": "low_stroke_continuity", "action": "SWITCH_VOLUMETRIC_HATCHING", "max_retries": 2},
    },
}


def resolve_calibrated_metric(metric_name: str, profile_name: str) -> tuple[dict[str, Any] | None, str]:
    spec = METRIC_SPECS.get(metric_name)
    if spec is None:
        return None, f"UNKNOWN_METRIC:{metric_name}"
    prof = spec["profiles"].get(profile_name)
    if prof is None:
        return None, f"UNCALIBRATED_PROFILE:{metric_name}:{profile_name}"
    return {
        "metric": metric_name,
        "version": spec["version"],
        "unit": spec["unit"],
        "direction": spec["direction"],
        "profile": profile_name,
        **prof,
    }, "OK"


@dataclass
class ConflictRecord:
    conflict_id: str
    task_id: str
    region_id: str
    plan_revision: int
    state_revision: int
    knowledge_release_id: str
    decision_a: dict[str, Any]
    decision_b: dict[str, Any]
    conflicting_constraint: str
    chosen: str
    rejected: str
    reason: str
    escalated_to_l1: bool = False
    patch_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
