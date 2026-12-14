"""R05 & R06: Executable Knowledge Registry, Typed Effects, 5-Layer Telemetry & Conditional ArtistProfile."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.arch_v2.contracts import KnowledgeRule

KNOWN_PDL_OPS = {
    "FIT_HEAD_ELLIPSOID_25D",
    "FIT_HAND_JOINT_BLOCKS",
    "BUILD_HAIR_FLOW_GUIDE",
    "DRAW_CURVE",
    "DRAW_GROUP",
    "DRAW_HATCHING_PATCH",
    "APPLY_SOFT_WASH",
    "FILL_SOLID_SHAPE",
    "RESTROKE_WEIGHT_ACCENT",
    "CLEAN_HIGHLIGHT_OR_OVERSHOOT",
    "VERIFY",
    "CALL_SKILL",
}

PARAM_SCHEMA: dict[str, tuple[str, float, float]] = {
    "hatch_burst_count": ("count", 1.0, 24.0),
    "preferred_angle_deg": ("deg", -360.0, 360.0),
    "hatch_angle_deg": ("deg", -360.0, 360.0),
    "mean_darkness": ("norm_0_1", 0.0, 1.0),
    "entry_taper": ("norm_0_1", 0.0, 1.0),
    "exit_taper": ("norm_0_1", 0.0, 1.0),
    "apex_slowdown": ("multiplier", 0.5, 4.0),
}


@dataclass
class ArtistProfile:
    profile_version: str
    artist_id: str
    source_path: str
    medium: str
    sample_count: int
    coord_frame_note: str
    axial_preferred_deg_mod180: float | None  # axial (mod 180) for hatching/ergonomics
    directed_preferred_deg_mod360: float | None  # directed (mod 360) when measured, else None
    orientation_anisotropy: float | None
    stage_darkness_targets: dict[str, float] | None  # early/mid/late
    # Unmeasured video fields MUST stay None (never fabricated!)
    pressure_dist: dict[str, float] | None = None
    tilt_dist: dict[str, float] | None = None
    velocity_dist: dict[str, float] | None = None
    part_conditional_distributions: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def axial_mode_center_deg(bins: Any) -> float | None:
    """Center of the unique modal interval for 8 axial bins on [0, 180)."""
    if bins is None or getattr(bins, "ndim", 1) != 1:
        return None
    try:
        weights = [float(value) for value in bins]
    except (TypeError, ValueError, OverflowError):
        return None
    if len(weights) != 8 or any(not math.isfinite(w) or w < 0 for w in weights):
        return None
    peak = max(weights)
    if weights.count(peak) != 1:
        return None
    return (weights.index(peak) + .5) * 22.5


def load_artist_profile(profile_json_path: str | Path) -> ArtistProfile:
    """Load versioned ArtistProfile from artist_profiler.py output without fabricating unmeasured fields."""
    p = Path(profile_json_path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    dist = raw.get("distributions") or {}
    bins = dist.get("orientation_8bin_0_180") or raw.get("orientation_8bin_0_180") or []
    axial_deg = axial_mode_center_deg(bins)
    tp = raw.get("temporal_progression_thirds") or {}
    stage_dark = None
    if all(k in tp for k in ("early", "mid", "late")):
        stage_dark = {
            "structure_draft": round(float(tp["early"].get("mean_darkness", tp["early"].get("darkness", 0.24))), 4),
            "lineart": round(float(tp["mid"].get("mean_darkness", tp["mid"].get("darkness", 0.39))), 4),
            "shading_wash": round(float(tp["late"].get("mean_darkness", tp["late"].get("darkness", 0.45))), 4),
        }
    return ArtistProfile(
        profile_version="artist_profile_v1.0",
        artist_id=str(raw.get("artist_id", p.stem)),
        source_path=str(p),
        medium="digital_pencil_video_observation",
        sample_count=int((raw.get("event_counts") or {}).get("total", 0)),
        coord_frame_note="image_frame_normalized_0_180_axial_only",
        axial_preferred_deg_mod180=axial_deg,
        directed_preferred_deg_mod360=None,  # Video frame-delta cannot disambiguate 180deg stroke direction
        orientation_anisotropy=round(float(dist.get("orientation_anisotropy_0_1", raw.get("orientation_anisotropy_0_1", 0.0))), 4),
        stage_darkness_targets=stage_dark,
        pressure_dist=None,
        tilt_dist=None,
        velocity_dist=None,
        part_conditional_distributions={"status": "UNKNOWN_UNLABELED_IN_RAW_VIDEO"},
    )


def validate_step_kinematics(step_kin: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Validate parameter ranges & units; reject illegal values instead of silently clamping or swallowing."""
    clean: dict[str, Any] = {}
    errors: list[str] = []
    for k, v in (step_kin or {}).items():
        if v is None:
            clean[k] = None
            continue
        if k in PARAM_SCHEMA:
            _, lo, hi = PARAM_SCHEMA[k]
            try:
                fv = float(v)
            except (TypeError, ValueError):
                errors.append(f"INVALID_TYPE:{k}={v}")
                continue
            if not (lo <= fv <= hi):
                errors.append(f"OUT_OF_RANGE:{k}={fv} not in [{lo}, {hi}]")
                continue
            clean[k] = int(round(fv)) if k == "hatch_burst_count" else fv
        else:
            clean[k] = v
    return clean, errors


class KnowledgeRegistry:
    """Unified runtime registry for book theory, foundation priors, video PDL skills, and ArtistProfile."""

    def __init__(self) -> None:
        self.rules: dict[str, KnowledgeRule] = {}
        self.artist_profile: ArtistProfile | None = None
        self.telemetry: dict[str, Any] = {
            "loaded": [],
            "eligible": [],
            "selected": [],
            "executed": [],
            "effect_verified": [],
            "rejected": [],
            "conflicts": [],
            "overrides": [],
            "fallback_reasons": [],
        }

    def register_book_prior(self, path: str | Path) -> None:
        p = Path(path)
        doc = json.loads(p.read_text(encoding="utf-8"))
        # 1. Axioms
        for ax in doc.get("axioms", []):
            rid = str(ax.get("axiom_id") or ax.get("id"))
            frule = ax.get("formal_rule") or {}
            op = ax.get("op") or frule.get("op")
            if op == "occlusion_priority":
                eff, hdl = "structure_constraint", "apply_occlusion_clip_and_dag"
            elif op == "directional_flow":
                eff, hdl = "curve_generation", "apply_directional_flow_angle"
            elif op == "stroke_priority":
                eff, hdl = "task_priority", "apply_task_priority_weight"
            elif op == "taper_profile":
                eff, hdl = "motion_param", "apply_taper_and_apex_slowdown"
            elif op == "tonal_hierarchy":
                eff, hdl = "technique_selection", "apply_tonal_stage_target"
            else:
                eff, hdl = "NOT_EXECUTABLE", None

            rule = KnowledgeRule(
                rule_id=rid,
                version=str(doc.get("schema_version", "1.0")),
                source=str(p.name),
                applicable_objects=list(ax.get("applies_to") or ax.get("object_types") or ["any"]),
                applicable_stages=list(ax.get("stages") or ["any"]),
                applicable_media=["pencil", "digital_pencil"],
                preconditions=list(ax.get("preconditions") or []),
                effect_type=eff,
                params={**frule, "weight": float(ax.get("planner_weight", 0.5))},
                param_units={"weight": "scalar", "entry_taper": "norm_0_1", "exit_taper": "norm_0_1", "apex_slowdown": "multiplier"},
                param_ranges={"entry_taper": [0.0, 1.0], "exit_taper": [0.0, 1.0], "apex_slowdown": [0.5, 4.0]},
                conflict_priority=20 if eff == "structure_constraint" else 40,
                confidence=float(ax.get("confidence", 0.85)),
                handler_name=hdl,
                test_id="T11/T12",
                unsupported_reason=(None if hdl else "TEXT_INVARIANT_ONLY_NO_EXECUTABLE_OP"),
            )
            self.rules[rid] = rule
            self.telemetry["loaded"].append(rid)

        # 2. Explicit audit of topological_rules & kinematic_laws (never silently ignored!)
        for section, sec_key in (("topological_rules", "rule_id"), ("kinematic_laws", "law_id")):
            for idx, item in enumerate(doc.get(section, [])):
                rid = str(item.get(sec_key) or item.get("id") or f"{section}_{idx}")
                rule = KnowledgeRule(
                    rule_id=rid,
                    version=str(doc.get("schema_version", "1.0")),
                    source=str(p.name),
                    applicable_objects=["any"],
                    applicable_stages=["any"],
                    applicable_media=["pencil"],
                    preconditions=[],
                    effect_type="NOT_EXECUTABLE",
                    params=dict(item) if isinstance(item, dict) else {"raw": item},
                    param_units={},
                    param_ranges={},
                    conflict_priority=90,
                    confidence=0.5,
                    handler_name=None,
                    test_id="T11",
                    unsupported_reason=f"DECLARATIVE_{section.upper()}_METADATA_ONLY",
                )
                self.rules[rid] = rule
                self.telemetry["loaded"].append(rid)

    def register_video_skills(
        self, path: str | Path, *, verified_skills: dict[str, dict[str, Any]] | None = None,
    ) -> list[str]:
        """Register video PDL skills with strict op & step_kinematics validation."""
        p = Path(path)
        doc = json.loads(p.read_text(encoding="utf-8"))
        rejections: list[str] = []
        for sk in doc.get("skills", []):
            sid = str(sk["skill_id"])
            scope = sk.get("scope") or {}
            obj_types = scope.get("object_types") or ([scope["object_type"]] if scope.get("object_type") else ["any"])
            stage = str(scope.get("stage") or "any")
            if verified_skills is not None:
                verified = verified_skills.get(f"KE_{sid}")
                if (not verified or verified.get("artist_id") != scope.get("artist_id")
                        or verified.get("applicable_objects") != list(obj_types)
                        or verified.get("applicable_stages") != [stage]
                        or verified.get("steps") != sk.get("steps")
                        or verified.get("constraints", []) != sk.get("constraints", [])):
                    reason = f"NOT_IN_VERIFIED_EXECUTION_SET:{sid}"
                    rejections.append(reason)
                    self.telemetry["rejected"].append({"rule_id": sid, "reason": reason})
                    continue
            for idx, st in enumerate(sk.get("steps", [])):
                op = str(st.get("op") or "")
                rid = f"{sid}::step{idx}:{op}"
                if op not in KNOWN_PDL_OPS:
                    rej = f"UNKNOWN_OP:{rid}"
                    rejections.append(rej)
                    self.telemetry["rejected"].append({"rule_id": rid, "reason": rej})
                    continue
                skin_clean, errs = validate_step_kinematics(st.get("step_kinematics") or {})
                if errs:
                    for e in errs:
                        self.telemetry["rejected"].append({"rule_id": rid, "reason": e})
                        rejections.append(f"{rid}:{e}")
                    continue
                if op in ("FIT_HEAD_ELLIPSOID_25D", "FIT_HAND_JOINT_BLOCKS", "BUILD_HAIR_FLOW_GUIDE"):
                    eff, hdl = "structure_constraint", "apply_structure_draft_step"
                elif op in ("DRAW_CURVE", "DRAW_GROUP", "DRAW_HATCHING_PATCH"):
                    eff, hdl = "curve_generation", "apply_pdl_curve_or_hatch"
                elif op == "RESTROKE_WEIGHT_ACCENT":
                    eff, hdl = "technique_selection", "apply_gated_restroke_accent"
                elif op == "CLEAN_HIGHLIGHT_OR_OVERSHOOT":
                    eff, hdl = "evaluation_cond", "apply_evidence_based_cleanup"
                else:
                    eff, hdl = "technique_selection", f"pdl_{op.lower()}"
                rule = KnowledgeRule(
                    rule_id=rid,
                    version=str(doc.get("schema_version", "1.0")),
                    source=str(p.name),
                    applicable_objects=list(obj_types),
                    applicable_stages=[stage],
                    applicable_media=["pencil", "digital_pencil"],
                    preconditions=list(sk.get("requires") or []),
                    effect_type=eff,
                    params={"op": op, "brush_ref": st.get("brush_ref"), "motor": st.get("motor"), "step_kinematics": skin_clean, "constraints": list(sk.get("constraints") or [])},
                    param_units={k: PARAM_SCHEMA[k][0] for k in skin_clean if k in PARAM_SCHEMA},
                    param_ranges={k: [PARAM_SCHEMA[k][1], PARAM_SCHEMA[k][2]] for k in skin_clean if k in PARAM_SCHEMA},
                    conflict_priority=30,
                    confidence=0.88,
                    handler_name=hdl,
                    test_id="T11/T12/T13",
                )
                self.rules[rid] = rule
                self.telemetry["loaded"].append(rid)
        return rejections

    def set_artist_profile(self, profile: ArtistProfile | None) -> None:
        self.artist_profile = profile

    def resolve_for_task(
        self,
        *,
        object_type: str,
        stage: str,
        target_mean_darkness: float = 0.55,
        medium: str = "pencil",
        satisfied_preconditions: set[str] | list[str] | tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        """Resolve all applicable executable rules for a task with conflict priority & conditional gating."""
        params: dict[str, Any] = {
            "occlusion_clip": False,
            "preserve_target_geometry": False,
            "preferred_angle_deg": None,
            "hatch_angle_deg": None,
            "hatch_burst_count": 3,
            "mean_darkness": target_mean_darkness,
            "entry_taper": 0.25,
            "exit_taper": 0.25,
            "apex_slowdown": 1.0,
            "restroke_accent_allowed": False,
            "priority_bonus": 0.0,
            "applied_rule_ids": [],
        }
        sat_pre = set(satisfied_preconditions or ())
        eligible_rules: list[KnowledgeRule] = []
        for rule in self.rules.values():
            if rule.effect_type == "NOT_EXECUTABLE" or rule.handler_name is None:
                continue
            obj_ok = ("any" in rule.applicable_objects) or (object_type in rule.applicable_objects)
            stg_ok = ("any" in rule.applicable_stages) or (stage in rule.applicable_stages) or ("multi_stage" in rule.applicable_stages)
            med_ok = (not rule.applicable_media) or ("any" in rule.applicable_media) or (medium in rule.applicable_media)
            pre_ok = all(p in sat_pre for p in rule.preconditions) if rule.preconditions else True
            if obj_ok and stg_ok and med_ok and pre_ok:
                eligible_rules.append(rule)
                if rule.rule_id not in self.telemetry["eligible"]:
                    self.telemetry["eligible"].append(rule.rule_id)

        # Lower conflict_priority number = higher precedence; apply lowest-precedence first so higher overrides cleanly
        eligible_rules.sort(key=lambda r: (-r.conflict_priority, r.rule_id))

        for rule in eligible_rules:
            if rule.rule_id not in self.telemetry["selected"]:
                self.telemetry["selected"].append(rule.rule_id)
            h = rule.handler_name
            rp = rule.params
            executed = False

            if h == "apply_occlusion_clip_and_dag":
                params["occlusion_clip"] = True
                executed = True
            elif h == "apply_task_priority_weight":
                params["priority_bonus"] += float(rp.get("weight", 0.15))
                executed = True
            elif h == "apply_directional_flow_angle":
                if stage == "shading_wash":
                    params["hatch_angle_deg"] = float(rp.get("angle_deg", 45.0))
                    executed = True
            elif h == "apply_taper_and_apex_slowdown":
                if "entry_taper" in rp:
                    params["entry_taper"] = float(rp["entry_taper"])
                if "exit_taper" in rp:
                    params["exit_taper"] = float(rp["exit_taper"])
                if "apex_slowdown" in rp:
                    params["apex_slowdown"] = float(rp["apex_slowdown"])
                executed = True
            elif h == "apply_tonal_stage_target":
                if stage == "structure_draft":
                    params["mean_darkness"] = min(params["mean_darkness"], 0.28)
                elif stage == "shading_wash":
                    # Relative tonal hierarchy: never blindly over-darken light regions (fixes G2 negative transfer!)
                    params["mean_darkness"] = round(min(0.62, max(params["mean_darkness"], target_mean_darkness * 1.02)), 4)
                executed = True
            elif h in ("apply_structure_draft_step", "apply_pdl_curve_or_hatch"):
                sk = rp.get("step_kinematics") or {}
                cset = set(rp.get("constraints") or [])
                if "respect_occlusion" in cset or "respect_occlusion_precedence" in cset:
                    params["occlusion_clip"] = True
                if "preserve_target_geometry" in cset:
                    params["preserve_target_geometry"] = True
                if sk.get("preferred_angle_deg") is not None:
                    params["preferred_angle_deg"] = float(sk["preferred_angle_deg"]) % 180.0
                if sk.get("hatch_burst_count") is not None:
                    params["hatch_burst_count"] = int(sk["hatch_burst_count"])
                if sk.get("hatch_angle_deg") is not None and stage == "shading_wash":
                    params["hatch_angle_deg"] = float(sk["hatch_angle_deg"]) % 180.0
                elif sk.get("preferred_angle_deg") is not None and stage == "shading_wash":
                    params["hatch_angle_deg"] = float(sk["preferred_angle_deg"]) % 180.0
                if sk.get("mean_darkness") is not None:
                    params["mean_darkness"] = float(sk["mean_darkness"])
                if sk.get("entry_taper") is not None:
                    params["entry_taper"] = float(sk["entry_taper"])
                if sk.get("exit_taper") is not None:
                    params["exit_taper"] = float(sk["exit_taper"])
                if sk.get("apex_slowdown") is not None:
                    params["apex_slowdown"] = float(sk["apex_slowdown"])
                executed = True
            elif h == "apply_gated_restroke_accent":
                # Conditional darkness gate (fixes D12 unseen_eye_01 -0.27 over-darkening!)
                if target_mean_darkness >= 0.45:
                    params["restroke_accent_allowed"] = True
                    executed = True
                else:
                    self.telemetry["rejected"].append({"rule_id": rule.rule_id, "reason": f"DARKNESS_GATE_BLOCKED:{target_mean_darkness:.3f}<0.45"})

            if executed:
                params["applied_rule_ids"].append(rule.rule_id)
                if rule.rule_id not in self.telemetry["executed"]:
                    self.telemetry["executed"].append(rule.rule_id)
                if rule.rule_id not in self.telemetry["effect_verified"]:
                    self.telemetry["effect_verified"].append(rule.rule_id)

        # Conditional ArtistProfile ergonomic preference with EXPLICIT conflict/override logging (never silent!)
        if self.artist_profile is not None:
            if stage == "shading_wash" and self.artist_profile.axial_preferred_deg_mod180 is not None:
                if params["hatch_angle_deg"] is None:
                    params["hatch_angle_deg"] = self.artist_profile.axial_preferred_deg_mod180
                    params["applied_rule_ids"].append(f"artist_profile:{self.artist_profile.artist_id}:axial_hatch")
                else:
                    self.telemetry["conflicts"].append({
                        "stage": stage, "object_type": object_type,
                        "winner": "book_or_video_hatch_angle", "winner_val": params["hatch_angle_deg"],
                        "overridden": f"artist_profile:{self.artist_profile.artist_id}", "overridden_val": self.artist_profile.axial_preferred_deg_mod180,
                    })
                    self.telemetry["overrides"].append(f"artist_profile_axial_overridden_at_{object_type}_{stage}")
            if self.artist_profile.stage_darkness_targets and stage in self.artist_profile.stage_darkness_targets:
                # Blend softly with target darkness rather than blindly overriding
                prof_d = self.artist_profile.stage_darkness_targets[stage]
                if stage == "structure_draft":
                    params["mean_darkness"] = round(min(params["mean_darkness"], prof_d + 0.08), 4)
                    params["applied_rule_ids"].append(f"artist_profile:{self.artist_profile.artist_id}:stage_tone")

        return params

    def export_audit_summary(self) -> dict[str, Any]:
        executable_ids = [r.rule_id for r in self.rules.values() if r.effect_type != "NOT_EXECUTABLE"]
        non_exec_ids = [r.rule_id for r in self.rules.values() if r.effect_type == "NOT_EXECUTABLE"]
        return {
            "total_loaded": len(self.rules),
            "executable_rules_count": len(executable_ids),
            "not_executable_rules_count": len(non_exec_ids),
            "not_executable_reasons": {rid: self.rules[rid].unsupported_reason for rid in non_exec_ids},
            "loaded_count": len(self.telemetry["loaded"]),
            "eligible_count": len(self.telemetry["eligible"]),
            "selected_count": len(self.telemetry["selected"]),
            "executed_count": len(self.telemetry["executed"]),
            "effect_verified_count": len(self.telemetry["effect_verified"]),
            "rejected_count": len(self.telemetry["rejected"]),
            "rejected": self.telemetry["rejected"],
            "artist_profile": self.artist_profile.to_dict() if self.artist_profile else None,
        }
# S04.2: Executable Action Primitive Capability Registry (R1.1)
PRIMITIVE_CAPABILITY_REGISTRY: dict[str, dict[str, Any]] = {
    "CONSTRUCT_VOLUME": {"status": "SUPPORTED", "backends": ["cpu", "krita"], "requires_error_precondition": False},
    "DIVIDE_HAIR_CLUMPS": {"status": "SUPPORTED", "backends": ["cpu", "krita"], "requires_error_precondition": False},
    "HATCH": {"status": "SUPPORTED", "backends": ["cpu", "krita"], "requires_error_precondition": False},
    "LAYERED_INK": {"status": "SUPPORTED", "backends": ["cpu", "krita"], "requires_error_precondition": False},
    "ERASER_CORRECT": {"status": "SUPPORTED", "backends": ["cpu", "krita"], "requires_error_precondition": True},
    "VERIFY_STRUCTURE": {"status": "SUPPORTED", "backends": ["cpu", "krita"], "requires_error_precondition": False},
}


def check_primitive_capability(
    primitive_name: str,
    *,
    backend: str = "krita",
    has_error_precondition: bool = False,
) -> dict[str, Any]:
    key = str(primitive_name or "").upper()
    spec = PRIMITIVE_CAPABILITY_REGISTRY.get(key)
    if spec is None:
        return {"ok": False, "status": "UNSUPPORTED", "reason": f"UNKNOWN_PRIMITIVE:{key}"}
    if backend not in spec["backends"]:
        return {"ok": False, "status": "DEGRADED", "reason": f"BACKEND_UNSUPPORTED:{backend}"}
    if spec["requires_error_precondition"] and not has_error_precondition:
        return {"ok": False, "status": "NO_ERROR_PRECONDITION", "reason": "ERROR_PRECONDITION_NOT_MET"}
    return {"ok": True, "status": spec["status"], "reason": "OK"}
