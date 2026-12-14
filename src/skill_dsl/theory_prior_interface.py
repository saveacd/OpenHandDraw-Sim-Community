"""Art Theory & Textbook Knowledge Prior Interface (V1.1 Foundation + V2 Textbook Distiller Hook).

Provides a unified, schema-validated interface (`TheoryPriorEngine`) so:
- Current V1.1 modules (M1, M3, M5, M6) query projective/topological/anatomical/kinematic principles
  to explain *why* an artist chooses a stroke order, restroke, or correction.
- Next-generation V2 Textbook Knowledge Distiller can ingest dozens of art textbooks into
  `ArtTheoryPriorIR` JSON packs and hot-mount them via `TheoryPriorEngine.mount_textbook_corpus()`
  without altering any M1–M6 module signatures.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import jsonschema

from src.contracts import assert_all_numbers_finite

REPO_ROOT = Path(__file__).resolve().parents[2]
from src.contracts import CONFIGS_DIR, SCHEMAS_DIR

DEFAULT_PRIOR_PATH = CONFIGS_DIR / "art_theory_priors_v1.json"
PRIOR_SCHEMA_PATH = SCHEMAS_DIR / "art_theory_prior.schema.json"
DRAWING_ROLES = {"structural_guide", "primary_contour", "secondary_detail", "solid_fill", "hatching_shade", "color_wash"}
FLOW_MODES = {"root_to_tip", "gravity_downward", "planar_diagonal", "cross_contour_arc"}


def _valid_roles(roles: Any) -> bool:
    return isinstance(roles, list) and bool(roles) and all(isinstance(r, str) and r in DRAWING_ROLES for r in roles)


def _is_num(val: Any) -> bool:
    return type(val) in (float, int) and math.isfinite(float(val))


def is_stroke_priority_rule(rule: dict) -> bool:
    """Check the typed planner operation shared by import and execution."""
    if not isinstance(rule, dict) or rule.keys() - {"op", "roles", "direction", "min_arc_fraction"}:
        return False
    fraction = rule.get("min_arc_fraction", 0)
    return (
        rule.get("op") == "stroke_priority"
        and _valid_roles(rule.get("roles"))
        and rule.get("direction") in ("earlier", "later")
        and _is_num(fraction) and 0 <= float(fraction) <= 1.5
    )


def is_occlusion_priority_rule(rule: dict) -> bool:
    """Typed T-junction overlap rule: prioritize foreground occluding bar & optionally accent it."""
    if not isinstance(rule, dict) or rule.keys() - {"op", "roles", "bar_boost", "stem_defer", "bar_accent_gain"}:
        return False
    bar_boost = rule.get("bar_boost", 0.0)
    stem_defer = rule.get("stem_defer", 0.0)
    accent = rule.get("bar_accent_gain", 1.0)
    return (
        rule.get("op") == "occlusion_priority"
        and _valid_roles(rule.get("roles"))
        and _is_num(bar_boost) and 0.0 <= float(bar_boost) <= 0.8
        and _is_num(stem_defer) and 0.0 <= float(stem_defer) <= 0.8
        and _is_num(accent) and 1.0 <= float(accent) <= 1.08
    )


def is_taper_profile_rule(rule: dict) -> bool:
    """Typed line-quality & neuromotor taper rule (entry/exit taper, curvature weight, apex pivot slowdown)."""
    allowed = {"op", "roles", "entry_taper", "exit_taper", "curvature_pressure_boost", "apex_slowdown"}
    if not isinstance(rule, dict) or rule.keys() - allowed or rule.get("op") != "taper_profile":
        return False
    if not _valid_roles(rule.get("roles")):
        return False
    checks = [
        ("entry_taper", 0.04, 0.32),
        ("exit_taper", 0.04, 0.45),
        ("curvature_pressure_boost", 0.0, 0.15),
        ("apex_slowdown", 0.0, 0.35),
    ]
    has_any = False
    for key, lo, hi in checks:
        if key in rule:
            has_any = True
            if not _is_num(rule[key]) or not (lo <= float(rule[key]) <= hi):
                return False
    return has_any


def is_directional_flow_rule(rule: dict) -> bool:
    """Typed directional flow rule aligning open strokes with anatomical, gravity, or planar hatching flow."""
    if not isinstance(rule, dict) or rule.keys() - {"op", "roles", "flow_mode", "preferred_angle_deg"}:
        return False
    if rule.get("op") != "directional_flow" or not _valid_roles(rule.get("roles")):
        return False
    if rule.get("flow_mode") not in FLOW_MODES:
        return False
    if "preferred_angle_deg" in rule:
        ang = rule["preferred_angle_deg"]
        if not _is_num(ang) or not (-180.0 <= float(ang) <= 180.0):
            return False
    return True


def is_tonal_hierarchy_rule(rule: dict) -> bool:
    """Typed tonal/pencil-grade hierarchy rule (lead selection, top-down iris gradient, highlight protection)."""
    allowed = {
        "op",
        "roles",
        "light_threshold",
        "dark_threshold",
        "top_dark_gradient",
        "protect_highlights",
        "prefer_light_brush_below_threshold",
    }
    if not isinstance(rule, dict) or rule.keys() - allowed or rule.get("op") != "tonal_hierarchy":
        return False
    if not _valid_roles(rule.get("roles")):
        return False
    has_any = False
    if "light_threshold" in rule:
        has_any = True
        if not _is_num(rule["light_threshold"]) or not (0.05 <= float(rule["light_threshold"]) <= 0.55):
            return False
    if "dark_threshold" in rule:
        has_any = True
        if not _is_num(rule["dark_threshold"]) or not (0.35 <= float(rule["dark_threshold"]) <= 0.90):
            return False
    if "top_dark_gradient" in rule:
        has_any = True
        if not _is_num(rule["top_dark_gradient"]) or not (0.0 <= float(rule["top_dark_gradient"]) <= 0.12):
            return False
    for bkey in ("protect_highlights", "prefer_light_brush_below_threshold"):
        if bkey in rule:
            has_any = True
            if not isinstance(rule[bkey], bool):
                return False
    return has_any


def is_executable_theory_rule(rule: dict) -> bool:
    """Return True if a formal_rule matches any typed executable planner/motor theory channel."""
    return (
        is_stroke_priority_rule(rule)
        or is_occlusion_priority_rule(rule)
        or is_taper_profile_rule(rule)
        or is_directional_flow_rule(rule)
        or is_tonal_hierarchy_rule(rule)
    )


def directional_unit_vector(rule, pts, bbox_xywh):
    """Resolve one validated flow rule in image coordinates."""
    mode = rule["flow_mode"]
    if "preferred_angle_deg" in rule:
        rad = math.radians(float(rule["preferred_angle_deg"]))
        vec = (math.cos(rad), math.sin(rad))
    elif mode in ("root_to_tip", "gravity_downward"):
        vec = (0.0, 1.0)
    elif mode == "planar_diagonal":
        rad = math.radians(45.0)
        vec = (math.cos(rad), math.sin(rad))
    else:  # cross_contour_arc: wrap consistently left-to-right across the curved form
        bx, by, bw, bh = bbox_xywh[0], bbox_xywh[1], max(1.0, bbox_xywh[2]), max(1.0, bbox_xywh[3])
        mx = 0.5 * (float(pts[0][0]) + float(pts[-1][0]))
        my = 0.5 * (float(pts[0][1]) + float(pts[-1][1]))
        cx, cy = bx + 0.5 * bw, by + 0.5 * bh
        # Tangent perpendicular to radial vector, oriented left-to-right / downward
        tx, ty = -(my - cy), (mx - cx)
        mag = math.hypot(tx, ty)
        if mag < 1e-4:
            vec = (1.0, 0.25)
        else:
            vec = (tx / mag, ty / mag)
            if vec[0] < 0:
                vec = (-vec[0], -vec[1])
    norm = math.hypot(*vec)
    return vec[0] / norm, vec[1] / norm


class TheoryPriorEngine:
    """Queryable store of foundational and textbook-distilled art theory axioms."""

    def __init__(self, prior_doc: dict[str, Any] | None = None) -> None:
        if prior_doc is None:
            prior_doc = json.loads(DEFAULT_PRIOR_PATH.read_text(encoding="utf-8"))
        self.validate_prior_doc(prior_doc)
        self.doc = copy.deepcopy(prior_doc)
        self._mounted_corpora: dict[str, str] = {prior_doc["prior_pack_id"]: self._fingerprint(prior_doc)}
        self._applied_axioms: set[str] = set()

    @staticmethod
    def validate_prior_doc(doc: dict[str, Any]) -> None:
        assert_all_numbers_finite(doc)
        schema = json.loads(PRIOR_SCHEMA_PATH.read_text(encoding="utf-8"))
        jsonschema.validate(instance=doc, schema=schema)

    @staticmethod
    def _fingerprint(doc: dict) -> str:
        canonical = json.dumps(doc, sort_keys=True, allow_nan=False, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def mount_textbook_corpus(self, corpus_json_path: str | Path) -> dict[str, Any]:
        """Mount a candidate atomically. Reusing an ID for different content is an error."""
        path = Path(corpus_json_path)
        raw = path.read_bytes()
        if re.fullmatch(r"[a-f0-9]{64}", path.stem) and hashlib.sha256(raw).hexdigest() != path.stem:
            raise ValueError("Textbook candidate snapshot does not match its content hash")
        extra = json.loads(raw)
        self.validate_prior_doc(extra)
        pack_id = extra["prior_pack_id"]
        digest = self._fingerprint(extra)
        if pack_id in self._mounted_corpora:
            if self._mounted_corpora[pack_id] != digest:
                raise ValueError(f"Conflicting textbook pack ID: {pack_id}")
            return {"mounted_pack_id": pack_id, "axioms_added": 0, "total_axioms": len(self.doc["axioms"])}

        merged = copy.deepcopy(self.doc)
        for collection, key in (("axioms", "axiom_id"), ("corpus_sources", "source_id"),
                                ("topological_rules", "rule_id"), ("kinematic_laws", "law_id")):
            indexed = {item[key]: item for item in merged[collection] if key in item}
            for item in extra[collection]:
                item_id = item.get(key)
                if item_id in indexed:
                    if indexed[item_id] != item:
                        raise ValueError(f"Conflicting {key}: {item_id}")
                    continue
                merged[collection].append(item)
                if item_id is not None:
                    indexed[item_id] = item
        added = len(merged["axioms"]) - len(self.doc["axioms"])
        self.doc = merged
        self._mounted_corpora[pack_id] = digest
        return {"mounted_pack_id": pack_id, "axioms_added": added, "total_axioms": len(merged["axioms"])}

    def applicable_axioms(self, object_type: str) -> list[dict[str, Any]]:
        out = []
        for ax in self.doc["axioms"]:
            targets = ax.get("applies_to", [])
            if "*" in targets or object_type in targets:
                out.append(ax)
        return out

    def explain_event_transition(
        self,
        prev_event: dict[str, Any] | None,
        curr_event: dict[str, Any],
        object_type: str,
    ) -> dict[str, Any]:
        """Infer theoretical art rationale for an observed artist event transition (used in M6 Round 2/3)."""
        matched_axioms: list[str] = []
        explanations: list[str] = []

        act = curr_event.get("action", "stroke")
        role_hint = curr_event.get("inferred_role", "")
        mean_d = float(curr_event.get("mean_darkness") or curr_event.get("pressure") or 0.35)
        enclosure = float(curr_event.get("enclosure_ratio", 0.0))
        rel_s = curr_event.get("rel_start_uv", [0.5, 0.5])
        rel_e = curr_event.get("rel_end_uv", [0.5, 0.5])

        if act == "erase_or_undo":
            matched_axioms.append("AX_BOUNDARY_CONTAINMENT_BEFORE_SHADING")
            explanations.append("Observed targeted pigment removal to clean overshoot or recover specular highlight.")
            return {
                "matched_axiom_ids": matched_axioms,
                "rationale_summary": "; ".join(explanations),
                "evidence_classification": "inferred_from_theory_and_observation",
            }

        if prev_event is None and (mean_d <= 0.30 or role_hint == "structural_guide"):
            matched_axioms.append("AX_COARSE_TO_FINE_ENVELOPE")
            explanations.append("Initial low-density stroke establishes proportional construction envelope.")

        if object_type in ("hair_clump", "hair_group", "hair_braid") and rel_e[1] > rel_s[1] + 0.12:
            matched_axioms.append("AX_HAIR_ROOT_TO_TIP_TAPER")
            explanations.append("Downward root-to-tip stroke aligns with scalp growth flow and terminal flick taper.")

        if prev_event is not None:
            prev_role = prev_event.get("inferred_role", "")
            if prev_role in ("primary_contour", "outer_boundary") and (
                enclosure >= 0.55 or role_hint in ("hatching_shade", "color_wash", "interior_detail")
            ):
                matched_axioms.append("AX_BOUNDARY_CONTAINMENT_BEFORE_SHADING")
                explanations.append("Bounding contour established prior to enclosed interior detail/shading.")
            if mean_d >= 0.55 and prev_role == role_hint:
                matched_axioms.append("AX_LINE_WEIGHT_ACCENT_HIERARCHY")
                explanations.append("High-density pass reinforces weight-bearing contour or shadow crease.")

        if not matched_axioms:
            matched_axioms.append("AX_LINE_WEIGHT_ACCENT_HIERARCHY")
            explanations.append("Sequential contour progression minimizing hand repositioning.")

        return {
            "matched_axiom_ids": matched_axioms,
            "rationale_summary": " ".join(explanations),
            "evidence_classification": "inferred_from_theory_and_observation",
        }

    def stroke_Intrinsic_priority_cost(
        self,
        prim: dict[str, Any],
        object_type: str,
        bbox_xywh: list[float],
    ) -> float:
        """Compute theory-guided coarse-to-fine intrinsic priority (smaller = draw earlier)."""
        role = prim.get("role", "secondary_detail")
        pts = prim.get("points_xy", [])
        arc_len = 0.0
        for k in range(1, len(pts)):
            arc_len += math.hypot(pts[k][0] - pts[k - 1][0], pts[k][1] - pts[k - 1][1])
        diag = max(10.0, math.hypot(bbox_xywh[2], bbox_xywh[3]))
        norm_len = min(1.5, arc_len / diag)

        role_base = {
            "structural_guide": 0.0,
            "primary_contour": 1.0,
            "secondary_detail": 2.1,
            "solid_fill": 3.0,
            "hatching_shade": 3.3,
            "color_wash": 3.6,
        }.get(role, 2.2)

        # Longer bounding contours come before short interior ticks (AX_COARSE_TO_FINE_ENVELOPE)
        cost = role_base - 0.45 * norm_len
        if prim.get("is_occluding_bar"):
            cost -= 0.35  # AX_T_JUNCTION_OCCLUSION_CAUSALITY: draw occluding/bounding bar before stem
        if prim.get("is_occluded_stem"):
            cost += 0.25
        adjustments = []
        for axiom in self.applicable_axioms(object_type):
            rule = axiom["formal_rule"]
            weight = float(axiom["planner_weight"])
            if not weight:
                continue
            if is_stroke_priority_rule(rule):
                if role in rule["roles"] and norm_len >= rule.get("min_arc_fraction", 0):
                    adjustments.append(-weight if rule["direction"] == "earlier" else weight)
                    self._applied_axioms.add(axiom["axiom_id"])
            elif is_occlusion_priority_rule(rule):
                if role in rule["roles"]:
                    if prim.get("is_occluding_bar") and float(rule.get("bar_boost", 0.0)) > 0.0:
                        adjustments.append(-weight * float(rule["bar_boost"]))
                        self._applied_axioms.add(axiom["axiom_id"])
                    if prim.get("is_occluded_stem") and float(rule.get("stem_defer", 0.0)) > 0.0:
                        adjustments.append(weight * float(rule["stem_defer"]))
                        self._applied_axioms.add(axiom["axiom_id"])
        return float(cost + max(-1.0, min(1.0, math.fsum(adjustments))))

    def stroke_directional_vector(
        self,
        prim: dict[str, Any],
        object_type: str,
        bbox_xywh: list[float],
    ) -> tuple[float, float] | None:
        """Compute a unit preferred traversal direction (ux, uy) from directional_flow book axioms, or None."""
        role = prim.get("role", "secondary_detail")
        pts = prim.get("points_xy", [])
        if len(pts) < 2:
            return None
        best_vec: tuple[float, float] | None = None
        best_weight = -1.0
        for axiom in self.applicable_axioms(object_type):
            rule = axiom["formal_rule"]
            weight = float(axiom["planner_weight"])
            if not weight or not is_directional_flow_rule(rule) or role not in rule["roles"]:
                continue
            if weight > best_weight:
                best_vec = directional_unit_vector(rule, pts, bbox_xywh)
                best_weight = weight
                self._applied_axioms.add(axiom["axiom_id"])
        return best_vec

    def stroke_execution_modifiers(
        self,
        prim: dict[str, Any],
        object_type: str,
        bbox_xywh: list[float],
    ) -> dict[str, Any]:
        """Aggregate bounded non-destructive motor/tonal modifiers from book axioms for one stroke."""
        return self.modifiers_for_axioms(prim, bbox_xywh, self.applicable_axioms(object_type), self._applied_axioms)

    @staticmethod
    def modifiers_for_axioms(prim, bbox_xywh, axioms, applied_ids):
        """Resolve already validated axioms without mounting other prior packs."""
        role = prim.get("role", "secondary_detail")
        kinematics: dict[str, Any] = {}
        constraints: set[str] = set()
        pressure_scale = 1.0
        brush_override: str | None = None

        entry_vals: list[tuple[float, float]] = []
        exit_vals: list[tuple[float, float]] = []
        curv_boost = 0.0
        apex_slow = 0.0
        top_grad = 0.0

        darks = prim.get("darkness") or []
        mean_d = (sum(float(v) for v in darks) / len(darks)) if darks else 0.4

        for axiom in axioms:
            rule = axiom["formal_rule"]
            weight = float(axiom["planner_weight"])
            if not weight:
                continue
            if is_taper_profile_rule(rule) and role in rule["roles"]:
                applied_ids.add(axiom["axiom_id"])
                if "entry_taper" in rule:
                    entry_vals.append((float(rule["entry_taper"]), weight))
                if "exit_taper" in rule:
                    exit_vals.append((float(rule["exit_taper"]), weight))
                if "curvature_pressure_boost" in rule:
                    curv_boost = max(curv_boost, float(rule["curvature_pressure_boost"]) * min(1.0, weight))
                if "apex_slowdown" in rule:
                    apex_slow = max(apex_slow, float(rule["apex_slowdown"]) * min(1.0, weight))
            elif is_occlusion_priority_rule(rule) and role in rule["roles"]:
                accent = float(rule.get("bar_accent_gain", 1.0))
                if prim.get("is_occluding_bar") and accent > 1.0:
                    pressure_scale *= 1.0 + (accent - 1.0) * min(1.0, weight)
                    applied_ids.add(axiom["axiom_id"])
            elif is_tonal_hierarchy_rule(rule) and role in rule["roles"]:
                applied_ids.add(axiom["axiom_id"])
                if rule.get("protect_highlights"):
                    constraints.add("protect_highlights")
                if "top_dark_gradient" in rule:
                    top_grad = max(top_grad, float(rule["top_dark_gradient"]) * min(1.0, weight))
                if rule.get("prefer_light_brush_below_threshold") and prim.get("primitive_type") in ("VariableWidthStroke", "CurveStroke"):
                    lt = float(rule.get("light_threshold", 0.30))
                    dt = float(rule.get("dark_threshold", 0.56))
                    if mean_d <= lt:
                        brush_override = "pencil_hatch_fine" if role == "hatching_shade" else "pencil_hb_calibrated"
                    elif mean_d >= dt:
                        brush_override = "pencil_4b_dark"

        if entry_vals:
            wsum = sum(w for _, w in entry_vals)
            kinematics["entry_taper"] = round(sum(v * w for v, w in entry_vals) / max(1e-6, wsum), 4)
        if exit_vals:
            wsum = sum(w for _, w in exit_vals)
            kinematics["exit_taper"] = round(sum(v * w for v, w in exit_vals) / max(1e-6, wsum), 4)
        if curv_boost > 0.0:
            kinematics["curvature_pressure_boost"] = round(min(0.15, curv_boost), 4)
        if apex_slow > 0.0:
            kinematics["apex_slowdown"] = round(min(0.35, apex_slow), 4)
        if top_grad > 0.0:
            kinematics["top_dark_gradient"] = round(min(0.12, top_grad), 4)
            kinematics["bbox_y_min"] = float(bbox_xywh[1])
            kinematics["bbox_y_span"] = max(10.0, float(bbox_xywh[3]))

        if not kinematics and not constraints and brush_override is None and abs(pressure_scale - 1.0) < 1e-6:
            return {}
        return {
            "kinematics": kinematics,
            "pressure_scale": round(max(0.92, min(1.08, pressure_scale)), 4),
            "brush_override": brush_override,
            "constraints": constraints,
        }

    def summary_metadata(self) -> dict[str, Any]:
        return {
            "prior_pack_id": self.doc["prior_pack_id"],
            "compatibility_target": self.doc["compatibility_target"],
            "mounted_corpora": list(self._mounted_corpora),
            "pack_sha256": dict(self._mounted_corpora),
            "applied_axiom_ids": sorted(self._applied_axioms),
            "axiom_count": len(self.doc["axioms"]),
            "topological_rule_count": len(self.doc["topological_rules"]),
            "kinematic_law_count": len(self.doc["kinematic_laws"]),
        }
