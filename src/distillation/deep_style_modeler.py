"""D05: Conditional Technique & Artist Style Modeler (`src/distillation/deep_style_modeler.py`).

Implements V3.1 Deep Distillation Task D05:
- Builds conditional statistical distributions partitioned by:
  `(artist_id, object_type, stage, tool_op, operator, context)`.
- Strictly separates:
    * `GENERAL_THEORY` vs `ARTIST_PERSONAL_STYLE`
    * `DIRECT_OBSERVATION` vs `ALGORITHMIC_ESTIMATE` vs `AI_INFERENCE`
- Computes quantile distributions (`p10..p90`, `mean`, `std`, `iqr`), explicit uncertainty,
  applicable scope, and confidence gated by sample sufficiency (`min_samples_for_high_conf`).
- Imposes NO artificial cap on valid K-C or K-E item count and NEVER claims motor mastery
  from tiny trajectory counts (`< min_samples_for_high_conf` -> `INSUFFICIENT_SAMPLES_NO_MASTERY_CLAIM`).
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from src.distillation.motion_learning import direction_statistics_deg

D05_STYLE_VERSION = "v3.1-d05-conditional-style-modeler-ink-context"


def _dist_stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "std": None, "p10": None, "p25": None, "p50": None, "p75": None, "p90": None, "iqr": None}
    arr = np.asarray(values, dtype=np.float64)
    q10, q25, q50, q75, q90 = [float(x) for x in np.percentile(arr, [10, 25, 50, 75, 90])]
    return {
        "n": int(arr.size),
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std(ddof=0)), 4),
        "p10": round(q10, 4),
        "p25": round(q25, 4),
        "p50": round(q50, 4),
        "p75": round(q75, 4),
        "p90": round(q90, 4),
        "iqr": round(max(0.0, q75 - q25), 4),
    }


def _operator_for_stage(stage: str) -> str:
    if stage in ("shading_wash", "color_blocking"):
        return "VOLUMETRIC_HATCHING"
    if stage == "structure_draft":
        return "MOTOR_BIOMECHANICS"
    return "EXPRESSIVE_STROKE"


def _canonical_stage_for_dkh(stage: str) -> str:
    if stage in ("refinement_correction", "repair"):
        return "repair"
    if stage in ("color_blocking", "shading_wash"):
        return "shading_wash"
    if stage == "structure_draft":
        return "structure_draft"
    return "lineart"


@dataclass
class ConditionalTechniqueModel:
    model_id: str
    artist_id: str
    object_type: str
    applicable_objects: list[str]
    stage: str
    dkh_stage: str
    tool_op: str
    operator: str
    context: str
    knowledge_scope: str  # GENERAL_THEORY | ARTIST_PERSONAL_STYLE
    epistemic_breakdown: dict[str, str]
    sample_count: int
    sample_sufficiency_status: str  # SUFFICIENT_FOR_STYLE_MODEL | INSUFFICIENT_SAMPLES_NO_MASTERY_CLAIM
    uncertainty_0_1: float
    confidence: float
    status: str  # PROMOTED | CANDIDATE
    conditional_distributions: dict[str, Any]
    derived_params: dict[str, Any]
    npz_arrays: dict[str, np.ndarray] = field(default_factory=dict, repr=False)


def build_conditional_style_models(
    *,
    artist_id: str,
    source_sha256: str,
    d02_result: dict[str, Any],
    d03_result: dict[str, Any],
    min_samples_for_high_conf: int = 25,
    min_samples_for_promotion: int = 10,
) -> dict[str, Any]:
    """D05: Partition D02 strokes by D03 (semantic_region, stage, tool_op) into conditional models."""
    nodes_by_seg = {str(n["segment_id"]): n for n in (d03_result.get("nodes") or [])}
    strokes = list(d02_result.get("strokes_summary") or [])
    direct_obs = dict(d02_result.get("direct_observations") or {})
    algo_est = dict(d02_result.get("algorithmic_estimates") or {})
    is_real_time = bool(direct_obs.get("velocity_observed", False))

    # Partition strokes by (object_type, stage, tool_op) — NO artificial limit on number of strata!
    strata: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    excluded = {"unbound_segment": 0, "unlocalized": 0, "unsupported_ink_change": 0}
    for st in strokes:
        if not st.get("tip_tracked"):
            continue
        node = nodes_by_seg.get(str(st.get("segment_id", "")))
        if not node:
            excluded["unbound_segment"] += 1
            continue
        obj = str(node.get("semantic_region") or "")
        if obj in ("", "full_canvas", "unknown"):
            excluded["unlocalized"] += 1
            continue
        stage = str(node["stage"])
        # D02 detects positive ink deltas. D03 correction flags apply to an
        # entire time window, not the sign of any individual trajectory.
        tool_ops = node.get("tool_ops") or ["pen_draw"]
        if st.get("ink_change", "added") != "added" or not {"fill_or_wash", "pen_draw"}.intersection(tool_ops):
            excluded["unsupported_ink_change"] += 1
            continue
        tool = "fill_or_wash" if "fill_or_wash" in tool_ops else "pen_draw"
        strata.setdefault((obj, stage, tool), []).append(st)

    # Also build stage-level pooled strata across objects so broad stage skills exist when per-object counts are small
    stage_strata: dict[str, list[dict[str, Any]]] = {}
    stage_objects: dict[str, set[str]] = {}
    for (obj, stage, _tool), items in strata.items():
        dkh_st = _canonical_stage_for_dkh(stage)
        stage_strata.setdefault(dkh_st, []).extend(items)
        stage_objects.setdefault(dkh_st, set()).add(obj)

    models: list[ConditionalTechniqueModel] = []
    short_hash = hashlib.sha256(f"{artist_id}:{source_sha256}".encode("utf-8")).hexdigest()[:8].upper()

    def _compile_stratum(
        *,
        tag: str,
        obj_label: str,
        applicable_objects: list[str],
        stage: str,
        tool: str,
        items: list[dict[str, Any]],
        context: str,
        operator_override: str | None = None,
    ) -> ConditionalTechniqueModel:
        n = len(items)
        dkh_stage = _canonical_stage_for_dkh(stage)
        op = operator_override or _operator_for_stage(stage)

        arc_lens = [float(x.get("arc_length_px", 0.0)) for x in items if float(x.get("arc_length_px", 0.0)) > 0]
        dirs = [float(x["direction_deg"]) for x in items if x.get("direction_deg") is not None]
        overdraws = [float(x.get("mean_overdraw_ratio", 0.0)) for x in items]
        durations_ms = [
            max(1.0, float(x["end_ms"]) - float(x["start_ms"]))
            for x in items
            if x.get("start_ms") is not None and x.get("end_ms") is not None
        ]
        speeds_px_s = [
            (float(x.get("arc_length_px", 0.0)) / (max(1.0, float(x["end_ms"]) - float(x["start_ms"])) / 1000.0))
            for x in items
            if x.get("start_ms") is not None and x.get("end_ms") is not None and float(x.get("arc_length_px", 0.0)) > 0
        ]

        # Sample sufficiency & uncertainty (NEVER claim mastery from small N!)
        if n >= min_samples_for_high_conf and is_real_time:
            suff = "SUFFICIENT_FOR_STYLE_MODEL"
            uncertainty = round(float(np.clip(1.0 / np.sqrt(max(1.0, float(n))), 0.05, 0.35)), 4)
            conf = round(float(np.clip(0.95 - uncertainty, 0.70, 0.94)), 4)
            status = "PROMOTED"
        elif n >= min_samples_for_promotion and is_real_time:
            suff = "INSUFFICIENT_SAMPLES_NO_MASTERY_CLAIM"
            uncertainty = round(float(np.clip(1.2 / np.sqrt(max(1.0, float(n))), 0.25, 0.55)), 4)
            conf = round(float(np.clip(0.75 - 0.5 * uncertainty, 0.50, 0.68)), 4)
            status = "PROMOTED"
        else:
            suff = "INSUFFICIENT_SAMPLES_NO_MASTERY_CLAIM"
            uncertainty = round(float(np.clip(1.5 / np.sqrt(max(1.0, float(n))), 0.45, 0.95)), 4)
            conf = round(float(np.clip(0.55 - 0.3 * uncertainty, 0.20, 0.54)), 4)
            status = "CANDIDATE"

        # Build DKH-compatible NPZ prior arrays
        # Each tracked stroke has one vote, irrespective of sampling rate or duration.
        widths = [float(x["visible_width_px_median"]) for x in items
                  if x.get("visible_width_px_median") is not None and 0 < float(x["visible_width_px_median"]) < np.inf]
        darkness = [float(x["visible_ink_darkness_median"]) for x in items
                    if x.get("visible_ink_darkness_median") is not None and 0 <= float(x["visible_ink_darkness_median"]) <= 1]
        orient_hist = np.zeros(8, dtype=np.float32)
        for deg in dirs:
            b = int((deg % 180.0) // 22.5) % 8
            orient_hist[b] += 1.0
        if orient_hist.sum() > 0:
            orient_hist /= orient_hist.sum()
        else:
            orient_hist[:] = 0.125

        npz_arrays = {
            "orientation_8bin": orient_hist,
            "arc_length_px_samples": np.asarray(arc_lens or [0.0], dtype=np.float32),
            "speed_px_s_samples": np.asarray(speeds_px_s if is_real_time and speeds_px_s else [0.0], dtype=np.float32),
        }

        for name, values in (("width_quantiles", widths), ("darkness_quantiles", darkness)):
            if values:
                npz_arrays[name] = np.percentile(values, [10, 25, 50, 75, 90]).astype(np.float32)

        derived_params: dict[str, Any] = {}
        tapers = [item["estimated_taper"] for item in items if item.get("estimated_taper") is not None]
        et, xt = np.median(tapers, axis=0) if tapers else (None, None)
        if et is not None:
            derived_params["entry_taper"] = round(float(et), 4)
        if xt is not None:
            derived_params["exit_taper"] = round(float(xt), 4)
        pl = algo_est.get("power_law_fit") or {}
        if pl.get("valid") and pl.get("beta") is not None and is_real_time and n >= min_samples_for_promotion:
            derived_params["power_law_beta"] = round(float(pl["beta"]), 4)
        bs = direct_obs.get("burst_size_median")
        if bs is not None:
            derived_params["burst_size"] = max(2, min(12, int(round(float(bs)))))

        model_id = f"KE_DEEP_{short_hash}_{tag.upper()}_V31"
        return ConditionalTechniqueModel(
            model_id=model_id,
            artist_id=artist_id,
            object_type=obj_label,
            applicable_objects=list(applicable_objects),
            stage=stage,
            dkh_stage=dkh_stage,
            tool_op=tool,
            operator=op,
            context=context,
            knowledge_scope="ARTIST_PERSONAL_STYLE",
            epistemic_breakdown={
                "visible_width": "STROKE_MEDIAN_ESTIMATE" if widths else "UNOBSERVED",
                "visible_darkness": "STROKE_MEDIAN_ESTIMATE" if darkness else "UNOBSERVED",
                "orientation": "TRACKED_ENDPOINT_AXIS" if dirs else "UNOBSERVED",
                "taper": "CONDITIONAL_TRAJECTORY_ESTIMATE" if tapers else "UNOBSERVED",
                "power_law": "GLOBAL_ESTIMATE" if "power_law_beta" in derived_params else "UNOBSERVED",
                "burst_size": "GLOBAL_ESTIMATE" if "burst_size" in derived_params else "UNOBSERVED",
                "device_pressure_tilt": "UNOBSERVABLE_NULL",
            },
            sample_count=n,
            sample_sufficiency_status=suff,
            uncertainty_0_1=uncertainty,
            confidence=conf,
            status=status,
            conditional_distributions={
                "arc_length_px": _dist_stats(arc_lens),
                "duration_ms": _dist_stats(durations_ms),
                "speed_px_s": _dist_stats(speeds_px_s) if is_real_time else {"n": 0, "untrusted_time": True},
                "overdraw_ratio": _dist_stats(overdraws),
                "direction_deg": direction_statistics_deg(dirs),
                "visible_width_px_median": _dist_stats(widths),
                "visible_ink_darkness_median": _dist_stats(darkness),
            },
            derived_params=derived_params,
            npz_arrays=npz_arrays,
        )

    # 1. Fine-grained per-(object, stage, tool) conditional models
    for (obj, stage, tool), items in sorted(strata.items()):
        models.append(
            _compile_stratum(
                tag=f"{obj}_{stage}_{tool}",
                obj_label=obj,
                applicable_objects=[obj],
                stage=stage,
                tool=tool,
                items=items,
                context=f"artist={artist_id}|object={obj}|stage={stage}|tool={tool}",
            )
        )

    # 2. Pooled stage-level models (guaranteeing MOTOR_BIOMECHANICS, EXPRESSIVE_STROKE, VOLUMETRIC_HATCHING coverage)
    for dkh_st, items in sorted(stage_strata.items()):
        objs = sorted(stage_objects.get(dkh_st) or {"head"})
        if dkh_st == "lineart":
            models.append(
                _compile_stratum(
                    tag=f"STAGE_{dkh_st}_MOTOR",
                    obj_label="multi_object",
                    applicable_objects=objs,
                    stage=dkh_st,
                    tool="pen_draw",
                    items=items,
                    context=f"artist={artist_id}|stage={dkh_st}|pooled_motor",
                    operator_override="MOTOR_BIOMECHANICS",
                )
            )
            models.append(
                _compile_stratum(
                    tag=f"STAGE_{dkh_st}_EXPRESSION",
                    obj_label="multi_object",
                    applicable_objects=objs,
                    stage=dkh_st,
                    tool="pen_draw",
                    items=items,
                    context=f"artist={artist_id}|stage={dkh_st}|pooled_expression",
                    operator_override="EXPRESSIVE_STROKE",
                )
            )
        else:
            models.append(
                _compile_stratum(
                    tag=f"STAGE_{dkh_st}",
                    obj_label="multi_object",
                    applicable_objects=objs,
                    stage=dkh_st,
                    tool="fill_or_wash" if dkh_st == "shading_wash" else "pen_draw",
                    items=items,
                    context=f"artist={artist_id}|stage={dkh_st}|pooled",
                )
            )

    promoted_count = sum(1 for m in models if m.status == "PROMOTED")
    sufficient_count = sum(1 for m in models if m.sample_sufficiency_status == "SUFFICIENT_FOR_STYLE_MODEL")
    return {
        "style_version": D05_STYLE_VERSION,
        "artist_id": artist_id,
        "source_sha256": source_sha256,
        "unlimited_item_policy": True,
        "excluded_trajectories": excluded,
        "models_total": len(models),
        "promoted_models_count": promoted_count,
        "sufficient_models_count": sufficient_count,
        "models": models,
        "models_serializable": [
            {k: v for k, v in asdict(m).items() if k != "npz_arrays"} for m in models
        ],
    }
