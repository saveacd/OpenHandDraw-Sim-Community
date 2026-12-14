#!/usr/bin/env python3
"""R1.1 S08 Reusable 5-Arm Ablation Runner & Paired Counterfactual Promotion Evaluator.

Emits runner arguments and requires complete, provenance-matched pairs with valid metrics
before granting `EFFECTIVE` promotion.

Arms:
  A: Knowledge-off baseline (K-C and K-E disabled)
  B: Legacy knowledge (release_id=rel_v2_2_real_video_distilled)
  C: V3.1.4 deep knowledge (release_id=rel_v3_1_deep_2h_r4, cpu)
  D: V3.1.4 deep knowledge + closed-loop live canvas feedback (backend=krita)
  E: V3.1.4 deep knowledge + live krita + real stylus /dev/uinput probe (BLOCKED if unavailable)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class AblationArmSpec:
    arm_id: str
    name: str
    description: str
    use_knowledge: bool
    release_id: str
    backend: str
    planner_mode: str
    require_uinput_pressure: bool


ABLATION_ARMS: Dict[str, AblationArmSpec] = {
    "A": AblationArmSpec(
        arm_id="A",
        name="baseline_no_knowledge",
        description="DKH K-C and K-E disabled, with the same planner mode as B and C.",
        use_knowledge=False,
        release_id="rel_v3_1_deep_2h_r4",
        backend="cpu",
        planner_mode="economy",
        require_uinput_pressure=False,
    ),
    "B": AblationArmSpec(
        arm_id="B",
        name="legacy_ke_release",
        description="Legacy V2.2 knowledge release (rel_v2_2_real_video_distilled).",
        use_knowledge=True,
        release_id="rel_v2_2_real_video_distilled",
        backend="cpu",
        planner_mode="economy",
        require_uinput_pressure=False,
    ),
    "C": AblationArmSpec(
        arm_id="C",
        name="r1_1_v314_cpu",
        description="V3.1.4 deep release (rel_v3_1_deep_2h_r4) with R1.1 fixes on CPU backend.",
        use_knowledge=True,
        release_id="rel_v3_1_deep_2h_r4",
        backend="cpu",
        planner_mode="economy",
        require_uinput_pressure=False,
    ),
    "D": AblationArmSpec(
        arm_id="D",
        name="r1_1_v314_krita_live",
        description="V3.1.4 deep release (rel_v3_1_deep_2h_r4) with live Krita canvas observation & eraser route.",
        use_knowledge=True,
        release_id="rel_v3_1_deep_2h_r4",
        backend="krita",
        planner_mode="economy",
        require_uinput_pressure=False,
    ),
    "E": AblationArmSpec(
        arm_id="E",
        name="r1_1_v314_krita_stylus",
        description="Arm D + Linux /dev/uinput stylus pressure probe (auto-marked BLOCKED if unavailable).",
        use_knowledge=True,
        release_id="rel_v3_1_deep_2h_r4",
        backend="krita",
        planner_mode="economy",
        require_uinput_pressure=True,
    ),
}


@dataclass
class ArmMetricSummary:
    arm_id: str
    n_total_runs: int
    n_valid_runs: int
    pass_rate: float
    fidelity_mean: float
    fidelity_std: float
    ssim_mean: float
    skeleton_f1_mean: float
    semantic_win_rate_mean: float
    clip_fragment_ratio_mean: float
    stage_transitions_mean: float
    wall_time_s_mean: float
    runs: Tuple[Dict[str, Any], ...] = ()


METRIC_BOUNDS = {
    "fidelity_score": (0.0, 100.0),
    "ssim": (-1.0, 1.0),
    "skeleton_f1_2px_euclidean": (0.0, 1.0),
    "skeleton_f1": (0.0, 1.0),
    "semantic_win_rate": (0.0, 1.0),
    "clip_fragment_ratio": (0.0, math.inf),
    "stage_transitions": (0.0, math.inf),
    "wall_time_s": (0.0, math.inf),
}
PAIR_PROVENANCE = (
    "reference_sha256", "evaluation_protocol_sha256", "software_sha256",
    "brush_config_sha256", "runtime_environment_sha256", "experiment_manifest_sha256",
)


def _finite_number(value: Any) -> bool:
    if type(value) is int:
        return abs(value) <= sys.float_info.max
    return type(value) is float and math.isfinite(value)


def _valid_metric(metric: str, value: Any) -> bool:
    minimum, maximum = METRIC_BOUNDS[metric]
    return _finite_number(value) and minimum <= value <= maximum


def _safe_mean(vals: Sequence[float]) -> float:
    return float(statistics.mean(vals)) if vals else 0.0


def _safe_std(vals: Sequence[float]) -> float:
    return float(statistics.stdev(vals)) if len(vals) >= 2 else 0.0


def _run_f1(run: Dict[str, Any]) -> Optional[float]:
    val = run.get("skeleton_f1_2px_euclidean", run.get("skeleton_f1"))
    return float(val) if _finite_number(val) else None


def _is_valid_run(run: Dict[str, Any]) -> bool:
    if not isinstance(run, dict):
        return False
    status = str(run.get("terminal_status") or "").upper()
    if status != "QUALITY_PASS":
        return False
    f1_key = "skeleton_f1_2px_euclidean" if "skeleton_f1_2px_euclidean" in run else "skeleton_f1"
    required = ("fidelity_score", "ssim", f1_key)
    return all(_valid_metric(key, run.get(key)) for key in required) and all(
        _valid_metric(key, run[key]) for key in METRIC_BOUNDS.keys() & run.keys()
    )


def _pair_key(run: Dict[str, Any]) -> Optional[Tuple[str, int, str]]:
    img = run.get("image_id") or run.get("reference_image")
    seed = run.get("seed")
    backend = run.get("backend")
    if not isinstance(img, str) or not img or type(seed) is not int or not isinstance(backend, str) or not backend:
        return None
    return (img, seed, backend)


def aggregate_arm_runs(arm_id: str, runs: Sequence[Dict[str, Any]]) -> ArmMetricSummary:
    """Aggregate multi-seed run metrics while keeping failed runs in the denominator."""
    total = len(runs)
    valid_runs = [r for r in runs if _is_valid_run(r)]
    fidelities = [float(r["fidelity_score"]) for r in valid_runs]
    ssims = [float(r["ssim"]) for r in valid_runs]
    f1s = [float(_run_f1(r) or 0.0) for r in valid_runs]
    sem_wins = [float(r.get("semantic_win_rate", 0.0)) for r in valid_runs]
    clip_ratios = [float(r.get("clip_fragment_ratio", 0.0)) for r in valid_runs]
    transitions = [float(r.get("stage_transitions", 0.0)) for r in valid_runs]
    wall_times = [float(r.get("wall_time_s", 0.0)) for r in valid_runs]
    pass_rate = round(len(valid_runs) / float(total), 4) if total > 0 else 0.0
    return ArmMetricSummary(
        arm_id=str(arm_id),
        n_total_runs=total,
        n_valid_runs=len(valid_runs),
        pass_rate=pass_rate,
        fidelity_mean=round(_safe_mean(fidelities), 4),
        fidelity_std=round(_safe_std(fidelities), 4),
        ssim_mean=round(_safe_mean(ssims), 4),
        skeleton_f1_mean=round(_safe_mean(f1s), 4),
        semantic_win_rate_mean=round(_safe_mean(sem_wins), 4),
        clip_fragment_ratio_mean=round(_safe_mean(clip_ratios), 4),
        stage_transitions_mean=round(_safe_mean(transitions), 2),
        wall_time_s_mean=round(_safe_mean(wall_times), 2),
        runs=tuple(dict(r) if isinstance(r, dict) else {} for r in runs),
    )


def evaluate_counterfactual_promotion(
    summaries: Dict[str, ArmMetricSummary],
    *,
    treatment_arm: str = "C",
    control_arm: str = "B",
    min_fidelity_gain: float = 0.5,
    min_semantic_win_rate: float = 0.05,
    max_clip_ratio: float = 0.55,
    min_pass_rate: float = 1.0,
    expected_pairs: Sequence[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    """DRAW-03: Require strict (image_id, seed, backend) pairing, QUALITY_PASS status, and full denominator."""
    if treatment_arm not in summaries or control_arm not in summaries:
        return {
            "status": "NOT_RUN",
            "promoted": False,
            "reason": f"missing_arm:{treatment_arm}_or_{control_arm}",
        }
    treat = summaries[treatment_arm]
    ctrl = summaries[control_arm]
    if treat.n_total_runs <= 0 or ctrl.n_total_runs <= 0:
        return {
            "status": "NOT_RUN",
            "promoted": False,
            "reason": "insufficient_runs",
        }

    # Reject if failed runs exist in denominator
    if treat.pass_rate < float(min_pass_rate) or ctrl.pass_rate < float(min_pass_rate):
        return {
            "status": "REJECTED_FAILED_RUNS",
            "promoted": False,
            "reason": f"pass_rate_below_threshold:treat={treat.pass_rate},ctrl={ctrl.pass_rate}",
            "treatment_pass_rate": treat.pass_rate,
            "control_pass_rate": ctrl.pass_rate,
        }

    # Strict pairing by (image_id, seed, backend)
    treat_by_key = {k: r for r in treat.runs if _is_valid_run(r) and (k := _pair_key(r)) is not None}
    ctrl_by_key = {k: r for r in ctrl.runs if _is_valid_run(r) and (k := _pair_key(r)) is not None}
    shared_keys = sorted(set(treat_by_key.keys()) & set(ctrl_by_key.keys()))
    if (not shared_keys or set(treat_by_key) != set(ctrl_by_key)
            or len(treat_by_key) != treat.n_total_runs or len(ctrl_by_key) != ctrl.n_total_runs):
        return {
            "status": "REJECTED_UNPAIRED",
            "promoted": False,
            "reason": "each_run_requires_one_unique_valid_pair",
            "paired_count": len(shared_keys),
        }

    for key in shared_keys:
        treatment, control = treat_by_key[key], ctrl_by_key[key]
        for field in PAIR_PROVENANCE:
            value = treatment.get(field)
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) or value != control.get(field):
                return {"status": "REJECTED_PROVENANCE", "promoted": False, "pair": key, "field": field}
        for run in (treatment, control):
            applied_seed = run.get("execution_seed")
            if (type(applied_seed) is not int or applied_seed != key[1]) and run.get("deterministic") is not True:
                return {"status": "REJECTED_PROVENANCE", "promoted": False, "pair": key, "field": "execution_seed"}
            if not _valid_metric("skeleton_f1_2px_euclidean", run.get("skeleton_f1_2px_euclidean")):
                return {"status": "REJECTED_METRICS", "promoted": False, "pair": key, "field": "skeleton_f1_2px_euclidean"}
        if any(not _valid_metric(field, treatment.get(field)) for field in ("semantic_win_rate", "clip_fragment_ratio")):
            return {
                "status": "REJECTED_METRICS", "promoted": False, "pair": key,
                "field": "semantic_win_rate_or_clip_fragment_ratio",
            }
    inventory = {_pair_key(run) for run in expected_pairs if isinstance(run, dict)} if expected_pairs is not None else set()
    if (not expected_pairs or None in inventory or len(inventory) != len(expected_pairs)
            or inventory != set(shared_keys)):
        return {"status": "REJECTED_INVENTORY", "promoted": False, "paired_count": len(shared_keys)}
    inventory_sha = hashlib.sha256(json.dumps(shared_keys, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    if any(treat_by_key[key]["experiment_manifest_sha256"] != inventory_sha for key in shared_keys):
        return {"status": "REJECTED_INVENTORY", "promoted": False, "reason": "inventory_hash_mismatch"}

    def mean_delta(metric: str) -> Decimal:
        return statistics.mean(
            Decimal(str(treat_by_key[key][metric])) - Decimal(str(ctrl_by_key[key][metric]))
            for key in shared_keys
        )

    sem_wins = [float(treat_by_key[k]["semantic_win_rate"]) for k in shared_keys]
    clip_ratios = [float(treat_by_key[k]["clip_fragment_ratio"]) for k in shared_keys]

    fidelity_delta = mean_delta("fidelity_score")
    ssim_delta = mean_delta("ssim")
    f1_delta = mean_delta("skeleton_f1_2px_euclidean")

    checks = {
        "paired_runs_ok": len(shared_keys) > 0,
        "pass_rate_ok": treat.pass_rate >= float(min_pass_rate) and ctrl.pass_rate >= float(min_pass_rate),
        "fidelity_gain_ok": fidelity_delta >= Decimal(str(min_fidelity_gain)),
        "ssim_non_regressing": ssim_delta >= Decimal("-0.005"),
        "skeleton_f1_non_regressing": f1_delta >= Decimal("-0.005"),
        "semantic_win_rate_ok": _safe_mean(sem_wins) >= float(min_semantic_win_rate),
        "clip_ratio_ok": _safe_mean(clip_ratios) <= float(max_clip_ratio),
    }
    promoted = all(checks.values())
    return {
        "status": "EFFECTIVE" if promoted else "PARTIAL",
        "promoted": promoted,
        "treatment_arm": treatment_arm,
        "control_arm": control_arm,
        "paired_count": len(shared_keys),
        "deltas": {
            "fidelity_delta": float(fidelity_delta),
            "ssim_delta": float(ssim_delta),
            "skeleton_f1_delta": float(f1_delta),
        },
        "checks": checks,
    }


def build_ablation_plan(
    arms: Sequence[str],
    seeds: Sequence[int],
    reference_images: Sequence[str],
    *,
    out_root: str = "outputs/r1_1_ablation",
) -> Dict[str, Any]:
    """Generate an executable multi-seed matrix using ONLY valid `run-v2` CLI flags & runner kwargs."""
    selected = []
    for arm_id in arms:
        key = str(arm_id).strip().upper()
        if key not in ABLATION_ARMS:
            raise ValueError(f"Unknown ablation arm: {arm_id!r}")
        selected.append(ABLATION_ARMS[key])

    jobs: List[Dict[str, Any]] = []
    for spec in selected:
        for img in reference_images:
            img_stem = Path(str(img)).stem
            for seed in seeds:
                out_dir = f"{out_root}/arm_{spec.arm_id}/{img_stem}_seed{int(seed)}"
                cli_argv = [
                    "run-v2",
                    "--image",
                    str(img),
                    "--out-dir",
                    out_dir,
                    "--backend",
                    spec.backend,
                    "--planner-mode",
                    spec.planner_mode,
                    "--release-id",
                    spec.release_id,
                ]
                if not spec.use_knowledge:
                    cli_argv.extend(["--no-kc", "--no-ke"])
                blocked = spec.require_uinput_pressure
                jobs.append(
                    {
                        "arm_id": spec.arm_id,
                        "arm_name": spec.name,
                        "image_id": img_stem,
                        "reference_image": str(img),
                        "seed": int(seed),
                        "backend": spec.backend,
                        "status": "BLOCKED_NATIVE_PRESSURE_UNVERIFIED" if blocked else "PLANNED",
                        "seed_is_assignment_only": True,
                        "cli_argv": None if blocked else cli_argv,
                        "runner_kwargs": None if blocked else {
                            "use_cognitive_knowledge": spec.use_knowledge,
                            "use_execution_knowledge": spec.use_knowledge,
                            "release_id": spec.release_id,
                            "backend": spec.backend,
                            "planner_mode": spec.planner_mode,
                        },
                    }
                )
    return {
        "schema_version": "r1.1-s08-v2",
        "arms": [asdict(s) for s in selected],
        "seeds": [int(s) for s in seeds],
        "reference_images": [str(i) for i in reference_images],
        "total_jobs": len(jobs),
        "jobs": jobs,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="R1.1 S08 5-Arm Ablation Runner & Paired Evaluator")
    parser.add_argument("--list-arms", action="store_true", help="List all 5 ablation arms as JSON.")
    parser.add_argument("--plan", action="store_true", help="Generate a multi-seed ablation plan JSON.")
    parser.add_argument("--arms", default="A,B,C,D,E", help="Comma-separated arm IDs (default: A,B,C,D,E).")
    parser.add_argument("--seeds", default="42,101,202", help="Comma-separated integer seeds.")
    parser.add_argument(
        "--images",
        default="sample_portrait_a.png,sample_portrait_b.png",
        help="Comma-separated reference image paths (general multi-image set).",
    )
    parser.add_argument("--evaluate-json", default="", help="Path to collected multi-arm run results JSON.")
    parser.add_argument("--out", default="", help="Optional output file path.")
    args = parser.parse_args(argv)

    if args.list_arms:
        payload: Any = {k: asdict(v) for k, v in ABLATION_ARMS.items()}
    elif args.evaluate_json:
        raw = json.loads(Path(args.evaluate_json).read_text(encoding="utf-8"))
        arm_runs = raw.get("arms", raw) if isinstance(raw, dict) else {}
        summaries = {
            arm_id: aggregate_arm_runs(arm_id, runs)
            for arm_id, runs in arm_runs.items()
            if isinstance(runs, list)
        }
        expected = raw.get("expected_pairs") if isinstance(raw, dict) else None
        expected = expected if isinstance(expected, list) else None
        payload = {
            "summaries": {
                k: {fk: fv for fk, fv in asdict(v).items() if fk != "runs"}
                for k, v in summaries.items()
            },
            "promotion_c_vs_b": evaluate_counterfactual_promotion(
                summaries, treatment_arm="C", control_arm="B", expected_pairs=expected,
            ),
            "promotion_d_vs_c": evaluate_counterfactual_promotion(
                summaries,
                treatment_arm="D",
                control_arm="C",
                min_fidelity_gain=0.1,
                expected_pairs=expected,
            ),
        }
    else:
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        images = [i.strip() for i in args.images.split(",") if i.strip()]
        payload = build_ablation_plan(arms=arms, seeds=seeds, reference_images=images)

    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
