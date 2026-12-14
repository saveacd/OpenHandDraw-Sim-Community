"""M5 v2.1 Independent Evidence-Verified Multi-Dimensional & Anti-Cheat Evaluator (`ohd_eval_protocol_v2.1`).

Strictly separated from frozen M5 v1 (`ohd_eval_protocol_v1.0_frozen` in `src/m5_qa_verifier.py`).
NEVER trusts self-reported metadata (`geometry_source`, `structure_revision`, `feedback_events`,
`residual_reduction`, or `effect_verified_count`) without independent geometric, temporal, or pixel verification.
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from skimage.morphology import skeletonize

FORBIDDEN_DECORATIVE_SKILL_REFS = {
    "human_loomis_construction_draft",
    "human_blockin_eyewear_glasses",
    "human_blockin_hand",
    "human_rough_silhouette_draft",
}


def audit_anti_fakery_violations(
    actions: list[dict[str, Any]],
    decision_traces: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Detect surface fakery: decorative drafts, unjustified WAITs, synthetic jitter, unmotivated erasures."""
    violations: list[dict[str, Any]] = []
    for a in actions:
        sref = str(a.get("skill_ref") or "")
        if sref in FORBIDDEN_DECORATIVE_SKILL_REFS:
            violations.append({"kind": "DECORATIVE_DRAFT", "action_id": a.get("action_id"), "detail": sref})
        if a.get("op") == "WAIT" and not a.get("sync_reason"):
            violations.append({"kind": "UNJUSTIFIED_WAIT", "action_id": a.get("action_id"), "detail": a.get("duration_ms")})
        if a.get("op") == "ERASE_STROKE" and not a.get("evidence_obs_revision"):
            violations.append({"kind": "UNMOTIVATED_ERASE", "action_id": a.get("action_id"), "detail": "missing_evidence_obs_revision"})
        if a.get("jitter_injected") is True:
            violations.append({"kind": "SYNTHETIC_JITTER", "action_id": a.get("action_id"), "detail": "jitter_injected=True"})
    return violations


def _reference_darkness(target_bgr, rendered_bgr, paper_rgb_u8):
    if target_bgr.shape[:2] != rendered_bgr.shape[:2]:
        rendered_bgr = cv2.resize(rendered_bgr, (target_bgr.shape[1], target_bgr.shape[0]), interpolation=cv2.INTER_AREA)
    p = np.maximum(40.0, np.array(paper_rgb_u8[::-1], dtype=np.float32))[None, None, :]
    t_tr = np.clip(target_bgr.astype(np.float32) / p, 0.0, 1.0)
    r_tr = np.clip(rendered_bgr.astype(np.float32) / p, 0.0, 1.0)
    t_d = np.clip(1.0 - (0.114 * t_tr[:, :, 0] + 0.587 * t_tr[:, :, 1] + 0.299 * t_tr[:, :, 2]), 0.0, 1.0)
    r_d = np.clip(1.0 - (0.114 * r_tr[:, :, 0] + 0.587 * r_tr[:, :, 1] + 0.299 * r_tr[:, :, 2]), 0.0, 1.0)

    fg_mask = (t_d > 0.06) | (r_d > 0.06)
    return t_d, r_d, fg_mask


def diagnose_foreground_ink(
    target_bgr: np.ndarray, rendered_bgr: np.ndarray,
    paper_rgb_u8: tuple[int, int, int] = (248, 245, 238),
) -> dict[str, Any]:
    """Attribute foreground MAE to visible deficits and excess, without changing scoring.

    Distance to visible ink is not proof of which pen paths touched the pixel.
    All contributions share the foreground union denominator.
    """
    target, actual, union = _reference_darkness(target_bgr, rendered_bgr, paper_rgb_u8)
    count = int(union.sum())
    delta = target - actual
    visible = actual > .06
    missing = union & ~visible
    adjacent = np.zeros_like(missing)
    if missing.any() and visible.any():
        distance = cv2.distanceTransform((~visible).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        adjacent = missing & (distance <= 2.)
    masks = {
        "below_threshold_near_visible_2px": adjacent,
        "below_threshold_far_or_no_visible_ink": missing & ~adjacent,
        "visible_but_light": visible & (delta > 0),
        "excess": union & (delta < 0),
    }
    return {
        "foreground_pixels": count,
        "pixels": {k: int(mask.sum()) for k, mask in masks.items()},
        "mae_contributions": {
            k: round(float(np.abs(delta[mask]).sum(dtype=np.float64)) / max(count, 1), 8)
            for k, mask in masks.items()
        },
    }


def compute_reference_fidelity(
    target_bgr: np.ndarray,
    rendered_bgr: np.ndarray,
    paper_rgb_u8: list[int] | tuple[int, ...] = (248, 245, 238),
) -> dict[str, float]:
    """Compute independent reference fidelity metrics without altering frozen M5 v1."""
    t_d, r_d, fg_mask = _reference_darkness(target_bgr, rendered_bgr, paper_rgb_u8)
    fg_mae = float(np.mean(np.abs(t_d[fg_mask] - r_d[fg_mask]))) if np.any(fg_mask) else 0.0
    full_mae = float(np.mean(np.abs(t_d - r_d)))

    t_sk = skeletonize(t_d > 0.14)
    r_sk = skeletonize(r_d > 0.14)
    if np.any(t_sk) and np.any(r_sk):
        k5 = np.ones((5, 5), np.uint8)
        t_dil = cv2.dilate(t_sk.astype(np.uint8), k5) > 0
        r_dil = cv2.dilate(r_sk.astype(np.uint8), k5) > 0
        prec = float(np.mean(t_dil[r_sk]))
        rec = float(np.mean(r_dil[t_sk]))
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    else:
        f1 = 0.0

    fidelity_score = max(0.0, min(100.0, 100.0 * (0.55 * f1 + 0.45 * max(0.0, 1.0 - fg_mae * 4.0))))

    # AUD-D06: Independent structural & geometric fidelity metrics (SSIM + symmetric Chamfer distance)
    try:
        from skimage.metrics import structural_similarity as _ssim
        ssim_val = float(_ssim(t_d, r_d, data_range=1.0))
    except Exception:
        ssim_val = 0.0
    if np.any(t_sk) and np.any(r_sk):
        dt_t = cv2.distanceTransform((~t_sk).astype(np.uint8), cv2.DIST_L2, 5)
        dt_r = cv2.distanceTransform((~r_sk).astype(np.uint8), cv2.DIST_L2, 5)
        chamfer_px = 0.5 * (float(np.mean(dt_t[r_sk])) + float(np.mean(dt_r[t_sk])))
        e_prec = float(np.mean(dt_t[r_sk] <= 2.0 + 1e-6))
        e_rec = float(np.mean(dt_r[t_sk] <= 2.0 + 1e-6))
        f1_euc = (2.0 * e_prec * e_rec / (e_prec + e_rec)) if (e_prec + e_rec) > 0 else 0.0
    else:
        chamfer_px = 999.0
        f1_euc = 0.0

    return {
        "foreground_mae": round(fg_mae, 5),
        "full_image_mae": round(full_mae, 5),
        "skeleton_f1_2px": round(f1, 4),
        "skeleton_f1_2px_euclidean": round(f1_euc, 4),
        "skeleton_f1_norm": "L_inf_square_5x5",
        "fidelity_score_0_100": round(fidelity_score, 2),
        "ssim_0_1": round(ssim_val, 4),
        "chamfer_distance_px": round(chamfer_px, 4),
    }


def verify_independent_counterfactual(proof: dict[str, Any] | None) -> tuple[bool, str]:
    """Independently verify structural anchor counterfactual geometry: localized shift, unrelated invariance, exact restore."""
    if not proof or not isinstance(proof, dict):
        return False, "MISSING_INDEPENDENT_COUNTERFACTUAL_PROOF"
    try:
        b_dep = proof["baseline_dependent_pts"]
        p_dep = proof["perturbed_dependent_pts"]
        r_dep = proof["restored_dependent_pts"]
        b_unrel = proof["baseline_unrelated_pts"]
        p_unrel = proof["perturbed_unrelated_pts"]
        exp_dx = float(proof["expected_dx"])
        exp_dy = float(proof["expected_dy"])
    except (KeyError, TypeError, ValueError):
        return False, "INCOMPLETE_COUNTERFACTUAL_PROOF"

    if not b_dep or len(b_dep) != len(p_dep) or len(b_dep) != len(r_dep):
        return False, "INVALID_DEPENDENT_POINT_ARRAYS"
    if abs(exp_dx) < 1e-3 and abs(exp_dy) < 1e-3:
        return False, "ZERO_EXPECTED_INTERVENTION"

    # 1. Exact restoration check (rejects random jitter!)
    max_restore_err = max(math.hypot(r["x"] - b["x"], r["y"] - b["y"]) for b, r in zip(b_dep, r_dep))
    if max_restore_err > 1e-2:
        return False, f"RESTORE_NOT_REPRODUCIBLE:{max_restore_err:.4f}"

    # 2. Unrelated region invariance
    if b_unrel and p_unrel and len(b_unrel) == len(p_unrel):
        max_unrel_err = max(math.hypot(p["x"] - b["x"], p["y"] - b["y"]) for b, p in zip(b_unrel, p_unrel))
        if max_unrel_err > 1e-2:
            return False, f"UNRELATED_REGION_MOVED:{max_unrel_err:.4f}"

    # 3. Dependent region moved in expected direction & magnitude
    mean_dx = float(np.mean([p["x"] - b["x"] for b, p in zip(b_dep, p_dep)]))
    mean_dy = float(np.mean([p["y"] - b["y"] for b, p in zip(b_dep, p_dep)]))
    shift_err = math.hypot(mean_dx - exp_dx, mean_dy - exp_dy)
    if shift_err > max(2.0, 0.25 * math.hypot(exp_dx, exp_dy)):
        return False, f"SHIFT_MISMATCH:got=({mean_dx:.2f},{mean_dy:.2f}),exp=({exp_dx:.2f},{exp_dy:.2f})"

    return True, "VERIFIED"


def verify_incremental_batch_authenticity(
    batch_log: list[dict[str, Any]] | None,
    *,
    actions_pregenerated_before_stroke_1: int,
    cache_invalidations: int,
    pregenerated_all_before_stroke_1: bool,
) -> tuple[bool, str]:
    """Verify genuine incremental rolling execution (rejects sliced static pre-compiled plans)."""
    if pregenerated_all_before_stroke_1 or actions_pregenerated_before_stroke_1 > 0:
        return False, "PREGENERATED_STATIC_PLAN"
    if not batch_log or len(batch_log) < 2:
        return False, "INSUFFICIENT_INCREMENTAL_BATCHES"
    if cache_invalidations < 1:
        return False, "NO_CACHE_INVALIDATION_EVIDENCE"
    revs = [b.get("state_revision_in") for b in batch_log]
    times = [b.get("generated_at_monotonic_s") for b in batch_log]
    if any(r is None for r in revs) or len(set(revs)) < 2:
        return False, "STATIC_STATE_REVISION_ACROSS_BATCHES"
    if any(t is None for t in times):
        return False, "MISSING_MONOTONIC_BATCH_TIMESTAMPS"
    if any(times[i] < times[i - 1] for i in range(1, len(times))):
        return False, "NON_MONOTONIC_BATCH_TIMESTAMPS"
    # Detect sliced static plan (all batches generated at the exact same instant < 1e-6s apart)
    if (times[-1] - times[0]) < 1e-5:
        return False, "SUSPECTED_SLICED_STATIC_PLAN"
    return True, "VERIFIED"


def verify_independent_canvas_feedback(proofs: list[dict[str, Any]] | None) -> tuple[bool, float, str]:
    """Independently compute pixel-level residual recovery from real canvas snapshots; blocks deliberate self-sabotage."""
    if not proofs:
        return False, 0.0, "MISSING_PIXEL_FEEDBACK_PROOF"
    valid_gains: list[float] = []
    for pr in proofs:
        if not pr.get("is_external_perturbation", False):
            # Reject self-inflicted deliberate mistakes claiming repair gain!
            return False, 0.0, "REJECTED_NON_EXTERNAL_OR_DELIBERATE_MISTAKE"
        try:
            tgt = pr["target_bgr"]
            pert = pr["perturbed_bgr"]
            after = pr["after_repair_bgr"]
            before = pr.get("before_bgr")
        except KeyError:
            return False, 0.0, "MISSING_SNAPSHOT_ARRAYS"
        if not (isinstance(tgt, np.ndarray) and isinstance(pert, np.ndarray) and isinstance(after, np.ndarray)):
            return False, 0.0, "INVALID_SNAPSHOT_TYPE"
        m_pert = compute_reference_fidelity(tgt, pert)["foreground_mae"]
        m_after = compute_reference_fidelity(tgt, after)["foreground_mae"]
        if m_after >= m_pert - 1e-4:
            return False, 0.0, f"NO_NET_PIXEL_RECOVERY:{m_pert:.5f}->{m_after:.5f}"
        # If before_bgr provided, verify repair did not end significantly worse than clean pre-perturbation state
        if isinstance(before, np.ndarray):
            m_before = compute_reference_fidelity(tgt, before)["foreground_mae"]
            if m_after > m_before + 0.05:
                return False, 0.0, f"RECOVERY_BELOW_CLEAN_BASELINE:{m_after:.5f}>{m_before:.5f}"
        valid_gains.append(m_pert - m_after)

    return True, round(float(sum(valid_gains)), 5), "VERIFIED"


def evaluate_m5_v2(
    target_bgr: np.ndarray | None,
    rendered_bgr: np.ndarray | None,
    actions: list[dict[str, Any]],
    *,
    canvas_wh: tuple[int, int] = (512, 512),
    decision_traces: list[dict[str, Any]] | None = None,
    knowledge_telemetry: dict[str, Any] | None = None,
    feedback_events: list[dict[str, Any]] | None = None,
    perf_stats: dict[str, Any] | None = None,
    incremental_batches: int = 0,
    pregenerated_all_before_stroke_1: bool = True,
    actions_pregenerated_before_stroke_1: int = 0,
    batch_generation_log: list[dict[str, Any]] | None = None,
    cache_invalidations: int = 0,
    independent_counterfactual_proof: dict[str, Any] | None = None,
    independent_feedback_proofs: list[dict[str, Any]] | None = None,
    independent_knowledge_delta_verified: bool = False,
) -> dict[str, Any]:
    """Evaluate drawing system across 5 orthogonal dimensions using ONLY independently verified evidence."""
    traces = decision_traces or []
    kt = knowledge_telemetry or {}
    violations = audit_anti_fakery_violations(actions, traces)

    # 1. Reference Fidelity
    if target_bgr is not None and rendered_bgr is not None:
        ref_fid = compute_reference_fidelity(target_bgr, rendered_bgr)
    else:
        ref_fid = {"foreground_mae": None, "full_image_mae": None, "skeleton_f1_2px": None, "fidelity_score_0_100": None}

    # 2. Drawing Capability — ZERO trust in self-reported metadata!
    stroke_acts = [a for a in actions if a.get("op") == "DRAW_STROKE"]
    target_acts = [a for a in stroke_acts if a.get("stage") != "structure_draft"]
    claimed_semantic = [
        a for a in target_acts
        if a.get("geometry_source") == "semantic_structure_solver"
        and a.get("structure_revision") is not None
        and int(a.get("structure_revision", -1)) >= 0
    ]
    semantic_ratio = len(claimed_semantic) / float(max(1, len(target_acts)))

    # 2a. Structural Causality requires INDEPENDENT counterfactual verification!
    cf_ok, cf_reason = verify_independent_counterfactual(independent_counterfactual_proof)
    has_decorative_violation = any(v["kind"] in ("DECORATIVE_DRAFT", "SYNTHETIC_JITTER") for v in violations)
    if has_decorative_violation or not cf_ok or not claimed_semantic:
        structural_causality = 0.0
    else:
        structural_causality = min(100.0, 50.0 + 50.0 * min(1.0, semantic_ratio * 2.5))

    # 2b. Skill Applicability requires INDEPENDENT knowledge causal delta verification!
    executed_rules = int(kt.get("executed_count", 0))
    verified_rules = int(kt.get("effect_verified_count", 0))
    if not independent_knowledge_delta_verified or executed_rules == 0:
        skill_applicability = 0.0
    else:
        skill_applicability = min(100.0, 100.0 * (verified_rules / float(max(1, executed_rules))))

    # 2c. Task Dependency / Incremental Rolling requires INDEPENDENT batch log authenticity!
    inc_ok, inc_reason = verify_incremental_batch_authenticity(
        batch_generation_log,
        actions_pregenerated_before_stroke_1=actions_pregenerated_before_stroke_1,
        cache_invalidations=cache_invalidations,
        pregenerated_all_before_stroke_1=pregenerated_all_before_stroke_1,
    )
    if any(v["kind"] == "UNJUSTIFIED_WAIT" for v in violations) or not inc_ok:
        task_dependency = 0.0
    else:
        task_dependency = min(100.0, 50.0 + 50.0 * min(1.0, len(batch_generation_log or []) / 4.0))

    # 2d. State Feedback & Repair Gain require INDEPENDENT pixel snapshot verification!
    has_unmotivated_erase = any(v["kind"] == "UNMOTIVATED_ERASE" for v in violations)
    fb_ok, verified_gain, fb_reason = verify_independent_canvas_feedback(independent_feedback_proofs)
    if has_unmotivated_erase or not fb_ok:
        state_feedback = 0.0
        repair_gain = 0.0
    else:
        state_feedback = min(100.0, 60.0 + 40.0 * min(1.0, len(independent_feedback_proofs or []) / 2.0))
        repair_gain = min(100.0, 100.0 * min(1.0, verified_gain * 8.0))

    capability_total = round(
        0.30 * structural_causality
        + 0.25 * skill_applicability
        + 0.20 * task_dependency
        + 0.15 * state_feedback
        + 0.10 * repair_gain,
        2,
    )

    # 3. Process Behavior (resolution-normalized)
    diag = max(1.0, math.hypot(canvas_wh[0], canvas_wh[1]))
    lens, jumps = [], []
    prev_xy = None
    for a in target_acts:
        pts = a.get("points") or []
        if len(pts) < 2:
            continue
        if prev_xy is not None:
            jumps.append(math.hypot(pts[0]["x"] - prev_xy[0], pts[0]["y"] - prev_xy[1]))
        prev_xy = (pts[-1]["x"], pts[-1]["y"])
        lens.append(sum(math.hypot(pts[i]["x"] - pts[i - 1]["x"], pts[i]["y"] - pts[i - 1]["y"]) for i in range(1, len(pts))))
    lens.sort()
    jumps.sort()
    p50_len = lens[len(lens) // 2] if lens else 0.0
    p90_jump = jumps[int(len(jumps) * 0.9)] if jumps else 0.0
    short_ratio = sum(1 for l in lens if l < 10.0) / float(max(1, len(lens)))

    return {
        "protocol_id": "ohd_eval_protocol_v2.1_independent_verified",
        "reference_fidelity": ref_fid,
        "drawing_capability": {
            "total_capability_0_100": capability_total,
            "structural_causality": round(structural_causality, 2),
            "skill_applicability": round(skill_applicability, 2),
            "task_dependency": round(task_dependency, 2),
            "state_feedback": round(state_feedback, 2),
            "repair_gain": round(repair_gain, 2),
            "semantic_stroke_ratio": round(semantic_ratio, 4),
            "independent_verification": {
                "counterfactual_ok": cf_ok,
                "counterfactual_reason": cf_reason,
                "incremental_ok": inc_ok,
                "incremental_reason": inc_reason,
                "pixel_feedback_ok": fb_ok,
                "pixel_feedback_reason": fb_reason,
                "verified_pixel_gain": verified_gain,
                "knowledge_delta_verified": independent_knowledge_delta_verified,
            },
            "anti_fakery_violations": violations,
            "anti_fakery_clean": len(violations) == 0,
        },
        "process_behavior": {
            "target_stroke_count": len(target_acts),
            "stroke_len_p50_px": round(p50_len, 2),
            "stroke_len_p50_norm_diag": round(p50_len / diag, 5),
            "short_stroke_under_10px_ratio": round(short_ratio, 4),
            "air_jump_p90_px": round(p90_jump, 2),
            "air_jump_p90_norm_diag": round(p90_jump / diag, 5),
        },
        "cpu_performance": perf_stats or {"gpu_used": False, "per_stroke_cloud_llm": False},
        "human_blind_review": {
            "status": "UNVERIFIED_PENDING_HUMAN_JURY",
            "note": "Algorithmic scores are engineering diagnostics and must never be interpreted as human-likeness probability.",
        },
    }


def measure_local_canvas(
    reference: np.ndarray, observed: np.ndarray, highlights: np.ndarray,
    *, highlight_observation: np.ndarray | None = None,
) -> dict[str, float | None]:
    """Measure local observed ink, including unsupported marks and missing geometry."""
    ref_fg = reference > .09
    drawn_fg = observed > .085
    highlight_fg = drawn_fg if highlight_observation is None else highlight_observation > .085
    union = ref_fg | drawn_fg
    ref_count = int(ref_fg.sum())
    draw_count = int(drawn_fg.sum())
    kernel = np.ones((3, 3), dtype=np.uint8)
    supported = cv2.dilate(ref_fg.astype(np.uint8), kernel).astype(bool) if ref_fg.size else ref_fg
    detected = cv2.dilate(drawn_fg.astype(np.uint8), kernel).astype(bool) if drawn_fg.size else drawn_fg
    recall = float((ref_fg & detected).sum()) / ref_count if ref_count else None
    precision = float((drawn_fg & supported).sum()) / draw_count if draw_count else 0.
    contour_f1 = 2 * precision * recall / (precision + recall) if recall and precision else (0. if ref_count else None)
    return {
        "coverage_ratio": recall,
        "contour_f1": contour_f1,
        "foreground_mae": float(np.abs(reference - observed)[union].mean()) if union.any() else None,
        "highlight_spill": float(highlight_fg[highlights].mean()) if highlights.any() else None,
        "false_positive_ratio": float((drawn_fg & ~supported).sum()) / max(1, draw_count),
        "overink_ratio": float((drawn_fg & (observed - reference > .20)).sum()) / max(1, draw_count),
        "ink_to_target_area_ratio": draw_count / ref_count if ref_count else None,
    }
