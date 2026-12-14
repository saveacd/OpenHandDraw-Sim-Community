"""M5 Automatic Dual-Objective Quality Evaluator & Residual Feedback Engine (Spec Section 10 & 11).

Upgrades over baseline:
- Replaces circular metadata-based process self-scoring with `src.m5_independent_critic`, which
  strips ALL planner strings (`stage`, `skill_ref`, `layer` names, `object_id`) and evaluates
  process plausibility strictly from physical `(x, y, pressure, t_ms, size_px)` kinematics,
  scanline/air-travel ergonomics, Viviani Two-Thirds Power Law regression, and chronological
  checkpoint PNG progression!
- Keeps visual fidelity protocol 100% frozen to `configs/eval_protocol_v1.json` (zero threshold lowering!).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

from src.contracts import validate_qa_report
from src.m5_independent_critic import evaluate_blind_process_plausibility


def _compute_darkness_and_lab(bgr_u8: np.ndarray, paper_rgb_u8: list[int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    rgb = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2RGB).astype(np.float32)
    if paper_rgb_u8 is None:
        p_est = np.percentile(rgb.reshape(-1, 3), 92.0, axis=0)
    else:
        p_est = np.array(paper_rgb_u8, dtype=np.float32)
    p_safe = np.maximum(40.0, p_est[None, None, :])
    trans = np.clip(rgb / p_safe, 0.0, 1.0)
    lum = 0.299 * trans[:, :, 0] + 0.587 * trans[:, :, 1] + 0.114 * trans[:, :, 2]
    darkness = np.clip(1.0 - lum, 0.0, 1.0)
    lab = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
    return darkness, lab


def _skeleton_f1_and_chamfer(
    target_fg: np.ndarray,
    render_fg: np.ndarray,
    tol_px: float = 2.0,
) -> tuple[float, float]:
    if not np.any(target_fg) and not np.any(render_fg):
        return 1.0, 0.0
    if not np.any(target_fg) or not np.any(render_fg):
        return 0.0, 25.0

    skel_t = skeletonize(target_fg > 0)
    skel_r = skeletonize(render_fg > 0)
    if not np.any(skel_t) or not np.any(skel_r):
        skel_t = target_fg > 0
        skel_r = render_fg > 0

    dt_to_r = distance_transform_edt(~skel_r)
    dt_to_t = distance_transform_edt(~skel_t)

    d_t2r = dt_to_r[skel_t]
    d_r2t = dt_to_t[skel_r]

    recall = float(np.mean(d_t2r <= tol_px))
    precision = float(np.mean(d_r2t <= tol_px))
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 1e-8 else 0.0
    sym_chamfer = 0.5 * (float(np.mean(d_t2r)) + float(np.mean(d_r2t)))
    return f1, sym_chamfer


def _roi_visual_score(
    t_dark: np.ndarray,
    r_dark: np.ndarray,
) -> float:
    t_fg = t_dark > 0.08
    r_fg = r_dark > 0.08
    if not np.any(t_fg):
        return 100.0 if not np.any(r_fg) else 80.0
    f1, cham = _skeleton_f1_and_chamfer(t_fg, r_fg, tol_px=2.0)
    union = cv2.dilate((t_fg | r_fg).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    fg_mae = float(np.mean(np.abs(t_dark[union] - r_dark[union]))) if np.any(union) else 0.0
    s_geom = 50.0 * f1 + 50.0 * math.exp(-cham / 2.5)
    s_tone = 100.0 * max(0.0, 1.0 - fg_mae / 0.24)
    return float(np.clip(0.60 * s_geom + 0.40 * s_tone, 0.0, 100.0))


def _discover_checkpoint_snapshots(rendered_image_path: str | Path) -> list[Path]:
    rdir = Path(rendered_image_path).resolve().parent
    snaps: list[Path] = []
    ckpt_sub = rdir / "checkpoints"
    if ckpt_sub.exists():
        snaps.extend(sorted(ckpt_sub.glob("ckpt_*.png")))
    snaps.extend(sorted(rdir.glob("krita_ckpt_*.png")))
    return snaps


def _trace_covers_plan(plan: dict[str, Any], trace: list[dict[str, Any]]) -> bool:
    actions = [(a.get("action_id"), a.get("op")) for a in plan.get("actions", [])]
    planned_ids = {aid for aid, _ in actions}
    if not actions or None in planned_ids or len(planned_ids) != len(actions):
        return False
    seen = set()
    witnessed = []
    for row in trace:
        if not isinstance(row, dict):
            return False
        aid, op = row.get("action_id"), row.get("op")
        if not isinstance(aid, str) or not aid or aid in seen:
            return False
        if row.get("tx_state") not in {"DRAWN", "VERIFIED", "VERIFIED_LIVE_PIXEL_READBACK", "DURABLE"}:
            return False
        seen.add(aid)
        if aid in planned_ids:
            witnessed.append((aid, op))
        elif op not in {"DRAW_STROKE", "ERASE_STROKE"}:
            return False
    return witnessed == actions


def evaluate_drawing_execution(
    target_image_path: str | Path,
    rendered_image_path: str | Path,
    plan_path: str | Path,
    trace_jsonl_path: str | Path | None = None,
    artwork_ir_path: str | Path | None = None,
    out_report_path: str | Path | None = None,
    backend_name: str = "offline_pure_pencil",
    real_hardware_pressure_verified: bool = False,
) -> dict[str, Any]:
    """Run full M5 Dual-Objective QA evaluation (with metadata-blind process critic) and emit `qa_report.json`."""
    t_bgr = cv2.imread(str(target_image_path), cv2.IMREAD_COLOR)
    r_bgr = cv2.imread(str(rendered_image_path), cv2.IMREAD_COLOR)
    if t_bgr is None or r_bgr is None:
        raise FileNotFoundError("Target or rendered image missing for M5 QA evaluation.")
    if t_bgr.shape[:2] != r_bgr.shape[:2]:
        r_bgr = cv2.resize(r_bgr, (t_bgr.shape[1], t_bgr.shape[0]), interpolation=cv2.INTER_AREA)

    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    artwork_ir = (
        json.loads(Path(artwork_ir_path).read_text(encoding="utf-8"))
        if artwork_ir_path and Path(artwork_ir_path).exists()
        else None
    )

    trace_records: list[dict[str, Any]] = []
    if trace_jsonl_path and Path(trace_jsonl_path).exists():
        for line in Path(trace_jsonl_path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                trace_records.append(json.loads(line))

    paper_rgb = plan.get("canvas", {}).get("paper_rgb_u8")
    t_dark, t_lab = _compute_darkness_and_lab(t_bgr, paper_rgb)
    r_dark, r_lab = _compute_darkness_and_lab(r_bgr, paper_rgb)

    # Foreground masks & union evaluation domain (Spec Section 11.1: NEVER full-white-dominated MAE!)
    t_fg = t_dark > 0.075
    r_fg = r_dark > 0.075
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    t_fg_dil = cv2.dilate(t_fg.astype(np.uint8), k_dil) > 0
    r_fg_dil = cv2.dilate(r_fg.astype(np.uint8), k_dil) > 0
    union_fg = t_fg_dil | r_fg_dil

    t_safe_zone = cv2.dilate(t_fg.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
    stray_bg_mask = (~t_safe_zone) & (r_dark > 0.18)
    stray_bg_ratio = float(np.mean(stray_bg_mask))
    stray_penalty = min(15.0, stray_bg_ratio * 220.0)

    # 1. Structure & proportion (20%)
    h, w = t_dark.shape
    if np.any(t_fg) and np.any(r_fg):
        ty, tx = np.where(t_fg)
        ry, rx = np.where(r_fg)
        bbox_err = (
            abs(float(np.min(tx) - np.min(rx))) / w
            + abs(float(np.max(tx) - np.max(rx))) / w
            + abs(float(np.min(ty) - np.min(ry))) / h
            + abs(float(np.max(ty) - np.max(ry))) / h
        ) * 0.25
        cent_err = math.hypot(
            (float(np.mean(tx)) - float(np.mean(rx))) / w,
            (float(np.mean(ty)) - float(np.mean(ry))) / h,
        )
        rel_struct_err = 0.6 * bbox_err + 0.4 * cent_err
        s_structure = 100.0 * math.exp(-rel_struct_err / 0.065)
    else:
        rel_struct_err = 1.0
        s_structure = 0.0

    # 2. Contour & centerline (25%): Skeleton F1 (2px) + Symmetric Chamfer
    skel_f1, sym_chamfer = _skeleton_f1_and_chamfer(t_fg, r_fg, tol_px=2.0)
    s_contour = 50.0 * skel_f1 + 50.0 * math.exp(-sym_chamfer / 2.5)

    # 3. Width & stroke morphology (15%)
    dt_t = cv2.distanceTransform(t_fg.astype(np.uint8), cv2.DIST_L2, 5)
    dt_r = cv2.distanceTransform(r_fg.astype(np.uint8), cv2.DIST_L2, 5)
    mean_wt = float(np.mean(dt_t[t_fg])) * 2.0 if np.any(t_fg) else 2.0
    mean_wr = float(np.mean(dt_r[r_fg])) * 2.0 if np.any(r_fg) else 0.0
    rel_width_err = abs(mean_wt - mean_wr) / max(1.0, mean_wt)
    s_width = 100.0 * math.exp(-rel_width_err / 0.35)

    # 4. Ink tone & value (15%)
    fg_mae = float(np.mean(np.abs(t_dark[union_fg] - r_dark[union_fg]))) if np.any(union_fg) else 1.0
    ink_ratio = float(np.sum(r_dark)) / max(1e-5, float(np.sum(t_dark)))
    p95_t = float(np.percentile(t_dark[t_fg], 95.0)) if np.any(t_fg) else 0.5
    p95_r = float(np.percentile(r_dark[r_fg], 95.0)) if np.any(r_fg) else 0.0
    deep_black_ratio = p95_r / max(0.1, p95_t)
    s_tone = 100.0 * max(0.0, 1.0 - fg_mae / 0.24) * math.exp(-0.25 * abs(math.log(max(0.2, min(3.0, ink_ratio)))))

    # 5. Key details ROI (eyes, hands, glasses, hair clumps) (15%)
    region_residuals: list[dict[str, Any]] = []
    feedback_recs: list[dict[str, Any]] = []
    roi_scores: list[float] = []

    if artwork_ir is not None:
        for obj in artwork_ir.get("objects", []):
            otype = obj["object_type"]
            if otype == "character":
                continue
            bx, by, bw_o, bh_o = [int(round(v)) for v in obj["bbox_xywh"]]
            x0, y0 = max(0, bx), max(0, by)
            x1, y1 = min(w, bx + max(1, bw_o)), min(h, by + max(1, bh_o))
            if x1 <= x0 + 2 or y1 <= y0 + 2:
                continue
            sub_t = t_dark[y0:y1, x0:x1]
            sub_r = r_dark[y0:y1, x0:x1]
            r_sc = _roi_visual_score(sub_t, sub_r)
            if otype in ("eye", "iris_pupil", "hand", "eyewear_glasses", "hair_clump", "hair_braid"):
                roi_scores.append(r_sc)

            t_mass = float(np.mean(sub_t))
            r_mass = float(np.mean(sub_r))
            signed_ink_gap = t_mass - r_mass
            region_residuals.append(
                {
                    "object_id": obj["object_id"],
                    "object_type": otype,
                    "bbox_xywh": [x0, y0, x1 - x0, y1 - y0],
                    "roi_visual_score": round(r_sc, 2),
                    "target_mean_darkness": round(t_mass, 4),
                    "rendered_mean_darkness": round(r_mass, 4),
                    "signed_darkness_deficit": round(signed_ink_gap, 4),
                }
            )
            if r_sc < 88.0 and abs(signed_ink_gap) > 0.015:
                if signed_ink_gap > 0.015:
                    gain = min(1.45, max(1.08, t_mass / max(0.02, r_mass)))
                    feedback_recs.append(
                        {
                            "target_module": "M3_parameter_optimizer",
                            "object_id": obj["object_id"],
                            "issue": "under_inked_region",
                            "recommended_pressure_gain": round(gain, 3),
                        }
                    )
                else:
                    gain = max(0.68, min(0.92, t_mass / max(0.02, r_mass)))
                    feedback_recs.append(
                        {
                            "target_module": "M3_parameter_optimizer",
                            "object_id": obj["object_id"],
                            "issue": "over_inked_region",
                            "recommended_pressure_gain": round(gain, 3),
                        }
                    )

    s_key_details = float(np.mean(roi_scores)) if roi_scores else float(0.5 * (s_contour + s_tone))

    # 6. Color tint (5%): CIE Lab a*, b* error over union foreground
    if np.any(union_fg):
        ab_mae = float(np.mean(np.abs(t_lab[:, :, 1:3][union_fg] - r_lab[:, :, 1:3][union_fg])))
    else:
        ab_mae = 10.0
    s_color = 100.0 * math.exp(-ab_mae / 12.0)

    # 7. Texture & grain (5%): High-frequency Laplacian energy ratio over foreground
    lap_t = np.abs(cv2.Laplacian(t_dark, cv2.CV_32F, ksize=3))
    lap_r = np.abs(cv2.Laplacian(r_dark, cv2.CV_32F, ksize=3))
    e_t = float(np.mean(lap_t[union_fg])) if np.any(union_fg) else 0.1
    e_r = float(np.mean(lap_r[union_fg])) if np.any(union_fg) else 0.0
    hf_rel_err = abs(e_t - e_r) / max(0.02, e_t)
    s_texture = 100.0 * math.exp(-hf_rel_err / 0.55)

    raw_visual_total = (
        0.20 * s_structure
        + 0.25 * s_contour
        + 0.15 * s_width
        + 0.15 * s_tone
        + 0.15 * s_key_details
        + 0.05 * s_color
        + 0.05 * s_texture
    ) - stray_penalty
    visual_total = round(float(np.clip(raw_visual_total, 0.0, 100.0)), 2)

    # Run 100% Metadata-Blind Independent Process Plausibility Critic!
    ckpt_snaps = _discover_checkpoint_snapshots(rendered_image_path)
    if Path(rendered_image_path).exists():
        ckpt_snaps = ckpt_snaps + [Path(rendered_image_path)]

    proc_total, proc_subscores, proc_stats = evaluate_blind_process_plausibility(
        plan=plan,
        trace_records=trace_records,
        target_darkness=t_dark,
        checkpoint_png_paths=ckpt_snaps,
        paper_rgb_u8=paper_rgb,
    )

    is_diag_reveal = "diagnostic" in backend_name.lower() or "reveal" in backend_name.lower()
    complete_trace = _trace_covers_plan(plan, trace_records)
    blank_start = complete_trace and trace_records[0].get("op") == "CREATE_CANVAS"
    hard_gates = {
        "started_from_blank_canvas": (not is_diag_reveal) and blank_start,
        "real_brush_no_reveal_mask": not is_diag_reveal,
        "complete_execution_trace": complete_trace,
        "real_hardware_pressure_verified": bool(real_hardware_pressure_verified),
        "all_hard_gates_passed": (not is_diag_reveal) and blank_start,
    }

    min_roi_ok = (min(roi_scores) >= 90.0) if roi_scores else (s_key_details >= 90.0)
    visual_passed = (visual_total >= 95.0) and min_roi_ok and hard_gates["all_hard_gates_passed"]
    proc_alg_passed = (
        (proc_total >= 90.0)
        and all(v >= 80.0 for v in proc_subscores.values())
        and hard_gates["all_hard_gates_passed"]
    )

    limitations = [
        "UNVERIFIED_EXTERNAL_HUMAN_JURY: Process score is computed by the metadata-blind biomechanical & snapshot critic (`m5_independent_critic.py`); external blind professional human artist review has not yet been conducted.",
    ]
    if not real_hardware_pressure_verified:
        limitations.append(
            f"PRESSURE_HARDWARE_NOTE: Backend '{backend_name}' did not execute over physical kernel /dev/uinput stylus hardware."
        )

    report = {
        "schema_version": "1.0",
        "job_id": plan.get("job_id", "job_qa"),
        "protocol_id": "ohd_eval_protocol_v1.0_frozen",
        "backend": backend_name,
        "provenance": "automated_brush_simulation",
        "hard_gates": hard_gates,
        "visual_fidelity": {
            "total_score_0_100": visual_total,
            "target_threshold": 95.0,
            "passed": bool(visual_passed),
            "subscores": {
                "structure_proportion": round(s_structure, 2),
                "contour_centerline": round(s_contour, 2),
                "width_stroke_morphology": round(s_width, 2),
                "ink_tone_value": round(s_tone, 2),
                "key_details_eye_hand_hair": round(s_key_details, 2),
                "color_tint": round(s_color, 2),
                "texture_grain": round(s_texture, 2),
                "background_stray_penalty": round(stray_penalty, 2),
            },
            "raw_metrics": {
                "foreground_weighted_mae": round(fg_mae, 5),
                "full_image_mae_diagnostic_only": round(float(np.mean(np.abs(t_dark - r_dark))), 5),
                "skeleton_f1_2px": round(skel_f1, 4),
                "symmetric_chamfer_px": round(sym_chamfer, 4),
                "ink_mass_ratio": round(ink_ratio, 4),
                "deep_black_p95_ratio": round(deep_black_ratio, 4),
                "mean_target_width_px": round(mean_wt, 3),
                "mean_rendered_width_px": round(mean_wr, 3),
                "lab_chroma_ab_mae": round(ab_mae, 4),
            },
        },
        "process_plausibility": {
            "total_score_0_100": proc_total,
            "target_threshold": 90.0,
            "passed_algorithmic_gate": bool(proc_alg_passed),
            "external_human_jury_status": "UNVERIFIED_EXTERNAL_HUMAN_JURY",
            "subscores": proc_subscores,
            "process_stats": proc_stats,
        },
        "dual_objective_algorithmic_pass": bool(visual_passed and proc_alg_passed),
        # The frozen final protocol requires an independent human jury.
        "dual_objective_joint_pass": False,
        "region_residuals": region_residuals,
        "feedback_recommendations": feedback_recs,
        "limitations_and_unverified": limitations,
    }

    validate_qa_report(report)
    if out_report_path is not None:
        out_p = Path(out_report_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
