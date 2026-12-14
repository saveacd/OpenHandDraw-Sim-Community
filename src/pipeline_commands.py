"""CLI Subcommand Dispatch Implementations for M1–M6 (Spec Section 12)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.backends.android_bridge import package_offline_android_bundle
from src.backends.calibration_patterns import build_calibration_plan, measure_calibration_sheet
from src.backends.krita_backend import execute_plan_in_krita
from src.m1_decomposer import decompose_artwork
from src.m2_vectorizer_py import extract_stroke_graph
from src.m3_choreographer import compile_drawing_plan
from src.m4_pure_pencil_renderer import render_plan_pure_pencil
from src.m5_qa_verifier import evaluate_drawing_execution
from src.m6_distiller import distill_artist_session
from src.runtime.recovery import resume_from_checkpoint

REPO_ROOT = Path(__file__).resolve().parents[1]


def cmd_analyze(args: argparse.Namespace) -> int:
    m1_res = decompose_artwork(args.image, args.out_dir, job_id=args.job_id)
    sg = extract_stroke_graph(args.out_dir, args.out_dir)
    print(
        json.dumps(
            {
                "status": "OK",
                "job_id": args.job_id,
                "objects": len(m1_res["artwork_ir"]["objects"]),
                "primitives": len(sg["primitives"]),
                "recomposition_mae": m1_res["artwork_ir"]["decomposition_summary"]["recomposition_mae"],
                "out_dir": str(args.out_dir),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def cmd_distill(args: argparse.Namespace) -> int:
    res = distill_artist_session(args.session_dir, args.out_dir, provider=args.provider)
    print(
        json.dumps(
            {
                "status": "OK",
                "session_id": res["session_id"],
                "provider_used": res["provider_used"],
                "skills_extracted": len(res["artist_skills_doc"]["skills"]),
                "artifacts": res["paths"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def cmd_import_knowledge(args: argparse.Namespace) -> int:
    from src.m6_distillation.offline_import import import_external_skills

    result = import_external_skills(args.package, args.exchange_manifest, args.store)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def cmd_export_theory(args: argparse.Namespace) -> int:
    from src.m6_distillation.theory_exchange import export_theory_excerpt

    result = export_theory_excerpt(args.source, args.out_dir, title=args.title, author=args.author,
                                   locator=args.locator, license_status=args.license_status, source_url=args.source_url)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def cmd_import_theory(args: argparse.Namespace) -> int:
    from src.m6_distillation.theory_exchange import import_external_theory

    result = import_external_theory(args.package, args.exchange_manifest, args.store)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def cmd_select_knowledge(args: argparse.Namespace) -> int:
    from src.m6_distillation.library import select_version

    print(json.dumps({"research_version": select_version(args.store, args.snapshot)}))
    return 0


def cmd_rollback_knowledge(args: argparse.Namespace) -> int:
    from src.m6_distillation.library import rollback_version

    print(json.dumps({"research_version": rollback_version(args.store, args.version)}))
    return 0


def cmd_compile(args: argparse.Namespace) -> int:
    bprof = (
        REPO_ROOT / "configs" / "brush_profiles" / "krita_pencil2_v1.json"
        if args.backend == "krita"
        else REPO_ROOT / "configs" / "brush_profiles" / "offline_pencil_hb_v1.json"
    )
    res = compile_drawing_plan(
        analysis_dir=args.analysis_dir,
        out_dir=args.out_dir,
        skills_path=args.skills if args.skills else None,
        theory_prior_path=args.theory_prior,
        knowledge_store=args.knowledge_store,
        knowledge_version=args.knowledge_version,
        brush_profile_path=bprof if bprof.exists() else None,
        mode=args.mode,
        execution_mode=getattr(args, 'execution_mode', 'legacy_reconstruct'),
    )
    if args.backend == "android":
        package_offline_android_bundle(res["drawing_plan"], Path(args.out_dir) / "android_bundle")
    print(
        json.dumps(
            {
                "status": "OK",
                "plan_path": res["plan_path"],
                "actions": len(res["drawing_plan"]["actions"]),
                "mode": args.mode,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def cmd_preview(args: argparse.Namespace) -> int:
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    res = render_plan_pure_pencil(plan, args.out_dir, save_snapshots=True)
    print(json.dumps({"status": "OK", **res}, indent=2, ensure_ascii=False))
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    out_p = Path(args.out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    plan = build_calibration_plan()
    plan_file = out_p / "calibration_plan.json"
    plan_file.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.backend == "offline":
        ex = render_plan_pure_pencil(plan, out_p)
        met = measure_calibration_sheet(ex["rendered_png"])
        print(json.dumps({"status": "OK", "metrics": met}, indent=2, ensure_ascii=False))
        return 0
    if args.backend == "krita":
        ex = execute_plan_in_krita(plan_file, out_p, record_video=True)
        met = measure_calibration_sheet(ex["rendered_png"])
        print(json.dumps({"status": "OK", "metrics": met}, indent=2, ensure_ascii=False))
        return 0
    ex = package_offline_android_bundle(plan, out_p)
    print(json.dumps(ex, indent=2, ensure_ascii=False))
    return 0


def cmd_execute(args: argparse.Namespace) -> int:
    plan_p = Path(args.plan)
    plan = json.loads(plan_p.read_text(encoding="utf-8"))
    if args.backend == "offline":
        res = render_plan_pure_pencil(plan, args.out_dir, save_snapshots=True)
    elif args.backend == "krita":
        res = execute_plan_in_krita(plan_p, args.out_dir, record_video=args.record_video)
    else:
        res = package_offline_android_bundle(plan, args.out_dir)

    if args.target_image and res.get("rendered_png"):
        qa = evaluate_drawing_execution(
            target_image_path=args.target_image,
            rendered_image_path=res["rendered_png"],
            plan_path=plan_p,
            trace_jsonl_path=res.get("trace_jsonl"),
            out_report_path=Path(args.out_dir) / "qa_report.json",
            backend_name=args.backend,
        )
        res["qa_summary"] = {
            "visual_score": qa["visual_fidelity"]["total_score_0_100"],
            "process_score": qa["process_plausibility"]["total_score_0_100"],
        }
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def cmd_qa(args: argparse.Namespace) -> int:
    rep = evaluate_drawing_execution(
        target_image_path=args.target,
        rendered_image_path=args.rendered,
        plan_path=args.plan,
        trace_jsonl_path=args.trace if args.trace else None,
        out_report_path=args.out,
    )
    print(
        json.dumps(
            {
                "status": "OK",
                "visual_score": rep["visual_fidelity"]["total_score_0_100"],
                "process_score": rep["process_plausibility"]["total_score_0_100"],
                "algorithmic_joint_pass": rep["dual_objective_algorithmic_pass"],
                "human_jury_status": rep["process_plausibility"]["external_human_jury_status"],
                "joint_pass": rep["dual_objective_joint_pass"],
                "report": str(args.out),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def cmd_resume(args: argparse.Namespace) -> int:
    res = resume_from_checkpoint(args.state_dir)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def cmd_run_guided(args: argparse.Namespace) -> int:
    from src.arch_v2.production_runner import run_knowledge_guided_production

    res = run_knowledge_guided_production(
        analysis_dir=args.analysis_dir if args.analysis_dir else None,
        image_path=args.image,
        out_dir=args.out_dir,
        theory_prior_paths=args.theory_prior,
        skills_path=args.skills if args.skills else None,
        artist_profile_path=args.artist_profile if args.artist_profile else None,
        max_batch_strokes=int(args.max_batch_strokes),
        backend=str(getattr(args, "backend", "cpu")),
        record_video=bool(getattr(args, "record_video", False)),
        strict_api=bool(getattr(args, "strict_api", False)),
    )
    print(json.dumps({
        "status": "OK",
        "execution_mode": "knowledge_guided",
        "plan_path": res["plan_path"],
        "rendered_png": res["rendered_png"],
        "incremental_batches": res["drawing_plan"]["incremental_batches"],
        "actions_pregenerated_before_stroke_1": res["drawing_plan"]["actions_pregenerated_before_stroke_1"],
        "reference_fidelity": res["reference_fidelity"],
        "coverage_conservation": res["coverage_conservation"],
    }, indent=2, ensure_ascii=False))
    return 0


def cmd_run_v2(args: argparse.Namespace) -> int:
    from src.v2.v2_production_runner import run_v2_llm_guided_production

    res = run_v2_llm_guided_production(
        image_path=args.image,
        analysis_dir=(args.analysis_dir or None),
        out_dir=args.out_dir,
        reference_scope=args.reference_scope,
        planner_mode=args.planner_mode,
        strategy_override=(args.strategy or None),
        cached_plan_path=(args.cached_plan or None),
        release_id=(args.release_id or None),
        max_batch_strokes=int(args.max_batch_strokes),
        backend=str(getattr(args, "backend", "cpu")),
        record_video=bool(getattr(args, "record_video", False)),
        strict_api=bool(getattr(args, "strict_api", False)),
        l1_request_limit=getattr(args, "l1_request_limit", None),
        http_attempt_limit=getattr(args, "http_attempt_limit", None),
        l1_rescue_limit=getattr(args, "l1_rescue_limit", 2),
        reserved_replan_requests=args.reserve_replan_requests,
        phase_review=args.phase_review,
        enable_priority_rules=getattr(args, "priority_rules", False),
        stage_aware_rollback=args.stage_aware_rollback,
        ribbon_feedback=getattr(args, "ribbon_feedback", False),
        separate_ink_passes=getattr(args, "separate_ink_passes", False),
        rank_cognitive_retrieval=args.rank_kc,
        contextual_kc=args.contextual_kc,
        arc_length_taper=args.arc_length_taper,
        local_curvature_window_px=args.curvature_window_px,
        motor_pixel_scale=args.motor_pixel_scale,
        local_pressure_search=args.local_pressure_search,
        fine_dab_integral=args.fine_dab_integral,
        local_width_search=args.local_width_search,
        hb_nib_calibration=args.hb_nib_calibration,
        hb_ink_limit=args.hb_ink_limit,
        defer_geometry_conflicts=args.defer_geometry_conflicts,
        use_cognitive_knowledge=args.use_cognitive_knowledge,
        use_execution_knowledge=args.use_execution_knowledge,
        profile_run=args.profile_run,
    )
    result = res.get("summary") or res.get("plan_result") or {}
    if not res.get("ok") and res.get("terminal_status") and "terminal_status" not in result:
        result = {**result, "terminal_status": res["terminal_status"]}
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if res.get("ok") else 1
