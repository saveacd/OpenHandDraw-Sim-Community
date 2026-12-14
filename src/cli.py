"""Unified CLI entry point for OpenHandDraw-Sim V1.1 (Spec Section 12).

Subcommands:
  probe-env | analyze | distill | compile | preview | calibrate | execute | qa | resume
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any, Callable


def _load_optional_callable(mod_name: str, fn_name: str) -> Callable[..., Any] | None:
    try:
        mod = importlib.import_module(mod_name)
        fn = getattr(mod, fn_name, None)
        return fn if callable(fn) else None
    except ModuleNotFoundError:
        return None


def _not_implemented_exit(subcommand: str, target_module: str) -> int:
    payload = {
        "status": "NOT_IMPLEMENTED_YET",
        "subcommand": subcommand,
        "target_module": target_module,
        "message": f"Module {target_module} has not been implemented at current stage gate.",
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ohd",
        description="OpenHandDraw-Sim | Drawing research CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_probe = sub.add_parser("probe-env", help="Probe host environment, toolchains, permissions, and blockers")
    p_probe.add_argument("--out", default="outputs/p0/env_probe_report.json", help="Output JSON path")

    p_analyze = sub.add_parser("analyze", help="M1+M2: Decompose reference image and reconstruct Stroke Graph IR")
    p_analyze.add_argument("--image", required=True, help="Input PNG/JPG path")
    p_analyze.add_argument("--out-dir", required=True, help="Output directory for IRs and layers")
    p_analyze.add_argument("--job-id", default="job_analyze_001")

    p_distill = sub.add_parser("distill", help="M6: Distill artist events/video into parameterized Artist Skill IR")
    p_distill.add_argument("--session-dir", required=True, help="Input teaching clip / event directory")
    p_distill.add_argument("--out-dir", required=True, help="Output directory for events, evidence, and skills")
    p_distill.add_argument("--provider", choices=["local", "offline_bundle"], default="offline_bundle")

    p_import = sub.add_parser("import-knowledge", help="Validate an external video skill return and store a candidate snapshot")
    p_import.add_argument("--package", required=True, type=Path)
    p_import.add_argument("--exchange-manifest", required=True, type=Path)
    p_import.add_argument("--store", required=True, type=Path)

    p_book = sub.add_parser("export-theory", help="Prepare an authorized book excerpt for external analysis")
    p_book.add_argument("--source", required=True, type=Path)
    p_book.add_argument("--out-dir", required=True, type=Path)
    p_book.add_argument("--title", required=True)
    p_book.add_argument("--author", required=True)
    p_book.add_argument("--locator", required=True)
    p_book.add_argument("--license-status", required=True)
    p_book.add_argument("--source-url")

    p_theory = sub.add_parser("import-theory", help="Validate one returned theory pack and store a candidate")
    p_theory.add_argument("--package", required=True, type=Path)
    p_theory.add_argument("--exchange-manifest", required=True, type=Path)
    p_theory.add_argument("--store", required=True, type=Path)

    p_select = sub.add_parser("select-knowledge", help="Select a validated set of candidate snapshots for research")
    p_select.add_argument("--store", required=True, type=Path)
    p_select.add_argument("--snapshot", action="append", required=True)
    p_rollback = sub.add_parser("rollback-knowledge", help="Restore a previously selected research version")
    p_rollback.add_argument("--store", required=True, type=Path)
    p_rollback.add_argument("--version", required=True)

    p_compile = sub.add_parser("compile", help="M3: Compile Artwork IR + Stroke Graph + Skills into Drawing Plan IR")
    p_compile.add_argument("--analysis-dir", required=True, help="Directory with artwork_ir.json & stroke_graph.json")
    p_compile.add_argument("--skills", default="", help="Optional artist_skills.json path")
    p_compile.add_argument("--theory-prior", action="append", default=[], help="Mount a textbook candidate snapshot for this run")
    p_compile.add_argument("--knowledge-store", type=Path)
    p_compile.add_argument("--knowledge-version")
    p_compile.add_argument("--backend", choices=["offline", "krita", "android"], default="offline")
    p_compile.add_argument("--mode", choices=["A_raw", "B_struct", "C_motor", "D_skill", "E_full"], default="E_full")
    p_compile.add_argument("--execution-mode", choices=["legacy_reconstruct", "knowledge_guided"], default="legacy_reconstruct")

    p_guided = sub.add_parser("run-guided", help="V1.1 Production: Run knowledge-guided rolling planner end-to-end")
    p_guided.add_argument("--image", required=True, help="Input reference PNG/JPG path")
    p_guided.add_argument("--analysis-dir", default="", help="Optional M1+M2 analysis dir for reference conservation")
    p_guided.add_argument("--out-dir", required=True, help="Output directory")
    p_guided.add_argument("--theory-prior", action="append", default=[])
    p_guided.add_argument("--skills", default="")
    p_guided.add_argument("--artist-profile", default="")
    p_guided.add_argument("--max-batch-strokes", type=int, default=64)

    p_v2 = sub.add_parser("run-v2", help="V2.0-R2 Production: Dual-channel DKH + VAM + L1 Planner + PDL Compiler + Bionic L3")
    p_v2.add_argument("--image", required=True, help="Input reference PNG/JPG path")
    p_v2.add_argument("--analysis-dir", default="", help="Validated M1+M2 cache; defaults to generating or reusing out-dir/analysis")
    p_v2.add_argument("--reference-scope", choices=["auto", "full_scene", "eye_crop", "hair_clump_crop", "geometry_only"],
                      default="auto", help="Declare the input layout, or preserve geometry without semantic labels")
    p_v2.add_argument("--out-dir", required=True, help="Output directory")
    p_v2.add_argument("--planner-mode", choices=["plan_only", "cached_plan", "economy", "quality"], default="economy")
    p_v2.add_argument("--strategy", default="", help="Optional strategy override")
    p_v2.add_argument("--cached-plan", default="", help="Optional cached plan JSON for offline cached_plan mode")
    p_v2.add_argument("--release-id", default="rel_v2_2_real_video_distilled", help="DKH release_id")
    p_v2.add_argument("--max-batch-strokes", type=int, default=64)
    p_v2.add_argument("--backend", choices=["cpu", "krita"], default="cpu", help="Execution backend (cpu or live krita)")
    p_v2.add_argument("--record-video", action="store_true", help="Record unedited MP4 when backend=krita")
    p_v2.add_argument("--strict-api", action="store_true", help="Fail explicitly if live LLM API call fails (zero silent fallback)")
    p_v2.add_argument("--l1-request-limit", type=int, choices=[3, 6, 10, 20, 40],
                      help="Shared logical request cap for grounding, planning, phase review and rescue")
    p_v2.add_argument("--http-attempt-limit", type=int, default=None,
                      help="Shared relay attempt cap including retries, at least the logical request limit")
    p_v2.add_argument("--l1-rescue-limit", type=int, default=2,
                      help="Maximum runtime rescue attempts within the shared L1 budget")
    p_v2.add_argument("--reserve-replan-requests", type=int, default=0,
                      help="Reserve requests within the live planner budget for runtime replanning")
    p_v2.add_argument("--priority-rules", "--book-rules", action="store_true", help="Enable explicit K-C/K-E book rules")
    p_v2.add_argument("--phase-review", action="store_true",
                      help="Reserve one live review for a measured contour-to-shading transition")
    p_v2.add_argument("--stage-aware-rollback", action="store_true",
                      help="Enable experimental contour-aware rollback for lineart and repair")
    p_v2.add_argument("--ribbon-feedback", action="store_true",
                      help="Experimentally prioritize medial paths and limit ink on later ribbon strokes")
    p_v2.add_argument("--separate-ink-passes", action="store_true",
                      help="Observe between medial, ribbon and accent passes (implies --ribbon-feedback)")
    p_v2.add_argument("--rank-kc", action="store_true",
                      help="Rank K-C retrieval by applicability and text relevance")
    p_v2.add_argument("--contextual-kc", action="store_true",
                      help="Preserve structured K-C conditions and re-retrieve for canvas feedback")
    p_v2.add_argument("--arc-length-taper", action="store_true",
                      help="Measure pen taper along the path rather than by sample index")
    p_v2.add_argument("--curvature-window-px", type=float, default=None,
                      help="Use a fixed arc-length window for experimental curvature timing")
    p_v2.add_argument("--local-pressure-search", action="store_true",
                      help="Compare bounded pressure variants on CPU canvas copies before pencil strokes")
    p_v2.add_argument("--defer-geometry-conflicts", action="store_true",
                      help="Route contradictory semantic assignments to residual drawing tasks")
    p_v2.add_argument("--hb-ink-limit", action="store_true",
                      help="Limit fine HB fallback lines using the observed native canvas")
    p_v2.add_argument("--hb-nib-calibration", action="store_true",
                      help="Experimental Krita HB fine-nib ink calibration")
    p_v2.add_argument("--fine-dab-integral", action="store_true",
                      help="Experimental area-preserving thin CPU pencil tips")
    p_v2.add_argument("--local-width-search", action="store_true",
                      help="Compare bounded CPU pencil widths after optional pressure search")
    p_v2.add_argument("--motor-pixel-scale", type=float, default=None,
                      help="Target pixels per measured video pixel for fitted timing with --curvature-window-px")
    p_v2.add_argument("--no-kc", dest="use_cognitive_knowledge", action="store_false",
                      help="Disable cognitive knowledge for a controlled comparison")
    p_v2.add_argument("--no-ke", dest="use_execution_knowledge", action="store_false",
                      help="Disable execution knowledge for a controlled comparison")
    p_v2.add_argument("--profile-run", action="store_true", help="Record stage and backend batch timings")
    p_compile.add_argument("--out-dir", required=True, help="Output plan directory")

    p_preview = sub.add_parser("preview", help="M4 Offline: Render Drawing Plan with calibrated physical pencil engine")
    p_preview.add_argument("--plan", required=True, help="Path to drawing_plan.json")
    p_preview.add_argument("--out-dir", required=True, help="Output preview directory")

    p_cal = sub.add_parser("calibrate", help="M4: Run pressure/speed/curve calibration suite on target backend")
    p_cal.add_argument("--backend", choices=["offline", "krita", "android"], default="offline")
    p_cal.add_argument("--out-dir", required=True, help="Calibration output directory")

    p_exec = sub.add_parser("execute", help="M4: Execute Drawing Plan on target backend (offline, krita, android)")
    p_exec.add_argument("--backend", choices=["offline", "krita", "android"], required=True)
    p_exec.add_argument("--plan", required=True, help="Path to drawing_plan.json")
    p_exec.add_argument("--target-image", default="", help="Optional reference image ONLY for M5 QA feedback")
    p_exec.add_argument("--out-dir", required=True, help="Execution output directory")
    p_exec.add_argument("--record-video", action="store_true", help="Record X11/canvas drawing video")

    p_qa = sub.add_parser("qa", help="M5: Evaluate rendered output and execution trace on dual 95/90 protocol")
    p_qa.add_argument("--target", required=True, help="Reference image path")
    p_qa.add_argument("--rendered", required=True, help="Rendered image path")
    p_qa.add_argument("--plan", required=True, help="Drawing Plan JSON path")
    p_qa.add_argument("--trace", default="", help="Execution trace JSONL path")
    p_qa.add_argument("--out", required=True, help="Output qa_report.json path")

    p_resume = sub.add_parser("resume", help="Runtime: Resume interrupted execution from durable checkpoint")
    p_resume.add_argument("--state-dir", required=True, help="Checkpoint/execution directory")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "probe-env":
        from tools.probe_env import probe_environment

        report = probe_environment()
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"status": "OK", "report": str(out_path)}, indent=2))
        return 0

    dispatch_table = {
        "analyze": ("src.pipeline_commands", "cmd_analyze"),
        "distill": ("src.pipeline_commands", "cmd_distill"),
        "import-knowledge": ("src.pipeline_commands", "cmd_import_knowledge"),
        "export-theory": ("src.pipeline_commands", "cmd_export_theory"),
        "import-theory": ("src.pipeline_commands", "cmd_import_theory"),
        "select-knowledge": ("src.pipeline_commands", "cmd_select_knowledge"),
        "rollback-knowledge": ("src.pipeline_commands", "cmd_rollback_knowledge"),
        "compile": ("src.pipeline_commands", "cmd_compile"),
        "run-guided": ("src.pipeline_commands", "cmd_run_guided"),
        "run-v2": ("src.pipeline_commands", "cmd_run_v2"),
        "preview": ("src.pipeline_commands", "cmd_preview"),
        "calibrate": ("src.pipeline_commands", "cmd_calibrate"),
        "execute": ("src.pipeline_commands", "cmd_execute"),
        "qa": ("src.pipeline_commands", "cmd_qa"),
        "resume": ("src.pipeline_commands", "cmd_resume"),
    }
    mod_name, fn_name = dispatch_table[args.command]
    fn = _load_optional_callable(mod_name, fn_name)
    if fn is None:
        return _not_implemented_exit(args.command, f"{mod_name}.{fn_name}")
    return int(fn(args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
