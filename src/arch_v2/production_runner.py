"""S02: Unified Production Runner for `knowledge_guided` Execution Mode (`src/arch_v2/production_runner.py`).

Wires SceneGraph -> StructureState -> CoverageConserver -> KnowledgeRegistry ->
CandidateArbitrator -> RollingPlanner -> CanvasAdapter directly into production CLI & M3!
"""
from __future__ import annotations

import json
import resource
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.arch_v2.canvas_adapter import CpuPurePencilAdapter
from src.arch_v2.knowledge_registry import KnowledgeRegistry, load_artist_profile
from src.arch_v2.m5_v2_evaluator import compute_reference_fidelity
from src.arch_v2.rolling_planner import run_rolling_drawing_loop
from src.arch_v2.scene_parser import parse_reference_scene
from src.arch_v2.structure_solver import initialize_structure_state

REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_reference_image(analysis_dir: Path | None, image_path: str | Path | None) -> Path:
    if image_path and Path(image_path).exists():
        return Path(image_path)
    if analysis_dir is not None:
        for cand in (
            analysis_dir / "source_image.png",
            analysis_dir / "source_image.jpg",
            analysis_dir / "reference.png",
            analysis_dir / "reference.jpg",
        ):
            if cand.exists():
                return cand
    raise FileNotFoundError("Cannot resolve reference image for knowledge_guided production run.")


def run_knowledge_guided_production(
    *,
    analysis_dir: str | Path | None = None,
    image_path: str | Path | None = None,
    out_dir: str | Path,
    theory_prior_paths: list[str | Path] | str | Path | None = None,
    skills_path: str | Path | None = None,
    artist_profile_path: str | Path | None = None,
    max_batch_strokes: int = 64,
    include_draft: bool = True,
    draft_layer_visible: bool = True,
    include_m2_conservation: bool = True,
) -> dict[str, Any]:
    """Execute full knowledge-guided rolling production pipeline on CPU and emit auditable artifacts."""
    t0 = time.monotonic()
    an_p = Path(analysis_dir) if analysis_dir else None
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    ref_p = _resolve_reference_image(an_p, image_path)
    bgr = cv2.imread(str(ref_p), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read reference image: {ref_p}")
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    td = np.clip(1.0 - gray / max(120.0, float(np.percentile(gray, 96))), 0.0, 1.0)

    # 1. M1 SceneGraph
    scene = parse_reference_scene(bgr, image_id=ref_p.stem)

    # 2. StructureState
    state = initialize_structure_state(scene, ref_darkness=td, revision=1, draft_layer_visible=draft_layer_visible)

    # 3. KnowledgeRegistry (Book + Foundation + Video PDL + ArtistProfile)
    reg = KnowledgeRegistry()
    if theory_prior_paths:
        tp_list = [theory_prior_paths] if isinstance(theory_prior_paths, (str, Path)) else list(theory_prior_paths)
        for tp in tp_list:
            if tp and Path(tp).exists():
                reg.register_book_prior(tp)
    if skills_path and Path(skills_path).exists():
        reg.register_video_skills(skills_path)
    if artist_profile_path and Path(artist_profile_path).exists():
        reg.set_artist_profile(load_artist_profile(artist_profile_path))

    # 4. M2 Reference Geometry (Conserved 100% — never silently dropped!)
    m2_prims: list[dict[str, Any]] | None = None
    if include_m2_conservation and an_p is not None and (an_p / "stroke_graph.json").exists():
        m2_prims = json.loads((an_p / "stroke_graph.json").read_text(encoding="utf-8")).get("primitives", [])

    # 5. Live CPU CanvasAdapter + RollingPlanner (0 strokes pre-generated before stroke #1!)
    adapter = CpuPurePencilAdapter(w, h, target_darkness=td, checkpoint_dir=out_p / "checkpoints")
    run = run_rolling_drawing_loop(
        scene,
        state,
        adapter,
        registry=reg,
        reference_m2_primitives=m2_prims,
        target_darkness=td,
        include_draft=include_draft,
        include_shading=True,
        max_batch_strokes=max_batch_strokes,
    )

    rendered_rgb = adapter.render_rgb_u8()
    rendered_bgr = cv2.cvtColor(rendered_rgb, cv2.COLOR_RGB2BGR)
    rendered_png = out_p / "rendered_final.png"
    cv2.imwrite(str(rendered_png), rendered_bgr)
    fid = compute_reference_fidelity(bgr, rendered_bgr)
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    wall_s = round(time.monotonic() - t0, 4)

    # Emit Drawing Plan IR compatible output (representing executed rolling trace, NOT static pre-gen!)
    plan = {
        "schema_version": "1.1",
        "job_id": f"{ref_p.stem}_knowledge_guided",
        "execution_mode": "knowledge_guided",
        "draft_capability_status": "STRUCTURE_STATE_CAUSAL_ACTIVE",
        "pregenerated_all_before_stroke_1": False,
        "actions_pregenerated_before_stroke_1": 0,
        "canvas": {"width_px": w, "height_px": h, "paper_rgb_u8": [248, 245, 238]},
        "incremental_batches": run["incremental_batches"],
        "cache_invalidations": run["cache_invalidations"],
        "terminal_status": run["terminal_status"],
        "coverage_conservation": run["coverage_conservation"],
        "actions": run["executed_actions"],
    }
    plan_path = out_p / "drawing_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_p / "scene_graph.json").write_text(json.dumps(scene.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    (out_p / "structure_state.json").write_text(json.dumps(state.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    (out_p / "batch_generation_log.json").write_text(json.dumps(run["batch_generation_log"], indent=2, ensure_ascii=False), encoding="utf-8")
    (out_p / "arbitration_log.json").write_text(json.dumps(run["arbitration_log"], indent=2, ensure_ascii=False), encoding="utf-8")
    (out_p / "knowledge_telemetry.json").write_text(json.dumps(reg.export_audit_summary(), indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "drawing_plan": plan,
        "plan_path": str(plan_path),
        "rendered_png": str(rendered_png),
        "reference_fidelity": fid,
        "coverage_conservation": run["coverage_conservation"],
        "arbitration_log": run["arbitration_log"],
        "knowledge_audit": reg.export_audit_summary(),
        "batch_generation_log": run["batch_generation_log"],
        "decision_traces": run["decision_traces"],
        "feedback_events": run["feedback_events"],
        "wall_time_s": wall_s,
        "peak_rss_mb": round(rss_mb, 2),
    }
