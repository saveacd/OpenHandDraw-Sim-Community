"""T16: Dual-Backend Canvas Adapter Verification — CPU Renderer & Real Headless Krita 5.1.5 (R07)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.arch_v2.canvas_adapter import CpuPurePencilAdapter
from src.arch_v2.contracts import StrokePlan

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_t16_cpu_adapter_real_readback_checkpoint_and_no_replay_resume(tmp_path: Path) -> None:
    """CPU adapter reads real pixels, persists checkpoints, restores cleanly, and never replays committed strokes."""
    ad = CpuPurePencilAdapter(160, 160, checkpoint_dir=tmp_path / "ckpts")
    s1 = StrokePlan(
        stroke_id="st_001",
        task_id="t1",
        object_id="head_0",
        stage="lineart",
        layer="main_lineart",
        geometry_source="semantic_structure_solver",
        structure_revision=1,
        points=[{"x": 30.0, "y": 80.0, "pressure": 0.7, "t_ms": 0.0}, {"x": 130.0, "y": 80.0, "pressure": 0.7, "t_ms": 50.0}],
        brush_ref="pencil_hb_calibrated",
        size_px=3.0,
        color_srgb_u8=[20, 20, 20],
        planned_duration_ms=50.0,
    )
    obs0 = ad.observe({"box": [20.0, 60.0, 120.0, 40.0]})
    rec1 = ad.execute_bounded_batch([s1])
    obs1 = ad.observe({"box": [20.0, 60.0, 120.0, 40.0]})
    assert obs1.frame_hash != obs0.frame_hash
    assert obs1.region_metrics["box"]["mean_darkness"] > obs0.region_metrics["box"]["mean_darkness"]
    assert rec1["executed_count"] == 1 and rec1["planned_duration_ms"] == 50.0

    # Persist checkpoint and simulate crash/restart in a fresh adapter instance!
    ad.checkpoint("cp_1", state_revision=2, pending_task_ids=["t2"])
    ad2 = CpuPurePencilAdapter(160, 160, checkpoint_dir=tmp_path / "ckpts")
    rest = ad2.restore("cp_1")
    assert rest["restored"] is True and rest["pending_task_ids"] == ["t2"]
    # Re-submitting s1 must SKIP (0 re-executed!)
    rec_dup = ad2.execute_bounded_batch([s1])
    assert rec_dup["executed_count"] == 0 and rec_dup["skipped_already_committed"] == 1


def test_t16_real_krita_live_pixel_readback_and_no_replay_resume(tmp_path: Path) -> None:
    """Real Krita 5.1.5 headless run: verifies live VERIFY_REGION pixel readback & committed_action_ids skip."""
    if not shutil.which("krita") or not shutil.which("xvfb-run"):
        pytest.skip("Krita/xvfb-run not available for real T16 test")

    out_dir = tmp_path / "krita_t16"
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = {
        "schema_version": "1.0",
        "job_id": "t16_real_krita_live_obs",
        "execution_mode": "knowledge_guided",
        "canvas": {"width_px": 200, "height_px": 200, "paper_rgb_u8": [248, 245, 238]},
        "actions": [
            {"action_id": "K000", "op": "CREATE_CANVAS", "stage": "layout", "requires": []},
            {"action_id": "K001", "op": "CREATE_LAYER", "layer": "main_lineart", "blend_mode": "multiply", "opacity": 1.0, "stage": "lineart", "requires": ["K000"]},
            {
                "action_id": "K002",
                "op": "DRAW_STROKE",
                "layer": "main_lineart",
                "stage": "lineart",
                "brush_ref": "pencil_hb_calibrated",
                "size_px": 3.0,
                "color_srgb_u8": [25, 25, 25],
                "points": [{"x": 40.0, "y": 100.0, "pressure": 0.7, "t_ms": 0.0}, {"x": 160.0, "y": 100.0, "pressure": 0.7, "t_ms": 45.0}],
                "requires": ["K001"],
            },
            {
                "action_id": "K003",
                "op": "VERIFY_REGION",
                "object_id": "head_0",
                "check_name": "mid_stage_live_check",
                "bbox_xywh": [20.0, 20.0, 160.0, 160.0],
                "stage": "lineart",
                "requires": ["K002"],
            },
            {"action_id": "K004", "op": "CHECKPOINT", "stage": "lineart", "requires": ["K003"]},
        ],
    }
    plan_p = out_dir / "plan.json"
    plan_p.write_text(json.dumps(plan), encoding="utf-8")
    env = os.environ.copy()
    env.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
    env.pop("QT_PLUGIN_PATH", None)
    cmd = [
        "xvfb-run", "-a", "-s", "-screen 0 1280x1024x24",
        sys.executable, "-c",
        (
            "from src.backends.krita_backend import execute_plan_in_krita; "
            f"execute_plan_in_krita({str(plan_p)!r}, {str(out_dir)!r}, record_video=False, timeout_sec=60.0, committed_action_ids=['K002'])"
        ),
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=75)
    trace_p = out_dir / "execution.jsonl"
    assert trace_p.exists(), f"Krita did not produce execution.jsonl (rc={proc.returncode}, stderr={proc.stderr[-300:]})"
    recs = [json.loads(line) for line in trace_p.read_text(encoding="utf-8").splitlines() if line.strip()]
    k2 = next(r for r in recs if r["action_id"] == "K002")
    k3 = next(r for r in recs if r["action_id"] == "K003")
    assert k2["tx_state"] == "SKIPPED_ALREADY_COMMITTED"
    assert k3["tx_state"] == "VERIFIED_LIVE_PIXEL_READBACK"
    assert k3["live_obs_bytes"] >= 200 * 200 * 4 and k3["live_obs_hash"]


def test_cpu_checkpoint_restores_layers_history_and_branch_identity(tmp_path):
    import pytest

    def draw(adapter, name):
        adapter.execute_bounded_batch([dict(action_id=name, layer=name, points=[
            dict(x=2, y=4, pressure=.8), dict(x=20, y=4, pressure=.8)])])

    def save(adapter, key):
        adapter.checkpoint(key, state_revision=1, pending_task_ids=["next"])

    for directory in (None, tmp_path):
        adapter = CpuPurePencilAdapter(32, 24, checkpoint_dir=directory)
        save(adapter, "initial")
        draw(adapter, "first")
        adapter.set_layer_opacity("first", .25)
        adapter.engine.set_blend_mode("first", "normal")
        expected = adapter.observe({}).frame_hash
        save(adapter, "first_branch")
        adapter.restore("initial")
        assert "first" not in adapter.engine.layers
        draw(adapter, "second")
        save(adapter, "other")
        adapter.restore("first_branch")
        assert adapter.observe({}).frame_hash == expected
        assert [a["action_id"] for a in adapter.executed_actions_log] == ["first"]
        assert "second" not in adapter.engine.layers

    resumed = CpuPurePencilAdapter(32, 24, checkpoint_dir=tmp_path)
    resumed.restore("first_branch")
    assert resumed.observe({}).frame_hash == expected
    assert resumed.engine.active_layer == "first"
    assert resumed.engine.layers["first"].blend_mode == "normal"
    assert resumed.engine.layers["first"].opacity == .25
    draw(resumed, "third")
    save(resumed, "resumed")
    fresh = CpuPurePencilAdapter(32, 24, checkpoint_dir=tmp_path)
    fresh.restore("resumed")
    assert [a["action_id"] for a in fresh.executed_actions_log] == ["first", "third"]
    with pytest.raises(ValueError, match="render settings"):
        CpuPurePencilAdapter(32, 24, checkpoint_dir=tmp_path, fine_dab_integral=True).restore("resumed")
    before = fresh.observe({}).frame_hash
    for chunk in (tmp_path / "actions").glob("*.json"):
        chunk.write_bytes(b"[]")
    with pytest.raises(ValueError, match="digest mismatch"):
        fresh.restore("first_branch")
    assert fresh.observe({}).frame_hash == before
    assert fresh.committed_action_ids == {"first", "third"}
