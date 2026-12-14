"""Tests for V3.1 Deep Distillation D03: Semantic Stage & Workflow Graph Distiller."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.distillation.deep_motion_inverter import invert_all_segments_motion
from src.distillation.deep_video_parser import parse_video_full_sequential
from src.distillation.deep_workflow_distiller import (
    classify_segment_stage_from_visual_behavior,
    distill_semantic_workflow_graph,
)


def test_d03_stage_classification_uses_visual_behavior_not_time_ratio():
    # Broad solid color blocking -> color_blocking regardless of timestamp
    st1, ev1 = classify_segment_stage_from_visual_behavior(
        median_width_px=14.0,
        mean_darkness_0_1=0.65,
        edge_density_ratio=0.12,
        fill_solidity=0.78,
        overdraw_ratio=0.05,
        erase_to_add_ratio=0.0,
        area_delta_px=8000,
        roi_area_px=100000,
    )
    assert st1 == "color_blocking"
    assert ev1["used_time_ratio"] is False

    # Light exploratory sketch -> structure_draft
    st2, ev2 = classify_segment_stage_from_visual_behavior(
        median_width_px=3.0,
        mean_darkness_0_1=0.35,
        edge_density_ratio=0.38,
        fill_solidity=0.22,
        overdraw_ratio=0.05,
        erase_to_add_ratio=0.10,
        area_delta_px=600,
        roi_area_px=100000,
    )
    assert st2 == "structure_draft"
    assert ev2["used_time_ratio"] is False

    # Crisp dark thin contour -> lineart
    st3, _ = classify_segment_stage_from_visual_behavior(
        median_width_px=2.5,
        mean_darkness_0_1=0.82,
        edge_density_ratio=0.45,
        fill_solidity=0.25,
        overdraw_ratio=0.55,
        erase_to_add_ratio=0.02,
        area_delta_px=700,
        roi_area_px=100000,
    )
    assert st3 == "lineart"

    # Heavy erase -> refinement_correction
    st4, _ = classify_segment_stage_from_visual_behavior(
        median_width_px=3.0,
        mean_darkness_0_1=0.50,
        edge_density_ratio=0.30,
        fill_solidity=0.20,
        overdraw_ratio=0.0,
        erase_to_add_ratio=0.65,
        area_delta_px=400,
        roi_area_px=100000,
    )
    assert st4 == "refinement_correction"


def test_d03_builds_directed_workflow_graph_with_region_switches_and_dependencies(tmp_path: Path):
    vp = tmp_path / "d03_workflow.avi"
    w, h, fps = 320, 240, 20.0
    vw = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    canvas = np.full((h, w, 3), 245, dtype=np.uint8)

    for _ in range(5):
        vw.write(canvas)
    # Segment 1 (head region, y=105): light gray structure draft
    for i in range(12):
        cv2.line(canvas, (100 + i * 8, 105), (108 + i * 8, 105), (165, 165, 165), 3)
        vw.write(canvas)
    # Pause 2.0s (40 frames) to separate segments cleanly
    for _ in range(40):
        vw.write(canvas)
    # Segment 2 (garment region, y=195): broad dark flat color block
    for i in range(8):
        cv2.rectangle(canvas, (80 + i * 16, 175), (96 + i * 16, 225), (70, 70, 70), -1)
        vw.write(canvas)
    for _ in range(40):
        vw.write(canvas)
    # Segment 3 (return to head region, y=105): dark crisp lineart overdraw
    for i in range(12):
        cv2.line(canvas, (100 + i * 8, 105), (108 + i * 8, 105), (15, 15, 15), 2)
        vw.write(canvas)
    for _ in range(5):
        vw.write(canvas)
    vw.release()

    d01 = parse_video_full_sequential(vp, cache_dir=tmp_path / "c", roi_xywh=[0, 0, w, h], chunk_frames=100)
    d02 = invert_all_segments_motion(vp, d01_result=d01, cache_dir=tmp_path / "c")
    wf = distill_semantic_workflow_graph(vp, d01_result=d01, d02_result=d02, cache_dir=tmp_path / "c")

    assert wf["completed"] is True
    assert wf["used_time_ratio_only"] is False
    assert wf["nodes_count"] >= 3
    assert wf["region_switches_count"] >= 2
    relations = {e["relation"] for e in wf["edges"]}
    assert "temporal_next" in relations
    assert "refines_region" in relations
    assert "depends_on_structure" in relations
    assert wf["inferred_l1_strategy"] == "structure_draft_first"

    changed = distill_semantic_workflow_graph(
        vp, d01_result=d01, d02_result=d02, cache_dir=tmp_path / "c",
        semantic_boxes={"garment": [0., 0., 1., 1.]},
    )
    assert not changed["resumed_from_cache"]
    assert {node["semantic_region"] for node in changed["nodes"]} == {"garment"}
    old = distill_semantic_workflow_graph(vp, d01_result=d01, d02_result=d02, cache_dir=tmp_path / "c")
    assert old["resumed_from_cache"] and old["nodes"] == wf["nodes"]
