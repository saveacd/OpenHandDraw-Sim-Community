"""D03: Semantic Stage & Artist Workflow Graph Distiller (`src/distillation/deep_workflow_distiller.py`).

Implements V3.1 Deep Distillation Task D03:
- Replaces naive video-time-fraction stage heuristics (`frac < 0.25`) with evidence-based
  stage classification driven by visual ink morphology, stroke behavior, tool operations,
  and semantic canvas regions.
- Reconstructs the artist's region-switching sequence, drafting order, structural build-up,
  local refinement passes, and viewport-observation -> correction loops.
- Builds a directed, timeline-anchored Drawing Workflow Graph (`nodes` + `edges`) with
  explicit dependency relations (`depends_on_structure`, `refines_region`, `follows_correction`,
  `temporal_next`) that directly inform D04 cognitive reasoning and L1 planning.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.distillation.deep_cache import analysis_key, publish_checkpoint, read_checkpoint
from src.distillation.ingestion import compute_file_sha256

D03_WORKFLOW_VERSION = "v3.1-d03-semantic-workflow-graph-baseline"


@dataclass
class WorkflowNode:
    node_id: str
    segment_id: str
    stage: str  # structure_draft | lineart | shading_wash | color_blocking | refinement_correction
    stage_evidence: dict[str, Any]
    semantic_region: str  # head | eye | hair_clump | garment | torso | background | full_canvas
    focus_xy_norm: list[float]
    start_frame: int
    end_frame: int
    start_s: float
    end_s: float
    tool_ops: list[str]
    stroke_count: int
    overdraw_ratio: float
    correction_events_in_window: int
    viewport_inspections_before: int


@dataclass
class WorkflowEdge:
    src: str
    dst: str
    relation: str  # temporal_next | depends_on_structure | refines_region | follows_correction
    dt_s: float
    rationale: str


def _map_focus_to_semantic_region(
    cx_norm: float,
    cy_norm: float,
    span_w_norm: float,
    span_h_norm: float,
    semantic_boxes: dict[str, list[float]] | None = None,
) -> str:
    """Map normalized focus coordinates to canonical semantic object region.

    Uses explicit `semantic_boxes` ({label: [x0, y0, x1, y1]} normalized 0..1) when available,
    falling back to portrait/figure spatial priors with full-canvas detection.
    """
    if span_w_norm >= 0.65 and span_h_norm >= 0.65:
        return "full_canvas"
    if semantic_boxes:
        best_label = None
        best_area = 1e9
        for label, box in semantic_boxes.items():
            x0, y0, x1, y1 = box
            if x0 <= cx_norm <= x1 and y0 <= cy_norm <= y1:
                area = max(1e-6, (x1 - x0) * (y1 - y0))
                if area < best_area:
                    best_area = area
                    best_label = label
        if best_label:
            return str(best_label)
    # Portrait spatial fallback
    if cy_norm < 0.24:
        return "hair_clump"
    if 0.24 <= cy_norm < 0.44 and 0.25 <= cx_norm <= 0.75:
        return "eye"
    if 0.24 <= cy_norm < 0.62 and 0.20 <= cx_norm <= 0.80:
        return "head"
    if cy_norm >= 0.62:
        return "garment"
    return "hair_clump"


def classify_segment_stage_from_visual_behavior(
    *,
    median_width_px: float,
    mean_darkness_0_1: float,
    edge_density_ratio: float,
    fill_solidity: float,
    overdraw_ratio: float,
    erase_to_add_ratio: float,
    area_delta_px: int,
    roi_area_px: int,
) -> tuple[str, dict[str, Any]]:
    """Classify drawing stage purely from visual content + stroke behavior (NO video time ratio!)."""
    evidence = {
        "median_width_px": round(median_width_px, 3),
        "mean_darkness_0_1": round(mean_darkness_0_1, 4),
        "edge_density_ratio": round(edge_density_ratio, 4),
        "fill_solidity": round(fill_solidity, 4),
        "overdraw_ratio": round(overdraw_ratio, 4),
        "erase_to_add_ratio": round(erase_to_add_ratio, 4),
        "area_delta_frac": round(float(area_delta_px) / max(1.0, float(roi_area_px)), 5),
        "used_time_ratio": False,
    }

    # 1. Active correction / refinement pass (heavy erasing relative to drawing)
    if erase_to_add_ratio >= 0.45:
        return "refinement_correction", evidence

    # 2. Broad flat color/tone blocking (large solid filled regions)
    if fill_solidity >= 0.55 and (median_width_px >= 9.0 or float(area_delta_px) / max(1.0, float(roi_area_px)) >= 0.035):
        return "color_blocking", evidence

    # 3. Shading / volumetric hatching wash (wider strokes or mid-tone broad coverage)
    if (median_width_px >= 6.5 and mean_darkness_0_1 <= 0.78) or (fill_solidity >= 0.42 and edge_density_ratio < 0.35):
        return "shading_wash", evidence

    # 4. Crisp high-contrast lineart (thin/medium dark sharp strokes, or overdraw darkening pass)
    if (mean_darkness_0_1 >= 0.58 and median_width_px <= 6.5 and edge_density_ratio >= 0.22) or (
        overdraw_ratio >= 0.40 and mean_darkness_0_1 >= 0.55
    ):
        return "lineart", evidence

    # 5. Light exploratory construction / structure draft (low darkness / sketchy loose marks)
    if mean_darkness_0_1 < 0.58:
        return "structure_draft", evidence

    return "lineart", evidence


def _extract_segment_visual_features(
    cap: cv2.VideoCapture,
    *,
    start_frame: int,
    end_frame: int,
    roi_xywh: list[int],
) -> dict[str, Any]:
    """Read segment boundary frames (start & end) to measure visual morphology & spatial focus."""
    rx, ry, rw, rh = roi_xywh
    def boundary(index):
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
            raise RuntimeError(f"Cannot seek to D03 boundary {index}")
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Cannot decode D03 boundary {index}")
        return frame

    f1, f2 = boundary(start_frame), boundary(end_frame)
    c1 = f1[ry : ry + rh, rx : rx + rw]
    c2 = f2[ry : ry + rh, rx : rx + rw]
    if c1.size == 0 or c2.size == 0:
        raise ValueError("Empty D03 canvas ROI")
    g1 = cv2.cvtColor(c1, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g2 = cv2.cvtColor(c2, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = g1.shape[:2]

    delta_dark = np.maximum(0.0, g1 - g2)
    mask = (delta_dark >= 14.0).astype(np.uint8)
    area_px = int(mask.sum())
    if area_px < 4:
        return {
            "cx_norm": 0.5,
            "cy_norm": 0.5,
            "span_w_norm": 0.1,
            "span_h_norm": 0.1,
            "mean_darkness_0_1": 0.4,
            "edge_density_ratio": 0.25,
            "fill_solidity": 0.2,
            "area_delta_px": area_px,
            "roi_area_px": max(1, h * w),
        }

    ys, xs = np.where(mask > 0)
    cx_norm = float(xs.mean()) / max(1.0, float(w))
    cy_norm = float(ys.mean()) / max(1.0, float(h))
    span_w = float(xs.max() - xs.min() + 1) / max(1.0, float(w))
    span_h = float(ys.max() - ys.min() + 1) / max(1.0, float(h))

    # Darkness of newly deposited ink (0 = white, 1 = black)
    ink2 = np.clip((255.0 - g2) / 255.0, 0.0, 1.0)
    mean_darkness = float(ink2[mask > 0].mean())

    # Edge density vs fill solidity
    edges = cv2.Canny(mask * 255, 50, 150)
    edge_px = int((edges > 0).sum())
    edge_density = float(edge_px) / max(1.0, float(area_px))

    bbox_area = max(1, int(xs.max() - xs.min() + 1) * int(ys.max() - ys.min() + 1))
    # Distance transform measures local stroke thickness / fill solidity
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    med_radius = float(np.median(dist[mask > 0])) if area_px > 0 else 1.0
    fill_solidity = float(np.clip((area_px / float(bbox_area)) * 0.5 + min(1.0, med_radius / 10.0) * 0.5, 0.0, 1.0))

    return {
        "cx_norm": round(cx_norm, 4),
        "cy_norm": round(cy_norm, 4),
        "span_w_norm": round(span_w, 4),
        "span_h_norm": round(span_h, 4),
        "mean_darkness_0_1": round(mean_darkness, 4),
        "edge_density_ratio": round(edge_density, 4),
        "fill_solidity": round(fill_solidity, 4),
        "est_width_px": round(max(1.0, 2.0 * med_radius), 3),
        "area_delta_px": area_px,
        "roi_area_px": max(1, h * w),
    }


def distill_semantic_workflow_graph(
    video_path: str | Path,
    *,
    d01_result: dict[str, Any],
    d02_result: dict[str, Any],
    semantic_boxes: dict[str, list[float]] | None = None,
    cache_dir: str | Path | None = None,
    resume_from_cache: bool = True,
) -> dict[str, Any]:
    """D03: Build timeline-anchored semantic workflow graph from D01 + D02 + visual morphology."""
    vp = Path(video_path)
    source_sha256 = str(d01_result["source_sha256"])
    roi_xywh = list(d01_result["roi_xywh"])
    stride = max(1, int(d01_result.get("frame_stride", 1)))
    segments = list(d01_result.get("active_segments") or [])
    transitions = list(d01_result.get("transitions") or [])
    strokes_summary = list(d02_result.get("strokes_summary") or [])

    if d02_result.get("source_sha256") != source_sha256 or compute_file_sha256(vp) != source_sha256:
        raise ValueError("D03 requires matching D01, D02 and source video")
    key = analysis_key(
        workflow=D03_WORKFLOW_VERSION, source=source_sha256, roi=roi_xywh, stride=stride,
        segments=segments, transitions=transitions, strokes=strokes_summary,
        # Overlapping boxes use first-match precedence.
        boxes=list((semantic_boxes or {}).items()),
    )
    manifest_path: Path | None = None
    if cache_dir is not None:
        croot = Path(cache_dir) / f"d03_{source_sha256[:12]}_{key[:24]}"
        croot.mkdir(parents=True, exist_ok=True)
        manifest_path = croot / "d03_workflow_graph.json"
        if resume_from_cache:
            cached = read_checkpoint(manifest_path, key)
            if cached is not None:
                return {**cached, "resumed_from_cache": True}

    # Index D02 strokes by segment_id
    strokes_by_seg: dict[str, list[dict[str, Any]]] = {}
    for st in strokes_summary:
        strokes_by_seg.setdefault(str(st.get("segment_id", "")), []).append(st)

    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {vp}")

    nodes: list[WorkflowNode] = []
    try:
        for idx, seg in enumerate(segments, 1):
            seg_id = str(seg["segment_id"])
            f0 = int(seg["start_frame"])
            f1 = int(seg["end_frame"])
            t0 = float(seg["start_s"])
            t1 = float(seg["end_s"])
            added_px = int(seg.get("total_added_px", 0))
            erased_px = int(seg.get("total_erased_px", 0))

            vis = _extract_segment_visual_features(cap, start_frame=max(0, f0 - stride), end_frame=f1, roi_xywh=roi_xywh)
            seg_strokes = strokes_by_seg.get(seg_id, [])
            overdraw_ratios = [float(s.get("mean_overdraw_ratio", 0.0)) for s in seg_strokes]
            mean_overdraw = float(np.mean(overdraw_ratios)) if overdraw_ratios else 0.0
            med_width = float(vis.get("est_width_px", 3.0))
            erase_ratio = float(erased_px) / max(1.0, float(added_px))

            # Transitions occurring inside or immediately before this segment (within 5s)
            corr_in = sum(
                1
                for tr in transitions
                if tr.get("kind") == "correction" and (t0 - 1.0) <= float(tr.get("t_after_s", -99)) <= (t1 + 1.0)
            )
            vp_before = sum(
                1
                for tr in transitions
                if tr.get("kind") == "viewport_shift" and (t0 - 5.0) <= float(tr.get("t_after_s", -99)) <= t0
            )
            layer_near = sum(
                1
                for tr in transitions
                if tr.get("kind") == "layer_toggle" and (t0 - 5.0) <= float(tr.get("t_after_s", -99)) <= (t1 + 1.0)
            )

            stage, stage_ev = classify_segment_stage_from_visual_behavior(
                median_width_px=med_width,
                mean_darkness_0_1=float(vis["mean_darkness_0_1"]),
                edge_density_ratio=float(vis["edge_density_ratio"]),
                fill_solidity=float(vis["fill_solidity"]),
                overdraw_ratio=mean_overdraw,
                erase_to_add_ratio=erase_ratio,
                area_delta_px=int(vis["area_delta_px"]),
                roi_area_px=int(vis["roi_area_px"]),
            )
            region = _map_focus_to_semantic_region(
                float(vis["cx_norm"]),
                float(vis["cy_norm"]),
                float(vis["span_w_norm"]),
                float(vis["span_h_norm"]),
                semantic_boxes=semantic_boxes,
            )

            tool_ops: list[str] = ["pen_draw"]
            if stage in ("shading_wash", "color_blocking"):
                tool_ops.append("fill_or_wash")
            if corr_in > 0 or erase_ratio >= 0.25:
                tool_ops.append("eraser_correct")
            if vp_before > 0:
                tool_ops.append("viewport_inspect")
            if layer_near > 0:
                tool_ops.append("layer_switch")

            nodes.append(
                WorkflowNode(
                    node_id=f"wf_{idx:04d}",
                    segment_id=seg_id,
                    stage=stage,
                    stage_evidence=stage_ev,
                    semantic_region=region,
                    focus_xy_norm=[float(vis["cx_norm"]), float(vis["cy_norm"])],
                    start_frame=f0,
                    end_frame=f1,
                    start_s=round(t0, 3),
                    end_s=round(t1, 3),
                    tool_ops=tool_ops,
                    stroke_count=len(seg_strokes),
                    overdraw_ratio=round(mean_overdraw, 4),
                    correction_events_in_window=corr_in,
                    viewport_inspections_before=vp_before,
                )
            )
    finally:
        cap.release()

    # Build directed dependency & transition edges
    edges: list[WorkflowEdge] = []
    region_switches: list[dict[str, Any]] = []
    observation_correction_loops: list[dict[str, Any]] = []
    last_node_by_region: dict[str, WorkflowNode] = {}
    first_structure_by_region: dict[str, WorkflowNode] = {}

    for i, node in enumerate(nodes):
        if i > 0:
            prev = nodes[i - 1]
            dt_s = round(max(0.0, node.start_s - prev.end_s), 3)
            edges.append(
                WorkflowEdge(
                    src=prev.node_id,
                    dst=node.node_id,
                    relation="temporal_next",
                    dt_s=dt_s,
                    rationale=f"Sequential progression {prev.stage}({prev.semantic_region}) -> {node.stage}({node.semantic_region})",
                )
            )
            if prev.semantic_region != node.semantic_region:
                region_switches.append({
                    "from_node": prev.node_id,
                    "to_node": node.node_id,
                    "from_region": prev.semantic_region,
                    "to_region": node.semantic_region,
                    "at_s": node.start_s,
                })
            if prev.stage == "refinement_correction" or prev.correction_events_in_window > 0:
                edges.append(
                    WorkflowEdge(
                        src=prev.node_id,
                        dst=node.node_id,
                        relation="follows_correction",
                        dt_s=dt_s,
                        rationale="Drawing resumed after erase/correction event",
                    )
                )

        if node.viewport_inspections_before > 0 and (node.correction_events_in_window > 0 or node.stage == "refinement_correction"):
            observation_correction_loops.append({
                "node_id": node.node_id,
                "region": node.semantic_region,
                "at_s": node.start_s,
                "viewport_inspections_before": node.viewport_inspections_before,
                "correction_events": node.correction_events_in_window,
            })

        # Structural dependency: lineart/shading on region R depends on earlier structure_draft on R
        if node.stage == "structure_draft" and node.semantic_region not in first_structure_by_region:
            first_structure_by_region[node.semantic_region] = node
        elif node.stage in ("lineart", "shading_wash", "color_blocking"):
            s_node = first_structure_by_region.get(node.semantic_region)
            if s_node is not None and s_node.node_id != node.node_id:
                edges.append(
                    WorkflowEdge(
                        src=s_node.node_id,
                        dst=node.node_id,
                        relation="depends_on_structure",
                        dt_s=round(max(0.0, node.start_s - s_node.end_s), 3),
                        rationale=f"{node.stage} on {node.semantic_region} builds upon earlier structure_draft",
                    )
                )

        # Iterative refinement: returning to a previously drawn region
        prev_same = last_node_by_region.get(node.semantic_region)
        if prev_same is not None and prev_same.node_id != node.node_id and (i == 0 or nodes[i - 1].node_id != prev_same.node_id):
            edges.append(
                WorkflowEdge(
                    src=prev_same.node_id,
                    dst=node.node_id,
                    relation="refines_region",
                    dt_s=round(max(0.0, node.start_s - prev_same.end_s), 3),
                    rationale=f"Artist returned to refine {node.semantic_region}",
                )
            )
        last_node_by_region[node.semantic_region] = node

    # Summarize drafting order & stage counts
    stage_counts: dict[str, int] = {}
    drafting_order: list[str] = []
    seen_pairs: set[str] = set()
    for n in nodes:
        stage_counts[n.stage] = stage_counts.get(n.stage, 0) + 1
        pair = f"{n.semantic_region}:{n.stage}"
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            drafting_order.append(pair)

    early_stages = [n.stage for n in nodes[: max(1, min(3, len(nodes)))]]
    inferred_l1_strategy = (
        "structure_draft_first" if "structure_draft" in early_stages else "direct_contour_focal_first"
    )

    result = {
        "workflow_version": D03_WORKFLOW_VERSION,
        "analysis_key": key,
        "source_sha256": source_sha256,
        "used_time_ratio_only": False,
        "nodes_count": len(nodes),
        "edges_count": len(edges),
        "stage_counts": stage_counts,
        "drafting_order": drafting_order,
        "inferred_l1_strategy": inferred_l1_strategy,
        "region_switches_count": len(region_switches),
        "region_switches": region_switches,
        "observation_correction_loops_count": len(observation_correction_loops),
        "observation_correction_loops": observation_correction_loops,
        "nodes": [asdict(n) for n in nodes],
        "edges": [asdict(e) for e in edges],
        "resumed_from_cache": False,
        "completed": True,
    }
    if manifest_path is not None:
        publish_checkpoint(manifest_path, result)
    return result
