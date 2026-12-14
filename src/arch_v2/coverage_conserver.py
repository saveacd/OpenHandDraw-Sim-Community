"""S03: Reference Geometry Coverage Conservation (`src/arch_v2/coverage_conserver.py`).

Guarantees ZERO silent loss of M2 reference geometry when SceneGraph misses an object or
uses partial semantic replacement. Every M2 primitive gets an explicit auditable disposition:
- ASSIGNED_TO_SEMANTIC_REGION
- ASSIGNED_TO_UNASSIGNED_RESIDUAL_CLUSTER
- FILTERED_NOISE (empty/degenerate <2 pts)
"""
from __future__ import annotations

import math
from typing import Any

from src.arch_v2.contracts import SceneGraph


def conserve_reference_geometry(
    scene: SceneGraph,
    m2_primitives: list[dict[str, Any]],
    *,
    grid_cols: int = 3,
    grid_rows: int = 3,
    require_contained_geometry: bool = False,
    artwork_objects: list[dict[str, Any]] | None = None,
    defer_conflicts: bool = False,
) -> dict[str, Any]:
    """Assign 100% of valid M2 primitives to SceneGraph regions or spatial residual clusters."""
    cw = max(1, scene.coord_frame.width_px)
    ch = max(1, scene.coord_frame.height_px)
    by_region: dict[str, list[dict[str, Any]]] = {o.object_id: [] for o in scene.objects}
    verified = {obj.object_id: obj for obj in scene.objects if obj.source in {"m1_measured_reference", "m1_supported_prior"}}
    residual_clusters: dict[str, list[dict[str, Any]]] = {}
    residual_bboxes: dict[str, list[float]] = {}
    dispositions: dict[str, str] = {}
    counts = {
        "total_m2_primitives": len(m2_primitives),
        "ASSIGNED_TO_SEMANTIC_REGION": 0,
        "ASSIGNED_TO_UNASSIGNED_RESIDUAL_CLUSTER": 0,
        "FILTERED_NOISE": 0,
        "UNCOVERED_RESIDUAL": 0,
    }

    source = {o["object_id"]: o for o in artwork_objects or []}
    detected = {o.object_id: o.object_type for o in scene.objects}
    conflicts: dict[str, dict[str, str]] = {}
    if defer_conflicts and (not source or not require_contained_geometry):
        raise ValueError("Conflict deferral requires artwork objects and contained geometry")

    for idx, prim in enumerate(m2_primitives):
        sid = str(prim.get("stroke_id") or f"m2_{idx}")
        if sid in dispositions:
            raise ValueError(f"Duplicate reference geometry ID: {sid}")
        pts = prim.get("points_xy") or []
        if len(pts) < 2:
            dispositions[sid] = "FILTERED_NOISE"
            counts["FILTERED_NOISE"] += 1
            continue

        cx = sum(float(p[0]) for p in pts) / len(pts)
        cy = sum(float(p[1]) for p in pts) / len(pts)

        # In production require the whole reference polyline to fit its semantic binding.
        xs, ys = zip(*[(float(p[0]), float(p[1])) for p in pts])
        extent = (min(xs), min(ys), max(xs), max(ys)) if require_contained_geometry else (cx, cy, cx, cy)
        tolerance = 0.5 if require_contained_geometry else 4.0
        best_oid = None
        best_area = float("inf")
        linked = verified.get(prim.get("object_id"))
        if linked is not None:
            bx, by, bw, bh = linked.bbox_xywh
            if (bx - 1 <= extent[0] and extent[2] <= bx + bw + 1
                    and by - 1 <= extent[1] and extent[3] <= by + bh + 1):
                best_oid, best_area = linked.object_id, 0.
        _OBJ_AREA_WEIGHT = {
            "eye": 0.55,
            "nose": 0.55,
            "mouth": 0.55,
            "eyewear_glasses": 0.65,
            "hair_clump": 0.90,
            "attire_collar": 1.35,
            "garment": 1.35,
            "head": 1.60,
        }
        for obj in scene.objects:
            if obj.object_id in verified:
                continue
            bx, by, bw, bh = obj.bbox_xywh
            obj_tol = tolerance if require_contained_geometry else (
                max(tolerance, 3.0) if obj.object_type in {"eyewear_glasses", "hair_clump"} else tolerance
            )
            strict_fit = (
                bx - obj_tol <= extent[0] and extent[2] <= bx + bw + obj_tol
                and by - obj_tol <= extent[1] and extent[3] <= by + bh + obj_tol
            )
            if not strict_fit and (not require_contained_geometry) and obj.object_type in {"eyewear_glasses", "hair_clump"}:
                inside_cnt = sum(
                    1 for px, py in zip(xs, ys)
                    if (bx - obj_tol <= px <= bx + bw + obj_tol and by - obj_tol <= py <= by + bh + obj_tol)
                )
                strict_fit = (inside_cnt / max(1, len(xs))) >= 0.85
            if strict_fit:
                area = max(1.0, bw * bh) * _OBJ_AREA_WEIGHT.get(obj.object_type, 1.0)
                if area < best_area:
                    best_area = area
                    best_oid = obj.object_id

        # When a coarse detector box captures a different supported part,
        # preserve the geometry but withhold a disputed semantic label.
        prior = source.get(prim.get("object_id"))
        if prior and best_oid is not None and require_contained_geometry:
            kind = prior["object_type"]
            bx, by, bw, bh = prior["bbox_xywh"]
            if (kind not in {"character", "head", "hair_group"} and kind != detected[best_oid]
                    and prior.get("parent_id") != best_oid
                    and prior.get("confidence", 0.) >= .8
                    and prior.get("evidence_kind") in {"measured", "estimated", "inferred"}
                    and bx - 1 <= extent[0] and extent[2] <= bx + bw + 1
                    and by - 1 <= extent[1] and extent[3] <= by + bh + 1):
                conflicts[sid] = {"source": prior["object_id"], "candidate": best_oid}
                if prior.get("evidence_kind") != "measured":
                    conflicts[sid]["prior_evidence"] = prior["evidence_kind"]
                if defer_conflicts and prior.get("evidence_kind") != "inferred":
                    best_oid = None

        if best_oid is not None:
            by_region[best_oid].append(prim)
            dispositions[sid] = "ASSIGNED_TO_SEMANTIC_REGION"
            counts["ASSIGNED_TO_SEMANTIC_REGION"] += 1
        else:
            gx = min(grid_cols - 1, max(0, int(cx * grid_cols / cw)))
            gy = min(grid_rows - 1, max(0, int(cy * grid_rows / ch)))
            cid = f"residual_cluster_{gy}_{gx}"
            residual_clusters.setdefault(cid, []).append(prim)
            dispositions[sid] = "ASSIGNED_TO_UNASSIGNED_RESIDUAL_CLUSTER"
            counts["ASSIGNED_TO_UNASSIGNED_RESIDUAL_CLUSTER"] += 1

    # Compute exact tight bounding boxes for each residual cluster
    for cid, plist in residual_clusters.items():
        xs = [float(p[0]) for pr in plist for p in pr["points_xy"]]
        ys = [float(p[1]) for pr in plist for p in pr["points_xy"]]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        residual_bboxes[cid] = [round(x0, 2), round(y0, 2), round(max(8.0, x1 - x0), 2), round(max(8.0, y1 - y0), 2)]

    assigned = sum(map(len, by_region.values())) + sum(map(len, residual_clusters.values()))
    counts["UNCOVERED_RESIDUAL"] = len(m2_primitives) - assigned - counts["FILTERED_NOISE"]
    return {
        "ownership_conflicts": conflicts,
        "counts": counts,
        "by_region": by_region,
        "residual_clusters": residual_clusters,
        "residual_bboxes": residual_bboxes,
        "dispositions": dispositions,
        "conservation_verified": (counts["UNCOVERED_RESIDUAL"] == 0),
    }
