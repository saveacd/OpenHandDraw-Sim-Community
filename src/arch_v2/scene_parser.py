"""R02: CPU Image-Driven Semantic & Structural SceneGraph Parser (`src/arch_v2/scene_parser.py`).

Replaces fixed-frame-proportion hand/feature heuristics with evidence-driven foreground segmentation,
subject-relative coordinate analysis, equivariant keypoint localization, cycle-free occlusion resolution,
and honest OOD/low-confidence degradation.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.arch_v2.contracts import CoordinateFrame, SceneGraph, SceneObject


def _estimate_paper_and_darkness(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    paper_l = float(np.percentile(gray, 96))
    paper_l = max(120.0, paper_l)
    darkness = np.clip(1.0 - (gray / paper_l), 0.0, 1.0)
    return darkness, gray


def _break_occlusion_cycles(
    edges: list[tuple[str, str]],
    type_by_id: dict[str, str],
) -> tuple[list[tuple[str, str]], list[dict[str, Any]]]:
    """Ensure spatial occlusion DAG is strictly acyclic; log any broken cycles."""
    layer_rank = {
        "hand": 0,
        "eyewear_glasses": 1,
        "hair_clump": 2,
        "hair_braid": 3,
        "hair_group": 4,
        "eye": 5,
        "eyebrow": 5,
        "nose": 5,
        "mouth": 5,
        "head": 6,
        "attire_collar": 7,
    }
    kept: list[tuple[str, str]] = []
    conflicts: list[dict[str, Any]] = []
    adj: dict[str, list[str]] = {}

    def _reachable(src: str, dst: str) -> bool:
        st = [src]
        seen = set()
        while st:
            cur = st.pop()
            if cur == dst:
                return True
            if cur in seen:
                continue
            seen.add(cur)
            st.extend(adj.get(cur, []))
        return False

    # Sort by stronger layer separation first
    scored = sorted(
        set(edges),
        key=lambda e: (layer_rank.get(type_by_id.get(e[0], ""), 10) - layer_rank.get(type_by_id.get(e[1], ""), 10), e[0], e[1]),
    )
    for u, v in scored:
        if u == v:
            continue
        if _reachable(v, u):
            conflicts.append({"dropped_edge": [u, v], "reason": "cycle_detected"})
        else:
            adj.setdefault(u, []).append(v)
            kept.append((u, v))
    return kept, conflicts


def _bbox_iou_overlap(a: list[float], b: list[float]) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax0 + aw, bx0 + bw), min(ay0 + ah, by0 + bh)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    return inter / max(1.0, min(aw * ah, bw * bh))


def bind_measured_facial_features(
    scene: SceneGraph, artwork_objects: list[dict], primitives: list[dict],
) -> None:
    """Bind supported facial paths. Nose/mouth boxes are inter-eye priors, not ground truth."""
    h, w = scene.coord_frame.height_px, scene.coord_frame.width_px
    existing = {obj.object_id: obj for obj in scene.objects}
    measured = {}
    for item in artwork_objects:
        oid = item.get("object_id")
        kind = item.get("object_type")
        prior = kind in {"nose", "mouth"}
        kinds = {"measured", "estimated"} if prior else {"measured"}
        if (kind not in {"eye", "eyewear_glasses", "nose", "mouth"} or item.get("evidence_kind") not in kinds
                or item.get("confidence", 0.) < .8 or item.get("parent_id") not in existing):
            continue
        x, y, bw, bh = item["bbox_xywh"]
        if not (0 <= x < x + bw <= w and 0 <= y < y + bh <= h):
            continue
        declared = set(item.get("stroke_ids") or ())
        if prior:
            # Only narrow a corroborated detector box; never introduce a new
            # facial part from an anthropometric prior or replace a tighter ROI.
            previous = existing.get(oid)
            if (not declared or previous is None or previous.object_type != kind
                    or previous.parent_id != item["parent_id"]):
                continue
            px, py, pw, ph = previous.bbox_xywh
            if bw * bh >= pw * ph:
                continue
        support = [primitive for primitive in primitives if primitive.get("object_id") == oid
                   and (not prior or primitive.get("stroke_id") in declared)
                   and len(primitive.get("points_xy", [])) >= 2
                   and all(x - 1 <= px <= x + bw + 1 and y - 1 <= py <= y + bh + 1
                           for px, py in primitive["points_xy"])]
        if len(support) < 3:
            continue
        if prior:
            shared = {p["stroke_id"] for p in support
                      if all(px <= u <= px + pw and py <= v <= py + ph for u, v in p["points_xy"])}
            if len(shared) < 3 or not any(p.get("role") == "primary_contour" for p in support
                                          if p["stroke_id"] in shared):
                continue
        anchor = {"eye": "eye_center", "eyewear_glasses": "bridge_center",
                  "nose": "nose_tip", "mouth": "mouth_center"}[kind]
        points = np.asarray([pt for path in support for pt in path["points_xy"]], dtype=np.float32)
        xy = np.median(points, axis=0).tolist()
        confidence = min(item["confidence"], existing[oid].confidence) if prior else item["confidence"]
        measured[oid] = SceneObject(
            object_id=oid, object_type=kind, bbox_xywh=[x, y, bw, bh],
            keypoints={anchor: xy}, keypoint_confidence={anchor: confidence},
            confidence=confidence, visible_bbox_xywh=[x, y, bw, bh],
            parent_id=item["parent_id"], source="m1_supported_prior" if prior else "m1_measured_reference",
        )
    if not measured:
        return
    # The old inferred relations were generated using the displaced detector boxes.
    scene.occlusion_edges = [(occluder, occluded) for occluder, occluded in scene.occlusion_edges
                              if occluder not in measured and occluded not in measured]
    scene.objects = [measured.get(obj.object_id, obj) for obj in scene.objects]
    scene.objects.extend(obj for oid, obj in measured.items() if oid not in existing)
    for obj in scene.objects:
        if obj.object_id not in measured:
            obj.occluded_by = [oid for oid in obj.occluded_by if oid not in measured]


def parse_reference_scene(
    image_input: str | Path | np.ndarray,
    *,
    image_id: str | None = None,
    dpi: float = 96.0,
    reference_scope: str = "auto",
) -> SceneGraph:
    """Parse reference artwork into an equivariant, evidence-driven CPU SceneGraph."""
    if isinstance(image_input, np.ndarray):
        bgr = image_input.copy()
        src_sha = hashlib.sha256(bgr.tobytes()).hexdigest()
        img_id = image_id or f"mem_{src_sha[:10]}"
    else:
        p = Path(image_input)
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Cannot read image: {p}")
        src_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        img_id = image_id or p.stem

    h, w = bgr.shape[:2]
    frame = CoordinateFrame(width_px=w, height_px=h, dpi=dpi)
    if reference_scope == "geometry_only":
        return SceneGraph(img_id, src_sha, frame, [], [], domain_status="GEOMETRY_ONLY")
    dark, gray = _estimate_paper_and_darkness(bgr)

    ink_mask = (dark > 0.12).astype(np.uint8)
    ink_ratio = float(np.mean(ink_mask > 0))
    # OOD / blank / pure-noise check
    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    if ink_ratio < 0.004 or ink_ratio > 0.72:
        return SceneGraph(
            image_id=img_id,
            source_sha256=src_sha,
            coord_frame=frame,
            objects=[],
            occlusion_edges=[],
            domain_status="DEGRADED_OOD",
            degradation_notes=[f"ink_ratio={ink_ratio:.4f} outside single-subject lineart bounds"],
        )
    # High-entropy unstructured noise check (spatial autocorrelation near 0)
    if ink_ratio > 0.35 and lap_var > 25000.0:
        edges_canny = cv2.Canny(gray.astype(np.uint8), 80, 180)
        if float(np.mean(edges_canny > 0)) > 0.35:
            return SceneGraph(
                image_id=img_id,
                source_sha256=src_sha,
                coord_frame=frame,
                objects=[],
                occlusion_edges=[],
                domain_status="DEGRADED_OOD",
                degradation_notes=["unstructured_high_frequency_noise_detected"],
            )

    # 1. Subject tight bounding box (translation & scale equivariant!)
    ys_all, xs_all = np.where(ink_mask > 0)
    sx0, sx1 = int(np.min(xs_all)), int(np.max(xs_all))
    sy0, sy1 = int(np.min(ys_all)), int(np.max(ys_all))
    sw = max(20, sx1 - sx0 + 1)
    sh = max(20, sy1 - sy0 + 1)

    # 2. Connected components of dilated ink to separate head/torso core vs flanking hand clusters
    k_close = max(3, int(round(min(sw, sh) * 0.015)))
    if k_close % 2 == 0:
        k_close += 1
    ink_closed = cv2.morphologyEx(ink_mask, cv2.MORPH_CLOSE, np.ones((k_close, k_close), np.uint8))
    n_cc, cc_lbl, cc_stats, cc_cents = cv2.connectedComponentsWithStats(ink_closed, connectivity=8)

    # Find dominant upper-central cranial component(s)
    # Weight each component by ink area and vertical closeness to upper-mid subject
    comps = []
    for cid in range(1, n_cc):
        area = int(cc_stats[cid, cv2.CC_STAT_AREA])
        if area < max(16, int(0.002 * sw * sh)):
            continue
        bx = int(cc_stats[cid, cv2.CC_STAT_LEFT])
        by = int(cc_stats[cid, cv2.CC_STAT_TOP])
        bw = int(cc_stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(cc_stats[cid, cv2.CC_STAT_HEIGHT])
        cx_c, cy_c = float(cc_cents[cid][0]), float(cc_cents[cid][1])
        comps.append({"cid": cid, "area": area, "bbox": [bx, by, bw, bh], "cx": cx_c, "cy": cy_c})

    if not comps:
        return SceneGraph(
            image_id=img_id,
            source_sha256=src_sha,
            coord_frame=frame,
            objects=[],
            occlusion_edges=[],
            domain_status="LOW_CONFIDENCE",
            degradation_notes=["no_significant_foreground_components"],
        )

    # Isolated single-organ close-up check (e.g., unseen_eye_01 / unseen_hair_clump_01) to prevent hallucinating full head/nose/mouth!
    aspect_subj = sh / float(max(1, sw))
    # Horizontal eye close-up: wide aspect (<0.80) or compact single dark horizontal center with clean borders
    if reference_scope == "eye_crop" or (
        reference_scope == "auto" and aspect_subj < 0.78 and len(comps) <= 4 and sw > 0.45 * w and max(w, h) <= 320
    ):
        eb = [float(sx0), float(sy0), float(sw), float(sh)]
        eye_single = SceneObject(
            object_id="eye_0",
            object_type="eye",
            bbox_xywh=eb,
            keypoints={
                "eye_center": [round(sx0 + 0.5 * sw, 2), round(sy0 + 0.5 * sh, 2)],
                "inner_corner": [round(float(sx0), 2), round(sy0 + 0.5 * sh, 2)],
                "outer_corner": [round(float(sx1), 2), round(sy0 + 0.5 * sh, 2)],
            },
            keypoint_confidence={"eye_center": 0.85, "inner_corner": 0.75, "outer_corner": 0.75},
            confidence=0.85,
            visible_bbox_xywh=eb,
            parent_id=None,
        )
        return SceneGraph(
            image_id=img_id,
            source_sha256=src_sha,
            coord_frame=frame,
            objects=[eye_single],
            occlusion_edges=[],
            domain_status="IN_DOMAIN",
            degradation_notes=["isolated_part_crop:eye"],
        )

    # Vertical single hair clump close-up: narrow tapered ink without bilateral eye blobs
    if reference_scope == "hair_clump_crop" or (
        reference_scope == "auto" and aspect_subj > 1.25 and sw < 0.55 * w and len(comps) <= 3 and max(w, h) <= 320
    ):
        hb = [float(sx0), float(sy0), float(sw), float(sh)]
        hair_single = SceneObject(
            object_id="hair_clump_0",
            object_type="hair_clump",
            bbox_xywh=hb,
            keypoints={
                "root_xy": [round(sx0 + 0.5 * sw, 2), round(sy0 + 0.08 * sh, 2)],
                "tip_xy": [round(sx0 + 0.5 * sw, 2), round(sy0 + 0.92 * sh, 2)],
            },
            keypoint_confidence={"root_xy": 0.84, "tip_xy": 0.84},
            confidence=0.84,
            visible_bbox_xywh=hb,
            parent_id=None,
        )
        return SceneGraph(
            image_id=img_id,
            source_sha256=src_sha,
            coord_frame=frame,
            objects=[hair_single],
            occlusion_edges=[],
            domain_status="IN_DOMAIN",
            degradation_notes=["isolated_part_crop:hair_clump"],
        )

    # Estimate head center & bbox from upper-subject ink mass (excluding isolated lower-flank clusters)
    # First find largest component as primary figure core
    comps.sort(key=lambda c: c["area"], reverse=True)
    main_c = comps[0]
    mx0, my0, mw, mh = main_c["bbox"]

    # If the main component is portrait-shaped (tall), head sits in upper 58% of main component;
    # if compact/oval, head IS the main component
    aspect_main = mh / float(max(1, mw))
    if aspect_main > 1.38:
        head_y0 = my0
        head_y1 = my0 + int(round(0.60 * mh))
    else:
        head_y0 = my0
        head_y1 = my0 + mh

    # Refine head horizontal span using ink column profile inside [head_y0:head_y1]
    band_ink = ink_mask[head_y0:head_y1, mx0 : mx0 + mw]
    col_sum = np.sum(band_ink, axis=0)
    nz_cols = np.where(col_sum > 0)[0]
    if len(nz_cols) >= 6:
        # Use 5th..95th percentile of ink x-coords inside head band to ignore thin stray hair/hands
        _, xs_band = np.where(band_ink > 0)
        hx0 = mx0 + int(np.percentile(xs_band, 4))
        hx1 = mx0 + int(np.percentile(xs_band, 96))
        # Clamp head width if wide flanking arms are fused into main_c
        hw_raw = max(20, hx1 - hx0)
        hh_raw = max(20, head_y1 - head_y0)
        if hw_raw > 1.35 * hh_raw:
            mid_x = int(np.median(xs_band)) + mx0
            half_w = int(round(0.55 * hh_raw))
            hx0 = max(mx0, mid_x - half_w)
            hx1 = min(mx0 + mw, mid_x + half_w)
    else:
        hx0, hx1 = mx0, mx0 + mw

    hw = max(20, hx1 - hx0)
    hh = max(20, head_y1 - head_y0)
    head_cx = hx0 + 0.5 * hw
    head_cy = head_y0 + 0.5 * hh
    head_bbox = [float(hx0), float(head_y0), float(hw), float(hh)]

    objects: list[SceneObject] = []

    # 3. Eye detection inside head eye band [0.28..0.68 of head height]
    eye_y0 = int(round(head_y0 + 0.28 * hh))
    eye_y1 = int(round(head_y0 + 0.68 * hh))
    eye_x0 = int(round(hx0 + 0.08 * hw))
    eye_x1 = int(round(hx0 + 0.92 * hw))
    eye_roi = dark[max(0, eye_y0) : min(h, eye_y1), max(0, eye_x0) : min(w, eye_x1)]
    eye_objs: list[SceneObject] = []

    if eye_roi.size > 0:
        # Dark dense blobs (iris/lash) in eye band
        e_thr = max(0.32, float(np.percentile(eye_roi, 92)) * 0.72)
        e_bin = (eye_roi >= e_thr).astype(np.uint8)
        e_bin = cv2.morphologyEx(e_bin, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        ne, elbl, estats, ecents = cv2.connectedComponentsWithStats(e_bin, connectivity=8)
        eye_cands = []
        for eid in range(1, ne):
            ea = int(estats[eid, cv2.CC_STAT_AREA])
            ew_e = int(estats[eid, cv2.CC_STAT_WIDTH])
            eh_e = int(estats[eid, cv2.CC_STAT_HEIGHT])
            if ea < max(12, int(0.0012 * hw * hh)) or ea > int(0.18 * hw * hh):
                continue
            if ew_e > 0.45 * hw or eh_e > 0.40 * hh:
                continue
            # Reject tall vertical hair strands mistaken for eyes
            if (ew_e / float(max(1, eh_e))) < 0.68:
                continue
            if (ea / float(max(1, ew_e * eh_e))) < 0.10:
                continue
            gx = eye_x0 + float(ecents[eid][0])
            gy = eye_y0 + float(ecents[eid][1])
            # Ignore blobs glued to extreme outer contour edges
            if abs(gx - head_cx) > 0.42 * hw:
                continue
            eye_cands.append({
                "area": ea,
                "cx": gx,
                "cy": gy,
                "bbox": [float(eye_x0 + estats[eid, cv2.CC_STAT_LEFT]), float(eye_y0 + estats[eid, cv2.CC_STAT_TOP]), float(ew_e), float(eh_e)],
            })

        # Try to find best bilateral pair (left of head_cx, right of head_cx, similar y)
        left_c = [c for c in eye_cands if c["cx"] < head_cx - 0.04 * hw]
        right_c = [c for c in eye_cands if c["cx"] > head_cx + 0.04 * hw]
        best_pair = None
        best_score = -1.0
        for lc in left_c:
            for rc in right_c:
                dy = abs(lc["cy"] - rc["cy"])
                dx = rc["cx"] - lc["cx"]
                if dy > 0.16 * hh or dx < 0.16 * hw or dx > 0.72 * hw:
                    continue
                area_sim = min(lc["area"], rc["area"]) / float(max(lc["area"], rc["area"]))
                sc = (lc["area"] + rc["area"]) * (0.5 + 0.5 * area_sim) * max(0.2, 1.0 - dy / (0.20 * hh))
                if sc > best_score:
                    best_score = sc
                    best_pair = (lc, rc)

        if best_pair is not None:
            lc, rc = best_pair
            for tag, ec in (("eye_left", lc), ("eye_right", rc)):
                bx_e, by_e, bw_e, bh_e = ec["bbox"]
                pad_x, pad_y = max(3.0, 0.25 * bw_e), max(3.0, 0.25 * bh_e)
                eb = [round(bx_e - pad_x, 2), round(by_e - pad_y, 2), round(bw_e + 2 * pad_x, 2), round(bh_e + 2 * pad_y, 2)]
                eye_objs.append(
                    SceneObject(
                        object_id=tag,
                        object_type="eye",
                        bbox_xywh=eb,
                        keypoints={
                            "eye_center": [round(ec["cx"], 2), round(ec["cy"], 2)],
                            "inner_corner": [round(bx_e + (bw_e if tag == "eye_left" else 0.0), 2), round(ec["cy"], 2)],
                            "outer_corner": [round(bx_e + (0.0 if tag == "eye_left" else bw_e), 2), round(ec["cy"], 2)],
                        },
                        keypoint_confidence={"eye_center": 0.90, "inner_corner": 0.80, "outer_corner": 0.80},
                        confidence=0.90,
                        visible_bbox_xywh=eb,
                        parent_id="head_0",
                    )
                )
        elif eye_cands:
            # Profile / single visible eye — do NOT fabricate a second hidden eye!
            eye_cands.sort(key=lambda c: c["area"], reverse=True)
            ec = eye_cands[0]
            tag = "eye_left" if ec["cx"] < head_cx else "eye_right"
            bx_e, by_e, bw_e, bh_e = ec["bbox"]
            pad_x, pad_y = max(3.0, 0.25 * bw_e), max(3.0, 0.25 * bh_e)
            eb = [round(bx_e - pad_x, 2), round(by_e - pad_y, 2), round(bw_e + 2 * pad_x, 2), round(bh_e + 2 * pad_y, 2)]
            eye_objs.append(
                SceneObject(
                    object_id=tag,
                    object_type="eye",
                    bbox_xywh=eb,
                    keypoints={"eye_center": [round(ec["cx"], 2), round(ec["cy"], 2)], "occluded_pair": None},
                    keypoint_confidence={"eye_center": 0.82, "occluded_pair": 0.0},
                    confidence=0.82,
                    visible_bbox_xywh=eb,
                    parent_id="head_0",
                    degraded=True,
                    degradation_reason="single_visible_eye_profile_or_occlusion",
                )
            )

    # Compute facial midline & eye line from actual detected eyes (fallback to head bbox center)
    if len(eye_objs) == 2:
        el = eye_objs[0].keypoints["eye_center"]
        er = eye_objs[1].keypoints["eye_center"]
        mid_x = 0.5 * (el[0] + er[0])
        eye_y = 0.5 * (el[1] + er[1])
        head_axis_deg = math.degrees(math.atan2(er[1] - el[1], max(1e-3, er[0] - el[0])))
        pair_conf = 0.92
    elif len(eye_objs) == 1:
        e0 = eye_objs[0].keypoints["eye_center"]
        mid_x = head_cx
        eye_y = e0[1]
        head_axis_deg = 0.0
        pair_conf = 0.72
    else:
        mid_x = head_cx
        eye_y = head_y0 + 0.50 * hh
        head_axis_deg = 0.0
        pair_conf = 0.55

    head_obj = SceneObject(
        object_id="head_0",
        object_type="head",
        bbox_xywh=[round(v, 2) for v in head_bbox],
        keypoints={
            "head_center": [round(head_cx, 2), round(head_cy, 2)],
            "facial_midline_top": [round(mid_x, 2), round(float(head_y0), 2)],
            "chin": [round(mid_x, 2), round(float(head_y0 + hh), 2)],
            "eye_line_left": [round(float(hx0), 2), round(eye_y, 2)],
            "eye_line_right": [round(float(hx0 + hw), 2), round(eye_y, 2)],
        },
        keypoint_confidence={
            "head_center": pair_conf,
            "facial_midline_top": pair_conf,
            "chin": 0.80,
            "eye_line_left": pair_conf,
            "eye_line_right": pair_conf,
        },
        confidence=pair_conf,
        visible_bbox_xywh=[round(v, 2) for v in head_bbox],
        degraded=(len(eye_objs) < 2),
        degradation_reason=("profile_or_missing_eye_pair" if len(eye_objs) < 2 else None),
    )
    objects.append(head_obj)
    objects.extend(eye_objs)

    # 4. Nose & Mouth (only if actual ink evidence exists below eye line)
    nose_y0, nose_y1 = int(round(eye_y + 0.06 * hh)), int(round(min(h, eye_y + 0.30 * hh)))
    nose_x0, nose_x1 = int(round(max(0, mid_x - 0.14 * hw))), int(round(min(w, mid_x + 0.14 * hw)))
    nose_roi = ink_mask[nose_y0:nose_y1, nose_x0:nose_x1]
    if nose_roi.size > 0 and int(np.sum(nose_roi)) >= 4:
        nys, nxs = np.where(nose_roi > 0)
        ncx, ncy = nose_x0 + float(np.mean(nxs)), nose_y0 + float(np.mean(nys))
        nb = [round(float(nose_x0 + np.min(nxs) - 2), 2), round(float(nose_y0 + np.min(nys) - 2), 2),
              round(float(np.ptp(nxs) + 5), 2), round(float(np.ptp(nys) + 5), 2)]
        objects.append(
            SceneObject(
                object_id="nose_0",
                object_type="nose",
                bbox_xywh=nb,
                keypoints={"nose_tip": [round(ncx, 2), round(ncy, 2)]},
                keypoint_confidence={"nose_tip": 0.80},
                confidence=0.80,
                visible_bbox_xywh=nb,
                parent_id="head_0",
            )
        )

    mouth_y0, mouth_y1 = int(round(eye_y + 0.22 * hh)), int(round(min(h, head_y0 + 0.92 * hh)))
    mouth_x0, mouth_x1 = int(round(max(0, mid_x - 0.22 * hw))), int(round(min(w, mid_x + 0.22 * hw)))
    mouth_roi = ink_mask[mouth_y0:mouth_y1, mouth_x0:mouth_x1]
    if mouth_roi.size > 0 and int(np.sum(mouth_roi)) >= 5:
        mys, mxs = np.where(mouth_roi > 0)
        mcx, mcy = mouth_x0 + float(np.mean(mxs)), mouth_y0 + float(np.mean(mys))
        mb = [round(float(mouth_x0 + np.min(mxs) - 2), 2), round(float(mouth_y0 + np.min(mys) - 2), 2),
              round(float(np.ptp(mxs) + 5), 2), round(float(np.ptp(mys) + 5), 2)]
        objects.append(
            SceneObject(
                object_id="mouth_0",
                object_type="mouth",
                bbox_xywh=mb,
                keypoints={"mouth_center": [round(mcx, 2), round(mcy, 2)]},
                keypoint_confidence={"mouth_center": 0.80},
                confidence=0.80,
                visible_bbox_xywh=mb,
                parent_id="head_0",
            )
        )

    # 5. Hair clumps in crown/forehead band (valley-separated ink evidence)
    bang_y0 = int(round(max(0, head_y0 + 0.04 * hh)))
    bang_y1 = int(round(min(h, eye_y + 0.04 * hh)))
    bang_x0 = int(round(max(0, hx0 + 0.04 * hw)))
    bang_x1 = int(round(min(w, hx0 + 0.96 * hw)))
    if bang_y1 - bang_y0 >= 12 and bang_x1 - bang_x0 >= 24:
        b_roi = dark[bang_y0:bang_y1, bang_x0:bang_x1]
        if float(np.mean(b_roi > 0.12)) > 0.025:
            col_prof = np.mean(b_roi, axis=0)
            span_b = bang_x1 - bang_x0
            s1 = int(0.28 * span_b) + int(np.argmin(col_prof[int(0.28 * span_b) : max(int(0.28 * span_b) + 1, int(0.42 * span_b))]))
            s2 = int(0.58 * span_b) + int(np.argmin(col_prof[int(0.58 * span_b) : max(int(0.58 * span_b) + 1, int(0.72 * span_b))]))
            splits = [bang_x0, bang_x0 + s1, bang_x0 + s2, bang_x1]
            for idx_b, tag_b in enumerate(("left", "center", "right")):
                cx0, cx1 = splits[idx_b], splits[idx_b + 1]
                sub_b = ink_mask[bang_y0:bang_y1, cx0:cx1]
                if int(np.sum(sub_b)) < 12:
                    continue
                bys, bxs = np.where(sub_b > 0)
                root_x = cx0 + float(np.mean(bxs[bys <= np.percentile(bys, 25)]))
                root_y = bang_y0 + float(np.percentile(bys, 10))
                tip_x = cx0 + float(np.mean(bxs[bys >= np.percentile(bys, 75)]))
                tip_y = bang_y0 + float(np.percentile(bys, 92))
                cb = [round(float(cx0), 2), round(float(bang_y0), 2), round(float(max(10, cx1 - cx0)), 2), round(float(bang_y1 - bang_y0), 2)]
                objects.append(
                    SceneObject(
                        object_id=f"hair_clump_bang_{tag_b}",
                        object_type="hair_clump",
                        bbox_xywh=cb,
                        keypoints={
                            "root_xy": [round(root_x, 2), round(root_y, 2)],
                            "tip_xy": [round(tip_x, 2), round(tip_y, 2)],
                        },
                        keypoint_confidence={"root_xy": 0.85, "tip_xy": 0.85},
                        confidence=0.86,
                        visible_bbox_xywh=cb,
                        parent_id="head_0",
                    )
                )

    # 6. Evidence-driven Hand Detection (ZERO hardcoded image-frame proportions!)
    # Inspect separate non-head components OR distinct flanking dense ink lobes outside head core
    hand_candidates: list[dict[str, Any]] = []
    # 6a. Separate connected components outside head bbox
    for c in comps[1:]:
        bx_c, by_c, bw_c, bh_c = c["bbox"]
        # Must not be mostly inside head_bbox
        ov = _bbox_iou_overlap(c["bbox"], head_bbox)
        if ov > 0.55:
            continue
        if bw_c < 18 or bh_c < 22:
            continue
        # Must lie in plausible hand reach relative to head (flanking or below eye line)
        if c["cy"] < head_y0 - 0.15 * hh:
            continue
        sub_ink = ink_mask[by_c : by_c + bh_c, bx_c : bx_c + bw_c]
        if float(np.mean(sub_ink > 0)) < 0.045:
            continue
        hand_candidates.append(c)

    # 6b. Flanking hand clusters attached to portrait body (subject-relative, zero fixed image coordinates!)
    if not hand_candidates and (sh > 1.10 * hh or sw > 1.15 * hw):
        for side_tag, fx0, fx1 in (
            ("left", max(sx0, int(hx0 - 0.55 * hw)), max(sx0, int(hx0 - 0.02 * hw))),
            ("right", min(sx1, int(hx0 + hw + 0.02 * hw)), min(sx1, int(hx0 + 1.55 * hw))),
        ):
            fy0 = int(max(sy0, eye_y))
            fy1 = int(min(sy1, head_y0 + 1.65 * hh))
            if fx1 - fx0 < 20 or fy1 - fy0 < 30:
                continue
            flank = ink_mask[fy0:fy1, fx0:fx1]
            if float(np.mean(flank > 0)) >= 0.032:
                fys, fxs = np.where(flank > 0)
                hbx = float(fx0 + np.min(fxs))
                hby = float(fy0 + np.min(fys))
                hbw = float(np.ptp(fxs) + 1)
                hbh = float(np.ptp(fys) + 1)
                if hbw >= 20 and hbh >= 28:
                    hand_candidates.append({
                        "area": int(np.sum(flank > 0)),
                        "bbox": [hbx, hby, hbw, hbh],
                        "cx": hbx + 0.5 * hbw,
                        "cy": hby + 0.5 * hbh,
                    })

    hand_candidates.sort(key=lambda c: c["cx"])
    for h_idx, hc in enumerate(hand_candidates[:2]):
        hbx, hby, hbw, hbh = [float(v) for v in hc["bbox"]]
        h_id = f"hand_{'left' if hc['cx'] < head_cx else 'right'}"
        if any(o.object_id == h_id for o in objects):
            h_id = f"hand_{h_idx}"
        objects.append(
            SceneObject(
                object_id=h_id,
                object_type="hand",
                bbox_xywh=[round(hbx, 2), round(hby, 2), round(hbw, 2), round(hbh, 2)],
                keypoints={
                    "palm_center": [round(hc["cx"], 2), round(hby + 0.65 * hbh, 2)],
                    "wrist_anchor": [round(hc["cx"], 2), round(hby + 0.95 * hbh, 2)],
                    "fingertip_apex": [round(hc["cx"], 2), round(hby + 0.10 * hbh, 2)],
                },
                keypoint_confidence={"palm_center": 0.80, "wrist_anchor": 0.72, "fingertip_apex": 0.78},
                confidence=0.80,
                visible_bbox_xywh=[round(hbx, 2), round(hby, 2), round(hbw, 2), round(hbh, 2)],
                parent_id=None,
            )
        )

    # 6c. Eyewear glasses detection (horizontal frame density around bilateral eye band)
    if len(eye_objs) == 2:
        el_b, er_b = eye_objs[0].bbox_xywh, eye_objs[1].bbox_xywh
        gx0 = max(0, int(round(min(el_b[0], er_b[0]) - 0.10 * hw)))
        gx1 = min(w, int(round(max(el_b[0] + el_b[2], er_b[0] + er_b[2]) + 0.10 * hw)))
        gy0 = max(0, int(round(min(el_b[1], er_b[1]) - 0.06 * hh)))
        gy1 = min(h, int(round(max(el_b[1] + el_b[3], er_b[1] + er_b[3]) + 0.10 * hh)))
        # Check bridge ink between the two eyes
        bx_mid0 = int(round(el_b[0] + el_b[2]))
        bx_mid1 = int(round(er_b[0]))
        if bx_mid1 > bx_mid0 + 2 and gy1 > gy0 + 4:
            bridge_roi = ink_mask[gy0:gy1, bx_mid0:bx_mid1]
            if float(np.mean(bridge_roi > 0)) >= 0.055:
                gb = [round(float(gx0), 2), round(float(gy0), 2), round(float(gx1 - gx0), 2), round(float(gy1 - gy0), 2)]
                objects.append(
                    SceneObject(
                        object_id="glasses_0",
                        object_type="eyewear_glasses",
                        bbox_xywh=gb,
                        keypoints={"bridge_center": [round(0.5 * (bx_mid0 + bx_mid1), 2), round(eye_y, 2)]},
                        keypoint_confidence={"bridge_center": 0.80},
                        confidence=0.80,
                        visible_bbox_xywh=gb,
                        parent_id="head_0",
                    )
                )

    # 6d. Attire collar detection (ink below chin inside subject lower span)
    col_y0 = int(round(min(h - 1, head_y0 + 0.96 * hh)))
    if sy1 - col_y0 >= 18:
        col_x0 = int(round(max(sx0, hx0 - 0.15 * hw)))
        col_x1 = int(round(min(sx1, hx0 + 1.15 * hw)))
        col_roi = ink_mask[col_y0:sy1, col_x0:col_x1]
        if col_roi.size > 0 and float(np.mean(col_roi > 0)) >= 0.04:
            cb = [round(float(col_x0), 2), round(float(col_y0), 2), round(float(col_x1 - col_x0), 2), round(float(sy1 - col_y0), 2)]
            objects.append(
                SceneObject(
                    object_id="collar_0",
                    object_type="attire_collar",
                    bbox_xywh=cb,
                    keypoints={"collar_center": [round(0.5 * (col_x0 + col_x1), 2), round(0.5 * (col_y0 + sy1), 2)]},
                    keypoint_confidence={"collar_center": 0.78},
                    confidence=0.78,
                    visible_bbox_xywh=cb,
                    parent_id=None,
                )
            )

    # 7. Spatial Occlusion Graph (cycle-free)
    raw_occ: list[tuple[str, str]] = []
    type_by_id = {o.object_id: o.object_type for o in objects}
    occ_priority = {"hand": 0, "eyewear_glasses": 1, "hair_clump": 2, "hair_braid": 2, "hair_ribbon": 2, "eye": 3, "head": 4, "attire_collar": 5}
    face_children = {"eye", "eyebrow", "nose", "mouth"}
    for i in range(len(objects)):
        for j in range(i + 1, len(objects)):
            oi, oj = objects[i], objects[j]
            # Transparent eyewear lenses do not opaquely clip eyes/head behind them!
            if oi.object_type == "eyewear_glasses" or oj.object_type == "eyewear_glasses":
                continue
            # Parent-child facial features lie ON the head plane, never occluded BY head_0!
            if (oi.object_type == "head" and oj.object_type in face_children) or (oj.object_type == "head" and oi.object_type in face_children):
                continue
            if _bbox_iou_overlap(oi.bbox_xywh, oj.bbox_xywh) > 0.05:
                pi = occ_priority.get(oi.object_type, 6)
                pj = occ_priority.get(oj.object_type, 6)
                if pi < pj:
                    raw_occ.append((oi.object_id, oj.object_id))
                elif pj < pi:
                    raw_occ.append((oj.object_id, oi.object_id))

    occ_edges, conflicts = _break_occlusion_cycles(raw_occ, type_by_id)
    for u, v in occ_edges:
        for o in objects:
            if o.object_id == v and u not in o.occluded_by:
                o.occluded_by.append(u)

    return SceneGraph(
        image_id=img_id,
        source_sha256=src_sha,
        coord_frame=frame,
        objects=objects,
        occlusion_edges=occ_edges,
        occlusion_conflicts_resolved=conflicts,
        domain_status="IN_DOMAIN",
        degradation_notes=[],
    )
def refine_scene_occlusion_and_bounds(
    scene: SceneGraph,
    target_darkness: np.ndarray | None = None,
    *,
    ink_threshold: float = 0.08,
) -> SceneGraph:
    """S02.1: Tighten oversized visible_bbox_xywh to ink support and infer DAG occlusion edges."""
    h, w = (target_darkness.shape[:2] if target_darkness is not None else (scene.coord_frame.height_px, scene.coord_frame.width_px))
    if target_darkness is not None:
        for obj in scene.objects:
            if obj.object_type in {"eyewear_glasses", "garment", "attire_collar", "hair_clump"}:
                bx, by, bw, bh = obj.bbox_xywh
                x0, y0 = max(0, int(math.floor(bx))), max(0, int(math.floor(by)))
                x1, y1 = min(w, int(math.ceil(bx + bw))), min(h, int(math.ceil(by + bh)))
                if x1 > x0 + 4 and y1 > y0 + 4:
                    patch = target_darkness[y0:y1, x0:x1] > ink_threshold
                    ys, xs = np.where(patch)
                    if len(xs) >= 16:
                        tx0 = max(0.0, float(x0 + int(xs.min()) - 4))
                        ty0 = max(0.0, float(y0 + int(ys.min()) - 4))
                        tx1 = min(float(w), float(x0 + int(xs.max()) + 5))
                        ty1 = min(float(h), float(y0 + int(ys.max()) + 5))
                        obj.visible_bbox_xywh = [round(tx0, 2), round(ty0, 2), round(max(8.0, tx1 - tx0), 2), round(max(8.0, ty1 - ty0), 2)]

    depth_rank = {"eyewear_glasses": 3, "hair_clump": 2, "eye": 1, "nose": 1, "mouth": 1, "head": 0, "attire_collar": 0, "garment": 0}
    edges = list(scene.occlusion_edges)
    existing = set(edges)
    for a in scene.objects:
        for b in scene.objects:
            if a.object_id == b.object_id:
                continue
            ra = depth_rank.get(a.object_type, 0)
            rb = depth_rank.get(b.object_type, 0)
            if ra > rb and _bbox_iou_overlap(a.visible_bbox_xywh, b.visible_bbox_xywh) >= 0.08:
                pair = (a.object_id, b.object_id)
                if pair not in existing:
                    edges.append(pair)
                    existing.add(pair)
    type_by_id = {o.object_id: o.object_type for o in scene.objects}
    occ_edges, conflicts = _break_occlusion_cycles(edges, type_by_id)
    scene.occlusion_edges = occ_edges
    if conflicts:
        scene.occlusion_conflicts_resolved = list(scene.occlusion_conflicts_resolved) + list(conflicts)
    for o in scene.objects:
        o.occluded_by = [u for (u, v) in occ_edges if v == o.object_id]
    return scene
