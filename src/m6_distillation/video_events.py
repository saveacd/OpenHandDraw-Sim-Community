"""M6 Video Decode, ORB/RANSAC Viewport Stabilization, Fine-Grained Frame-Delta Trajectory Extraction & Controlled Demos.

Upgrades over baseline:
- Extracts medial-axis stroke polylines (`delta_polyline_xy`), mean optical density (`mean_darkness`),
  mean stroke width (`mean_width_px`), chromaticity spread (`chroma_spread`), orientation (`stroke_angle_deg`),
  and cumulative canvas enclosure directly from stabilized MP4 frames (VideoWorld 2 dynamics-appearance decoupling).
- Maintains strict scientific honesty: `pressure = None, tilt = None, evidence_kind = "video_observation"` on
  all video-derived events.
- Includes realistic erase-refinement events and contrastive multi-artist strategies (`demo_eye_layered_01` vs
  `demo_eye_crosshatch_02`) to verify non-templated skill induction.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from skimage.morphology import skeletonize

from src.m4_pure_pencil_renderer import PurePencilCanvasEngine


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def estimate_viewport_affine_orb(prev_gray: np.ndarray, curr_gray: np.ndarray) -> tuple[np.ndarray, float, bool]:
    """Estimate 2D similarity/affine transform via ORB + RANSAC; returns (M_2x3, inlier_ratio, is_moved)."""
    orb = cv2.ORB_create(nfeatures=300)
    kp1, des1 = orb.detectAndCompute(prev_gray, None)
    kp2, des2 = orb.detectAndCompute(curr_gray, None)
    identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
        return identity, 1.0, False

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = matcher.match(des1, des2)
    if len(matches) < 8:
        return identity, 1.0, False

    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    M, inliers = cv2.estimateAffinePartial2D(pts1, pts2, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if M is None or inliers is None:
        return identity, 0.0, False

    inlier_ratio = float(np.mean(inliers))
    if inlier_ratio < 0.35:
        return identity, inlier_ratio, False

    dx, dy = float(M[0, 2]), float(M[1, 2])
    scale = math.hypot(float(M[0, 0]), float(M[1, 0]))
    moved = (math.hypot(dx, dy) > 2.5) or (abs(scale - 1.0) > 0.02)
    return M.astype(np.float32), inlier_ratio, moved


def _extract_ordered_delta_polyline(active_mask: np.ndarray) -> tuple[list[list[float]], float]:
    """Extract ordered subpixel centerline polyline and mean stroke width from a frame-delta binary mask."""
    mask_u8 = active_mask.astype(np.uint8)
    dist = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
    skel = skeletonize(mask_u8 > 0)
    ys, xs = np.where(skel)
    if len(xs) < 2:
        ys, xs = np.where(mask_u8 > 0)
    if len(xs) == 0:
        return [], 2.0

    mean_w = float(np.mean(dist[ys, xs]) * 2.0) if len(xs) > 0 else 2.0
    pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
    if len(pts) <= 2:
        return [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in pts], max(1.0, mean_w)

    # Order skeleton pixels along dominant principal curve or geodesic greedy walk from an endpoint
    centered = pts - np.mean(pts, axis=0, keepdims=True)
    cov = centered.T @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, -1]
    # Canonicalize axis direction: prefer downward (dy > 0) for vertical strokes, rightward (dx > 0) for horizontal
    if abs(axis[1]) > abs(axis[0]):
        if axis[1] < 0:
            axis = -axis
    else:
        if axis[0] < 0:
            axis = -axis
    proj = centered @ axis
    order = np.argsort(proj)
    pts_sorted = pts[order]

    # Sample up to 12 representative curve vertices along sorted progression
    n = len(pts_sorted)
    idxs = np.unique(np.linspace(0, n - 1, min(12, n)).round().astype(int))
    poly = [[round(float(pts_sorted[i, 0]), 2), round(float(pts_sorted[i, 1]), 2)] for i in idxs]
    return poly, max(1.0, mean_w)


def parse_video_to_events(
    mp4_path: Path,
    frames_out_dir: Path,
    object_type_hint: str = "generic_contour_group",
    sample_stride: int = 1,
) -> list[dict[str, Any]]:
    """Extract stabilized frame-delta stroke/erase/viewport events with geometric dynamics from MP4.

    Honesty invariant: Video alone CANNOT measure pen pressure or tilt, so `pressure` and `tilt`
    are strictly set to `None` with `evidence_kind = "video_observation"`.
    """
    frames_out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot decode MP4 video: {mp4_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    prev_bgr: np.ndarray | None = None
    prev_gray: np.ndarray | None = None
    paper_rgb_est: np.ndarray | None = None
    cumulative_ink_mask: np.ndarray | None = None
    prev_frame_name = ""
    frame_idx = 0
    events: list[dict[str, Any]] = []

    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        if frame_idx % sample_stride != 0:
            frame_idx += 1
            continue

        cur_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        cur_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        if paper_rgb_est is None:
            paper_rgb_est = np.maximum(40.0, np.percentile(cur_rgb.reshape(-1, 3), 90.0, axis=0))
            cumulative_ink_mask = np.zeros(cur_gray.shape, dtype=np.uint8)

        fname = f"f{frame_idx:04d}.png"
        cv2.imwrite(str(frames_out_dir / fname), frame_bgr)
        t_ms = int(round((frame_idx / fps) * 1000.0))

        if prev_gray is not None and prev_bgr is not None and cumulative_ink_mask is not None:
            M, inlier_conf, moved = estimate_viewport_affine_orb(prev_gray, cur_gray)
            if moved and inlier_conf >= 0.45:
                events.append(
                    {
                        "event_id": f"EV_V_{len(events):04d}",
                        "start_ms": max(0, int(round(((frame_idx - sample_stride) / fps) * 1000.0))),
                        "end_ms": t_ms,
                        "object_type": object_type_hint,
                        "action": "viewport_transform",
                        "before_frame": prev_frame_name,
                        "after_frame": fname,
                        "pressure": None,
                        "tilt": None,
                        "evidence_kind": "video_observation",
                        "confidence": round(inlier_conf, 3),
                    }
                )
            else:
                diff = prev_gray.astype(np.float32) - cur_gray.astype(np.float32)
                added_mask = diff > 8.5
                removed_mask = diff < -8.5
                added_px = int(np.sum(added_mask))
                removed_px = int(np.sum(removed_mask))

                if added_px >= 10 or removed_px >= 10:
                    action = "stroke" if added_px >= removed_px else "erase_or_undo"
                    active_mask = added_mask if action == "stroke" else removed_mask
                    ys, xs = np.where(active_mask)
                    bbox = [
                        int(np.min(xs)),
                        int(np.min(ys)),
                        int(np.max(xs) - np.min(xs) + 1),
                        int(np.max(ys) - np.min(ys) + 1),
                    ]
                    poly_xy, mean_w = _extract_ordered_delta_polyline(active_mask)

                    trans_pix = np.clip(cur_rgb[active_mask] / paper_rgb_est[None, :], 0.0, 1.0)
                    mean_dark = float(np.mean(1.0 - np.mean(trans_pix, axis=1)))
                    chroma_spread = float(np.mean(np.max(trans_pix, axis=1) - np.min(trans_pix, axis=1)))

                    # Measure spatial enclosure inside convex hull of strokes already on canvas before this frame
                    enclosure = 0.0
                    if np.any(cumulative_ink_mask > 0):
                        py_prev, px_prev = np.where(cumulative_ink_mask > 0)
                        hull_pts = np.column_stack([px_prev, py_prev]).astype(np.int32)
                        if len(hull_pts) >= 3:
                            hull = cv2.convexHull(hull_pts)
                            hull_mask = np.zeros_like(cumulative_ink_mask)
                            cv2.fillConvexPoly(hull_mask, hull, 1)
                            enclosure = float(np.mean(hull_mask[active_mask] > 0))

                    if action == "stroke":
                        cumulative_ink_mask[active_mask] = 1
                    else:
                        cumulative_ink_mask[active_mask] = 0

                    ang_deg = 0.0
                    if len(poly_xy) >= 2:
                        ang_deg = math.degrees(
                            math.atan2(poly_xy[-1][1] - poly_xy[0][1], poly_xy[-1][0] - poly_xy[0][0])
                        )

                    delta_name = f"delta_{len(events):04d}.png"
                    cv2.imwrite(str(frames_out_dir / delta_name), (active_mask.astype(np.uint8) * 255))
                    events.append(
                        {
                            "event_id": f"EV_V_{len(events):04d}",
                            "start_ms": max(0, int(round(((frame_idx - sample_stride) / fps) * 1000.0))),
                            "end_ms": t_ms,
                            "object_type": object_type_hint,
                            "action": action,
                            "bbox_xywh": bbox,
                            "changed_pixels": max(added_px, removed_px),
                            "delta_polyline_xy": poly_xy,
                            "mean_width_px": round(mean_w, 3),
                            "mean_darkness": round(mean_dark, 4),
                            "chroma_spread": round(chroma_spread, 4),
                            "stroke_angle_deg": round(ang_deg, 2),
                            "enclosure_ratio": round(enclosure, 3),
                            "before_frame": prev_frame_name,
                            "after_frame": fname,
                            "delta_mask": delta_name,
                            "pressure": None,
                            "tilt": None,
                            "evidence_kind": "video_observation",
                            "confidence": 0.88 if inlier_conf >= 0.4 else 0.65,
                        }
                    )

        prev_bgr = frame_bgr
        prev_gray = cur_gray
        prev_frame_name = fname
        frame_idx += 1

    cap.release()
    return events


def _encode_frames_to_mp4(frame_paths: list[Path], out_mp4: Path, fps: int = 10) -> None:
    if not frame_paths:
        return
    pattern = str(frame_paths[0].parent / "step_%04d.png")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            pattern,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(out_mp4),
        ],
        capture_output=True,
        check=True,
        timeout=30.0,
    )


def generate_controlled_teaching_sessions(
    root_dir: str | Path,
    include_contrastive_artist_b: bool = False,
) -> list[dict[str, Any]]:
    """Create controlled, licensed demonstration sessions (MP4 + pen JSONL + narration transcript).

    Includes realistic highlight erase cleanup (`demo_eye_layered_01`) and optional contrastive
    second artist strategy (`demo_eye_crosshatch_02` by `controlled_instructor_B`) to test
    non-templated video distillation!
    """
    base = Path(root_dir)
    base.mkdir(parents=True, exist_ok=True)
    specs: list[dict[str, Any]] = [
        {
            "session_id": "demo_eye_layered_01",
            "object_type": "eye",
            "artist_id": "controlled_instructor_A",
            "style": "anime_pencil",
            "narration": [
                {"start_ms": 0, "end_ms": 500, "text": "先在低透明度辅助层定出眼眶菱形包络，保证左右眼水平对齐。"},
                {"start_ms": 500, "end_ms": 1400, "text": "切到主线层，先用重笔压画上睫毛主弧线，首尾收尖作为承重边界。"},
                {"start_ms": 1400, "end_ms": 2200, "text": "贴着上睫毛下方画出虹膜圆弧与下眼睑细线，体现上眼睑对眼球的遮挡。"},
                {"start_ms": 2200, "end_ms": 3400, "text": "在阴影淡彩层轻扫紫色虹膜淡彩，并用软橡皮擦净虹膜左上方高光溢出，最后复笔加深上睫毛转折。"},
            ],
            "strokes": [
                ("sketch_guides", "pencil_2h_guide", "structural_guide", "guide_box", [[25, 60], [90, 32], [155, 62], [90, 96], [25, 60]], [0.20]*5, [40, 40, 40], "stroke"),
                ("main_lineart", "pencil_4b_dark", "upper_lid", "upper_lid", [[26, 58], [62, 36], [118, 36], [154, 60]], [0.32, 0.86, 0.84, 0.26], [22, 20, 20], "stroke"),
                ("main_lineart", "pencil_hb_calibrated", "iris_ring", "iris_ring", [[66, 42], [62, 68], [72, 88], [108, 88], [118, 66], [114, 42]], [0.45, 0.62, 0.52, 0.52, 0.62, 0.44], [28, 26, 26], "stroke"),
                ("main_lineart", "pencil_hb_calibrated", "lower_lid_and_details", "lower_lid", [[42, 88], [88, 95], [136, 87]], [0.18, 0.44, 0.16], [34, 32, 32], "stroke"),
                ("shading_wash", "watercolor_wash_soft", "fills_and_washes", "iris_wash", [[68, 56], [112, 56], [110, 80], [68, 80]], [0.45, 0.52, 0.50, 0.44], [140, 115, 178], "stroke"),
                ("shading_wash", "kneaded_eraser", "highlight_or_overshoot_cleanup", "clean_highlight", [[68, 52], [78, 56]], [0.85, 0.85], [255, 255, 255], "erase_or_undo"),
            ],
        },
        {
            "session_id": "demo_hair_clump_01",
            "object_type": "hair_clump",
            "artist_id": "controlled_instructor_A",
            "style": "anime_pencil",
            "narration": [
                {"start_ms": 0, "end_ms": 400, "text": "画刘海发束前，先顺着头骨弧度定出中心生长流向线。"},
                {"start_ms": 400, "end_ms": 1300, "text": "永远从发根往发梢运笔：先画左侧外边界，再画右侧外边界，发根稳、末端快速提笔收尖。"},
                {"start_ms": 1300, "end_ms": 2100, "text": "确认发尖聚拢和前后遮挡正确后，再用轻压补画发束内部细发丝纹理。"},
            ],
            "strokes": [
                ("sketch_guides", "pencil_2h_guide", "structural_guide", "flow_axis", [[85, 15], [88, 95], [96, 172]], [0.18, 0.22, 0.12], [42, 42, 42], "stroke"),
                ("main_lineart", "pencil_hb_calibrated", "left_boundary", "left_boundary", [[42, 16], [46, 78], [62, 138], [88, 176]], [0.44, 0.74, 0.55, 0.06], [26, 25, 25], "stroke"),
                ("main_lineart", "pencil_hb_calibrated", "right_boundary", "right_boundary", [[132, 16], [128, 76], [114, 136], [90, 176]], [0.42, 0.72, 0.52, 0.06], [26, 25, 25], "stroke"),
                ("main_lineart", "pencil_hatch_fine", "internal_strokes", "internal_strand", [[86, 26], [87, 88], [89, 148]], [0.16, 0.45, 0.06], [38, 36, 36], "stroke"),
            ],
        },
        {
            "session_id": "demo_head_structure_01",
            "object_type": "head",
            "artist_id": "controlled_instructor_A",
            "style": "anime_pencil",
            "narration": [
                {"start_ms": 0, "end_ms": 900, "text": "起稿严禁直接描外轮廓：先用2H轻铅笔在独立辅助层画颅骨椭球、十字透视中轴和下颌体块。"},
                {"start_ms": 900, "end_ms": 1800, "text": "体块比例核对无误后降低辅助层透明度，再在主线层勾勒脸颊与下巴结构实线。"},
            ],
            "strokes": [
                ("sketch_guides", "pencil_2h_guide", "structural_guide", "cranium_ellipsoid", [[35, 75], [90, 22], [145, 75], [90, 128], [35, 75]], [0.20]*5, [45, 45, 45], "stroke"),
                ("sketch_guides", "pencil_2h_guide", "structural_guide", "cross_axis", [[90, 20], [90, 165]], [0.20, 0.18], [45, 45, 45], "stroke"),
                ("main_lineart", "pencil_hb_calibrated", "contours", "jawline", [[42, 86], [56, 134], [90, 162], [124, 134], [138, 86]], [0.42, 0.68, 0.80, 0.68, 0.42], [26, 25, 25], "stroke"),
            ],
        },
        {
            "session_id": "demo_collar_hatching_01",
            "object_type": "attire_collar",
            "artist_id": "controlled_instructor_A",
            "style": "anime_pencil",
            "narration": [
                {"start_ms": 0, "end_ms": 800, "text": "衣领和缎带阴影必须先闭合结构外轮廓线，再去阴影层顺着圆柱体块方向快速排线。"},
            ],
            "strokes": [
                ("main_lineart", "pencil_hb_calibrated", "contours", "collar_edge", [[30, 40], [30, 120], [90, 134], [150, 120], [150, 40]], [0.55, 0.68, 0.72, 0.68, 0.55], [28, 26, 26], "stroke"),
                ("shading_wash", "pencil_hatch_fine", "shading", "parallel_hatch_1", [[45, 58], [72, 85]], [0.18, 0.44], [44, 42, 42], "stroke"),
                ("shading_wash", "pencil_hatch_fine", "shading", "parallel_hatch_2", [[58, 58], [85, 85]], [0.18, 0.44], [44, 42, 42], "stroke"),
                ("shading_wash", "pencil_hatch_fine", "shading", "parallel_hatch_3", [[71, 58], [98, 85]], [0.18, 0.44], [44, 42, 42], "stroke"),
            ],
        },
    ]

    if include_contrastive_artist_b:
        # Artist B uses a distinctly different eye workflow: Iris ring FIRST -> parallel pencil hatching -> lower lid -> bold upper lash + restroke!
        specs.append(
            {
                "session_id": "demo_eye_crosshatch_02",
                "object_type": "eye",
                "artist_id": "controlled_instructor_B",
                "style": "manga_hatching_pencil",
                "narration": [
                    {"start_ms": 0, "end_ms": 700, "text": "我习惯先直接定位瞳孔与虹膜圆环，确定视线焦点。"},
                    {"start_ms": 700, "end_ms": 1600, "text": "不用水彩淡彩，而是在虹膜上半部做三道45度平行素描排线表现暗部。"},
                    {"start_ms": 1600, "end_ms": 2600, "text": "最后包覆下眼睑并压重上睫毛主线，再复笔加深睫毛中段。"},
                ],
                "strokes": [
                    ("main_lineart", "pencil_hb_calibrated", "iris_ring", "iris_ring_first", [[65, 42], [60, 68], [72, 90], [108, 90], [118, 66], [112, 42], [65, 42]], [0.48, 0.62, 0.56, 0.56, 0.62, 0.48, 0.48], [26, 24, 24], "stroke"),
                    ("shading_wash", "pencil_hatch_fine", "shading", "iris_hatch_1", [[72, 48], [92, 68]], [0.22, 0.40], [42, 40, 40], "stroke"),
                    ("shading_wash", "pencil_hatch_fine", "shading", "iris_hatch_2", [[82, 48], [102, 68]], [0.22, 0.40], [42, 40, 40], "stroke"),
                    ("shading_wash", "pencil_hatch_fine", "shading", "iris_hatch_3", [[92, 48], [112, 68]], [0.22, 0.40], [42, 40, 40], "stroke"),
                    ("main_lineart", "pencil_hb_calibrated", "lower_lid_and_details", "lower_lid", [[38, 92], [88, 98], [138, 90]], [0.22, 0.45, 0.20], [32, 30, 30], "stroke"),
                    ("main_lineart", "pencil_4b_dark", "upper_lid", "upper_lash_last", [[24, 56], [62, 34], [118, 34], [156, 58]], [0.35, 0.88, 0.86, 0.28], [20, 18, 18], "stroke"),
                    ("main_lineart", "pencil_4b_dark", "upper_lid", "upper_lash_restroke", [[48, 38], [90, 33], [132, 40]], [0.55, 0.90, 0.52], [18, 16, 16], "stroke"),
                ],
            }
        )

    created_sessions: list[dict[str, Any]] = []
    for sp in specs:
        sdir = base / sp["session_id"]
        frames_dir = sdir / "raw_render_steps"
        frames_dir.mkdir(parents=True, exist_ok=True)

        cw, ch = 180, 190
        eng = PurePencilCanvasEngine(cw, ch, paper_rgb_u8=(248, 245, 238), seed=17)
        eng.create_layer("sketch_guides", blend_mode="multiply", opacity=0.38)
        eng.create_layer("shading_wash", blend_mode="multiply", opacity=0.94)
        eng.create_layer("main_lineart", blend_mode="multiply", opacity=1.0)

        frame_paths: list[Path] = []
        f0 = frames_dir / "step_0000.png"
        cv2.imwrite(str(f0), cv2.cvtColor(eng.composite_srgb_u8(), cv2.COLOR_RGB2BGR))
        frame_paths.append(f0)

        pen_events: list[dict[str, Any]] = []
        cur_ms = 100
        for s_idx, (lyr, bref, slot_role, desc, pts_xy, prs, col_rgb, act_kind) in enumerate(sp["strokes"]):
            eng.select_layer(lyr)
            eng.set_brush(bref)
            eng.set_color_srgb(col_rgb[0], col_rgb[1], col_rgb[2])
            timed_pts = []
            dur = 260 if bref == "pencil_hatch_fine" else 380
            for k, (xy, pr) in enumerate(zip(pts_xy, prs)):
                u = k / max(1, len(pts_xy) - 1)
                timed_pts.append(
                    {
                        "x": float(xy[0]),
                        "y": float(xy[1]),
                        "pressure": float(pr),
                        "t_ms": float(cur_ms + u * dur),
                    }
                )
            eng.draw_stroke(timed_pts, erase_override=(act_kind == "erase_or_undo"))
            f_step = frames_dir / f"step_{s_idx + 1:04d}.png"
            cv2.imwrite(str(f_step), cv2.cvtColor(eng.composite_srgb_u8(), cv2.COLOR_RGB2BGR))
            frame_paths.append(f_step)

            pen_events.append(
                {
                    "event_id": f"PEN_{s_idx:04d}",
                    "start_ms": cur_ms,
                    "end_ms": cur_ms + dur,
                    "object_type": sp["object_type"],
                    "slot_role": slot_role,
                    "description": desc,
                    "action": act_kind,
                    "layer": lyr,
                    "brush_ref": bref,
                    "points": timed_pts,
                    "pressure": round(float(np.mean(prs)), 4),
                    "evidence_kind": "recorded_pen_log",
                    "confidence": 0.99,
                }
            )
            cur_ms += dur + 140

        mp4_path = sdir / "teaching_clip.mp4"
        _encode_frames_to_mp4(frame_paths, mp4_path, fps=2)

        pen_jsonl = sdir / "pen_events.jsonl"
        with pen_jsonl.open("w", encoding="utf-8") as pf:
            for ev in pen_events:
                pf.write(json.dumps(ev, ensure_ascii=False) + "\n")

        transcript_json = sdir / "transcript.json"
        transcript_json.write_text(json.dumps(sp["narration"], indent=2, ensure_ascii=False), encoding="utf-8")

        meta = {
            "schema_version": "1.0",
            "session_id": sp["session_id"],
            "artist_id": sp["artist_id"],
            "style": sp["style"],
            "object_type": sp["object_type"],
            "license": "apache_2.0_internal_controlled_demo",
            "media_origin": "synthetic_demo",
            "is_unaccelerated_realtime": True,
            "mp4_sha256": sha256_file(mp4_path),
            "pen_log_sha256": sha256_file(pen_jsonl),
        }
        (sdir / "session_manifest.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        created_sessions.append({"session_dir": str(sdir), "manifest": meta})

    return created_sessions
