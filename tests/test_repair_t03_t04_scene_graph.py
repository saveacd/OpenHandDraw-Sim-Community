"""T03 & T04: M1 SceneGraph Equivariance, Non-Hardcoded Hand Localization & Safe Degradation (R02)."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from src.arch_v2.scene_parser import parse_reference_scene

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_portrait(
    w: int = 400,
    h: int = 400,
    cx: int = 200,
    cy: int = 180,
    scale: float = 1.0,
    with_hand_at: tuple[int, int] | None = None,
    profile_view: bool = False,
) -> np.ndarray:
    img = np.full((h, w, 3), 248, dtype=np.uint8)
    rx = int(round(65 * scale))
    ry = int(round(82 * scale))
    # Head contour
    cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, (25, 25, 25), max(2, int(round(3 * scale))))
    # Hair bangs
    for dx in (-35, 0, 35):
        p0 = (cx + int(round(dx * scale)), cy - int(round(75 * scale)))
        p1 = (cx + int(round((dx - 8) * scale)), cy - int(round(20 * scale)))
        cv2.line(img, p0, p1, (30, 30, 30), max(2, int(round(4 * scale))))
    # Eyes
    if profile_view:
        # Single visible eye on right side of head
        ex, ey = cx + int(round(28 * scale)), cy - int(round(5 * scale))
        cv2.ellipse(img, (ex, ey), (int(round(12 * scale)), int(round(7 * scale))), 0, 0, 360, (15, 15, 15), -1)
    else:
        for sgn in (-1, 1):
            ex, ey = cx + sgn * int(round(26 * scale)), cy - int(round(5 * scale))
            cv2.ellipse(img, (ex, ey), (int(round(14 * scale)), int(round(8 * scale))), 0, 0, 360, (15, 15, 15), -1)
    # Nose & mouth
    cv2.line(img, (cx, cy + int(round(12 * scale))), (cx, cy + int(round(24 * scale))), (30, 30, 30), 2)
    cv2.ellipse(img, (cx, cy + int(round(44 * scale))), (int(round(14 * scale)), int(round(4 * scale))), 0, 0, 180, (25, 25, 25), 2)
    # Optional hand cluster at arbitrary position
    if with_hand_at is not None:
        hx, hy = with_hand_at
        cv2.rectangle(img, (hx - 24, hy - 18), (hx + 24, hy + 28), (25, 25, 25), 3)
        for fi in range(-2, 3):
            cv2.line(img, (hx + fi * 9, hy - 18), (hx + fi * 10, hy - 52), (25, 25, 25), 3)
    return img


def test_t03_translation_scaling_mirror_and_moved_hand_equivariance() -> None:
    """Keypoints & semantic objects must track translation, scaling, horizontal flip, and moved hand position."""
    base_img = _make_synthetic_portrait(400, 400, cx=200, cy=180, scale=1.0, with_hand_at=(95, 285))
    sg_base = parse_reference_scene(base_img, image_id="synth_base")
    head_base = next(o for o in sg_base.objects if o.object_type == "head")
    hc_base = head_base.keypoints["head_center"]
    assert hc_base is not None

    # 1. Translation (+50, +35)
    shifted = _make_synthetic_portrait(460, 460, cx=250, cy=215, scale=1.0, with_hand_at=(145, 320))
    sg_shift = parse_reference_scene(shifted, image_id="synth_shift")
    head_shift = next(o for o in sg_shift.objects if o.object_type == "head")
    hc_shift = head_shift.keypoints["head_center"]
    assert hc_shift is not None
    assert abs((hc_shift[0] - hc_base[0]) - 50.0) <= 18.0
    assert abs((hc_shift[1] - hc_base[1]) - 35.0) <= 18.0

    # 2. Horizontal mirror: hand moves from left side to right side
    mirrored = cv2.flip(base_img, 1)
    sg_mir = parse_reference_scene(mirrored, image_id="synth_mirror")
    hands_base = [o for o in sg_base.objects if o.object_type == "hand"]
    hands_mir = [o for o in sg_mir.objects if o.object_type == "hand"]
    assert len(hands_base) >= 1 and len(hands_mir) >= 1
    hb_cx = hands_base[0].bbox_xywh[0] + 0.5 * hands_base[0].bbox_xywh[2]
    hm_cx = hands_mir[0].bbox_xywh[0] + 0.5 * hands_mir[0].bbox_xywh[2]
    assert hb_cx < 200.0 and hm_cx > 200.0, f"Mirror hand did not flip: {hb_cx} vs {hm_cx}"

    # 3. Scaling (0.75x)
    scaled = _make_synthetic_portrait(400, 400, cx=200, cy=180, scale=0.75)
    sg_scaled = parse_reference_scene(scaled, image_id="synth_scale")
    head_sc = next(o for o in sg_scaled.objects if o.object_type == "head")
    assert head_sc.bbox_xywh[2] < head_base.bbox_xywh[2] * 0.92


def test_t04_handless_profile_ood_and_cycle_free_occlusion() -> None:
    """No fake hands on handless portrait; profile marks hidden eye null; OOD degrades cleanly; occlusion DAG cycle-free."""
    # 1. Handless portrait -> 0 hands
    handless = _make_synthetic_portrait(400, 400, cx=200, cy=180, scale=1.0, with_hand_at=None)
    sg_hl = parse_reference_scene(handless, image_id="synth_handless")
    assert [o for o in sg_hl.objects if o.object_type == "hand"] == []

    # 2. Profile view -> <= 1 visible eye, never fabricates a second high-confidence eye
    prof = _make_synthetic_portrait(400, 400, cx=200, cy=180, scale=1.0, profile_view=True)
    sg_prof = parse_reference_scene(prof, image_id="synth_profile")
    eyes_prof = [o for o in sg_prof.objects if o.object_type == "eye"]
    assert len(eyes_prof) <= 1

    # 3. OOD blank / random noise -> DEGRADED_OOD, no fake head/hands
    blank = np.full((300, 300, 3), 250, dtype=np.uint8)
    sg_blank = parse_reference_scene(blank, image_id="ood_blank")
    assert sg_blank.domain_status == "DEGRADED_OOD"
    assert len(sg_blank.objects) == 0

    rng = np.random.default_rng(42)
    noise = rng.integers(0, 255, size=(300, 300, 3), dtype=np.uint8)
    sg_noise = parse_reference_scene(noise, image_id="ood_noise")
    assert sg_noise.domain_status in ("DEGRADED_OOD", "LOW_CONFIDENCE")

    # 4. Main reference image -> valid SceneGraph with cycle-free occlusion graph
    sg_main = parse_reference_scene(_make_synthetic_portrait(with_hand_at=(85, 285)), image_id="ref_main")
    assert sg_main.domain_status == "IN_DOMAIN"
    obj_types = {o.object_type for o in sg_main.objects}
    assert "head" in obj_types and "eye" in obj_types
    # Verify occlusion edges are acyclic
    adj: dict[str, list[str]] = {}
    for u, v in sg_main.occlusion_edges:
        adj.setdefault(u, []).append(v)
    vis: dict[str, int] = {}

    def _has_cycle(n: str) -> bool:
        vis[n] = 1
        for nxt in adj.get(n, []):
            if vis.get(nxt) == 1 or (vis.get(nxt, 0) == 0 and _has_cycle(nxt)):
                return True
        vis[n] = 2
        return False

    for node in list(adj.keys()):
        if vis.get(node, 0) == 0:
            assert not _has_cycle(node), "Occlusion graph contains a cycle!"
