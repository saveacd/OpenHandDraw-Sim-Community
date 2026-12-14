"""T05, T06, T07: StructureState Counterfactual Causality, 3-Way Draft Causality & Topology-Safe Fusion (R03)."""
from __future__ import annotations

import copy
from pathlib import Path

from src.arch_v2.scene_parser import parse_reference_scene
from src.arch_v2.structure_solver import (
    generate_semantic_curves,
    initialize_structure_state,
    reconstruct_topology_safe_curves,
)
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_repair_t03_t04_scene_graph import _make_synthetic_portrait

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_t05_counterfactual_anchor_interventions_are_causal_local_and_reversible() -> None:
    """Intervening on eye_center, head axis, or hair root moves ONLY dependent curves deterministically."""
    img = _make_synthetic_portrait(400, 400, cx=200, cy=180, scale=1.0, with_hand_at=(95, 285))
    sg = parse_reference_scene(img, image_id="t05_synth")
    st_base = initialize_structure_state(sg)

    eye_id = next(o.object_id for o in sg.objects if o.object_type == "eye")
    hair_id = next(o.object_id for o in sg.objects if o.object_type == "hair_clump")
    hand_id = next(o.object_id for o in sg.objects if o.object_type == "hand")

    eye_base, _ = generate_semantic_curves(st_base, eye_id, task_id="t_eye", stage="lineart")
    hand_base, _ = generate_semantic_curves(st_base, hand_id, task_id="t_hand", stage="lineart")
    head_base, _ = generate_semantic_curves(st_base, "head_0", task_id="t_head", stage="lineart")
    hair_base, _ = generate_semantic_curves(st_base, hair_id, task_id="t_hair", stage="lineart")

    # 1. Intervene on eye_center (+12 px X)
    st_eye = copy.deepcopy(st_base)
    st_eye.revision += 1
    st_eye.models[eye_id].anchors["eye_center"][0] += 12.0
    eye_mod, _ = generate_semantic_curves(st_eye, eye_id, task_id="t_eye", stage="lineart")
    hand_after_eye, _ = generate_semantic_curves(st_eye, hand_id, task_id="t_hand", stage="lineart")
    dx_eye = eye_mod[0].points[0]["x"] - eye_base[0].points[0]["x"]
    assert abs(dx_eye - 12.0) < 1e-2, f"Expected +12px shift on eye curve, got {dx_eye}"
    assert [p.points for p in hand_after_eye] == [p.points for p in hand_base]

    # 2. Intervene on head axis (+10 deg)
    st_head = copy.deepcopy(st_base)
    st_head.revision += 1
    st_head.models["head_0"].local_axis_deg += 10.0
    head_mod, _ = generate_semantic_curves(st_head, "head_0", task_id="t_head", stage="lineart")
    assert head_mod[0].points != head_base[0].points

    # 3. Intervene on hair_clump root (+10 px Y)
    st_hair = copy.deepcopy(st_base)
    st_hair.revision += 1
    st_hair.models[hair_id].anchors["root_xy"][1] += 10.0
    hair_mod, _ = generate_semantic_curves(st_hair, hair_id, task_id="t_hair", stage="lineart")
    assert abs((hair_mod[0].points[0]["y"] - hair_base[0].points[0]["y"]) - 10.0) < 1e-2

    # 4. Restore anchor -> exact bit-for-bit reproducibility
    st_restore = copy.deepcopy(st_eye)
    st_restore.models[eye_id].anchors["eye_center"][0] -= 12.0
    eye_restored, _ = generate_semantic_curves(st_restore, eye_id, task_id="t_eye", stage="lineart")
    assert [p.points for p in eye_restored] == [p.points for p in eye_base]


def test_t06_three_way_draft_causality_normal_hidden_vs_removed_state() -> None:
    """Normal vs hidden display layer preserves StructureState; removing StructureState triggers explicit dependency failure."""
    img = _make_synthetic_portrait(400, 400, cx=200, cy=180, scale=1.0)
    sg = parse_reference_scene(img, image_id="t06_synth")

    # Arm 1: Normal (draft visible)
    st_norm = initialize_structure_state(sg, revision=3, draft_layer_visible=True)
    draft_norm, err_dn = generate_semantic_curves(st_norm, "head_0", task_id="draft_head", stage="structure_draft")
    line_norm, err_ln = generate_semantic_curves(st_norm, "head_0", task_id="line_head", stage="lineart")
    assert len(draft_norm) >= 2 and err_dn is None
    assert len(line_norm) >= 2 and err_ln is None
    assert all(s.structure_revision == 3 and s.geometry_source == "semantic_structure_solver" for s in line_norm)

    # Arm 2: Hide display layer only -> 0 visual draft strokes, identical internal StructureState & lineart
    st_hidden = initialize_structure_state(sg, revision=3, draft_layer_visible=False)
    draft_hid, reason_hid = generate_semantic_curves(st_hidden, "head_0", task_id="draft_head", stage="structure_draft")
    line_hid, _ = generate_semantic_curves(st_hidden, "head_0", task_id="line_head", stage="lineart")
    assert draft_hid == [] and reason_hid == "DRAFT_LAYER_HIDDEN_STATE_PRESERVED"
    assert [s.points for s in line_hid] == [s.points for s in line_norm]

    # Arm 3: Remove StructureState -> explicit dependency failure!
    line_no_state, reason_missing = generate_semantic_curves(None, "head_0", task_id="line_head", stage="lineart")
    assert line_no_state == [] and reason_missing == "DEPENDENCY_MISSING_STRUCTURE_STATE"


def test_t07_semantic_generation_across_parts_and_topology_safe_fusion() -> None:
    """Head, eye, hair_clump, hand each produce non-skeleton semantic curves; fusion respects occlusion boundaries."""
    img = _make_synthetic_portrait(400, 400, cx=200, cy=180, scale=1.0, with_hand_at=(95, 285))
    sg = parse_reference_scene(img, image_id="t07_synth")
    st = initialize_structure_state(sg, revision=1)

    for target_type in ("head", "eye", "hair_clump", "hand"):
        oid = next(o.object_id for o in sg.objects if o.object_type == target_type)
        strokes, err = generate_semantic_curves(st, oid, task_id=f"gen_{target_type}", stage="lineart")
        assert err is None and len(strokes) >= 1, f"Failed semantic gen for {target_type}"
        assert all(s.geometry_source == "semantic_structure_solver" for s in strokes)

    # Topology-safe fusion must NOT merge segments across an occluder bbox!
    prims = [
        {"stroke_id": "s1", "object_id": "head_0", "role": "primary_contour", "primitive_type": "CurveStroke", "points_xy": [[0.0, 10.0], [10.0, 10.0]]},
        {"stroke_id": "s2", "object_id": "head_0", "role": "primary_contour", "primitive_type": "CurveStroke", "points_xy": [[14.0, 10.0], [24.0, 10.0]]},
    ]
    fused_free = reconstruct_topology_safe_curves(prims, occluder_bboxes_by_obj={})
    assert len(fused_free) == 1  # merged cleanly when unoccluded
    fused_blocked = reconstruct_topology_safe_curves(prims, occluder_bboxes_by_obj={"head_0": [[11.0, 0.0, 2.0, 20.0]]})
    assert len(fused_blocked) == 2  # blocked by occluder boundary!
