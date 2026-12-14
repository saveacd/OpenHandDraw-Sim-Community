"""P2 Unified Ontology, JSON Schemas, Semantic Validators & Registered Primitives Test Suite."""

from __future__ import annotations

import math
import pytest

from src.compiler.primitive_ops import op_draw_curve, synthesize_motor_stroke
from src.contracts import (
    ContractValidationError,
    normalize_and_validate_artwork_ir,
    validate_and_partition_artist_skills,
    validate_drawing_plan_ir,
    validate_stroke_graph_ir,
)
from src.semantic_graph.structure_proxies import (
    build_hair_arch_guide,
    fit_hand_joint_proxy,
    fit_head_ellipsoid_proxy,
)


SHA_DUMMY = "a" * 64


def test_artwork_ir_alias_mapping_and_unresolved_routing() -> None:
    raw_ir = {
        "schema_version": "1.0",
        "job_id": "job_p2_01",
        "source_sha256": SHA_DUMMY,
        "coordinate_space": "canvas_px",
        "canvas": {"width_px": 512, "height_px": 512, "paper_rgb_u8": [248, 245, 238]},
        "objects": [
            {
                "object_id": "char_0",
                "object_type": "character",
                "parent_id": None,
                "bbox_xywh": [20, 20, 460, 470],
                "confidence": 0.95,
                "evidence_kind": "estimated",
            },
            {
                "object_id": "head_0",
                "object_type": "head",
                "parent_id": "char_0",
                "bbox_xywh": [100, 50, 300, 320],
                "confidence": 0.92,
                "evidence_kind": "estimated",
            },
            {
                "object_id": "eye_l",
                "object_type": "left_eye",  # alias -> eye
                "parent_id": "head_0",
                "bbox_xywh": [140, 180, 70, 45],
                "confidence": 0.90,
                "evidence_kind": "measured",
            },
            {
                "object_id": "mystery_prop",
                "object_type": "steampunk_jetpack",  # unknown -> unresolved_semantics!
                "parent_id": "char_0",
                "bbox_xywh": [10, 10, 50, 50],
                "confidence": 0.40,
                "evidence_kind": "inferred",
            },
        ],
        "unresolved_semantics": [],
    }
    clean = normalize_and_validate_artwork_ir(raw_ir)
    types = {o["object_id"]: o["object_type"] for o in clean["objects"]}
    assert types["eye_l"] == "eye"
    assert "mystery_prop" not in types
    assert len(clean["unresolved_semantics"]) == 1
    assert clean["unresolved_semantics"][0]["raw_object_type"] == "steampunk_jetpack"


def test_drawing_plan_rejects_cycles_and_nan() -> None:
    cyclic_plan = {
        "schema_version": "1.0",
        "job_id": "job_cycle",
        "coordinate_space": "canvas_px",
        "canvas": {"width_px": 300, "height_px": 300},
        "actions": [
            {"action_id": "A1", "op": "CREATE_CANVAS", "requires": ["A2"]},
            {"action_id": "A2", "op": "CHECKPOINT", "requires": ["A1"]},
        ],
    }
    with pytest.raises(ContractValidationError, match="cycle"):
        validate_drawing_plan_ir(cyclic_plan)

    nan_plan = {
        "schema_version": "1.0",
        "job_id": "job_nan",
        "coordinate_space": "canvas_px",
        "canvas": {"width_px": 300, "height_px": 300},
        "actions": [
            {
                "action_id": "A1",
                "op": "DRAW_STROKE",
                "requires": [],
                "points": [{"x": float("nan"), "y": 10.0, "pressure": 0.5, "t_ms": 0.0}],
            }
        ],
    }
    with pytest.raises(ContractValidationError, match="Non-finite"):
        validate_drawing_plan_ir(nan_plan)


def test_skill_dsl_rejects_empty_evidence_promotion_and_routes_capability_gaps() -> None:
    bad_promo = {
        "schema_version": "1.0",
        "library_version": "1.0.0",
        "skills": [
            {
                "schema_version": "1.0",
                "skill_id": "illegal_empty_evidence_skill",
                "knowledge_layer": "style_specific",
                "scope": {"object_type": "eye", "stage": "lineart", "style": "anime_pencil"},
                "requires": [],
                "steps": [{"op": "DRAW_CURVE", "target": "$object.upper_lid"}],
                "constraints": ["preserve_target_geometry"],
                "fallback": "generic_contour",
                "evidence": [],  # Empty evidence MUST fail when VALIDATED!
                "lifecycle_state": "VALIDATED",
            }
        ],
        "capability_gaps": [],
    }
    with pytest.raises(ContractValidationError, match="empty evidence"):
        validate_and_partition_artist_skills(bad_promo)

    gap_doc = {
        "schema_version": "1.0",
        "library_version": "1.0.0",
        "skills": [
            {
                "schema_version": "1.0",
                "skill_id": "smudge_finger_blend_v1",
                "knowledge_layer": "artist_personal_preference",
                "scope": {"object_type": "eye", "stage": "shading_wash", "style": "anime_pencil"},
                "requires": [],
                "steps": [{"op": "FINGER_SMUDGE_BLUR_3D", "target": "$object.lash_shadow"}],
                "constraints": [],
                "fallback": "generic_contour",
                "evidence": [
                    {
                        "evidence_id": "EV01",
                        "source_sha256": SHA_DUMMY,
                        "classification": "observed",
                    }
                ],
                "lifecycle_state": "LEARNED",
            }
        ],
        "capability_gaps": [],
    }
    partitioned = validate_and_partition_artist_skills(gap_doc)
    assert len(partitioned["skills"]) == 0
    assert len(partitioned["capability_gaps"]) == 1
    assert "FINGER_SMUDGE_BLUR_3D" in partitioned["capability_gaps"][0]["missing_ops"]


def test_25d_proxies_and_motor_primitive_compilation() -> None:
    head_obj = {"object_id": "head_0", "object_type": "head", "bbox_xywh": [320, 20, 380, 420]}
    head_res = fit_head_ellipsoid_proxy(head_obj, eye_centers=[(410.0, 240.0), (605.0, 238.0)])
    assert head_res["postcondition"] == "head_structure_ready"
    assert len(head_res["hypotheses"]) == 3
    assert len(head_res["best_proxy"]["guide_polylines"]) == 4

    hair_res = build_hair_arch_guide({"object_id": "hair_0", "bbox_xywh": [260, 0, 500, 480]}, head_res["best_proxy"])
    assert hair_res["postcondition"] == "hair_flow_ready"

    hand_res = fit_hand_joint_proxy({"object_id": "hand_l", "bbox_xywh": [180, 235, 165, 250]})
    assert hand_res["postcondition"] == "hand_structure_ready"

    # Compile a curve primitive and validate resulting Drawing Plan IR
    curve_act = op_draw_curve(
        action_id="S000002",
        object_id="hair_clump_01",
        polyline_xy=[[100.0, 60.0], [112.0, 110.0], [128.0, 180.0], [135.0, 230.0]],
        widths_px=[2.5, 3.0, 2.2, 1.0],
        darkness=[0.5, 0.7, 0.5, 0.2],
        layer="main_lineart",
        brush_ref="pencil_hb_calibrated",
        motor_name="hair_contour",
        stage="lineart",
        requires=["S000001"],
        skill_ref="hair_clump_lineart_v1",
    )
    plan = {
        "schema_version": "1.0",
        "job_id": "job_p2_prim",
        "coordinate_space": "canvas_px",
        "canvas": {"width_px": 500, "height_px": 500},
        "actions": [
            {"action_id": "S000001", "op": "CREATE_LAYER", "layer": "main_lineart", "requires": []},
            curve_act,
        ],
    }
    validate_drawing_plan_ir(plan)
    # Verify hair_contour exit taper made tip pressure lighter than mid-stroke pressure
    pts = curve_act["points"]
    assert pts[-1]["pressure"] < pts[1]["pressure"]
    assert pts[-1]["t_ms"] > pts[0]["t_ms"]


def test_brush_specific_inverse_pressure_prevents_4b_overinking() -> None:
    import numpy as np
    from src.compiler.primitive_ops import invert_brush_pressure, op_draw_curve
    from src.m4_pure_pencil_renderer import PurePencilCanvasEngine

    # Same target darkness requires lower stylus pressure on 4B than HB, and higher on fine hatch
    p_4b = invert_brush_pressure(0.55, 2.5, brush_ref="pencil_4b_dark", color_srgb_u8=[45, 45, 45])
    p_hb = invert_brush_pressure(0.55, 2.5, brush_ref="pencil_hb_calibrated", color_srgb_u8=[45, 45, 45])
    p_hatch = invert_brush_pressure(0.35, 2.0, brush_ref="pencil_hatch_fine", color_srgb_u8=[65, 65, 65])
    p_hb_light = invert_brush_pressure(0.35, 2.0, brush_ref="pencil_hb_calibrated", color_srgb_u8=[65, 65, 65])
    assert p_4b < p_hb
    assert p_hatch > p_hb_light

    # Empirical check on PurePencilCanvasEngine: 4B and HB should render consistent darkness for the same target
    paper_u8 = (248, 245, 238)
    paper = np.array(paper_u8, dtype=np.float32) / 255.0
    rendered_peaks = {}
    for bref in ("pencil_hb_calibrated", "pencil_4b_dark"):
        act = op_draw_curve(
            action_id="S1",
            object_id="glasses_0",
            polyline_xy=[[15.0 + i * 2.0, 20.0] for i in range(45)],
            widths_px=[2.5] * 45,
            darkness=[0.55] * 45,
            layer="main_lineart",
            brush_ref=bref,
            motor_name="contour_precise",
            stage="lineart",
            requires=[],
            color_srgb_u8=[45, 45, 45],
        )
        eng = PurePencilCanvasEngine(120, 40, paper_rgb_u8=paper_u8, seed=42)
        eng.set_brush(bref)
        eng.set_size(act["size_px"])
        eng.set_color_srgb(*act["color_srgb_u8"])
        eng.draw_stroke(act["points"])
        out = eng.composite_srgb_u8().astype(np.float32) / 255.0
        trans = np.clip(out / paper[None, None, :], 0.0, 1.0)
        dark = 1.0 - (0.299 * trans[:, :, 0] + 0.587 * trans[:, :, 1] + 0.114 * trans[:, :, 2])
        rendered_peaks[bref] = float(np.mean(np.max(dark[:, 35:85], axis=0)))
    assert abs(rendered_peaks["pencil_4b_dark"] - rendered_peaks["pencil_hb_calibrated"]) < 0.04


def test_solve_calibrated_base_size_respects_physical_pencil_tip_ceiling() -> None:
    from src.compiler.primitive_ops import solve_calibrated_base_size_px

    # Even at light pressure, pencil tips must stay within realistic physical pencil diameters
    assert solve_calibrated_base_size_px(3.8, 0.22, "pencil_hb_calibrated") <= 4.8
    assert solve_calibrated_base_size_px(4.2, 0.25, "pencil_4b_dark") <= 5.0
    assert solve_calibrated_base_size_px(3.2, 0.20, "pencil_hatch_fine") <= 4.8
    # Soft wash brush retains broad diameter capability
    assert solve_calibrated_base_size_px(8.0, 0.30, "watercolor_wash_soft") > 8.0


def test_pressure_drop_at_corner_never_extrapolates_dabs(monkeypatch):
    from src.m4_pure_pencil_renderer import PurePencilCanvasEngine

    engine = PurePencilCanvasEngine(64, 64)
    engine.size_override_px = 10.
    dabs = []
    monkeypatch.setattr(engine, "_stamp_dab", lambda layer, x, y, pressure, *args: dabs.append((x, y, pressure)))
    for repeated in (True, False):
        dabs.clear()
        samples = [(10., 10., 1.), (11.7, 10., 1.)]
        if repeated:
            samples.append((11.7, 10., .1))
        samples.append((11.7, 12., .1))
        count = engine.draw_stroke([dict(x=x, y=y, pressure=p) for x, y, p in samples])
        assert count == len(dabs) > 1
        assert dabs[0] == (10., 10., 1.)
        assert all(x == 11.7 and 10. < y <= 12. and .1 <= p <= 1. for x, y, p in dabs[1:])
        if repeated:
            assert all(p == .1 for _, _, p in dabs[1:])


def test_fine_dab_preserves_mass_and_centroid_across_pixel_boundaries():
    import numpy as np
    from src.m4_pure_pencil_renderer import PurePencilCanvasEngine

    engine = PurePencilCanvasEngine(16, 16, fine_dab_integral=True)
    engine.grain.fill(.5)  # isolate the footprint from paper texture
    engine.set_size(.8)
    alpha = engine.layers[engine.active_layer].alpha
    yy, xx = np.indices(alpha.shape)
    masses = []
    for x, y in [(6, 6), (6.125, 6.75), (6.5, 6.5), (6.99, 6.25)]:
        alpha.fill(0)
        engine.draw_stroke([dict(x=x, y=y, pressure=.75)])
        mass = alpha.sum()
        assert mass > 0
        masses.append(mass)
        assert (alpha * xx).sum() / mass == pytest.approx(x)
        assert (alpha * yy).sum() / mass == pytest.approx(y)
    np.testing.assert_allclose(masses, masses[0], rtol=1e-6)

    alpha.fill(0)
    engine.selection_mask = np.zeros_like(alpha, dtype=np.uint8)
    engine.selection_mask[:, :7] = 255
    point = dict(x=6.5, y=6.5, pressure=.75)
    engine.draw_stroke([point])
    assert alpha.sum() == pytest.approx(.5 * masses[0])
    assert not alpha[:, 7:].any()
    alpha.fill(.8)
    engine.draw_stroke([point], erase_override=True)
    assert alpha[6, 6] < .8
    assert alpha[6, 7] == pytest.approx(.8)


def test_default_fine_dab_does_not_disappear_between_four_pixels():
    from src.m4_pure_pencil_renderer import PurePencilCanvasEngine

    engine = PurePencilCanvasEngine(16, 16)
    engine.set_size(.8)
    engine.draw_stroke([dict(x=6.5, y=6.5, pressure=.75)])
    alpha = engine.layers[engine.active_layer].alpha
    assert (alpha[6:8, 6:8] > 0).all()
    assert (alpha > 0).sum() == 4
