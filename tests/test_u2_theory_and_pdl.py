import hashlib
import json

import pytest

from src.contracts import ContractValidationError, validate_and_partition_artist_skills
from src.m3_choreographer import compile_drawing_plan
from src.m6_distillation.offline_import import import_external_skills
from src.m6_distillation.theory_exchange import export_theory_excerpt, import_external_theory
from src.skill_dsl.conditions import evaluate_condition
from src.skill_dsl.theory_prior_interface import TheoryPriorEngine


def _analysis(tmp_path):
    """Known geometry fixture for ordering and guards; not demonstration evidence."""
    tmp_path.mkdir()
    identity = {"job_id": "pdl-probe", "source_sha256": "f" * 64}
    artwork = {**identity, "canvas": {"width_px": 110, "height_px": 100}, "objects": [
        {"object_id": "eye", "object_type": "eye", "bbox_xywh": [0, 0, 100, 100], "parent_id": None},
    ]}
    strokes = []
    for sid, start, end, role in (
        ("near", [55, 25], [65, 25], "primary_contour"),
        ("far", [90, 48], [39, 86], "primary_contour"),
        ("detail", [31, 50], [36, 55], "secondary_detail"),
    ):
        strokes.append({"stroke_id": sid, "object_id": "eye", "primitive_type": "VariableWidthStroke",
                        "points_xy": [start, end], "widths_px": [2, 2], "darkness": [.4, .4], "role": role})
    objects = {"artwork_ir": artwork, "sketch_guides": {"guides": []},
               "stroke_graph": {**identity, "primitives": strokes, "object_slots": {
                   "eye": {"upper_lid": ["far"], "all_strokes": ["near", "far", "detail"]},
               }}}
    for name, doc in objects.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(doc))
    return tmp_path


def _target_actions(plan):
    return [action for action in plan["actions"] if action.get("geometry_role") == "target"]


def test_book_rule_changes_order_with_fixed_geometry_and_locks_snapshot(tmp_path):
    excerpt = tmp_path / "excerpt.txt"
    excerpt.write_text("Test contract text, no claim of learned art practice.")
    ex_dir = tmp_path / "exchange"
    manifest = export_theory_excerpt(excerpt, ex_dir, author="fixture", title="fixture",
                                     locator="section one", license_status="fixture")
    claim = {"axiom_id": "fixture_outer", "domain": "construction_anatomy", "applies_to": ["eye"],
             "formal_rule": {"op": "stroke_priority", "roles": ["primary_contour"],
                             "direction": "earlier", "min_arc_fraction": .3},
             "planner_weight": 1, "rationale": "Call the long contour first for this fixture.",
             "evidence": {"source_sha256": manifest["source_sha256"], "locator": "section one",
                          "classification": "interpretation"}}
    payload = {"schema_version": "1.0", "exchange_sha256": manifest["exchange_sha256"],
               "prior_pack_id": "fixture_book", "axioms": [
                   claim, {**claim, "axiom_id": "unavailable", "formal_rule": {"op": "FIT_FACIAL_MUSCLE"}},
               ]}
    result_file = tmp_path / "return.json"
    result_file.write_text(json.dumps(payload))
    manifest_path = ex_dir / "exchange_manifest.json"
    result = import_external_theory(result_file, manifest_path, tmp_path / "candidates")
    assert result["executable_axiom_count"] == 1
    assert result["capability_gaps"] == [{"axiom_id": "unavailable", "reason": "unsupported_theory_rule"}]

    inputs = _analysis(tmp_path / "input")
    baseline = _target_actions(compile_drawing_plan(inputs, tmp_path / "plain", mode="C_motor")["drawing_plan"])
    loaded = compile_drawing_plan(inputs, tmp_path / "theory", mode="C_motor",
                                  theory_prior_path=result["snapshot"])["drawing_plan"]
    with_prior = _target_actions(loaded)
    assert baseline[0]["geometry_ref"] == "near" and with_prior[0]["geometry_ref"] == "far"
    assert {a["geometry_ref"]: {(p["x"], p["y"]) for p in a["points"]} for a in baseline} == {
        a["geometry_ref"]: {(p["x"], p["y"]) for p in a["points"]} for a in with_prior
    }
    assert loaded["theory_provenance"]["applied_axiom_ids"] == ["fixture_outer"]
    assert loaded["theory_provenance"]["pack_sha256"]["fixture_book"] == result["sha256"]
    prior = TheoryPriorEngine()
    prior.mount_textbook_corpus(result["snapshot"])
    assert prior.mount_textbook_corpus(result["snapshot"])["axioms_added"] == 0
    claim["planner_weight"] = .5
    result_file.write_text(json.dumps(payload))
    alternate = import_external_theory(result_file, manifest_path, tmp_path / "candidates")
    with pytest.raises(ValueError, match="Conflicting textbook pack ID"):
        prior.mount_textbook_corpus(alternate["snapshot"])
    assert prior.summary_metadata()["pack_sha256"]["fixture_book"] == result["sha256"]

    (ex_dir / "source_excerpt.txt").write_text("Different excerpt.")
    with pytest.raises(ValueError, match="source hash"):
        import_external_theory(result_file, manifest_path, tmp_path / "candidates")


def test_guarded_subskill_from_offline_snapshot_preserves_visible_fallback(tmp_path):
    manifest = tmp_path / "exchange_manifest.json"
    manifest.write_text(json.dumps({"bundle_kind": "ohd_m6_offline_exchange_bundle", "source_mp4_sha256": "a" * 64}))
    common = {"schema_version": "1.0", "knowledge_layer": "style_specific",
              "scope": {"object_type": "eye", "stage": "lineart", "style": "fixture"}, "requires": [],
              "constraints": [], "fallback": "generic_visible_contour", "lifecycle_state": "LEARNED",
              "evidence": [{"source_sha256": "a" * 64, "evidence_id": "fixture", "classification": "observed"}]}
    root = {**common, "skill_id": "root", "steps": [{"op": "CALL_SUBSKILL", "target": "long_line"}]}
    child = {**common, "skill_id": "long_line", "steps": [{"op": "DRAW_CURVE", "target": "$object.upper_lid",
              "brush_ref": "pencil_4b_dark"}],
             "conditions": [{"operator": "gte", "field": "stroke_count", "value": 3}]}
    doc = {"schema_version": "1.0", "library_version": "fixture", "skills": [root, child], "capability_gaps": []}
    payload = {"schema_version": "1.0", "exchange_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
               "source_sha256": "a" * 64, "artist_skills": doc}
    package = tmp_path / "return.json"
    inputs = _analysis(tmp_path / "input")
    for minimum, expected in ((3, ["long_line"]), (4, [])):
        child["conditions"][0]["value"] = minimum
        package.write_text(json.dumps(payload))
        snap = import_external_skills(package, manifest, tmp_path / "candidates")
        plan = compile_drawing_plan(inputs, tmp_path / str(minimum), mode="D_skill",
                                    skills_path=snap["snapshot"])["drawing_plan"]
        assert [a["skill_ref"] for a in _target_actions(plan) if a.get("skill_ref")] == expected
        assert {a["geometry_ref"] for a in _target_actions(plan)} == {"near", "far", "detail"}
        if not expected:
            assert plan["geometry_binding"]["skill_step_gaps"][0]["reason"] == "SUBSKILL_GUARD_UNSATISFIED"

    assert evaluate_condition({"operator": "not", "conditions": [{"operator": "eq",
                              "field": "boundary_status", "value": "PAIRED"}]}, {}) is None
    child["steps"] = [{"op": "CALL_SUBSKILL", "target": "root"}]
    with pytest.raises(ContractValidationError, match="recursive cycle"):
        validate_and_partition_artist_skills(doc)
    child["steps"] = [{"op": "DRAW_CURVE", "target": "$object.upper_lid"}]
    child["conditions"][0]["value"] = "3"
    with pytest.raises(ContractValidationError, match="incompatible observation type"):
        validate_and_partition_artist_skills(doc)


def test_knowledge_version_rollback_pins_reproducible_plans_and_refuses_conflicts(tmp_path):
    from src.m6_distillation.library import load_version, rollback_version, select_version
    from src.m6_distillation.offline_import import write_snapshot

    store = tmp_path / "store"
    rule = {"axiom_id": "outer_fixture", "domain": "construction_anatomy", "applies_to": ["eye"],
            "formal_rule": {"op": "stroke_priority", "roles": ["primary_contour"],
                            "direction": "earlier", "min_arc_fraction": .3}, "planner_weight": 1}
    book = {"schema_version": "1.0", "prior_pack_id": "fixture_book", "axioms": [rule], "corpus_sources": [],
            "compatibility_target": "OpenHandDraw-Sim_V2_BookDistiller", "topological_rules": [], "kinematic_laws": []}
    empty = {"schema_version": "1.0", "library_version": "fixture", "skills": [], "capability_gaps": []}
    _, first = write_snapshot(empty, store)
    _, book_id = write_snapshot(book, store)
    version_a = select_version(store, [first])
    version_b = select_version(store, [first, book_id, first])

    inputs = _analysis(tmp_path / "input")
    plan_b = compile_drawing_plan(inputs, tmp_path / "b", mode="C_motor", knowledge_store=store)["drawing_plan"]
    assert plan_b["knowledge_version"] == {"version": version_b, "snapshot_ids": [first, book_id]}
    assert _target_actions(plan_b)[0]["geometry_ref"] == "far"

    rule["planner_weight"] = 0.5
    conflicting_path, conflicting = write_snapshot(book, store)
    with pytest.raises(ValueError, match="Conflicting textbook pack"):
        select_version(store, [book_id, conflicting])
    assert load_version(store)[0] == version_b

    assert rollback_version(store, version_a) == version_a
    plan_a = compile_drawing_plan(inputs, tmp_path / "a", mode="C_motor", knowledge_store=store)["drawing_plan"]
    assert plan_a["knowledge_version"]["version"] == version_a
    assert _target_actions(plan_a)[0]["geometry_ref"] == "near"
    pinned = compile_drawing_plan(inputs, tmp_path / "pinned", mode="C_motor",
                                  knowledge_store=store, knowledge_version=version_b)["drawing_plan"]
    assert pinned == plan_b
    conflicting_path.write_text("{}")
    with pytest.raises(ValueError, match="changed on disk"):
        select_version(store, [conflicting])
    assert load_version(store)[0] == version_a


def test_extended_pdl_observations_drive_distinct_brush_techniques_on_same_geometry(tmp_path) -> None:
    import cv2
    import numpy as np
    from src.m1_decomposer import decompose_artwork
    from src.m2_vectorizer_py import extract_stroke_graph
    from src.m3_choreographer import compile_drawing_plan
    from src.m4_pure_pencil_renderer import render_plan_pure_pencil

    # Controlled synthetic eye-like target with crisp contour + tinted shading wash
    img = np.full((128, 160, 3), (238, 245, 248), dtype=np.uint8)
    cv2.ellipse(img, (80, 64), (36, 18), 0, 0, 360, (55, 52, 50), 3)
    cv2.circle(img, (80, 64), 14, (195, 160, 175), -1)
    cv2.circle(img, (80, 64), 14, (65, 60, 60), 2)
    tgt = tmp_path / "eye_synth.png"
    cv2.imwrite(str(tgt), img)

    an = tmp_path / "analysis"
    decompose_artwork(tgt, an, job_id="u2_two_tech")
    sg = extract_stroke_graph(an)
    target_ids = {p["stroke_id"] for p in sg["primitives"]}
    # Pick an object type present in the decomposed IR
    art = json.loads((an / "artwork_ir.json").read_text(encoding="utf-8"))
    otype = "eye" if any(o["object_type"] == "eye" for o in art["objects"]) else art["objects"][0]["object_type"]
    ev = [{"evidence_id": "EV1", "source_sha256": "a" * 64, "classification": "observed"}]

    def _make_skill_doc(skill_id: str, brush_ref: str, artist_id: str):
        doc = {
            "schema_version": "1.0",
            "library_version": "1.0.0",
            "skills": [
                {
                    "schema_version": "1.0",
                    "skill_id": skill_id,
                    "knowledge_layer": "style_specific",
                    "scope": {"object_type": otype, "stage": "lineart", "style": "sketch", "artist_id": artist_id},
                    "requires": [],
                    "conditions": [
                        {"operator": "gte", "field": "mean_darkness", "value": 0.05},
                        {"operator": "gt", "field": "mean_width_px", "value": 0.5},
                        {"operator": "in", "field": "occlusion_role", "value": ["occluder", "occluded", "mixed", "none"]},
                    ],
                    "steps": [{"op": "DRAW_GROUP", "target": "$object.all_strokes", "brush_ref": brush_ref}],
                    "constraints": ["preserve_target_geometry"],
                    "fallback": "generic_contour",
                    "evidence": ev,
                    "lifecycle_state": "VALIDATED",
                }
            ],
            "capability_gaps": [],
        }
        out_p = tmp_path / f"{skill_id}.json"
        out_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        return out_p

    sk_fine = _make_skill_doc("tech_fine_hatch_v1", "pencil_hatch_fine", "artist_a")
    sk_dark = _make_skill_doc("tech_4b_heavy_v1", "pencil_4b_dark", "artist_b")

    p_fine = compile_drawing_plan(an, tmp_path / "plan_fine", skills_path=sk_fine, mode="D_skill", preferred_artist_id="artist_a")
    p_dark = compile_drawing_plan(an, tmp_path / "plan_dark", skills_path=sk_dark, mode="D_skill", preferred_artist_id="artist_b")

    # Both skills must bind the exact same visible geometry target set
    g_fine = {a["geometry_ref"] for a in p_fine["drawing_plan"]["actions"] if a.get("geometry_role") == "target"}
    g_dark = {a["geometry_ref"] for a in p_dark["drawing_plan"]["actions"] if a.get("geometry_role") == "target"}
    assert g_fine == target_ids and g_dark == target_ids

    # And produce distinct brush selections and measurable offline canvas differences
    r_fine = render_plan_pure_pencil(p_fine["drawing_plan"], tmp_path / "ren_fine", save_snapshots=False)
    r_dark = render_plan_pure_pencil(p_dark["drawing_plan"], tmp_path / "ren_dark", save_snapshots=False)
    img_f = cv2.imread(r_fine["rendered_png"]).astype(np.float32) / 255.0
    img_d = cv2.imread(r_dark["rendered_png"]).astype(np.float32) / 255.0
    assert float(np.mean(np.abs(img_f - img_d))) > 0.001


def test_extended_book_theory_channels_compile_and_execute_with_zero_gaps(tmp_path) -> None:
    excerpt = tmp_path / "books_excerpt.txt"
    excerpt.write_text("Extended book theory channels fixture.")
    ex_dir = tmp_path / "exchange"
    manifest = export_theory_excerpt(
        excerpt, ex_dir, author="fixture", title="extended", locator="ch1", license_status="fixture"
    )
    ev = {"source_sha256": manifest["source_sha256"], "locator": "ch1", "classification": "source_claim"}
    payload = {
        "schema_version": "1.0",
        "exchange_sha256": manifest["exchange_sha256"],
        "prior_pack_id": "fixture_extended_channels",
        "axioms": [
            {
                "axiom_id": "AX_OCC",
                "domain": "occlusion_topology",
                "applies_to": ["eye"],
                "formal_rule": {
                    "op": "occlusion_priority",
                    "roles": ["primary_contour"],
                    "bar_boost": 0.4,
                    "stem_defer": 0.3,
                    "bar_accent_gain": 1.05,
                },
                "planner_weight": 0.8,
                "rationale": "Draw foreground bar before occluded stem with subtle accent.",
                "evidence": ev,
            },
            {
                "axiom_id": "AX_TAPER",
                "domain": "line_weight_hierarchy",
                "applies_to": ["eye"],
                "formal_rule": {
                    "op": "taper_profile",
                    "roles": ["primary_contour"],
                    "entry_taper": 0.12,
                    "exit_taper": 0.30,
                    "curvature_pressure_boost": 0.10,
                    "apex_slowdown": 0.25,
                },
                "planner_weight": 0.8,
                "rationale": "Modulate taper, curvature pressure, and apex slowdown.",
                "evidence": ev,
            },
            {
                "axiom_id": "AX_FLOW",
                "domain": "construction_anatomy",
                "applies_to": ["eye"],
                "formal_rule": {
                    "op": "directional_flow",
                    "roles": ["primary_contour"],
                    "flow_mode": "gravity_downward",
                },
                "planner_weight": 0.8,
                "rationale": "Orient open strokes downward along gravity flow.",
                "evidence": ev,
            },
            {
                "axiom_id": "AX_TONAL",
                "domain": "tonal_form_shading",
                "applies_to": ["eye"],
                "formal_rule": {
                    "op": "tonal_hierarchy",
                    "roles": ["primary_contour", "secondary_detail"],
                    "light_threshold": 0.30,
                    "dark_threshold": 0.55,
                    "top_dark_gradient": 0.10,
                    "protect_highlights": True,
                    "prefer_light_brush_below_threshold": True,
                },
                "planner_weight": 0.8,
                "rationale": "Apply tonal hierarchy and highlight protection.",
                "evidence": ev,
            },
        ],
    }
    ret_path = tmp_path / "return_ext.json"
    ret_path.write_text(json.dumps(payload), encoding="utf-8")
    res = import_external_theory(ret_path, ex_dir / "exchange_manifest.json", tmp_path / "store")
    assert res["executable_axiom_count"] == 4
    assert res["capability_gaps"] == []

    # Build fixture with an upward bent stroke + occluding bar
    an_dir = tmp_path / "an"
    an_dir.mkdir()
    identity = {"job_id": "ext-probe", "source_sha256": "e" * 64}
    artwork = {
        **identity,
        "canvas": {"width_px": 120, "height_px": 120},
        "objects": [{"object_id": "eye", "object_type": "eye", "bbox_xywh": [10, 10, 100, 100], "parent_id": None}],
    }
    strokes = [
        {
            "stroke_id": "upward_bar",
            "object_id": "eye",
            "primitive_type": "VariableWidthStroke",
            "points_xy": [[40, 90], [60, 50], [45, 20]],
            "widths_px": [2.2, 2.2, 2.2],
            "darkness": [0.45, 0.45, 0.45],
            "role": "primary_contour",
            "is_occluding_bar": True,
        },
        {
            "stroke_id": "light_detail",
            "object_id": "eye",
            "primitive_type": "VariableWidthStroke",
            "points_xy": [[20, 80], [30, 80]],
            "widths_px": [1.8, 1.8],
            "darkness": [0.22, 0.22],
            "role": "secondary_detail",
        },
    ]
    (an_dir / "artwork_ir.json").write_text(json.dumps(artwork))
    (an_dir / "sketch_guides.json").write_text(json.dumps({"guides": []}))
    (an_dir / "stroke_graph.json").write_text(
        json.dumps({**identity, "primitives": strokes, "object_slots": {"eye": {"all_strokes": ["upward_bar", "light_detail"]}}})
    )

    plain = compile_drawing_plan(an_dir, tmp_path / "plain", mode="C_motor")["drawing_plan"]
    ext = compile_drawing_plan(an_dir, tmp_path / "ext", mode="C_motor", theory_prior_path=res["snapshot"])["drawing_plan"]
    applied = set(ext["theory_provenance"]["applied_axiom_ids"])
    assert {"AX_OCC", "AX_TAPER", "AX_FLOW", "AX_TONAL"}.issubset(applied)

    ext_bar = next(a for a in _target_actions(ext) if a["geometry_ref"] == "upward_bar")
    plain_bar = next(a for a in _target_actions(plain) if a["geometry_ref"] == "upward_bar")
    # gravity_downward flipped [40,90]->[45,20] to start at y=20 and end at y=90
    assert ext_bar["points"][0]["y"] < ext_bar["points"][-1]["y"]
    # Pressure/timing differ due to taper_profile + tonal_hierarchy + bar_accent_gain
    assert [p["pressure"] for p in ext_bar["points"]] != [p["pressure"] for p in plain_bar["points"]]
    # Coordinate set is preserved exactly
    assert {(p["x"], p["y"]) for p in ext_bar["points"]} == {(p["x"], p["y"]) for p in plain_bar["points"]}
