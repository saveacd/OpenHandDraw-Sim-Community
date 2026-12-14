import json
import pytest


def test_pair_excludes_unreviewed_or_uncontrolled_runs():
    from tools.run_v4_cognitive_pair import compare
    rows = {arm: dict(quality_pass=True, fidelity=70., motor_sha256="motor", canvas_sha256="pixels",
                      logical_requests=1, http_attempts=1,
                      calls=[dict(model="fixture", status="OK", http_attempts=1)],
                      task_sequence=[], phase_outcomes=[], vam_sha256="same", plan_hash="plan") for arm in "ABCD"}
    assert compare(rows)["BC"]["excluded_reason"] == "NO_ACCEPTED_REVIEW"
    rows["C"]["phase_outcomes"] = ["KEEP"]
    assert not compare(rows)["BC"]["changed_actions"]
    rows["C"]["calls"][0]["attempt_log"] = [{"requested_model": "fixture"}]
    assert compare(rows)["BC"]["excluded_reason"] == "UNCONFIRMED_PROVIDER_MODEL"
    rows["C"]["calls"][0].pop("attempt_log")
    rows["C"]["calls"][0]["model"] = "changed"
    assert compare(rows)["BC"]["excluded_reason"] == "UNCONTROLLED_MODEL"
    rows["C"]["calls"][0]["model"] = "fixture"
    rows["C"]["http_attempts"] = None
    assert compare(rows)["BC"]["excluded_reason"] == "INCOMPLETE_RELAY_EVIDENCE"
    rows["C"]["plan_hash"] = "other"
    assert compare(rows)["BC"]["excluded_reason"] == "INITIAL_PLAN_MISMATCH"
    rows["C"]["vam_sha256"] = "other"
    assert compare(rows)["BC"]["excluded_reason"] == "GEOMETRY_MISMATCH"
    rows["A"]["quality_pass"] = False
    assert compare(rows)["AB"]["excluded_reason"] == "INCOMPLETE_OR_FAILED"


def test_cpu_frozen_review_only_buys_one_plan(monkeypatch, tmp_path):
    import cv2
    import numpy as np
    from src.v2 import llm_planner
    from src.v2.v2_production_runner import run_v2_llm_guided_production as run
    from tools.run_v4_cognitive_pair import experiment
    image = np.full((96, 144, 3), 255, np.uint8)
    for y in (22, 47, 72):
        cv2.ellipse(image, (72, y), (52, 10), 0, 180, 360, (110,)*3, 2, cv2.LINE_AA)
    ref = tmp_path / "test.png"
    assert cv2.imwrite(str(ref), image)
    plan = run(image_path=ref, reference_scope="eye_crop", use_cognitive_knowledge=False,
               use_execution_knowledge=False, out_dir=tmp_path / "plan", planner_mode="plan_only")
    contract = plan["plan_result"]["contract"]
    contract["priority_region_ids"] = []
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://fixture.invalid")
    plans = []
    def relay(prompt, **kwargs):
        meta = {"status": "OK", "model": "fixture", "http_attempts": 1}
        if "priority_region_ids" in prompt:
            plans.append(prompt)
            return contract, meta
        return {"decision": "KEEP", "rationale": "fixture"}, meta
    monkeypatch.setattr(llm_planner, "call_multimodal_relay_planner", relay)
    knowledge = tmp_path / "knowledge"
    (knowledge / "releases").mkdir(parents=True)
    (knowledge / "releases" / "fixture.json").write_text("{}")
    rows = experiment(ref, tmp_path / "plan" / "analysis", tmp_path / "result", knowledge, "fixture", "eye_crop")
    assert len(plans) == 2, rows
    assert rows["B"]["plan_hash"] == rows["C"]["plan_hash"]
    assert rows["B"]["logical_requests"] == rows["B"]["http_attempts"] == 1
    assert rows["C"]["logical_requests"] == 1
    assert rows["C"]["phase_outcomes"] == ["KEEP"]
    assert rows["A"]["logical_requests"] == 0
    report = json.loads((tmp_path / "result" / "paired.json").read_text())
    assert report["denominator"] == 4
    with pytest.raises(FileExistsError):
        experiment(ref, tmp_path / "plan" / "analysis", tmp_path / "result", knowledge, "fixture", "eye_crop")
    from tools.replay_v4_pressure_pair import replay
    replay_rows = replay(tmp_path / "result", tmp_path / "cross", ref, tmp_path / "plan" / "analysis", knowledge)
    assert len(plans) == 2
    assert all(row["logical_requests"] == 0 for row in replay_rows.values())
    assert replay_rows["A0"]["same_canvas_as_original"] and replay_rows["B0"]["same_canvas_as_original"]
    (knowledge / "releases" / "fixture.json").write_text('{"modified":true}')
    with pytest.raises(ValueError, match="Frozen inputs changed"):
        replay(tmp_path / "result", tmp_path / "drift", ref, tmp_path / "plan" / "analysis", knowledge)
    assert not (tmp_path / "drift").exists()


def test_binding_census_counts_release_even_without_npz(tmp_path):
    import hashlib
    from tools.audit_v4_bindings import audit
    (tmp_path / "releases").mkdir()
    items = []
    for channel, name, fields in [
        ("K-C", "card", dict(execution_refs=["one", "missing"])),
        ("K-C", "guard", dict(runtime_purpose="L3_CORRECTION_GUARD")),
        ("K-E", "one", dict(operator="EXPRESSIVE_STROKE")),
    ]:
        blob = json.dumps(dict(id=name, version="1", **fields)).encode()
        (tmp_path / name).write_bytes(blob)
        items.append(dict(id=name, version="1", rel_path=name, channel=channel,
                          content_hash=hashlib.sha256(blob).hexdigest()))
    manifest = dict(items=items, release_id="r", item_count=len(items))
    manifest["manifest_sha256"] = hashlib.sha256(json.dumps(manifest, indent=2, sort_keys=True).encode()).hexdigest()
    (tmp_path / "releases/r.json").write_text(json.dumps(manifest))
    ctx = dict(execution_knowledge_enabled=True, cognitive_knowledge_enabled=False,
               knowledge_release="r", plan_hash="h")
    (tmp_path / "v2_execution_report.json").write_text(json.dumps(dict(decision_context=ctx)))
    summary = dict(plan_hash="h", ke_model_runtime_telemetry={}, ke_consumption_funnel=dict(per_model={}))
    (tmp_path / "v2_run_summary.json").write_text(json.dumps(summary))
    result = audit(tmp_path, "r", tmp_path)
    assert result["ke_highest_stage"] == {"NO_MOTOR_PROFILE_IN_RUN": 1}
    assert result["link_slots_including_one_per_unlinked_card"] == {
        "NO_MOTOR_PROFILE_IN_RUN": 1, "NOT_IN_RELEASE": 1, "NO_EXPLICIT_LINK": 1}
    assert result["source_defect"] == "UNVERIFIED"
    (tmp_path / "card").write_bytes((tmp_path / "card").read_bytes() + b" ")
    with pytest.raises(ValueError, match="release item"):
        audit(tmp_path, "r", tmp_path)


def test_indirect_overlap_never_crosses_artist_stage_or_effective_operator():
    from tools.audit_v4_bindings import indirect_candidates
    card = dict(artist_id="artist", applicable_objects=["eye"], applicable_stages=["lineart"],
                medium="pencil", runtime_purpose="L2_EXPRESSION_PROFILE")
    profiles = {"x": card}
    telemetry = {"x": dict(loaded=True, bound_operator="EXPRESSIVE_STROKE")}
    assert indirect_candidates(card, profiles, telemetry) == ["x"]
    for change in [dict(artist_id="other"), dict(artist_id=None), dict(medium="paint"),
                   dict(applicable_stages=["repair"]), dict(applicable_objects=["head"])]:
        assert not indirect_candidates({**card, **change}, profiles, telemetry)
    telemetry["x"]["bound_operator"] = "ERASER_CORRECT"
    assert not indirect_candidates(card, profiles, telemetry)
