"""Development-only COG-06 screen. Explicit --live sends inputs to the configured relay.

A uses the deterministic algorithm. B buys one initial plan (including any
compiler retries). C replays B with one reserved review. D adds contextual
retrieval and rescue, so C->D can only be interpreted jointly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import cv2
import numpy as np

from src.v2.v2_production_runner import run_v2_llm_guided_production as run


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def summarize(result, folder):
    plan = result["plan_result"]
    summary = result.get("summary", {})
    calls = list((plan.get("live_api_meta") or {}).get("request_history", []))
    events = summary.get("l1_replan_events", [])
    calls.extend(e["relay"] for e in events if e.get("relay"))
    logical = summary.get("l1_requests_used", plan.get("requests_used", 0))
    complete = len(calls) == logical and all(type(c.get("http_attempts")) is int for c in calls)
    row = dict(status=summary.get("terminal_status", result.get("terminal_status")),
               error=plan.get("code"), logical_requests=logical, calls=calls,
               http_attempts=sum(c["http_attempts"] for c in calls) if complete else None,
               cost_usd=None if logical else 0, source=plan.get("planner_source"),
               phase_reviews=[e.get("decision") for e in events if e.get("kind") == "phase_review"])
    if not summary or "reference_fidelity" not in summary:
        return row
    report = json.loads((folder / "v2_execution_report.json").read_text())
    actions = result["executed_actions"]
    # Exclude timing/provenance unrelated to the executed motor instruction.
    fields = ("op", "layer", "points", "brush_ref", "size_px", "opacity", "color_srgb_u8")
    motor = [{k: a.get(k) for k in fields} for a in actions]
    save(folder / "retained_motor.json", motor)
    row.update(plan_hash=summary["plan_hash"], quality_pass=summary["quality_pass"],
               fidelity=summary["reference_fidelity"]["fidelity_score_0_100"],
               canvas_sha256=digest(folder / "rendered_final.png"),
               motor_sha256=hashlib.sha256(json.dumps(motor, sort_keys=True).encode()).hexdigest(),
               action_count=len(actions), task_sequence=[b["task_id"] for b in report["batch_generation_log"]],
               phase_outcomes=[e["decision"] for e in report["feedback_events"]
                               if e.get("reason") == "L1_PHASE_REVIEW"],
               stage_conflicts=sum(e.get("reason") == "STAGE_OBJECTIVE_CONFLICT" for e in report["feedback_events"]),
               vam_sha256=digest(folder / "vam.json"))
    return row


def compare(rows):
    comparisons = {}
    for a, b in ("AB", "BC", "CD"):
        left, right = rows[a], rows[b]
        reason = None
        if not all(row.get("quality_pass") for row in (left, right)):
            reason = "INCOMPLETE_OR_FAILED"
        elif left["vam_sha256"] != right["vam_sha256"]:
            reason = "GEOMETRY_MISMATCH"
        elif a == "B" and left["plan_hash"] != right["plan_hash"]:
            reason = "INITIAL_PLAN_MISMATCH"
        elif a != "A" and any(row["phase_outcomes"] not in (["KEEP"], ["PATCH"])
                              for row in ([right] if a == "B" else [left, right])):
            reason = "NO_ACCEPTED_REVIEW"
        if reason is None:
            paid = [right] if a == "A" else [left, right]
            models = {call.get("model") for row in paid for call in row.get("calls", [])}
            if any(not row.get("logical_requests") or row.get("http_attempts") is None
                   or len(row.get("calls", [])) != row["logical_requests"]
                   or any(call.get("status") != "OK" or not call.get("http_attempts")
                          for call in row["calls"]) for row in paid):
                reason = "INCOMPLETE_RELAY_EVIDENCE"
            elif any(call.get("attempt_log") is not None and (
                    len(call["attempt_log"]) != call.get("http_attempts")
                    or not call["attempt_log"] or not call["attempt_log"][-1].get("model")
                    or call["attempt_log"][-1]["model"] != call.get("model"))
                    for row in paid for call in row["calls"]):
                reason = "UNCONFIRMED_PROVIDER_MODEL"
            elif len(models) != 1 or any(not m or m == "unknown" for m in models):
                reason = "UNCONTROLLED_MODEL"
        comparisons[a+b] = {"excluded_reason": reason} if reason else dict(
            scope={"A": "INITIAL_PLANNING", "B": "CONDITIONAL_REVIEW", "C": "JOINT_ONLY"}[a],
            fidelity_delta=round(right["fidelity"] - left["fidelity"], 5),
            changed_actions=left["motor_sha256"] != right["motor_sha256"],
            changed_canvas=left["canvas_sha256"] != right["canvas_sha256"],
            changed_sequence=left["task_sequence"] != right["task_sequence"])
    return comparisons


def experiment(image, analysis, out, knowledge, release, scope, backend="cpu", seed=42):
    out.mkdir(parents=True, exist_ok=False)
    files = [image, knowledge / "releases" / (release + ".json")]
    files += [analysis / name for name in ("artwork_ir.json", "stroke_graph.json", "mask_manifest.json",
                                          "lineart_mul.png", "shading_mul.png", "highlight_guard_mask.png")]
    hashes = {str(p.resolve()): digest(p) for p in files}
    common = dict(image_path=image, analysis_dir=analysis, knowledge_root=knowledge, release_id=release,
                  reference_scope=scope, backend=backend, freeze_grounding=True, use_execution_knowledge=True)
    configs = {
        "A": dict(planner_mode="cached_plan", runtime_rescue=False, use_cognitive_knowledge=False),
        "B": dict(planner_mode="economy", strict_api=True, runtime_rescue=False, use_cognitive_knowledge=False),
        "C": dict(planner_mode="economy", phase_review=True, review_frozen_plan=True,
                  runtime_rescue=False, use_cognitive_knowledge=False),
        "D": dict(planner_mode="economy", phase_review=True, strict_api=True, runtime_rescue=True,
                  use_cognitive_knowledge=True, contextual_kc=True, rank_cognitive_retrieval=True),
    }
    src = Path(__file__).resolve().parents[1] / "src"
    sources = {p.relative_to(src).as_posix(): digest(p) for p in sorted(src.rglob("*.py"))}
    manifest = dict(source_sha256=hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest(),
                    driver_sha256=digest(Path(__file__)), motor_schema="physical_v2",
                    inputs=hashes, seed=seed, backend=backend, scope=scope, release=release,
                    freeze_grounding=True, execution_knowledge=True, arms=configs)
    save(out / "protocol.json", manifest)
    rows = {name: {"status": "NOT_RUN"} for name in configs}
    def checkpoint():
        save(out / "paired.json", dict(protocol_sha256=digest(out / "protocol.json"),
                                      denominator=len(rows), arms=rows, comparisons=compare(rows),
                                      independent_process_evaluation="UNVERIFIED"))
    checkpoint()
    for arm, settings in configs.items():
        try:
            if hashes != {str(p.resolve()): digest(p) for p in files}:
                raise ValueError("Frozen inputs changed")
            options = {**common, **settings}
            if arm == "A":
                base = run(**common, use_cognitive_knowledge=False, out_dir=out / "offline", planner_mode="plan_only")
                save(out / "algorithm.json", base["plan_result"]["contract"])
                options["cached_plan_path"] = out / "algorithm.json"
            if arm == "C":
                if not (out / "initial.json").exists():
                    rows[arm] = dict(status="MISSING_B_PLAN")
                    continue
                options["cached_plan_path"] = out / "initial.json"
            if arm == "D" and rows["B"].get("error") in {"STRICT_API_UNAVAILABLE", "RELAY_ERROR"}:
                rows[arm] = dict(status="RELAY_UNAVAILABLE")
                continue
            random.seed(seed)
            np.random.seed(seed)
            cv2.setRNGSeed(seed)
            result = run(**options, out_dir=out / arm)
            rows[arm] = summarize(result, out / arm)
            if any(not p.is_file() or digest(p) != hashes[str(p.resolve())] for p in files):
                rows[arm].update(status="INPUT_CHANGED", quality_pass=False)
                break
            if arm == "B" and result["plan_result"].get("ok"):
                save(out / "initial.json", result["plan_result"]["contract"])
        except Exception as exc:
            rows[arm] = dict(status="ERROR", error=type(exc).__name__, logical_requests=None, cost_usd=None)
        finally:
            checkpoint()
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("image", "analysis", "out", "knowledge"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--release", required=True)
    parser.add_argument("--scope", required=True)
    parser.add_argument("--backend", choices=["cpu", "krita"], default="cpu")
    parser.add_argument("--live", action="store_true", required=True)
    args = vars(parser.parse_args())
    args.pop("live")
    rows = experiment(**args)
    print({name: row["status"] for name, row in rows.items()})
    raise SystemExit(0 if all(row.get("quality_pass") for row in rows.values()) else 1)
