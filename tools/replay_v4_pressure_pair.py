"""Offline development screen. Cross frozen A/B contracts with CPU pressure search.

Use local, trusted run directories. Never call a live planner. Preserve failed
arms and do not interpret a change of terminal status as a causal gain.
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

from tools.run_v4_cognitive_pair import digest, run, save, summarize


def replay(pair, out, image, analysis, knowledge):
    protocol = json.loads((pair / "protocol.json").read_text())
    original = json.loads((pair / "paired.json").read_text())
    if (original["protocol_sha256"] != digest(pair / "protocol.json") or protocol["backend"] != "cpu"
            or not protocol["freeze_grounding"] or not protocol["execution_knowledge"]):
        raise ValueError("Expected frozen CPU pair")
    release = protocol["release"]
    inputs = [image, knowledge / "releases" / (release + ".json")]
    inputs += [analysis / name for name in ("artwork_ir.json", "stroke_graph.json", "mask_manifest.json",
                                            "lineart_mul.png", "shading_mul.png", "highlight_guard_mask.png")]
    expected = {Path(k).name: v for k, v in protocol["inputs"].items()}
    if len(expected) != len(inputs) or any(digest(p) != expected.get(p.name) for p in inputs):
        raise ValueError("Frozen inputs changed")
    plans = {"A": pair / "algorithm.json", "B": pair / "initial.json"}
    hashes = {p: digest(p) for p in inputs + list(plans.values())}
    rows = {key: dict(status="NOT_RUN") for key in ("A0", "A1", "B0", "B1")}
    report = dict(arms=rows, denominator=4, original_protocol=original["protocol_sha256"],
                  contract_sha256={a: hashes[p] for a, p in plans.items()},
                  driver_sha256=digest(Path(__file__)), source_attribution="UNVERIFIED")
    out.mkdir(parents=True, exist_ok=False)
    save(out / "pressure.json", report)
    for key in rows:
        arm, enabled = key
        seed = protocol["seed"]
        random.seed(seed)
        np.random.seed(seed)
        cv2.setRNGSeed(seed)
        try:
            if any(digest(p) != h for p, h in hashes.items()):
                raise ValueError("Inputs changed during replay")
            result = run(image_path=image, analysis_dir=analysis, out_dir=out / key, backend="cpu",
                         reference_scope=protocol["scope"], knowledge_root=knowledge, release_id=release,
                         freeze_grounding=True, planner_mode="cached_plan", cached_plan_path=plans[arm],
                         runtime_rescue=False, use_cognitive_knowledge=False, use_execution_knowledge=True,
                         local_pressure_search=enabled == "1")
            row = summarize(result, out / key)
            rows[key] = row
            if row.get("plan_hash") != original["arms"][arm].get("plan_hash") or not row.get("plan_hash"):
                raise ValueError("Unverified plan")
            if row.get("vam_sha256") != original["arms"][arm]["vam_sha256"] or row["logical_requests"] != 0:
                raise ValueError("Uncontrolled replay")
            row["metrics"] = result["summary"]["reference_fidelity"]
            row["same_canvas_as_original"] = row["canvas_sha256"] == original["arms"][arm]["canvas_sha256"]
            if any(digest(p) != h for p, h in hashes.items()):
                raise ValueError("Inputs changed during replay")
        except Exception as exc:
            rows[key].update(status="UNVERIFIED", quality_pass=False, error=type(exc).__name__)
            raise
        finally:
            save(out / "pressure.json", report)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pair", "out", "image", "analysis", "knowledge"):
        parser.add_argument(name, type=Path)
    results = replay(**vars(parser.parse_args()))
    for name, row in results.items():
        print(name, row["status"], row["fidelity"], row["metrics"]["skeleton_f1_2px"], row["metrics"]["ssim_0_1"])
    raise SystemExit(0 if all(r["quality_pass"] for r in results.values()) else 1)
