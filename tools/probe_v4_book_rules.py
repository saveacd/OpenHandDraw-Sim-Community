"""Probe explicit book links on synthetic VAM objects. No model calls or efficacy claims."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from src.arch_v2.contracts import CoordinateFrame, SceneGraph, SceneObject
from src.arch_v2.rolling_planner import _priority_bias
from src.v2.dkh import DrawingKnowledgeHub
from src.v2.pdl_compiler import compile_drawing_contract
from src.v2.vam import build_visual_anchor_map


def probe(hub, release):
    if not release or Path(release).name != release:
        raise ValueError("Invalid release")
    manifest = json.loads((hub.root / "releases" / (release + ".json")).read_text())
    expected = manifest.pop("manifest_sha256")
    raw = json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True).encode()
    if (hashlib.sha256(raw).hexdigest() != expected or manifest["release_id"] != release
            or manifest["item_count"] != len(manifest["items"])):
        raise ValueError("Invalid manifest")
    links, rules = {}, {}
    for item in manifest["items"]:
        key = item["id"]
        hits = hub.search("", channel=item["channel"], card_id=key, release_id=release, limit=2)
        if (len(hits) != 1 or hits[0]["version"] != item["version"]
                or hits[0]["content_hash"] != item["content_hash"]):
            raise ValueError(f"Missing, ambiguous or changed release entry {key}")
        doc = hits[0]["card"]
        if item["channel"] == "K-C":
            for ref in doc.get("execution_refs", []):
                links.setdefault(ref, []).append(doc)
        elif (doc.get("observability") or {}).get("source") == "book_axiom":
            rules[key] = doc

    rows = []
    bbox = [3, 3, 50, 50]
    for key, skill in rules.items():
        start = len(rows)
        for card in links.get(key, []):
            for obj in skill["applicable_objects"]:
                scene = SceneGraph("probe", "synthetic", CoordinateFrame(56, 56), [
                    SceneObject("sample", obj, bbox, {}, {}, .9, bbox),
                ], [])
                vam, _ = build_visual_anchor_map(np.full((56, 56, 3), 255, np.uint8), scene=scene)
                rid, region = next(iter(vam.regions.items()))
                for role in skill["params"]["roles"]:
                    stage = "lineart" if role in ("primary_contour", "secondary_detail") else "shading_wash"
                    cid = card["id"]
                    task = dict(id="probe", stage=stage, authority="PREFERRED", depends_on=[],
                                region_refs=[dict(id=rid, revision=region.revision)],
                                skills=[dict(id="DRAW_CURVE")], book_card_id=cid,
                                strategy=dict(knowledge_refs=[cid]))
                    contract = dict(schema_version="2.0", plan_id="synthetic", tasks=[task],
                                    reference_hash=vam.manifest.image_hash, vam_revision=vam.revision,
                                    knowledge_release_id=release, retrieved_kc_ids=[cid])
                    compiled = compile_drawing_contract(contract, vam, objective_hub=hub,
                                                         objective_release=release, enable_priority_rules=True)
                    row = dict(kc=cid, ke=key, object_type=obj, role=role, stage=stage,
                               operator=skill["operator"], compiled=compiled["ok"], matched=False)
                    if compiled["ok"]:
                        binding = compiled["ir"]["tasks"][0]["priority_binding"]
                        path = dict(role=role, primitive_type="CurveStroke", points_xy=[[5., 4.], [46., 40.]],
                                    darkness=[.7, .7], is_occluding_bar=True)
                        row["matched"] = bool(_priority_bias(path, bbox, binding))
                    else:
                        row["diagnostics"] = compiled["diagnostics"]
                    rows.append(row)
        if len(rows) == start:
            rows.append(dict(ke=key, matched=False, compiled=False, reason="NO_PROBEABLE_LINK"))
    return dict(release=release, manifest_sha256=expected, synthetic=True, rules=len(rules), cases=len(rows),
                matched=sum(row["matched"] for row in rows), execution="NOT_RUN", rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("release")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not (args.root / "index/knowledge.sqlite").is_file():
        parser.error("Expected indexed DKH root")
    report = probe(DrawingKnowledgeHub(root=args.root), args.release)
    with args.output.open("x") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print({k: v for k, v in report.items() if k != "rows"})
    raise SystemExit(0 if report["cases"] and report["matched"] == report["cases"] else 1)
