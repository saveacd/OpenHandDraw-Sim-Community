"""Read-only release and run reconciliation. No implicit K-C -> K-E inference."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from src.skill_dsl.theory_prior_interface import is_executable_theory_rule


def indirect_candidates(card, profiles, telemetry):
    """Scope overlap is a review candidate only, never a learned link."""
    purpose = card.get("runtime_purpose")
    expected = {"L2_EXPRESSION_PROFILE": "EXPRESSIVE_STROKE",
                "L2_HATCHING_PROFILE": "VOLUMETRIC_HATCHING",
                "L2_STROKE_MOTOR_PROFILE": "MOTOR_BIOMECHANICS",
                "L3_CORRECTION_GUARD": "ERASER_CORRECT"}.get(purpose)
    if not expected or not card.get("artist_id") or not card.get("medium"):
        return []
    matches = []
    for name, doc in profiles.items():
        t = telemetry.get(name, {})
        if not t.get("loaded") or t.get("bound_operator") != expected:
            continue
        if doc.get("artist_id") != card["artist_id"] or doc.get("medium") != card["medium"]:
            continue
        if any(not set(card.get(key, [])) & set(doc.get(key, []))
               for key in ("applicable_objects", "applicable_stages")):
            continue
        matches.append(name)
    return sorted(matches)



def audit(root, release, run):
    root = root.resolve()
    summary = json.loads((run / "v2_run_summary.json").read_text())
    report = json.loads((run / "v2_execution_report.json").read_text())
    ctx = report["decision_context"]
    if not (ctx["execution_knowledge_enabled"] and ctx["knowledge_release"] == release
            and ctx["plan_hash"] == summary["plan_hash"] and Path(release).name == release):
        raise ValueError("Run context mismatch")
    manifest = json.loads((root / "releases" / (release + ".json")).read_text())
    expected = manifest.pop("manifest_sha256")
    encoded = json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True).encode()
    if (manifest["release_id"] != release or manifest["item_count"] != len(manifest["items"])
            or hashlib.sha256(encoded).hexdigest() != expected):
        raise ValueError("Manifest mismatch")
    cards, profiles = [], {}
    ids = set()
    index = {}
    for item in manifest["items"]:
        path = (root / item["rel_path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Invalid release path")
        data = path.read_bytes()
        doc = json.loads(data)
        key = (doc["id"], doc["version"])
        if (key in ids or key != (item["id"], item["version"]) or
                hashlib.sha256(data).hexdigest() != item["content_hash"]):
            raise ValueError("Invalid or duplicate release item")
        ids.add(key)
        index[key] = (item["channel"], item["content_hash"], doc)
        if item["channel"] == "K-C":
            cards.append(doc)
        elif item["channel"] == "K-E":
            profiles["__".join(key) + ".npz"] = doc
        else:
            raise ValueError("Unknown channel")

    funnel = summary["ke_consumption_funnel"]["per_model"]
    telemetry = summary["ke_model_runtime_telemetry"]
    if set(funnel) != set(telemetry) or any(t["loaded"] for n, t in telemetry.items() if n not in profiles):
        raise ValueError("Inconsistent execution inventory")
    groups = defaultdict(list)
    counts = Counter()
    theory, candidates = {}, {}
    indirect = Counter()
    refs = defaultdict(list)
    for name, doc in profiles.items():
        refs[doc["id"]].append(name)
        if (doc.get("observability") or {}).get("source") == "book_axiom":
            rule = doc.get("params")
            valid = is_executable_theory_rule(rule) and rule["op"] == doc["operator"]
            theory[name[:-4]] = dict(operator=doc["operator"], typed_rule_valid=valid)
        ev = funnel.get(name)
        state = ev["highest_stage"] if ev else "NO_MOTOR_PROFILE_IN_RUN"
        counts[state] += 1
        if not ev or not ev["stages"]["APPLIED"]:
            reason = ev.get("untriggered_reason") or state if ev else state
            groups[("K-E", doc["operator"], reason)].append(name)
    link_counts = Counter()
    for card in cards:
        purpose = card.get("runtime_purpose", "UNSPECIFIED")
        direct = card.get("execution_refs") or []
        if not direct:
            reason = "NO_EXPLICIT_LINK" if purpose.startswith(("L2_", "L3_")) else "NO_DIRECT_LINK_REQUIRED_OR_UNKNOWN"
            if reason == "NO_EXPLICIT_LINK":
                matches = indirect_candidates(card, profiles, telemetry)
                candidates[card["id"] + "__" + card["version"]] = matches
                indirect["none" if not matches else "single" if len(matches) == 1 else "multiple"] += 1
            link_counts[reason] += 1
            groups[("K-C", purpose, reason)].append(card["id"] + "__" + card["version"])
        for ref in direct:
            matches = refs.get(ref, [])
            if len(matches) != 1:
                reason = "AMBIGUOUS_VERSION" if matches else "NOT_IN_RELEASE"
            else:
                reason = funnel.get(matches[0], {}).get("highest_stage", "NO_MOTOR_PROFILE_IN_RUN")
            link_counts[reason] += 1
            groups[("LINK", purpose, reason)].append([card["id"], card["version"], ref])
    # A retained hit on a book rule is separate from the NPZ funnel. A
    # changed prefix for one batch is not a causal end-to-end gain.
    orders = []
    for batch in report.get("batch_generation_log", []):
        ev = batch["decision_evidence"]
        ref = ev["decision_ref"]
        decision = report.get("decision_contracts", {}).get(ref, {})
        binding = (decision.get("pdl") or {}).get("priority_binding")
        retained = ev.get("retained_priority_matches", [])
        order = ev.get("priority_order")
        if not binding:
            if order or retained:
                raise ValueError("Missing priority binding")
            continue
        if (hashlib.sha256(json.dumps(decision, sort_keys=True, allow_nan=False).encode()).hexdigest() != ref
                or binding["release"] != release or binding["backend"] != ctx["backend"]
                or not ctx.get("priority_rules_enabled") or not ctx["cognitive_knowledge_enabled"]):
            raise ValueError("Unverified priority decision")
        for field, channel in (("kc", "K-C"), ("ke", "K-E")):
            ident = binding[field]
            entry = index.get((ident["id"], ident["version"]))
            if not entry or entry[:2] != (channel, ident["sha256"]):
                raise ValueError("Priority link differs from release")
        ke = binding["ke"]["id"]
        doc = index[(ke, binding["ke"]["version"])][2]
        card = index[(binding["kc"]["id"], binding["kc"]["version"])][2]
        if (card.get("execution_refs") != [ke] or binding["rule"] != doc.get("params")
                or binding["weight"] != doc.get("planner_weight")
                or order and order["changed"] != (order["selected"] != order["neutral"])):
            raise ValueError("Inconsistent priority rule or order")
        valid = set(ev["retained_ids"]) & set(ev["acknowledged_ids"])
        if (any(r["action_id"] not in valid or r["ke_id"] != ke for r in retained)
                or len({r["action_id"] for r in retained}) != len(retained)):
            raise ValueError("Priority claim lacks retained action")
        orders.append(dict(decision_ref=ref, step=batch["step_seq"], ke=ke,
                           changed=order["changed"] if order else None,
                           direction_changes=order.get("direction_changes") if order else None,
                           retained_matches=len(retained) if "retained_priority_matches" in ev else None))
    return dict(priority_batches=orders, release=release, manifest_sha256=expected, plan_hash=ctx["plan_hash"],
                theory_rules=theory, indirect_scope_counts=dict(indirect),
                unverified_scope_candidates=candidates,
                kc_cards=len(cards), ke_skills=len(profiles), ke_highest_stage=dict(counts),
                outside_release_profiles=len(set(telemetry) - set(profiles)),
                link_slots_including_one_per_unlinked_card=dict(link_counts),
                cognitive_knowledge_enabled=ctx["cognitive_knowledge_enabled"],
                causal_attribution="UNVERIFIED", source_defect="UNVERIFIED",
                groups=[dict(channel=k[0], capability=k[1], reason=k[2], items=v)
                        for k, v in sorted(groups.items(), key=lambda pair: -len(pair[1]))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("release")
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(args.root, args.release, args.run)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
    print({k: v for k, v in result.items() if k not in ("groups", "theory_rules", "unverified_scope_candidates")})
