"""Reconcile hash-pinned Phase 5 Track A results without reopening numeric payloads."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from src.common.data import json_bytes, run_metadata
from src.common.storage import file_sha256, phase1_root, publish
from src.stage2.schema import check
from src.stage3.artifacts import Store

from . import a2_run, a3_run
from .a3_common import TRIGGERS, advancing
from .contracts import GATES, MODELS, ROOT
from .prepare import BASE_COMMIT
from .stage2 import explicit_ref, load_plan, receipt

KIND = "p5_track_a_synthesis"
SCHEMA = "phase5.a4.synthesis.v1"
CPU_MODELS = MODELS[:2]
A2_AYA = ("dir5_consistency_probe", "aya")
DIRECTIONS = (1, 2, 4, 5)
STATES = {"advance", "park", "inconclusive", "blocked"}
IMPLEMENTATION_GAPS = {
    "dir1_logit_norm_e20": "The planned Dir 1 calibration and selective-risk follow-ups have no A3 producer in this bundle.",
    "subspace_removal": "The planned Aya subspace intervention has no A3 producer in this bundle.",
}
ALTERNATIVES = {
    1: "Loss gains can reflect marginal score calibration. Native answer confidence needs a separate behavioral test.",
    2: "Caption content and coverage can differ by language. The mention-proxy audit covers English and Hindi only.",
    4: "Removal or a regularizer can improve readout robustness without establishing a unique nuisance mechanism.",
    5: "Shared labels and response thresholds can drive turnover. Aya has no alternate-caption W or B minus W estimate.",
}


def ordered_refs(index):
    return [index[key] for key in sorted(index)]


def read_body(store, ref, kind, expected):
    ref = explicit_ref(ref)
    body = store.json(ref, "body.json", kind)
    check(all(body.get(key) == value for key, value in expected.items()),
          f"Wrong lineage or producer for {ref['path']}")
    return body


def a2_inventory(store, plan_ref, plan, routing, aya_ref):
    refs, bodies = {}, {}
    for ref in routing["results"] + ([aya_ref] if aya_ref and aya_ref not in routing["results"] else []):
        body = read_body(store, ref, a2_run.KIND, {"confirm_excluded": True})
        key = body["worker"], body["model"]
        worker, model = key
        check(worker in a2_run.WORKERS and (model in CPU_MODELS or key == A2_AYA)
              and worker in plan["lanes"].get(model, {}), f"Unexpected A2 lane {key}")
        check(key not in refs, f"Duplicate A2 lane {key}")
        expected = a2_run.identity(plan_ref, *key)
        check(all(body.get(k) == v for k, v in expected.items()), f"A2 identity mismatch {key}")
        allowed = {"fit_only"} if key == A2_AYA else {"evaluated", "blocked"}
        check(body["lane_status"] in allowed, f"Unexpected A2 lane status {key}")
        check(ref["path"].startswith(f"phase5/track_a/results/a2/{worker}/{model}/"),
              f"Unexpected A2 path {key}")
        refs[key], bodies[key] = ref, body

    required = {(worker, model) for worker in a2_run.WORKERS for model in CPU_MODELS}
    check(required <= set(refs), f"Missing A2 lanes {sorted(required - set(refs))}")
    check(set(routing["routing"]) == set(a2_run.WORKERS), "A2 worker coverage differs")
    for worker, branches in routing["routing"].items():
        panels = [bodies[worker, model]["primary_gate_contrasts"] for model in CPU_MODELS]
        check(set(branches) == set(panels[0]) | set(panels[1]), f"A2 branch coverage differs for {worker}")
        for branch, routed in branches.items():
            states = [panel.get(branch, {"decision": "blocked"})["decision"] for panel in panels]
            check(set(states) <= STATES, f"Unrecognized A2 decision for {worker}/{branch}")
            if states[0] == states[1] and states[0] in {"advance", "park"}:
                decision = states[0]
            else:
                decision = "blocked" if "blocked" in states else "inconclusive"
            check(routed == {"model_decisions": states, "decision": decision},
                  f"Routing verdict differs for {worker}/{branch}")
    return refs, bodies


def a3_inventory(store, plan_ref, routing_ref, routing, a2_refs, supplied, allow_pending_aya):
    expected = {}
    for worker in TRIGGERS:
        branches = sorted([list(pair) for pair in advancing(routing, worker)])
        if branches:
            for model in ("aya",) if "aya" in worker else CPU_MODELS:
                expected[worker, model] = branches
    source_hashes = {name: file_sha256(Path(__file__).with_name(name)) for name in a3_run.SOURCES}
    common = {
        "schema": "phase5.a3.result.v1", "plan_ref": plan_ref, "plan_sha256": plan_ref["sha256"],
        "routing_ref": routing_ref, "confirm_excluded": True, "source_sha256": source_hashes,
        "a3_plan_sha256": file_sha256(ROOT / "docs/phase5_stage3_a3_plan.md"),
    }
    refs, bodies = {}, {}
    for ref in supplied:
        body = read_body(store, ref, a3_run.KIND, common)
        worker, model = key = body["worker"], body["model"]
        check(key not in refs, f"Duplicate A3 lane {key}")
        check(key in expected, f"A3 lane was not triggered {key}")
        check(sorted(body["gate_branches"]) == expected[key], f"A3 trigger differs {key}")
        check(ref["path"].startswith(f"phase5/track_a/results/a3/{worker}/{model}/"),
              f"Unexpected A3 path {key}")
        status = body["lane_status"]
        check(status in {"evaluated", "blocked"} and (status == "blocked") == bool(body["blocker"]),
              f"Invalid A3 status {key}")
        if worker == "dir5_aya_consistency" and status == "evaluated":
            check(A2_AYA in a2_refs and body["input_refs"]["aya_a2_fit_only"] == a2_refs[A2_AYA],
                  "Aya A3 consistency does not bind the authenticated FIT-only A2 receipt")
        refs[key], bodies[key] = ref, body

    missing = sorted(set(expected) - set(refs))
    required = [key for key in missing if key[1] != "aya" or not allow_pending_aya]
    check(not required, f"Missing triggered A3 receipts {required}")
    return refs, bodies, missing


def at(record, *keys):
    for key in keys:
        if not isinstance(record, dict):
            return {}
        record = record.get(key, {})
    return record


def sign(interval):
    if (not isinstance(interval, dict) or interval.get("valid_draws", 0) < GATES["draws_min"]
            or interval.get("lower") is None or interval.get("upper") is None):
        return "unsupported"
    if interval["lower"] > 0:
        return "positive"
    if interval["upper"] < 0:
        return "negative"
    return "unresolved"


def direction_evidence(direction, a2, a3):
    """Use recorded gates and supported interval directions for the follow-up interpretation."""
    advances = {(worker, branch) for worker, branches in a2.items()
                for branch, result in branches.items() if result["decision"] == "advance"}
    if direction == 1:
        if advances:
            return "inconclusive_or_blocked", IMPLEMENTATION_GAPS["dir1_logit_norm_e20"]
    elif direction == 2 and advances:
        language = [at(a3, "dir2_aya_e33", "aya", "language_projection", "decision")]
        proxy = [sign(at(a3, "dir2_e37", model, "image_input_gain_shift", "caption_mean", route, "auroc"))
                 for model in CPU_MODELS for route in ("en->hi", "hi->en")]
        if any(proxy[i] == proxy[i + 2] and proxy[i] in {"positive", "negative"} for i in range(2)):
            return "revise_scope", (
                f"The EN/HI mention-proxy changes the paired image-input gain in both checkpoints "
                f"on at least one matched route (Qwen/Gemma EN→HI and HI→EN signs: {proxy}). "
                f"Aya midpoint language-projection verdict: {language[0] or 'unavailable'}."
            )
        return "merge_into_track_b", (
            "Carry the passing source-stratified or language-projection contrasts into B3/B6 "
            "as representation-level evidence. E32 and E37 qualify the interpretation. "
            f"Aya midpoint language-projection verdict: {language[0] or 'unavailable'}."
        )
    elif direction == 4 and advances:
        removal = ("dir4_nuisance_subspace", "subspace_removal") in advances
        addback = ("dir4_nuisance_subspace", "subspace_interpretation") in advances
        imitation = ("dir4_e13_imitation", "functional_imitation") in advances
        e22 = [sign(at(a3, "dir4_e22", model, "category_minus_permuted_categories", "auroc"))
               for model in CPU_MODELS]
        reverse = [sign(at(a3, "dir4_pool_reg", model, "unpenalized_refit", "reverse_swap_improvement"))
                   for model in CPU_MODELS]
        native = [sign(at(a3, "dir4_pool_reg", model, "unpenalized_refit", "native_mean_change"))
                  for model in CPU_MODELS]
        if removal and addback and all(value == "positive" for value in reverse):
            return "revise_scope", IMPLEMENTATION_GAPS["subspace_removal"]
        if imitation and not removal and all(value == "positive" for value in e22):
            return "advance_standalone", (
                "Advance the Qwen/Gemma functional-alignment study. The E22 category-anchor "
                "comparison beats the permuted-anchor control in both. Keep the nuisance mechanism separate."
            )
        return "revise_scope", (
            f"Removal gate={removal}, add-back gate={addback}, E13 gate={imitation}. "
            f"E22 versus permuted anchors={e22}, regularizer reverse-swap change={reverse}, "
            f"native-mean change={native} in Qwen/Gemma order. Keep contradictory controls visible."
        )
    elif direction == 5 and advances:
        consistency = ("dir5_consistency_probe", "consistency") in advances
        aya = at(a3, "dir5_aya_consistency", "aya", "consistency", "decision")
        changes = [sign(at(a3, "dir5_e07_turnover", model, comparison, metric))
                   for model in CPU_MODELS
                   for comparison in ("matched_minus_baseline", "matched_minus_different_image")
                   for metric in ("B", "B_minus_W", "W")]
        error = [sign(at(a3, "dir5_e07_turnover", model, comparison, "error"))
                 for model in CPU_MODELS
                 for comparison in ("matched_minus_baseline", "matched_minus_different_image")]
        b_changes = changes[::3]
        if (consistency and aya == "advance" and all(change == "negative" for change in b_changes)
                and all(change in {"negative", "unresolved"} for change in changes)
                and all(change in {"negative", "unresolved"} for change in error)):
            return "advance_standalone", (
                "Advance the consistency result. Both E07 controls show a reduction in B in Qwen/Gemma, "
                "with no supported increase in W, B minus W, or error. Aya verifies draw-0 consistency only."
            )
        if "unsupported" in changes and consistency:
            return "inconclusive_or_blocked", "E07 turnover follow-up lacks supported matched-control intervals."
        return "revise_scope", (
            f"Keep supported turnover diagnostics. The full consistency case is limited by the E07 controls "
            f"(B, B minus W, W: {changes}; error: {error}) or Aya draw-0 verdict ({aya or 'unavailable'})."
        )

    decisions = [row["decision"] for branches in a2.values() for row in branches.values()]
    if decisions and all(state == "park" for state in decisions):
        return "park", "The paired A2 gates ruled out the practical effects on both checkpoints."
    return "inconclusive_or_blocked", "No branch reached the two-model A2 advance rule."


def assemble(root, plan, routing_ref, a3_input, aya_ref, allow_pending_aya):
    store, plan_ref, a1, _ = load_plan(root, "a", plan)
    routing = read_body(store, routing_ref, "p5_a2_routing", {
        "schema": "phase5.a2.routing.v1", "plan_ref": plan_ref, "plan_sha256": plan_ref["sha256"],
        "models": list(CPU_MODELS), "confirm_excluded": True,
    })
    a2_refs, a2 = a2_inventory(store, plan_ref, a1, routing, aya_ref)
    a3_refs, a3, pending = a3_inventory(store, plan_ref, routing_ref, routing["routing"], a2_refs,
                                       a3_input, allow_pending_aya)
    cards, handoff = [], []
    for direction in DIRECTIONS:
        prefix = f"dir{direction}_"
        gates = {w: v for w, v in routing["routing"].items() if w.startswith(prefix)}
        followups = {}
        statuses = {}
        blockers = {}
        for (worker, model), body in sorted(a3.items()):
            if worker.startswith(prefix):
                followups.setdefault(worker, {})[model] = body["primary_contrasts"]
                statuses.setdefault(worker, {})[model] = body["lane_status"]
                if body["blocker"]:
                    blockers[f"{worker}/{model}"] = body["blocker"]
        missing_aya = [worker for worker, _ in pending if worker.startswith(prefix)]
        aya_status = {worker: models["aya"] for worker, models in statuses.items() if "aya" in models}
        aya_status.update({worker: "pending_b2_3a" for worker in missing_aya})
        disposition, reason = direction_evidence(direction, gates, followups)
        if blockers or missing_aya:
            disposition = "inconclusive_or_blocked"
            reason = f"Required follow-up blocked or pending. Blockers: {blockers}. Pending Aya: {missing_aya}."
        next_action = {
            "advance_standalone": "Prepare a standalone study lock limited to the verified scope.",
            "merge_into_track_b": "Pass the signed evidence and its limits to B3/B6.",
            "revise_scope": "Retain the narrower result and qualify it with the recorded controls.",
            "park": "Archive the result and stop work on this direction.",
            "inconclusive_or_blocked": "Resolve the recorded evidence gap before advancing.",
        }[disposition]
        pointers = {
            "a2": ordered_refs({key: value for key, value in a2_refs.items() if key[0].startswith(prefix)}),
            "a3": ordered_refs({key: value for key, value in a3_refs.items() if key[0].startswith(prefix)}),
        }
        cards.append(dict(direction=direction, disposition=disposition, aya_status=aya_status,
                          supporting_contrasts={"a2_routing": gates, "a3": followups},
                          strongest_contrary_evidence=reason, remaining_alternative=ALTERNATIVES[direction],
                          next_action=next_action, artifact_refs=pointers))
        if direction == 2 and disposition == "merge_into_track_b":
            handoff.append(dict(direction=direction, stages=["B3", "B6"], artifacts=pointers,
                                interpretation_limit=ALTERNATIVES[direction]))

    def summaries(bodies, refs, contrast_key):
        return [dict(worker=w, model=m, reference=refs[w, m], lane_status=body["lane_status"],
                     contrasts=body[contrast_key], support=body["support"], parity_checks=body["parity_checks"],
                     blocker=body.get("blocker"))
                for (w, m), body in sorted(bodies.items())]

    count = 2 + len(a2_refs) + len(a3_refs)
    body = dict(schema=SCHEMA, plan_ref=plan_ref, routing_ref=routing_ref, a2_refs=ordered_refs(a2_refs),
                a3_refs=ordered_refs(a3_refs), aya_a2_fit_only=a2_refs.get(A2_AYA),
                allow_pending_aya=allow_pending_aya, confirm_excluded=True,
                integrity_checks={"a2": len(a2), "a3": len(a3), "pending_aya": [list(key) for key in pending]},
                source_sha256=file_sha256(Path(__file__)),
                a2_summary=summaries(a2, a2_refs, "primary_gate_contrasts"),
                a3_summary=summaries(a3, a3_refs, "primary_contrasts"),
                direction_register=cards, track_b_handoff=handoff)
    return store, body, count


def review(body):
    lines = ["# Phase 5 Track A synthesis", "",
             "SCREEN evidence. CONFIRM remained closed. B3/B6 handoffs are representation-level evidence.", "",
             "| Direction | Disposition | Aya A3 |", "|---|---|---|"]
    for card in body["direction_register"]:
        aya = ", ".join(f"{lane}: {status}" for lane, status in card["aya_status"].items()) or "No triggered receipt"
        lines.append(f"| {card['direction']} | {card['disposition']} | {aya} |")
    for card in body["direction_register"]:
        lines.extend(["", f"## Direction {card['direction']}", "", card["strongest_contrary_evidence"],
                      "", card["remaining_alternative"], "", card["next_action"], "", "A2 routing", ""])
        for worker, branches in card["supporting_contrasts"]["a2_routing"].items():
            for branch, result in branches.items():
                decisions = "/".join(result["model_decisions"])
                lines.append(f"- {worker}/{branch}: {result['decision']} (Qwen/Gemma {decisions})")
    lines.extend(["", "## A3 evidence availability", ""])
    for lane in body["a3_summary"]:
        details = f"; {lane['blocker']}" if lane["blocker"] else ""
        lines.append(f"- {lane['worker']}/{lane['model']}: {lane['lane_status']}{details}")
    lines.extend(["", "The structured release retains the signed estimates, intervals, support, "
                  "parity details and exact input pointers.", ""])
    return "\n".join(lines).encode("utf-8")


def readback(count):
    return dict(verified=True, subprocess_exit_code=0, verified_artifact_count=count)


def verify_release(root, reference, release_root=None):
    # The marker's own lineage is rechecked after rebuilding the same report from its source receipts.
    protocol = json.loads((ROOT / "configs/protocol.json").read_text(encoding="utf-8"))
    reader = Store(release_root or root, protocol)
    body = read_body(reader, reference, KIND, {"schema": SCHEMA, "confirm_excluded": True})
    store, expected, count = assemble(root, body["plan_ref"], body["routing_ref"], body["a3_refs"],
                                      body["aya_a2_fit_only"], body["allow_pending_aya"])
    expected["independent_readback"] = readback(count)
    check(expected == body, "Synthesis differs on independent replay")
    reader.dataset = store.dataset
    _, _, marker = reader.marker(reference, KIND)
    check(marker["upstream_artifacts"] == upstream(expected)
          and set(marker["files"]) == {"body.json", "track_a_review.md"}, "Release manifest inventory differs")
    check(reader.payload(reference, "track_a_review.md", KIND) == review(expected), "Review differs on replay")
    print(json.dumps({"verified": True, "verified_artifact_count": count}), flush=True)


def upstream(body):
    return [body["plan_ref"], body["routing_ref"], *body["a2_refs"], *body["a3_refs"]]


def input_args(args):
    return args.phase1_root, args.plan, args.routing, args.a3_results, args.aya_a2_fit_only, args.allow_pending_aya


def synthesize(args):
    store, body, count = assemble(*input_args(args))
    interpreter = [sys.executable, "-S"] if sys.flags.no_site else [sys.executable]
    fresh = [*interpreter, "-m", "src.phase5.a4_synthesize", "--phase1-root", str(store.root)]
    body["independent_readback"] = readback(count)
    meta = run_metadata(KIND, store.protocol, BASE_COMMIT, store.dataset, "persistent-drive")
    meta["upstream_artifacts"] = upstream(body)
    namespace = f"phase5/track_a/releases/{meta['run_id']}"
    payloads = {"body.json": json_bytes(body), "track_a_review.md": review(body)}
    with TemporaryDirectory(prefix="p5-a4-readback-") as staging:
        staging_root = Path(staging).resolve()
        candidate = publish(staging_root, namespace, meta, payloads)
        candidate_ref = Store(staging_root, store.protocol).ref(candidate / "_COMPLETE.json")
        subprocess.run([*fresh, "verify-release", "--release", json.dumps(candidate_ref),
                        "--staging-root", str(staging_root)], cwd=ROOT, check=True)
    directory = publish(store.root, namespace, meta, payloads)
    ref = store.ref(directory / "_COMPLETE.json")
    check(ref == candidate_ref, "Published release differs from independently verified candidate")
    print(payloads["track_a_review.md"].decode("utf-8"), flush=True)
    receipt("P5_TRACK_A_SYNTHESIS", ref)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-root", type=phase1_root, required=True)
    commands = parser.add_subparsers(dest="task", required=True)
    for name in ("synthesize", "verify-inputs"):
        command = commands.add_parser(name)
        command.add_argument("--plan", type=json.loads, required=True)
        command.add_argument("--routing", type=json.loads, required=True)
        command.add_argument("--a3-results", type=json.loads, required=True)
        command.add_argument("--aya-a2-fit-only", type=json.loads)
        command.add_argument("--allow-pending-aya", action="store_true")
    verify = commands.add_parser("verify-release")
    verify.add_argument("--release", type=json.loads, required=True)
    verify.add_argument("--staging-root", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.task == "synthesize":
        synthesize(args)
    elif args.task == "verify-inputs":
        _, _, count = assemble(*input_args(args))
        print(json.dumps({"event": "p5_a4_inputs_verified", "artifacts": count}), flush=True)
    else:
        verify_release(args.phase1_root, args.release, args.staging_root)


if __name__ == "__main__":
    main()
