"""Synthesize the three P1 Part B SCREEN reports on CPU."""

import argparse
import json
import math
from pathlib import Path

from src.common.contracts import LANGUAGES, fingerprint
from src.common.data import json_bytes, run_metadata
from src.common.storage import file_sha256, phase1_root, publish
from src.postlim.aya_setup import SOURCE_COMMIT, read
from src.postlim.p1b_stage1 import MODELS, POOLS, READY_KIND, check
from src.postlim.p1b_stage2 import RELEASE_KIND, emit, existing
from src.postlim.p1b_stage3 import COHORT_KIND, load_plan
from src.postlim.p1b_stage4 import (
    KIND as ANALYSIS_KIND, MATCHED, SCOPES, TOKEN_METRICS, validate_report, verdict,
)
from src.stage3.artifacts import Store
from src.stage3.data import runtime

REPO = Path(__file__).resolve().parents[2]
KIND = "p1b_screen_synthesis"
DECISIONS = ("position_singleton", "aggregation_average", "aggregation_early", "aggregation_late")
ANCHOR_METRICS = ("last_head_gain", "mean_head_gain", "head_by_pool_interaction",
                  "last_caption_gap_reduction", "caption_mean_gap_reduction")
POSITIVE, NEGATIVE = "consequential_positive", "consequential_negative"


def checked_estimate(value, design):
    check(set(value) == {"estimate", "lower", "upper", "valid_draws", "total_draws"},
          "Wrong estimate fields")
    valid = value["valid_draws"]
    check(type(valid) is int and 0 <= valid <= value["total_draws"] == design["bootstrap_draws"],
          "Wrong bootstrap coverage")
    for name in ("estimate", "lower", "upper"):
        x = value[name]
        check(x is None or (type(x) in (int, float) and math.isfinite(x)), "Invalid estimate")
    low, high = value["lower"], value["upper"]
    check((low is None and high is None) if not valid else
          (low is not None and high is not None and low <= high), "Invalid interval")
    return value


def project(report, design):
    """Validate decisions against the frozen rule and keep aggregate/language views."""
    model = {}
    for scope in SCOPES:
        support = report["scope_support"][scope]
        views = {}
        for language in ("all", *LANGUAGES):
            anchor = report["anchor"][scope]
            panels = anchor["by_pool"][language]
            check(set(panels) == {f"{head}|{pool}" for head in POOLS for pool in POOLS}
                  and all(set(panel) == {"absolute_transfer", "receiving_diagonal", "gap"}
                          for panel in panels.values()), "Wrong anchor panels")
            for panel in panels.values():
                for value in panel.values():
                    checked_estimate(value, design)
            contrasts = anchor["contrasts"][language]
            for key in ANCHOR_METRICS:
                checked_estimate(contrasts[key], design)
            last, interaction = [verdict(contrasts[key], design, support["primary_status"])
                                 for key in ("last_head_gain", "head_by_pool_interaction")]
            check(contrasts["last_head_status"] == last and contrasts["interaction_status"] == interaction
                  and contrasts["supports_asymmetry"] is (last == interaction == POSITIVE),
                  "Anchor verdict disagrees with the frozen rule")
            view = {"anchor_panels": panels, "anchor_contrasts": contrasts}
            if scope in MATCHED:
                explanation = {}
                for pool in POOLS:
                    row = report["explanations"][pool][scope]["aggregates"][language]
                    check(set(row["metrics"]) == set(TOKEN_METRICS), "Incomplete explanation metrics")
                    for value in row["metrics"].values():
                        checked_estimate(value, design)
                    statuses = {key: verdict(row["metrics"][key], design, support["primary_status"],
                                             signed=key == "position_singleton") for key in DECISIONS}
                    check(row["contrast_status"] == statuses, "Explanation verdict disagrees with the frozen rule")
                    position = statuses["position_singleton"] in (POSITIVE, NEGATIVE)
                    aggregation = statuses["aggregation_average"] == POSITIVE
                    pattern = { (True, True): "both", (True, False): "position",
                                (False, True): "aggregation", (False, False): "neither_resolved" }
                    explanation[pool] = dict(row, pattern=pattern[position, aggregation])
                view["explanations"] = explanation
            views[language] = view
        model[scope] = {"support": support, "views": views}
    return model


def read_model(store, cohort_ref, lock, plan, model, ref):
    readiness_ref = lock["readiness"][model]
    score_ref = lock["screen_releases"][model]
    readiness = store.json(readiness_ref, "body.json", READY_KIND)
    scores = store.json(score_ref, "body.json", RELEASE_KIND)
    _, _, score_marker = store.marker(score_ref, RELEASE_KIND)
    check(readiness["schema"] == "p1b.model_readiness.v1" and readiness["model"] == model
          and readiness["dataset"] == plan["dataset"] and readiness["protocol"] == lock["plan"]
          and readiness["protocol_identity"] == plan["identity"] and readiness["confirm_excluded"] is True
          and scores["schema"] == "p1b.screen_score_release.v1" and scores["model"] == model
          and scores["plan"] == lock["plan"] and scores["readiness"] == readiness_ref
          and scores["screen_ids"] == plan["screen_ids"] and scores["confirm_excluded"] is True
          and scores["screen_inventory"] == fingerprint(plan["screen_views"])
          and scores["row_count"] == len(plan["screen_ids"]) * len(LANGUAGES)
          and scores["bundle_sha256"] == score_marker["worker_bundle_sha256"]
          and scores["model_fingerprint"] == score_marker["model_fingerprint"]
          == fingerprint(readiness["execution_identity"]), f"Wrong readiness or score lineage for {model}")
    context = dict(model=model, cohorts=cohort_ref, plan=lock["plan"], screen_release=score_ref,
                   readiness=readiness_ref, bootstrap=plan["bootstrap"], confirm_excluded=True,
                   implementation_sha256=file_sha256(Path(__file__).with_name("p1b_stage4.py")),
                   score_bundle_sha256=scores["bundle_sha256"],
                   cohort_reader_sha256=file_sha256(Path(__file__).with_name("p1b_stage3.py")))
    context["identity"] = fingerprint(context)
    _, _, marker = store.marker(ref, ANALYSIS_KIND)
    report = store.json(ref, "body.json", ANALYSIS_KIND)
    reused = {item["reference"]["path"]: item["reference"] for item in scores["route_map"]
              if item["kind"] == "stage4"}
    parents = [cohort_ref, lock["plan"], score_ref, readiness_ref, plan["bootstrap"]["artifact"], *reused.values()]
    check(marker["upstream_artifacts"] == parents and report["parity"] == scores["parity"],
          f"Wrong analysis parent or parity record for {model}")
    scopes = lock["cohorts"]
    check(report["scope_support"] == {"full_anchor": scopes["full_anchor"],
          "shared_matched": scopes["shared_matched"], "model_matched": scopes["model_matched"][model]},
          f"Wrong analysis scope for {model}")
    validate_report(report, context)
    return project(report, plan["design"])


def joint_decisions(models):
    views = {m: models[m]["shared_matched"]["views"]["all"] for m in MODELS}
    anchor = {m: v["anchor_contrasts"]["supports_asymmetry"] for m, v in views.items()}
    primary = {m: v["explanations"][POOLS[0]]["contrast_status"] for m, v in views.items()}
    position = {m: v["position_singleton"] for m, v in primary.items()}
    aggregation = {m: v["aggregation_average"] for m, v in primary.items()}
    agree_position = next((s for s in (POSITIVE, NEGATIVE) if all(v == s for v in position.values())), None)
    return {
        "anchor": {"by_model": anchor, "all_three": all(anchor.values())},
        "position": {"by_model": position, "all_three_direction": agree_position},
        "aggregation": {"by_model": aggregation, "all_three": all(v == POSITIVE for v in aggregation.values())},
        "joint_explanation": all(anchor.values()) and (agree_position is not None or
                                                       all(v == POSITIVE for v in aggregation.values())),
    }


def formatted(value):
    point = value["estimate"]
    low, high = value["lower"], value["upper"]
    interval = "undefined" if low is None else f"[{low:+.4f}, {high:+.4f}]"
    estimate = "undefined" if point is None else f"{point:+.4f}"
    return f"{estimate} {interval} ({value['valid_draws']}/{value['total_draws']})"


def register(body):
    joint = body["joint_decisions"]
    lines = ["# P1 Part B SCREEN decision register", "",
             "Paired AUROC estimates with 95% intervals and valid/total draws. CONFIRM stayed closed.",
             "", "| Model | Scope | Images | Last-head gain | Interaction | Position | Aggregation | Pattern |",
             "|---|---|---:|---|---|---|---|---|"]
    for model in MODELS:
        for scope in MATCHED:
            result = body["models"][model][scope]
            view = result["views"]["all"]
            a = view["anchor_contrasts"]
            e = view["explanations"][POOLS[0]]
            p, g = DECISIONS[:2]
            lines.append(f"| {model} | {scope} | {result['support']['image_count']} | "
                         f"{formatted(a['last_head_gain'])} | {formatted(a['head_by_pool_interaction'])} | "
                         f"{formatted(e['metrics'][p])} ({e['contrast_status'][p]}) | "
                         f"{formatted(e['metrics'][g])} ({e['contrast_status'][g]}) | {e['pattern']} |")
    lines.extend(["", "## Shared-cohort decisions", ""])
    for key in ("anchor", "position", "aggregation"):
        decision = joint[key]
        values = ", ".join(f"{m}={decision['by_model'][m]}" for m in MODELS)
        lines.append(f"- **{key.capitalize()}** — {values}.")
    lines.extend(["", "## Shared-cohort anchor panels", "",
                  "| Model | Training pool | Scoring pool | Absolute transfer | Receiving diagonal | Gap |",
                  "|---|---|---|---|---|---|"])
    for model in MODELS:
        panels = body["models"][model]["shared_matched"]["views"]["all"]["anchor_panels"]
        for head in POOLS:
            for pool in POOLS:
                row = panels[f"{head}|{pool}"]
                lines.append(f"| {model} | {head} | {pool} | {formatted(row['absolute_transfer'])} | "
                             f"{formatted(row['receiving_diagonal'])} | {formatted(row['gap'])} |")
    lines.extend(["", "## Confirmation handoff", ""])
    if joint["anchor"]["all_three"]:
        lines.append("- The four-cell swap qualifies for held-out confirmation across all three checkpoints.")
    else:
        lines.append("- A three-checkpoint anchor claim remains open. Preserve model-specific results and check "
                     "shared-cohort support and the receiving diagonals before choosing a follow-up.")
    if joint["joint_explanation"]:
        lines.append("- Carry qualifying shared-cohort explanation contrasts into the confirmation design.")
    else:
        lines.append("- Keep the joint explanation unresolved. Separate opposing positions, low support and "
                     "practical equivalence before choosing a narrower test.")
    lines.append("- Freeze confirmation contrasts, reporting and multiplicity treatment before opening CONFIRM.")
    return "\n".join(lines) + "\n"


def synthesize(root, protocol, cohort_ref, analysis_refs):
    store = Store(root, protocol)
    cohort_ref = store.ref(cohort_ref)
    check(set(analysis_refs) == set(MODELS), "Supply one report for each model")
    refs = {m: store.ref(analysis_refs[m]) for m in MODELS}
    check(len({r["path"] for r in refs.values()}) == len(MODELS), "Duplicate analysis reports")
    _, _, marker = store.marker(cohort_ref, COHORT_KIND)
    store.dataset = marker["dataset_fingerprint"]
    lock = store.json(cohort_ref, "body.json", COHORT_KIND)
    check(lock["schema"] == "p1b.screen_cohort_lock.v1" and lock["confirm_excluded"] is True
          and lock["identity"] == fingerprint({k: v for k, v in lock.items() if k != "identity"})
          and set(lock["readiness"]) == set(lock["screen_releases"]) == set(MODELS), "Wrong cohort lock")
    plan = load_plan(store, lock["plan"])
    check(store.dataset == marker["dataset_fingerprint"] == plan["dataset_fingerprint"]
          and lock["protocol_identity"] == plan["identity"]
          and all(lock[k] == plan[k] for k in ("dataset", "bootstrap", "categories", "primary",
                                               "known_targets_fingerprint")), "Wrong cohort protocol")
    scopes = lock["cohorts"]
    ids = {m: set(scopes["model_matched"][m]["screen_indices"]) for m in MODELS}
    check(scopes["full_anchor"]["screen_indices"] == list(range(len(plan["screen_ids"])))
          and scopes["shared_matched"]["screen_indices"] == sorted(set.intersection(*ids.values())),
          "Wrong shared image scope")
    models = {}
    for model in MODELS:
        models[model] = read_model(store, cohort_ref, lock, plan, model, refs[model])
        emit("p1b_analysis_verified", model=model)
    context = dict(cohorts=cohort_ref, plan=lock["plan"], analyses=refs, bootstrap=plan["bootstrap"],
                   implementation_sha256=file_sha256(Path(__file__)), confirm_excluded=True)
    identity = fingerprint(context)
    body = dict(context, identity=identity, schema="p1b.screen_synthesis.v1", models=models,
                joint_decisions=joint_decisions(models))
    markdown = register(body)
    namespace = f"results/postlim/p1b/synthesis/{identity}"
    result = existing(store, namespace)
    parents = [cohort_ref, lock["plan"], *refs.values()]
    if result is None:
        meta = run_metadata(KIND, protocol, SOURCE_COMMIT, store.dataset, "persistent-drive")
        meta.update(model_fingerprint=None, upstream_artifacts=parents, software_versions=runtime(),
                    worker_sha256=context["implementation_sha256"])
        folder = publish(root, f"{namespace}/{meta['run_id']}", meta,
                         {"body.json": json_bytes(body), "decision_register.md": markdown.encode("utf-8")})
        result = store.ref(folder / "_COMPLETE.json")
    reader = Store(root, protocol)
    reader.dataset = store.dataset
    _, _, completion = reader.marker(result, KIND)
    check(completion["upstream_artifacts"] == parents and reader.json(result, "body.json", KIND) == body
          and reader.payload(result, "decision_register.md", KIND).decode("utf-8") == markdown,
          "Synthesis readback mismatch")
    return result, markdown


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phase1-root", required=True)
    cli.add_argument("--cohorts", required=True, type=json.loads)
    cli.add_argument("--analyses", required=True, type=json.loads)
    args = cli.parse_args()
    result, markdown = synthesize(phase1_root(args.phase1_root), read(REPO / "configs/protocol.json"),
                                  args.cohorts, args.analyses)
    print(markdown, flush=True)
    print("P1B_SYNTHESIS =", json.dumps(result), flush=True)
    emit("p1b_synthesis_complete", part_b_complete=True, confirm_excluded=True)


if __name__ == "__main__":
    main()
