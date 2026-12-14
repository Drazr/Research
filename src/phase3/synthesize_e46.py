"""C3 compact validation and decision register for E46."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from math import isclose, isfinite
from pathlib import Path, PurePosixPath
import platform
from statistics import fmean

from src.common.contracts import canonical_bytes, fingerprint, require_sha256
from src.common.storage import MARKER, new_run_id, phase1_root, publish
from src.phase3.prepare_e46 import (
    DEPTHS, E07_REPORTS, PANEL, POOLINGS, SUPPORT_CODE_COMMIT, TARGETS, check, metadata, payload,
)


KIND = "phase3_e46_synthesis"
SCHEMA = "phase3.e46_synthesis.v1"
ANALYSIS_KIND = "phase3_e46_analysis"
DECISION = {"presence_threshold": .5, "turnover_floor": .05, "equivalence_margin": .03}
EDGES = ("within_a", "within_b", "between_0", "between_k")
METRICS = {"error", "alternate_error_change", "gap",
           *(f"{m}_{edge}" for m, edge in product(("disagreement", "common_wrong"), EDGES + ("within", "between"))),
           *(f"{m}_{label}" for m, label in product(("correct_to_wrong", "wrong_to_correct"), ("positive", "negative")))}
HEADLINE = ("disagreement_within", "disagreement_between", "gap", "error",
            "common_wrong_within", "common_wrong_between")


def artifact(root, ref, kind, namespace, identity=None):
    p = PurePosixPath(ref["path"])
    check(p.name == MARKER and p.parent.parent.as_posix() == namespace, f"Unexpected namespace: {p}")
    folder, marker = result = metadata(root, ref, kind)
    if identity is not None:
        check(all(marker[k] == identity[k] for k in ("dataset_fingerprint", "protocol_fingerprint")),
              f"Incompatible dataset or protocol: {folder}")
    return marker, json.loads(payload(result, "body.json"))


def groups(plan):
    expected = {}
    for pool, cohort, category in product(POOLINGS, plan["cohorts"], plan["panel"]):
        support = cohort["support"][category]
        pos, neg = support["positive"], support["negative"]
        images = len(cohort["image_ids"])
        check(min(pos, neg) >= 20 and pos + neg <= images, "Invalid C1 support")
        for source in cohort["sources"]:
            key = (pool, tuple(cohort["targets"]), cohort["draw"], source, category)
            check(key not in expected, "Duplicate C1 stratum")
            expected[key] = (images, pos + neg, pos, neg)
    check(len(expected) == 168, "Incomplete C1 stratum grid")
    return expected


def close(a, b):
    return isclose(a, b, rel_tol=0, abs_tol=1e-12)


def finite_between(value, lower, upper):
    return type(value) in (int, float) and isfinite(value) and lower - 1e-12 <= value <= upper + 1e-12


def validate_summary(group, rows, label):
    means = {}
    for pool in POOLINGS:
        selected = [row for row in rows if row["pooling"] == pool]
        check(group["strata_per_pool"] == len(selected) and selected, f"Wrong stratum count: {label}")
        means[pool] = {metric: fmean(row["metrics"][metric] for row in selected) for metric in METRICS}
    means["mean_minus_last"] = {m: means["caption_mean"][m] - means["last_caption"][m] for m in METRICS}
    for pool, expected in means.items():
        check(set(group[pool]) == METRICS, f"Wrong summary metrics: {label}/{pool}")
        for metric, point in expected.items():
            record = group[pool][metric]
            limits = ((-2, 2) if metric in ("gap", "alternate_error_change") else (-1, 1)) if pool == "mean_minus_last" else (
                (-1, 1) if metric in ("gap", "alternate_error_change") else (0, 1))
            check(finite_between(record["value"], *limits) and close(record["value"], point),
                  f"Incorrect summary point estimate: {label}/{pool}/{metric}")
            ci = record["interval"]
            n, total = ci["valid_draws"], ci["total_draws"]
            check(type(n) is int and total == 2000 and 0 <= n <= total, "Invalid bootstrap draw counts")
            lo, hi = ci["lower"], ci["upper"]
            check((lo is None and hi is None) if n == 0 else
                  (finite_between(lo, *limits) and finite_between(hi, *limits) and lo <= hi),
                  f"Invalid interval: {label}/{pool}/{metric}")


def validate_analysis(plan, plan_ref, model, marker, body, expected):
    flow = plan["blocks"][model]
    model_ids = {flow[p][t]["model_fingerprint"] for p, t in product(POOLINGS, TARGETS)}
    check(len(model_ids) == 1 and marker["model_fingerprint"] in model_ids, f"Wrong C2 model fingerprint: {model}")
    require_sha256(marker["worker_sha256"])
    inputs = [plan["inputs"][key] for key in ("stage4_plan", "dataset", "e07_audit")]
    inputs += [flow[p][t][key] for p, t, key in product(POOLINGS, TARGETS, ("changed", "draw0"))]
    required = {"schema": "phase3.e46_analysis.v1", "experiment": "E46", "model": model,
                "model_fingerprint": marker["model_fingerprint"], "midpoint_depth": DEPTHS[model],
                "worker_sha256": marker["worker_sha256"], "software_versions": marker["software_versions"],
                "plan": plan_ref, "plan_identity": plan["identity"], "condition": "image_caption",
                "split": "SCREEN", "confirm_excluded": True, "e46_complete": False,
                "panel": plan["panel"], "poolings": list(POOLINGS), "bootstrap": plan["bootstrap"],
                "decision": DECISION, "primary_pooling": "caption_mean", "inputs": inputs}
    check(all(body[k] == v for k, v in required.items()) and body["confirm_excluded"] is True
          and body["e46_complete"] is False and marker["upstream_artifacts"] == [plan_ref, *inputs],
          f"Wrong C2 identity or input lineage: {model}")
    controls = body["checks"]["unchanged_views"]
    check(body["checks"]["passed"] is True and set(controls) == set(POOLINGS) and controls[POOLINGS[0]] == controls[POOLINGS[1]],
          f"Failed or mismatched unchanged-view controls: {model}")
    check(set(controls[POOLINGS[0]]) == set(TARGETS), "Incomplete control targets")
    for counts in controls[POOLINGS[0]].values():
        check(set(counts) == {"1", "2"} and all(type(n) is int and 0 < n < 360 for n in counts.values()),
              "Missing unchanged control rows")

    seen = set()
    slices = {"overall": body["strata"]}
    for row in body["strata"]:
        pair = tuple(row["target_pair"])
        key = (row["pooling"], pair, row["draw"], row["source"], row["category"])
        check(key in expected and key not in seen and tuple(row[k] for k in ("images", "known", "positive", "negative"))
              == expected[key], f"Invalid C2 stratum or support: {key}")
        seen.add(key)
        metrics, ranks = row["metrics"], row["kendall_tau_b"]
        check(set(metrics) == METRICS and all(finite_between(v, -1 if k in ("gap", "alternate_error_change") else 0, 1)
                                               for k, v in metrics.items()), f"Invalid stratum rates: {key}")
        for kind in ("disagreement", "common_wrong"):
            for arm, edges in (("within", EDGES[:2]), ("between", EDGES[2:])):
                check(close(metrics[f"{kind}_{arm}"], fmean(metrics[f"{kind}_{edge}"] for edge in edges)),
                      f"Inconsistent paired edges: {key}")
        check(close(metrics["gap"], metrics["disagreement_between"] - metrics["disagreement_within"]),
              f"Inconsistent gap: {key}")
        net = sum(row[label] * (metrics[f"correct_to_wrong_{label}"] - metrics[f"wrong_to_correct_{label}"])
                  for label in ("positive", "negative")) / row["known"]
        check(close(net, metrics["alternate_error_change"]), f"Inconsistent transition rates: {key}")
        check(set(ranks) == set(EDGES) and all(v is None or finite_between(v, -1, 1) for v in ranks.values()),
              f"Invalid rank diagnostics: {key}")
        slices.setdefault("pair:" + "-".join(pair), []).append(row)
        slices.setdefault(f"draw:{row['draw']}", []).append(row)
    check(seen == set(expected) and set(slices) == set(body["summaries"]), f"Incomplete C2 coverage: {model}")
    for label, rows in slices.items():
        validate_summary(body["summaries"][label], rows, label)


def decide(primary, settings):
    w, b, g = (primary[m]["interval"] for m in HEADLINE[:3])
    if any(ci["lower"] is None or ci["upper"] is None for ci in (w, b, g)):
        return "insufficient_evidence"
    floor, margin = settings["turnover_floor"], settings["equivalence_margin"]
    if w["lower"] > floor and ((g["lower"] >= -margin and g["upper"] <= margin) or g["upper"] < -margin):
        return "caption_view_robustness"
    if b["lower"] > floor and g["lower"] > margin:
        return "caption_context_portability"
    if max(w["upper"], b["upper"]) < floor:
        return "low_turnover"
    return "inconclusive"


def model_register(body, settings):
    overall = body["summaries"]["overall"]
    primary = overall["caption_mean"]
    label, qualified = max(((label, group["caption_mean"]["gap"]) for label, group in body["summaries"].items()
                            if label != "overall"), key=lambda entry: abs(entry[1]["value"] - primary["gap"]["value"]))
    ranks = {}
    for pool, edge in product(POOLINGS, EDGES):
        values = [row["kendall_tau_b"][edge] for row in body["strata"] if row["pooling"] == pool]
        defined = [v for v in values if v is not None]
        ranks.setdefault(pool, {})[edge] = {"defined": len(defined), "undefined": len(values) - len(defined),
                                           "mean": fmean(defined) if defined else None}
    return {"verdict": decide(primary, settings),
            "overall": {pool: {m: overall[pool][m] for m in HEADLINE} for pool in (*POOLINGS, "mean_minus_last")},
            "largest_slice_difference": {"slice": label, "gap": qualified},
            "kendall_tau_b_descriptive": ranks}


def build(root, plan_ref, analyses):
    marker, plan = artifact(root, plan_ref, "phase3_e46_plan", "phase3/plans/e46")
    check(plan["identity"] == fingerprint({k: v for k, v in plan.items() if k != "identity"})
          and plan["schema"] == "phase3.e46_plan.v1" and plan["experiment"] == "E46"
          and plan["confirm_excluded"] is True and plan["split"] == "SCREEN" and plan["condition"] == "image_caption"
          and plan["models"] == DEPTHS and plan["panel"] == [c for c in plan["categories"] if c in PANEL]
          and set(plan["panel"]) == PANEL and plan["poolings"] == list(POOLINGS)
          and plan["primary_pooling"] == "caption_mean" and plan["decision"] == DECISION
          and plan["inputs"]["e07_reports"] == E07_REPORTS, "Invalid E46 C1 plan")
    check(set(analyses) == set(DEPTHS) and len({ref["path"] for ref in analyses.values()}) == 2,
          "Supply two distinct model results")
    expected = groups(plan)
    models, producers, fingerprints = {}, set(), set()
    for model in DEPTHS:
        meta, body = artifact(root, analyses[model], ANALYSIS_KIND, f"phase3/results/e46/{model}", marker)
        try:
            validate_analysis(plan, plan_ref, model, meta, body, expected)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f'{analyses[model]["path"]}: {exc}') from exc
        models[model] = model_register(body, plan["decision"])
        producers.add(body["worker_sha256"])
        fingerprints.add(body["model_fingerprint"])
    check(len(producers) == 1 and len(fingerprints) == 2, "Incompatible workers or duplicate model fingerprints")
    outcomes = Counter(row["verdict"] for row in models.values())
    joint = next(iter(outcomes)) if len(outcomes) == 1 else "model_specific"
    interpretation = {
        "caption_view_robustness": "Keep asymmetric pooling portability as the lead. Caption-view robustness merits follow-up in the supported cohort.",
        "caption_context_portability": "Keep asymmetric pooling portability as the lead. The greater between-context turnover motivates a focused portability follow-up.",
        "low_turnover": "Keep asymmetric pooling portability as the lead. Park turnover as a follow-up in the supported cohort.",
        "inconclusive": "Keep asymmetric pooling portability as the lead. The turnover evidence does not prioritize a follow-up.",
        "insufficient_evidence": "Keep asymmetric pooling portability as the lead. The turnover evidence lacks a usable decision interval.",
        "model_specific": "Keep asymmetric pooling portability as the lead. Preserve model-specific turnover conclusions without a common follow-up claim.",
    }[joint]
    return marker, {"schema": SCHEMA, "experiment": "E46", "plan": plan_ref, "analyses": analyses,
                    "plan_identity": plan["identity"], "decision": plan["decision"], "models": models,
                    "joint_verdict": joint, "interpretation": interpretation, "panel": plan["panel"],
                    "cohorts": [{"targets": c["targets"], "draw": c["draw"], "images": len(c["image_ids"]),
                                 "support": {k: c["support"][k] for k in plan["panel"]}} for c in plan["cohorts"]],
                    "analysis_worker_sha256": next(iter(producers)), "confirm_excluded": True, "e46_complete": True}


def render(body):
    def format_rate(record):
        ci = record["interval"]
        bounds = ("unavailable" if ci["lower"] is None else
                  f"{ci['lower'] * 100:+.2f} to {ci['upper'] * 100:+.2f}")
        return f"{record['value'] * 100:+.2f} [{bounds}] ({ci['valid_draws']}/{ci['total_draws']})"

    lines = ["# E46 decision register", "", body["interpretation"], "",
             "Scope: paired changed-caption SCREEN cohorts in English, Hindi and Telugu, with seven category roots.",
             "Shared image labels and frozen readouts support a descriptive comparison. Caption wording and content may vary together.",
             "The image cohort is shared across models. CONFIRM stayed closed.", "",
             "Estimates in percentage points [95% interval] (valid/total bootstrap draws).",
             "Use absolute and common-wrong error alongside disagreement to interpret stability.", ""]
    for model, row in body["models"].items():
        lines.extend([f"## {model.title()} — {row['verdict'].replace('_', ' ')}", "",
                      "| Measure | Last-caption | Caption-mean | Mean minus last |",
                      "|---|---:|---:|---:|"])
        for metric in HEADLINE:
            values = [format_rate(row["overall"][pool][metric]) for pool in (*POOLINGS, "mean_minus_last")]
            lines.append("| " + " | ".join([metric.replace("_", " "), *values]) + " |")
        q = row["largest_slice_difference"]
        lines.extend(["", f"Largest slice deviation from the overall caption-mean gap: {q['slice']} "
                      f"{format_rate(q['gap'])}.", ""])
    lines.extend(["## Cohort support", "",
                  "| Target pair | Draw | Paired images | Minimum known positives / negatives across seven roots |",
                  "|---|---:|---:|---:|"])
    for c in body["cohorts"]:
        pos = min(s["positive"] for s in c["support"].values())
        neg = min(s["negative"] for s in c["support"].values())
        lines.append(f"| {'–'.join(c['targets'])} | {c['draw']} | {c['images']} | {pos} / {neg} |")
    return "\n".join(lines) + "\n"


def synthesize(root, plan_ref, analyses, storage_scope):
    marker, body = build(root, plan_ref, analyses)
    run_id = new_run_id()
    folder = publish(root, f"phase3/results/e46/synthesis/{run_id}", {
        "kind": KIND, "status": "passed", "run_id": run_id, "storage_scope": storage_scope,
        "code_commit": SUPPORT_CODE_COMMIT, "worker_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "dataset_fingerprint": marker["dataset_fingerprint"], "protocol_fingerprint": marker["protocol_fingerprint"],
        "model_fingerprint": None, "software_versions": {"python": platform.python_version()},
        "seeds": {}, "upstream_artifacts": [plan_ref, *[analyses[m] for m in DEPTHS]],
    }, {"body.json": canonical_bytes(body), "e46_review.md": render(body).encode("utf-8")})
    return {"path": (folder / MARKER).relative_to(root).as_posix(), "sha256": sha256((folder / MARKER).read_bytes()).hexdigest()}


def verify_result(root, ref):
    marker, body = artifact(root, ref, KIND, "phase3/results/e46/synthesis")
    original, expected = build(root, body["plan"], body["analyses"])
    bundle = metadata(root, ref, KIND)
    check(canonical_bytes(body) == canonical_bytes(expected)
          and all(marker[k] == original[k] for k in ("dataset_fingerprint", "protocol_fingerprint"))
          and marker["upstream_artifacts"] == [body["plan"], *[body["analyses"][m] for m in DEPTHS]]
          and payload(bundle, "e46_review.md") == render(expected).encode("utf-8"),
          "Synthesis readback disagrees with the authenticated C1/C2 inputs")
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-root", type=Path, required=True)
    parser.add_argument("--storage-scope", choices=("persistent-drive", "local-development"), default="local-development")
    commands = parser.add_subparsers(dest="task", required=True)
    create = commands.add_parser("synthesize")
    create.add_argument("--plan", type=json.loads, required=True)
    create.add_argument("--analyses", type=json.loads, required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--synthesis", type=json.loads, required=True)
    args = parser.parse_args()
    root = phase1_root(args.phase1_root)
    if args.task == "synthesize":
        ref = synthesize(root, args.plan, args.analyses, args.storage_scope)
        print(json.dumps({"status": "published", "e46_synthesis": ref}))
    else:
        body = verify_result(root, args.synthesis)
        print(render(body))
        print(json.dumps({"status": "passed", "e46_synthesis": args.synthesis, "e46_complete": True,
                          "joint_verdict": body["joint_verdict"]}))


if __name__ == "__main__":
    main()
