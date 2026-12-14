"""C2 analysis of fixed-head decision turnover on paired SCREEN caption views."""
import argparse
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np
import scipy
from scipy.special import expit
from scipy.stats import kendalltau

from src.common.contracts import canonical_bytes, fingerprint, require_sha256
from src.common.storage import MARKER, new_run_id, phase1_root, publish
from src.phase3.prepare_e46 import (
    DEPTHS, DRAWS, E07_REPORTS, LANGUAGES, PANEL, POOLINGS, SUPPORT_CODE_COMMIT, TARGETS,
    bind_cohorts, check, metadata, payload,
)


EDGES = {"within_a": (0, 1), "within_b": (2, 3), "between_0": (0, 2), "between_k": (1, 3)}
KIND = "phase3_e46_analysis"
SCHEMA = "phase3.e46_analysis.v1"
DECISION = {"presence_threshold": 0.5, "turnover_floor": 0.05, "equivalence_margin": 0.03}


def array(artifact, name, dtype, shape):
    result = np.load(BytesIO(payload(artifact, name)), allow_pickle=False)
    check(isinstance(result, np.ndarray) and result.dtype == np.dtype(dtype) and result.shape == shape,
          f"Wrong {name} dtype or shape: {artifact[0]}")
    return result


def bootstrap_counts(draws):
    size = draws.shape[1]
    check(np.all((0 <= draws) & (draws < size)), "Bootstrap image index out of range")
    counts = np.zeros(draws.shape, dtype=np.float64)
    np.add.at(counts, (np.arange(len(draws))[:, None], draws), 1)
    return counts


def interval(draws):
    valid = draws[np.isfinite(draws)]
    bounds = np.quantile(valid, [0.025, 0.975], method="linear").tolist() if len(valid) else [None, None]
    return dict(lower=bounds[0], upper=bounds[1], valid_draws=len(valid), total_draws=len(draws))


def reconstruct(anchor, changed, row_map, selected, screen_ids, n_changed):
    """Rebuild a draw in SCREEN order and verify its unaffecteds against the anchor."""
    count = len(screen_ids)
    check(set(row_map) == set(selected), "Changed-view rows disagree with E07 caption audit")
    positions, indices = [], []
    for key, row in row_map.items():
        position, index = int(key), row["changed_view_index"]
        check(0 <= position < count and str(position) == key and type(index) is int and 0 <= index < n_changed
              and row["image_id"] == screen_ids[position]
              and (row["caption_id"], row["caption_text_sha256"]) == selected[key], "Invalid E07 changed row")
        positions.append(position)
        indices.append(index)
    result = anchor.copy()
    result[:, positions, :] = changed[:, indices, :]
    unchanged = np.ones(count, dtype=bool)
    unchanged[positions] = False
    baseline, reused = anchor[:, unchanged, :], result[:, unchanged, :]
    check(np.array_equal(reused, baseline) and np.array_equal(expit(reused) >= .5, expit(baseline) >= .5),
          "Unchanged-view parity failed")
    return result, int(unchanged.sum())


def load_views(get, plan, stage4, audit_views, model, pool, lang):
    refs = plan["blocks"][model][pool][lang]
    pred = get(refs["changed"], "phase2_prediction_block")
    baseline = get(refs["draw0"], "stage4_prediction_block")
    p = json.loads(payload(pred, "body.json"))
    a = json.loads(payload(baseline, "body.json"))
    ids, categories = plan["screen_ids"], plan["categories"]
    for key, value in {
        "schema": "phase2.prediction.v1", "experiment": "E07", "confirm_excluded": True,
        "model": model, "midpoint_depth": DEPTHS[model], "condition": "image_caption",
        "pooling": pool, "target_language": lang, "split": "SCREEN",
        "category_order": categories, "screen_ids_sha256": fingerprint(ids), "n_screen_images": len(ids),
        "n_categories": len(categories), "plan": plan["inputs"]["phase2_plan"],
        "e07_audit_ref": plan["inputs"]["e07_audit"], "draw0_block_ref": refs["draw0"],
        "e07_verdict": "passed_restricted",
    }.items():
        check(p[key] == value, f"Incompatible E07 {key}")
    check(pred[1]["model_fingerprint"] == refs["model_fingerprint"]
          and p["draw0_self_check"]["passed"] is True and p["draw0_self_check"]["max_abs_diff"] == 0.,
          "Incompatible model or E07 reference parity")
    check(a["schema"] == "stage4.prediction.v1" and a["plan"] == plan["inputs"]["stage4_plan"]
          and a["plan_identity"] == stage4["identity"] and a["block"]["split"] == "SCREEN"
          and a["block"] == stage4["blocks"][a["block_id"]], "Wrong draw-0 prediction block")
    # Neither the anchor row order nor the source order is assumed to be canonical.
    pos = {row["image_id"]: i for i, row in enumerate(a["rows"])}
    check(len(pos) == len(a["rows"]) == len(ids) and set(pos) == set(ids), "Invalid draw-0 image rows")
    for iid in ids:
        row = a["rows"][pos[iid]]
        check(row["split"] == "SCREEN" and row["language"] == lang
              and all(row["caption_id"] == audit_views[iid, lang, draw]["draw0_caption_id"] for draw in DRAWS),
              "Wrong draw-0 caption identity")
    p_routes = {r["source_language"]: r for r in p["routes"]}
    a_routes = {r["source_group"]: i for i, r in enumerate(a["block"]["routes"])}
    check(set(p_routes) == set(LANGUAGES) and len(p["routes"]) == len(a["block"]["routes"]) == len(LANGUAGES)
          and len(a_routes) == len(LANGUAGES), "Wrong prediction route inventory")
    p_slots, a_slots = [], []
    for source in LANGUAGES:
        route = p_routes[source]
        system = route["source_system_ref"]
        group = system["group_id"]
        ordinary = stage4["ordinary"][group]
        slot = a_routes[group]
        check(all(system[k] == ordinary[k] for k in ("selection", "candidate", "C"))
              and a["provenance"]["sources"][slot] == ordinary, "Wrong frozen source head")
        p_slots.append(route["row_index"])
        a_slots.append(slot)
    check(set(p_slots) == set(a_slots) == set(range(len(LANGUAGES))), "Duplicate or invalid source slot")
    check(p["source_languages"] == [source for _, source in sorted(zip(p_slots, LANGUAGES))],
          "E07 source axis mismatch")
    n_changed = p["n_changed_views"]
    check(type(n_changed) is int and 0 <= n_changed <= len(ids) * len(DRAWS), "Invalid changed-view count")
    shape = (len(LANGUAGES), len(categories))
    av = array(baseline, "estimable.npy", "|b1", shape)[a_slots]
    pv = array(pred, "estimable.npy", "|b1", shape)[p_slots]
    check(np.array_equal(av, pv), "E07 and anchor estimability differ")
    anchor = array(baseline, "logits.npy", "<f8", (shape[0], len(ids), shape[1]))[a_slots][:, [pos[i] for i in ids], :]
    changed = array(pred, "logits.npy", "<f8", (shape[0], n_changed, shape[1]))[p_slots]
    check(np.isfinite(anchor).all() and np.isfinite(changed).all(), "Nonfinite logits")
    canonical = {}
    for iid, draw in product(ids, DRAWS):
        view = audit_views[iid, lang, draw]
        canonical.setdefault((iid, view["selected_text_sha256"]), view["selected_caption_id"])
    result, unchanged_counts = {0: anchor}, {}
    index_views = {}
    for draw in DRAWS:
        selected = {}
        for i, iid in enumerate(ids):
            view = audit_views[iid, lang, draw]
            if view["bucket"] == "changed_text_vs_draw0":
                digest = view["selected_text_sha256"]
                selected[str(i)] = (canonical[iid, digest], digest)
        mapping = p["draw_indices"][f"draw_{draw}"]["changed_row_map"]
        result[draw], unchanged_counts[str(draw)] = reconstruct(anchor, changed, mapping, selected, ids, n_changed)
        for key, row in mapping.items():
            view_key = (key, *selected[key])
            check(index_views.setdefault(row["changed_view_index"], view_key) == view_key,
                  "Inconsistent changed-view index between draws")
    check(set(index_views) == set(range(n_changed)) and len(set(index_views.values())) == n_changed,
          "Incomplete or duplicated changed-view inventory")
    return result, av, unchanged_counts


def rates(values, valid, weights):
    denominators = weights @ valid.astype(np.float64)
    numerators = weights @ np.where(valid, values, 0.)
    return np.divide(numerators, denominators, out=np.full_like(numerators, np.nan), where=denominators > 0)


def measure(logits, y, weights):
    """Return one point estimate followed by paired draws for each metric."""
    d = expit(logits) >= 0.5
    wrong = d != y[:, None]
    columns = {}
    for edge, (a, b) in EDGES.items():
        columns[f"disagreement_{edge}"] = d[:, a] != d[:, b]
        columns[f"common_wrong_{edge}"] = wrong[:, a] & wrong[:, b]
    columns["error"] = wrong.mean(axis=1)
    columns["alternate_error_change"] = wrong[:, [1, 3]].mean(axis=1) - wrong[:, [0, 2]].mean(axis=1)
    wrongward = (~wrong[:, [0, 2]] & wrong[:, [1, 3]]).mean(axis=1)
    rightward = (wrong[:, [0, 2]] & ~wrong[:, [1, 3]]).mean(axis=1)
    keys = list(columns)
    values = np.stack(list(columns.values()), axis=1)
    estimates = dict(zip(keys, rates(values, np.ones_like(values, dtype=bool), weights).T))
    for label, keep in (("positive", y), ("negative", ~y)):
        flips = np.stack((wrongward, rightward), axis=1)
        result = rates(flips, np.broadcast_to(keep[:, None], flips.shape), weights)
        estimates[f"correct_to_wrong_{label}"], estimates[f"wrong_to_correct_{label}"] = result.T
    for arm, edges in (("within", ("within_a", "within_b")), ("between", ("between_0", "between_k"))):
        for metric in ("disagreement", "common_wrong"):
            estimates[f"{metric}_{arm}"] = np.mean([estimates[f"{metric}_{e}"] for e in edges], axis=0)
    estimates["gap"] = estimates["disagreement_between"] - estimates["disagreement_within"]
    positive = weights @ y.astype(np.float64)
    total = weights.sum(axis=1)
    net = weights @ (wrongward - rightward)
    check(np.allclose(estimates["alternate_error_change"][total > 0],
                      (net[total > 0] / total[total > 0]), atol=1e-14, rtol=0), "Transition accounting mismatch")
    point_pos = positive[0] / total[0]
    expected = (point_pos * (estimates["correct_to_wrong_positive"][0] - estimates["wrong_to_correct_positive"][0])
                + (1. - point_pos) * (estimates["correct_to_wrong_negative"][0] - estimates["wrong_to_correct_negative"][0]))
    check(np.isclose(expected, estimates["alternate_error_change"][0], atol=1e-14, rtol=0),
          "Class-stratified transition accounting mismatch")
    rank = {}
    for edge, (a, b) in EDGES.items():
        value = kendalltau(logits[:, a], logits[:, b], variant="b").statistic
        rank[edge] = float(value) if np.isfinite(value) else None
    return estimates, rank


def estimate_record(values):
    return {k: {"value": float(v[0]), "interval": interval(v[1:])} for k, v in values.items()}


def summarize(by_pool):
    """Average complete strata per resample, then take paired pool differences."""
    template = by_pool[POOLINGS[0]]
    check(set(template) == set(by_pool[POOLINGS[1]]) and len(template) == 84, "Incomplete E46 stratum grid")
    views = {"overall": list(template)}
    for key in template:
        pair, draw, _, _ = key
        for name in ("pair:" + "-".join(pair), f"draw:{draw}"):
            views.setdefault(name, []).append(key)
    summaries = {}
    for name, keys in views.items():
        per_pool = {}
        for pool in POOLINGS:
            per_pool[pool] = {metric: np.mean([by_pool[pool][key][metric] for key in keys], axis=0)
                              for metric in template[keys[0]]}
        delta = {metric: per_pool["caption_mean"][metric] - per_pool["last_caption"][metric]
                 for metric in per_pool["caption_mean"]}
        summaries[name] = {"strata_per_pool": len(keys),
                           **{pool: estimate_record(values) for pool, values in per_pool.items()},
                           "mean_minus_last": estimate_record(delta)}
    return summaries


def run(root, plan_ref, model, worker_hash, storage_scope, resume=None):
    bound_plan = metadata(root, plan_ref, "phase3_e46_plan")
    plan = json.loads(payload(bound_plan, "body.json"))
    identity = plan["identity"]
    check(identity == fingerprint({k: v for k, v in plan.items() if k != "identity"})
          and plan["schema"] == "phase3.e46_plan.v1" and plan["experiment"] == "E46"
          and plan["confirm_excluded"] is True and plan["split"] == "SCREEN"
          and plan["condition"] == "image_caption" and plan["models"] == DEPTHS
          and plan["poolings"] == list(POOLINGS) and plan["primary_pooling"] == "caption_mean"
          and plan["decision"] == DECISION and plan["inputs"]["e07_reports"] == E07_REPORTS
          and model in DEPTHS, "Incompatible C1 plan")
    dataset_id = bound_plan[1]["dataset_fingerprint"]
    protocol_id = bound_plan[1]["protocol_fingerprint"]
    model_ids = {entry["model_fingerprint"] for pool in POOLINGS for entry in plan["blocks"][model][pool].values()}
    check(len(model_ids) == 1, "Mixed model fingerprints in plan")
    model_id = next(iter(model_ids))
    require_sha256(model_id)
    inputs_read = []

    def get(ref, kind):
        artifact = metadata(root, ref, kind)
        marker = artifact[1]
        check(marker["dataset_fingerprint"] == dataset_id and marker["protocol_fingerprint"] == protocol_id,
              f"Dataset/protocol mismatch: {ref['path']}")
        inputs_read.append(ref)
        return artifact

    def read_result(ref):
        body = json.loads(payload(get(ref, KIND), "body.json"))
        check(body["schema"] == SCHEMA and body["plan"] == plan_ref and body["plan_identity"] == identity
              and body["model"] == model and body["worker_sha256"] == worker_hash
              and body["model_fingerprint"] == model_id and body["confirm_excluded"] is True
              and body["e46_complete"] is False and len(body["strata"]) == 168,
              "Incompatible completed E46 result")
        return ref

    if resume is not None:
        return read_result(resume)

    refs = plan["inputs"]
    stage4_artifact = get(refs["stage4_plan"], "stage4_plan")
    stage4 = json.loads(payload(stage4_artifact, "body.json"))
    check(stage4["schema"] == "stage4.plan.v1" and stage4["screen_ids"] == plan["screen_ids"]
          and stage4["categories"] == plan["categories"], "Incorrect Stage 4 SCREEN identity")
    dataset = get(refs["dataset"], "stage1_dataset")
    targets = {}
    for line in payload(dataset, "targets.jsonl").splitlines():
        row = json.loads(line)
        if row["split"] == "SCREEN":
            iid, values = row["image_id"], row["values"]
            check(iid not in targets and len(values) == 25 and set(values) <= {0, 1, None}, "Invalid SCREEN target")
            targets[iid] = values
    audit = get(refs["e07_audit"], "phase2_e07_audit")
    audit_body = json.loads(payload(audit, "body.json"))
    check(audit_body["dataset_ref"] == refs["dataset"] and audit_body["confirm_excluded"] is True
          and audit_body["verdict"] == "passed_restricted" and audit_body["draw0_verified"] is True,
          "Incorrect E07 audit identity")
    resolutions = map(json.loads, payload(audit, "draw_resolutions.jsonl").splitlines())
    ids, cats = plan["screen_ids"], plan["categories"]
    cohorts, audit_views = bind_cohorts(ids, cats, stage4["primary"], targets, resolutions)
    check(cohorts == plan["cohorts"] and plan["panel"] == [c for c in cats if c in PANEL]
          and targets["6a20677eee04fd08"][cats.index("plant.n.02")] is None, "C1 support or label mask changed")
    boot = plan["bootstrap"]
    check(boot["shape"] == [2000, 360] and stage4_artifact[1]["files"]["bootstrap.npy"] == boot["file_sha256"],
          "Wrong bootstrap file identity")
    draws = array(stage4_artifact, "bootstrap.npy", "<i8", (2000, 360))
    check(sha256(draws.tobytes()).hexdigest() == boot["sha256"], "Wrong bootstrap raw-array identity")
    weights = np.vstack((np.ones(len(ids)), bootstrap_counts(draws)))
    positions = {iid: i for i, iid in enumerate(ids)}
    results, strata, controls = {}, [], {}
    for pool in POOLINGS:
        views, estimable = {}, {}
        controls[pool] = {}
        check(set(plan["blocks"][model][pool]) == set(TARGETS), "Wrong target inventory")
        for lang in TARGETS:
            pair_ref = plan["blocks"][model][pool][lang]
            try:
                views[lang], estimable[lang], controls[pool][lang] = load_views(
                    get, plan, stage4, audit_views, model, pool, lang)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{model}/{pool}/{lang} prediction pair {pair_ref}: {exc}") from exc
            print(json.dumps({"event": "e46_prediction_verified", "model": model, "pooling": pool, "target": lang}),
                  flush=True)
        results[pool] = {}
        for cohort in cohorts:
            a, b = pair = tuple(cohort["targets"])
            draw = cohort["draw"]
            for source, category in product(cohort["sources"], plan["panel"]):
                source_i, j = LANGUAGES.index(source), cats.index(category)
                check(estimable[a][source_i, j] and estimable[b][source_i, j],
                      f"Unestimable required E46 cell: {model}/{pool}/{source}/{pair}/{category}")
                known_ids = [iid for iid in cohort["image_ids"] if targets[iid][j] is not None]
                rows = [positions[iid] for iid in known_ids]
                y = np.array([targets[iid][j] for iid in known_ids], dtype=bool)
                support = cohort["support"][category]
                check(int(y.sum()) == support["positive"] and int((~y).sum()) == support["negative"],
                      "Support differs from C1")
                logits = np.column_stack([views[t][k][source_i, rows, j] for t, k in ((a, 0), (a, draw), (b, 0), (b, draw))])
                estimates, rank = measure(logits, y, weights[:, rows])
                key = (pair, draw, source, category)
                results[pool][key] = estimates
                strata.append({"pooling": pool, "target_pair": list(pair), "draw": draw, "source": source,
                               "category": category, "images": len(cohort["image_ids"]), "known": len(rows),
                               **support, "metrics": {k: float(v[0]) for k, v in estimates.items()}, "kendall_tau_b": rank})
    summaries = summarize(results)
    check(len(strata) == 168, "Wrong E46 result count")
    deps = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}
    body = {"schema": SCHEMA, "experiment": "E46", "plan": plan_ref, "plan_identity": identity,
            "model": model, "model_fingerprint": model_id, "midpoint_depth": DEPTHS[model],
            "condition": plan["condition"], "split": plan["split"], "worker_sha256": worker_hash,
            "software_versions": deps, "inputs": inputs_read, "panel": plan["panel"],
            "poolings": list(POOLINGS), "primary_pooling": plan["primary_pooling"], "decision": DECISION,
            "bootstrap": boot, "checks": {"unchanged_views": controls, "passed": True},
            "strata": strata, "summaries": summaries, "confirm_excluded": True, "e46_complete": False}
    run_id = new_run_id()
    folder = publish(root, f"phase3/results/e46/{model}/{run_id}", {
        "kind": KIND, "status": "passed", "run_id": run_id, "storage_scope": storage_scope,
        "code_commit": SUPPORT_CODE_COMMIT, "worker_sha256": worker_hash, "protocol_fingerprint": protocol_id,
        "dataset_fingerprint": dataset_id, "model_fingerprint": model_id, "software_versions": deps,
        "seeds": {"bootstrap": 2026111804}, "upstream_artifacts": [plan_ref, *inputs_read],
    }, {"body.json": canonical_bytes(body)})
    ref = {"path": (folder / MARKER).relative_to(root).as_posix(),
           "sha256": sha256((folder / MARKER).read_bytes()).hexdigest()}
    return read_result(ref)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-root", type=Path, required=True)
    parser.add_argument("--model", choices=DEPTHS, required=True)
    parser.add_argument("--plan", type=json.loads, required=True)
    parser.add_argument("--resume", type=json.loads)
    parser.add_argument("--storage-scope", choices=("persistent-drive", "local-development"), default="local-development")
    args = parser.parse_args()
    hashes = {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
              for name in ("run_e46.py", "prepare_e46.py")}
    ref = run(phase1_root(args.phase1_root), args.plan, args.model, fingerprint(hashes), args.storage_scope, args.resume)
    print(json.dumps({"status": "passed", "model": args.model, "e46_analysis": ref, "e46_complete": False}))


if __name__ == "__main__":
    main()
