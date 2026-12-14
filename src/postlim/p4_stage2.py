"""Independent replay arithmetic and an outcome-free CPU readiness gate."""

import argparse
import json
import platform
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.special import expit

from src.common.data import json_bytes, run_metadata
from src.common.storage import file_sha256, phase1_root, publish
from src.stage3.artifacts import Store
from src.stage2.schema import check


ROOT = Path(__file__).resolve().parents[2]
MODELS = ("qwen", "gemma", "aya")
LANGUAGES = ("en", "hi", "bn", "te")
ROUTES = tuple((s, t) for t in LANGUAGES for s in LANGUAGES if s != t)
LAST, MEAN = "last_caption", "caption_mean"
BATCH = 256
KIND = "p4_scorer_ready"


def auc(logits, labels, weights, *, estimable=True, batch=BATCH):
    """All draws for one score vector, using an ascending weighted pair count."""
    result = np.full(len(weights), np.nan)
    if not estimable:
        return result
    known = np.flatnonzero(labels >= 0)
    scores = expit(np.asarray(logits, dtype=np.float64)[known])
    check(np.isfinite(logits[known]).all(), "Nonfinite known-cell logit")
    order = np.argsort(scores, kind="stable")
    row_ids = known[order]
    if not len(row_ids):
        return result
    boundaries = np.r_[0, 1 + np.flatnonzero(scores[order][1:] != scores[order][:-1])]
    positive = labels[row_ids] == 1
    for off in range(0, len(weights), batch):
        block = weights[off:off + batch, row_ids]
        pos = np.add.reduceat(block * positive, boundaries, axis=1, dtype=np.int64)
        neg = np.add.reduceat(block * ~positive, boundaries, axis=1, dtype=np.int64)
        below = np.cumsum(neg, axis=1) - neg
        numerator = (pos * (2 * below + neg)).sum(axis=1)
        denominator = 2 * pos.sum(axis=1) * neg.sum(axis=1)
        out = result[off:off + len(block)]
        np.divide(numerator, denominator, out=out, where=denominator > 0)
    return result


def anchor(cube, routes=ROUTES):
    """Cube keys are trained pool, scored pool, source language, target language."""
    cells = {(head, pool): np.stack([
        np.mean([cube[head, pool, s, t] for s, t in routes], axis=0),
        np.mean([cube[head, pool, t, t] for _, t in routes], axis=0),
    ]) for head in (LAST, MEAN) for pool in (LAST, MEAN)}
    forward = cells[LAST, MEAN] - cells[LAST, LAST]
    reverse = cells[MEAN, LAST] - cells[MEAN, MEAN]
    interaction = forward + reverse
    common = np.isfinite(interaction).all(axis=0)
    return dict(cells=cells, forward=forward, reverse=reverse, interaction=interaction,
                primary={"H1": forward[0],
                         "H2_transfer": np.where(common, -interaction[0], np.nan),
                         "H2_gap": np.where(common, interaction[0] - interaction[1], np.nan)})


def token_pair(logits, slots, head):
    pair = np.asarray(logits, dtype=np.float64)[slots, head]
    return pair[..., 1, :], np.mean(pair, axis=-2)


def summarize(values, *, alpha=None, minimum=19000, margin=.015):
    point = float(values[0]) if np.isfinite(values[0]) else None
    draws = values[1:]
    finite = draws[np.isfinite(draws)]
    low, high = (np.quantile(finite, [.025, .975], method="linear") if len(finite) else (None, None))
    result = dict(estimate=point, lower=None if low is None else float(low),
                  upper=None if high is None else float(high), valid_draws=len(finite), total_draws=len(draws))
    if alpha is not None:
        bound = float(np.quantile(finite, alpha, method="linear")) if point is not None and len(finite) >= minimum else None
        result.update(lower_adjusted=bound, passed=bound is not None and bound > margin)
    return result


def family_decisions(models):
    result = {}
    for name, components in (("H1", ("H1",)), ("H2", ("H2_transfer", "H2_gap")), ("H3", ("H3",))):
        entries = [models.get(model, {}).get(key) for model in MODELS for key in components]
        if any(entry is None or entry["lower_adjusted"] is None for entry in entries):
            result[name] = "unresolved"
        else:
            result[name] = "confirmed" if all(entry["passed"] for entry in entries) else "did_not_meet_threshold"
    return result


def fixture_checks():
    scores = np.array([1., 1., 0., 1000., 999., -5.])
    labels = np.array([1, 0, 0, 1, 0, -1])
    weights = np.array([[1, 1, 1, 1, 1, 1], [2, 3, 1, 0, 2, 9], [0, 1, 1, 0, 1, 1]])
    np.testing.assert_allclose(auc(scores, labels, weights, batch=1), [4/6, 2.5/6, np.nan])
    p = expit(scores)
    oracle = []
    for w in weights:
        pairs = [(w[i] * w[j], (float(p[i] > p[j]) + .5 * float(p[i] == p[j])))
                 for i in np.flatnonzero(labels == 1) for j in np.flatnonzero(labels == 0)]
        den = sum(m for m, _ in pairs)
        oracle.append(sum(m * credit for m, credit in pairs) / den if den else np.nan)
    np.testing.assert_allclose(auc(scores, labels, weights), oracle, rtol=0, atol=1e-15)
    check(np.isnan(auc(scores, labels, weights, estimable=False)).all(), "Unsupported head fixture failed")
    check(np.isnan(np.mean([auc(scores, labels, weights), auc(scores, labels, weights, estimable=False)], axis=0)).all(),
          "Fixed macro fixture failed")
    cube = {(h, p, s, t): np.array([v, v, np.nan if h == MEAN and s == t else v])
            for h, p, tr, diag in ((LAST, LAST, .5, .6), (LAST, MEAN, .6, .61),
                                    (MEAN, LAST, .4, .5), (MEAN, MEAN, .6, .8))
            for s in LANGUAGES for t in LANGUAGES for v in [diag if s == t else tr]}
    primary = anchor(cube)["primary"]
    np.testing.assert_allclose([primary[k][0] for k in ("H1", "H2_transfer", "H2_gap")], [.1, .1, .19])
    check(np.isnan(primary["H2_gap"][-1]) and np.isnan(primary["H2_transfer"][-1]), "H2 common draws failed")
    later, mean = token_pair(np.array([[[8.]], [[0.]]]), np.array([[0, 1]]), 0)
    np.testing.assert_array_equal(later, [[0.]])
    np.testing.assert_array_equal(mean, [[4.]])
    pair_logits = np.array([[[4.]], [[0.]], [[1.]], [[2.]]])
    pair_slots = np.array([[0, 1], [2, 3]])
    later, mean = token_pair(pair_logits, pair_slots, 0)
    unit = np.ones((1, 2), dtype=int)
    np.testing.assert_array_equal(auc(mean[:, 0], np.array([1, 0]), unit), [1.])
    np.testing.assert_array_equal(auc(later[:, 0], np.array([1, 0]), unit), [0.])
    check(summarize(np.array([.1, .015, .015]), alpha=.05 / 3, minimum=2)["passed"] is False,
          "Strict threshold fixture failed")
    check(summarize(np.array([.1, 0., 1.]))["lower"] == .025, "Linear percentile fixture failed")
    comp = {key: summarize(value, alpha=.05 / 3, minimum=1) for key, value in primary.items()}
    comp["H3"] = summarize(np.array([1., 1.]), alpha=.05 / 3, minimum=1)
    check(set(family_decisions(dict.fromkeys(MODELS, comp)).values()) == {"confirmed"}, "Decision fixture failed")
    return ["weighted_pair_oracle", "mask_and_fixed_macro", "crossed_heads_and_paired_draws",
            "paired_token_arithmetic", "quantiles_thresholds_and_joint_decisions"]


def cohort_check(store, inputs):
    lock = inputs["lock"]
    plan = store.json(lock, "body.json", "p3_lock")
    ids = plan["ids"]
    mass = store.array(lock, "bootstrap.npy", "<i2", (20000, 720))
    check(sha256(mass.tobytes()).hexdigest() == inputs["bootstrap"]["counts_sha256"] == plan["bootstrap_hash"]
          and np.all(mass >= 0) and np.all(mass.sum(axis=1) == len(ids)), "Bootstrap differs")
    check(plan["design"]["minimum_caption_tokens"] == 4, "Wrong minimum caption length")
    matched = np.ones(len(ids), dtype=bool)
    expected = [(image, lang) for image in ids for lang in LANGUAGES]
    for model in MODELS:
        records = []
        for chunk in inputs["models"][model]["chunks"]:
            ref = chunk["reference"]
            body = store.json(ref, "body.json", "p3_chunk")
            _, _, marker = store.marker(ref, "p3_chunk")
            check(body["model"] == model and all(marker["files"].get(name) == spec["sha256"]
                  for name, spec in chunk["payloads"].items()), f"{model}: inventory differs")
            records.extend(body["rows"])
        check([(r["image_id"], r["language"]) for r in records] == expected, f"{model}: caption order differs")
        matched &= np.array([r["caption_tokens"] >= 4 for r in records]).reshape(-1, len(LANGUAGES)).all(axis=1)
    indices = np.flatnonzero(matched).tolist()
    cohort = store.json(inputs["cohort"], "body.json", "p3_cohort")
    check(indices == cohort["indices"] == inputs["support"]["shared_matched"]["screen_indices"], "H3 mask differs")
    targets = {r["image_id"]: r["values"] for r in store.rows(inputs["dataset"], "targets.jsonl") if r["split"] == "CONFIRM"}
    for name, selection in (("full_anchor", list(range(len(ids)))), ("shared_matched", indices)):
        images = [ids[i] for i in selection]
        values = np.array([[-1 if x is None else x for x in targets[i]] for i in images])
        counts = {category: dict(positive=int((column == 1).sum()), negative=int((column == 0).sum()),
                                 unknown=int((column == -1).sum()))
                  for category, column in zip(inputs["categories"], values.T)}
        previous = inputs["support"][name]
        check(images == previous["image_ids"] and counts == previous["support"]
              and all(min(counts[k]["positive"], counts[k]["negative"]) >= 20 for k in inputs["primary"]),
              f"{name}: support differs")
        if name == "shared_matched":
            check(previous == cohort["support"], "Published H3 support differs")
    return indices, mass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-root")
    parser.add_argument("--inputs", type=json.loads)
    parser.add_argument("--fixtures-only", action="store_true")
    args = parser.parse_args()
    fixtures = fixture_checks()
    print("P4 fixtures passed:", ", ".join(fixtures), flush=True)
    if args.fixtures_only:
        return
    check(args.phase1_root and args.inputs, "Pass the Drive root and Stage 1 receipt")
    protocol = json.loads((ROOT / "configs/protocol.json").read_text(encoding="utf-8"))
    store = Store(phase1_root(args.phase1_root), protocol)
    _, _, marker = store.marker(args.inputs, "p4_replay_inputs")
    store.dataset = marker["dataset_fingerprint"]
    inputs = store.json(args.inputs, "body.json", "p4_replay_inputs")
    check(inputs["schema"] == "postlim.p4.replay_inputs.v1", "Wrong P4 input schema")
    indices, mass = cohort_check(store, inputs)
    # Time one representative synthetic score vector against the production-size draws.
    rng = np.random.default_rng(0)
    scores, labels = rng.normal(size=720), rng.integers(0, 2, size=720)
    start = perf_counter()
    result = auc(scores, labels, mass)
    check(np.isfinite(result).all(), "Synthetic timing fixture failed")
    profile = dict(seconds=perf_counter() - start, vectors=1, images=720, draws=len(mass))
    if platform.system() == "Linux":
        import resource
        profile["process_peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    versions = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)
    receipt = dict(schema="postlim.p4.scorer_ready.v1", inputs=args.inputs, lock=inputs["lock"],
                   cohort=inputs["cohort"], matched_indices=indices, support=inputs["support"],
                   bootstrap=inputs["bootstrap"], scorer_sha256=file_sha256(Path(__file__)),
                   versions=versions, fixtures=fixtures, batch=BATCH, synthetic_profile=profile)
    metadata = run_metadata(KIND, protocol, marker["code_commit"], store.dataset, "persistent-drive")
    metadata.update(upstream_artifacts=[args.inputs], software_versions=versions)
    folder = publish(store.root, f"postlim/p4/stage2/{metadata['run_id']}", metadata, {"body.json": json_bytes(receipt)})
    reader = Store(store.root, protocol)
    ref = reader.ref(folder / "_COMPLETE.json")
    check(reader.json(ref, "body.json", KIND) == receipt, "Stage 2 publication readback differs")
    print("P4_READY =", json.dumps(ref), flush=True)


if __name__ == "__main__":
    main()
