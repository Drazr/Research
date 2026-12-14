"""Replay one model from the frozen CONFIRM logits using the independent scorer."""

import argparse
import json
import platform
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

from src.common.data import json_bytes, run_metadata
from src.common.storage import file_sha256, phase1_root, publish
from src.postlim import p4_stage2 as scorer
from src.stage2.schema import check
from src.stage3.artifacts import Store


LANGS = scorer.LANGUAGES
POOLS = (scorer.LAST, scorer.MEAN)
HEADS = tuple((pool, lang) for pool in POOLS for lang in LANGS)
ROUTES = scorer.ROUTES
ALL_ROUTES = (*ROUTES, *((lang, lang) for lang in LANGS))
KIND = "p4_model_replay"


def load_scores(store, inputs, model, ids):
    inventory = inputs["models"][model]
    ref = inputs["scores"][model]
    release = store.json(ref, "body.json", "p3_scores")
    valid = np.asarray(inventory["estimable"])
    check(inventory["reference"] == ref and release["model"] == model and release["lock"] == inputs["lock"]
          and valid.dtype == bool and valid.shape == (8, 25) and release["valid"] == valid.tolist()
          and release["chunks"] == [c["reference"] for c in inventory["chunks"]], "Score inventory differs")
    expected = [(i, lang) for i in ids for lang in LANGS]
    records = {(r["image_id"], r["language"]): r["caption_id"]
               for r in store.rows(inputs["dataset"], "records.jsonl") if r["split"] == "CONFIRM"}
    check(set(records) == set(expected), "Frozen caption inventory differs")
    anchors = np.empty((len(expected), 2, 8, 25), dtype="<f8")
    tokens = {}
    offset = 0
    for chunk in inventory["chunks"]:
        ref = chunk["reference"]
        _, _, marker = store.marker(ref, "p3_chunk")
        block = store.json(ref, "body.json", "p3_chunk")
        rows = block["rows"]
        n = len(rows)
        check(block["model"] == model and marker["upstream_artifacts"] == [inputs["lock"], inventory["readiness"]]
              and offset == chunk["offset"] and n == chunk["rows"] and 0 < n <= len(expected) - offset,
              "Score chunk identity differs")
        shapes = {"anchors.npy": (n, 2, 8, 25),
                  "singletons.npy": (sum(len(row["unique_positions"]) for row in rows), 8, 25)}
        arrays = {}
        for name, shape in shapes.items():
            spec = chunk["payloads"][name]
            check(spec["shape"] == list(shape) and spec["dtype"] == "<f8"
                  and marker["files"][name] == spec["sha256"], "Score array manifest differs")
            arrays[name] = store.array(ref, name, "<f8", shape)
            check(not arrays[name][..., ~valid].any(), "Unestimable-head padding differs")
        anchors[offset:offset + n] = arrays["anchors.npy"]
        start = 0
        for j, row in enumerate(rows):
            key = expected[offset + j]
            size = len(row["unique_positions"])
            slots = np.asarray(row["pair_slots"])
            check((row["image_id"], row["language"]) == key and row["caption_id"] == records[key]
                  and row["eligible"] is release["eligible"][offset + j], "Score row identity differs")
            if row["eligible"]:
                check(slots.shape == (16, 2, 2) and slots.dtype.kind == "i"
                      and np.all((0 <= slots) & (slots < size)), "Singleton slot out of bounds")
                tokens[key] = (arrays["singletons.npy"][start:start + size], slots)
            else:
                check(size == 0 and not slots.size, "Ineligible row contains token slots")
            start += size
        offset += n
        print(f"{model}: verified score rows {offset}/{len(expected)}", flush=True)
    check(offset == len(expected), "Incomplete score rows")
    return anchors.reshape(len(ids), len(LANGS), 2, 8, 25), tokens, valid


def replay(ids, anchors, tokens, valid, labels, weights, indices, roots, inference, design, support, batch):
    def score(logits, target, mass, estimable):
        return scorer.auc(logits, target, mass, estimable=estimable, batch=batch)

    def summary(values):
        return scorer.summarize(values)

    def primary(values, scope):
        result = scorer.summarize(values, alpha=inference["alpha"], margin=inference["margin"],
                                  minimum=design["minimum_valid_draws"])
        if support[scope]["primary_status"] != "supported":
            result.update(lower_adjusted=None, passed=False)
        return result

    cube = {}
    for h, (head, source) in enumerate(HEADS):
        for view in POOLS:
            for target in LANGS:
                logits = anchors[:, LANGS.index(target), POOLS.index(view), h]
                cube[head, view, source, target] = np.mean([
                    score(logits[:, k], labels[:, k], weights, valid[h, k]) for k in roots
                ], axis=0)
    companion = {}
    results = {}
    for language in ("all", *LANGS):
        routes = [r for r in ROUTES if language == "all" or r[1] == language]
        panel = scorer.anchor(cube, routes)
        if language == "all":
            results = {k: primary(v, "full_anchor") for k, v in panel["primary"].items()}
        companion[language] = dict(cells={"|".join(key): dict(
            transfer=summary(a[0]), diagonal=summary(a[1]), gap=summary(a[1] - a[0]))
            for key, a in panel["cells"].items()})
        for key, field in (("forward", "last_head_mean_minus_last"), ("reverse", "mean_head_last_minus_mean"),
                           ("interaction", "last_minus_mean_head_interaction")):
            a = panel[key]
            companion[language][field] = dict(transfer=summary(a[0]), diagonal=summary(a[1]), gap_reduction=summary(a[0] - a[1]))
    print("Full-anchor replay complete", flush=True)

    h3 = None
    if support["shared_matched"]["primary_status"] == "supported":
        matched_weights = weights[:, indices]
        matched_labels = labels[indices]
        views = {}
        draws = design["token_draws"]
        for head in POOLS:
            per_route = {}
            for source, target in ALL_ROUTES:
                started = perf_counter()
                h = HEADS.index((head, source))
                pairs = [scorer.token_pair(*tokens[ids[i], target], h) for i in indices]
                later = np.stack([p[0] for p in pairs], axis=2)
                means = np.stack([p[1] for p in pairs], axis=2)
                total = np.zeros((2, len(weights)))
                for k in roots:
                    cache = {}
                    for draw in range(draws):
                        for half in range(2):
                            pair_auc = []
                            for vector in (means[draw, half, :, k], later[draw, half, :, k]):
                                key = vector.tobytes()
                                if key not in cache:
                                    cache[key] = score(vector, matched_labels[:, k], matched_weights, valid[h, k])
                                pair_auc.append(cache[key])
                            total[half] += pair_auc[0] - pair_auc[1]
                per_route[source, target] = total / (len(roots) * draws)
                print(f"H3 {head} {source}->{target} complete in {perf_counter()-started:.1f}s", flush=True)
            views[head] = {}
            for language in ("all", *LANGS):
                routes = [r for r in ROUTES if language == "all" or r[1] == language]
                tr = np.mean([per_route[r] for r in routes], axis=0)
                dg = np.mean([per_route[t, t] for _, t in routes], axis=0)
                views[head][language] = {name: dict(early=summary(a[0]), late=summary(a[1]), average=summary(a.mean(axis=0)))
                                         for name, a in (("transfer", tr), ("diagonal", dg), ("gap_reduction", tr-dg))}
                if head == scorer.LAST and language == "all":
                    results["H3"] = primary(tr.mean(axis=0), "shared_matched")
        h3 = dict(primary=results["H3"], companions=views)
    else:
        results["H3"] = primary(np.full(len(weights), np.nan), "shared_matched")
    return dict(primary=results, companions=companion, h3=h3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-root", required=True)
    parser.add_argument("--ready", type=json.loads, required=True)
    parser.add_argument("--model", choices=scorer.MODELS, required=True)
    args = parser.parse_args()
    started = perf_counter()
    protocol = json.loads((scorer.ROOT / "configs/protocol.json").read_text(encoding="utf-8"))
    store = Store(phase1_root(args.phase1_root), protocol)
    _, _, marker = store.marker(args.ready, scorer.KIND)
    store.dataset = marker["dataset_fingerprint"]
    ready = store.json(args.ready, "body.json", scorer.KIND)
    inputs = store.json(ready["inputs"], "body.json", "p4_replay_inputs")
    versions = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)
    check(ready["schema"] == "postlim.p4.scorer_ready.v1"
          and inputs["schema"] == "postlim.p4.replay_inputs.v1"
          and marker["upstream_artifacts"] == [ready["inputs"]]
          and ready["versions"] == versions and ready["batch"] == scorer.BATCH
          and ready["scorer_sha256"] == file_sha256(Path(scorer.__file__))
          and all(ready[k] == inputs[k] for k in ("lock", "cohort", "bootstrap", "support")),
          "Readiness, scorer, or runtime differs")
    plan = store.json(inputs["lock"], "body.json", "p3_lock")
    ids = plan["ids"]
    indices = ready["matched_indices"]
    check(all(plan[k] == inputs[k] for k in ("dataset", "categories", "primary", "inference", "design"))
          and len(ids) == 720 and inputs["design"]["token_draws"] == 16
          and ids == inputs["support"]["full_anchor"]["image_ids"]
          and indices == inputs["support"]["shared_matched"]["screen_indices"], "Frozen lock or cohort differs")
    mass = store.array(inputs["lock"], "bootstrap.npy", "<i2", (20000, 720))
    check(sha256(mass.tobytes()).hexdigest() == inputs["bootstrap"]["counts_sha256"] == plan["bootstrap_hash"],
          "Bootstrap digest differs")
    weights = np.concatenate((np.ones((1, len(ids)), dtype=mass.dtype), mass), axis=0)
    records = [r for r in store.rows(inputs["dataset"], "targets.jsonl") if r["split"] == "CONFIRM"]
    targets = {r["image_id"]: r["values"] for r in records}
    check(len(records) == len(targets) == len(ids) and set(targets) == set(ids), "Wrong replay target inventory")
    labels = np.array([[-1 if v is None else v for v in targets[i]] for i in ids], dtype=np.int8)
    check(labels.shape == (720, 25) and np.isin(labels, [-1, 0, 1]).all(), "Invalid replay labels")
    roots = [inputs["categories"].index(k) for k in inputs["primary"]]
    anchors, tokens, valid = load_scores(store, inputs, args.model, ids)
    check(all((ids[i], lang) in tokens for i in indices for lang in LANGS), "Shared cohort token rows missing")
    result = replay(ids, anchors, tokens, valid, labels, weights, indices, roots, inputs["inference"],
                    inputs["design"], inputs["support"], ready["batch"])
    parents = [args.ready, ready["inputs"], inputs["lock"], inputs["scores"][args.model], inputs["cohort"]]
    body = dict(schema="postlim.p4.model_replay.v1", model=args.model, ready=args.ready, inputs=ready["inputs"],
                lock=inputs["lock"], scores=inputs["scores"][args.model], cohort=inputs["cohort"],
                support=inputs["support"], bootstrap=inputs["bootstrap"], versions=versions,
                scorer_sha256=ready["scorer_sha256"], worker_sha256=file_sha256(Path(__file__)),
                diagnostics=dict(rows=anchors.shape[0]*len(LANGS), elapsed_seconds=perf_counter()-started), **result)
    meta = run_metadata(KIND, protocol, marker["code_commit"], store.dataset, "persistent-drive")
    meta.update(upstream_artifacts=parents, software_versions=versions)
    path = publish(store.root, f"postlim/p4/stage3/{args.model}/{meta['run_id']}", meta, {"body.json": json_bytes(body)})
    reader = Store(store.root, protocol)
    ref = reader.ref(path / "_COMPLETE.json")
    check(reader.json(ref, "body.json", KIND) == body
          and reader.marker(ref, KIND)[2]["upstream_artifacts"] == parents, "Replay report readback differs")
    print("P4_REPLAY =", json.dumps({"model": args.model, **ref}), flush=True)


if __name__ == "__main__":
    main()
