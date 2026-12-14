"""Verify the archived Phase 3 inputs and publish a CPU replay receipt."""

import argparse
import json
from pathlib import Path

import numpy as np

from src.common.data import json_bytes, run_metadata
from src.common.storage import file_sha256, phase1_root, publish
from src.postlim.p3_confirm import (
    HEAD_ORDER, LANGUAGES, MODELS, READY_KIND, RELEASE_KIND, ROOT, SOURCE_COMMIT,
    Store, bind, bootstrap, check, confirm_targets, read, score_release,
    summarize_scope, tokenize_draws,
)


KIND = "p4_replay_inputs"
COMPARISON = {"auroc_atol": 1e-10, "auroc_rtol": 0, "require_exact_decisions": True}


def verify_scores(store, lock, plan, model, ref, rows):
    report = score_release(store, lock, ref, model, len(plan["ids"]))
    ready_ref = plan["ready"][model]
    ready = store.json(ready_ref, "body.json", READY_KIND)
    screen = store.json(plan["screen_scores"][model], "body.json", RELEASE_KIND)
    valid = np.asarray(report["valid"])
    check(ready["model"] == screen["model"] == model
          and ready["dataset"] == plan["dataset"] and screen["readiness"] == ready_ref
          and screen["head_order"] == [list(head) for head in HEAD_ORDER]
          and valid.dtype == bool and valid.shape == (8, 25)
          and report["valid"] == screen["estimable"], f"{model}: inconsistent heads or mask")
    chunks = []
    offset = 0
    for chunk in report["chunks"]:
        _, _, marker = store.marker(chunk, "p3_chunk")
        body = store.json(chunk, "body.json", "p3_chunk")
        block = body["rows"]
        expected = rows[offset:offset + 128]
        check(body["model"] == model and marker["upstream_artifacts"] == [lock, ready_ref]
              and len(block) == len(expected) and expected, f"{model}: wrong chunk: {chunk['path']}")
        for i, (row, key) in enumerate(zip(block, expected), offset):
            check((row["image_id"], row["language"], row["caption_id"]) == key,
                  f"{model}: wrong caption identity at row {i}")
            count = row["caption_tokens"]
            check(type(count) is int and count >= 1, f"{model}: invalid token count at row {i}")
            positions, slots = tokenize_draws(key[0], count)
            check((row["unique_positions"], row["pair_slots"]) == (positions, slots)
                  and row["eligible"] is bool(slots) is report["eligible"][i],
                  f"{model}: wrong token slot or eligibility at row {i}")
        count = sum(len(row["unique_positions"]) for row in block)
        shapes = {"anchors.npy": [len(block), 2, 8, 25], "singletons.npy": [count, 8, 25]}
        chunks.append(dict(reference=chunk, offset=offset, rows=len(block), payloads={
            name: dict(shape=shape, dtype="<f8", sha256=marker["files"][name])
            for name, shape in shapes.items()
        }))
        offset += len(block)
    check(offset == len(rows), f"{model}: incomplete row coverage")
    return dict(reference=ref, readiness=ready_ref, estimable=report["valid"], chunks=chunks, rows=offset)


def preflight(store, lock, scores, cohort, synthesis):
    plan = bind(store, lock)
    dataset = plan["dataset"]
    splits = store.json(dataset, "splits.json", "stage1_dataset")
    all_ids = [image for part in splits.values() for image in part]
    ids = plan["ids"]
    check(splits == read(ROOT / "data/manifests/g9q6_split_planning_audit.json")["partitions"]
          and ids == splits["CONFIRM"] and len(ids) == 720 and len(set(all_ids)) == len(all_ids)
          and plan["categories"] == store.protocol["category_order"] and len(plan["categories"]) == 25
          and plan["primary"] == store.protocol["primary_categories"] and len(plan["primary"]) == 14,
          "Frozen CONFIRM split or categories differ")
    expected = [(image, lang) for image in ids for lang in LANGUAGES]
    records = [row for row in store.rows(dataset, "records.jsonl") if row["split"] == "CONFIRM"]
    captions = {(row["image_id"], row["language"]): row["caption_id"] for row in records}
    check(len(records) == len(captions) == len(set(captions.values())) == len(expected)
          and set(captions) == set(expected), "CONFIRM captions differ")
    rows = [(*key, captions[key]) for key in expected]
    targets = confirm_targets(store, plan)
    bootstrap(store, lock, plan)
    check(set(scores) == set(MODELS), "Expected all three score releases")
    matched = store.json(cohort, "body.json", "p3_cohort")
    indices = matched["indices"]
    check(matched["lock"] == lock and matched["scores"] == scores
          and store.marker(cohort, "p3_cohort")[2]["upstream_artifacts"] == [lock, *(scores[m] for m in MODELS)]
          and all(type(i) is int and 0 <= i < len(ids) for i in indices)
          and indices == sorted(set(indices)), "Shared cohort lineage or membership differs")
    support = {name: summarize_scope(dict(plan, screen_ids=ids), targets, scope)
               for name, scope in (("full_anchor", list(range(len(ids)))), ("shared_matched", indices))}
    check(plan["design"]["minimum_support"] == 20 and support["shared_matched"] == matched["support"]
          and all(row["primary_status"] == "supported" for row in support.values()), "Cohort support differs")
    summary = store.json(synthesis, "body.json", "p3_synthesis")
    analyses = summary["analyses"]
    check(summary["lock"] == lock and summary["cohort"] == cohort and not summary["blocked"]
          and set(analyses) == set(MODELS)
          and store.marker(synthesis, "p3_synthesis")[2]["upstream_artifacts"] == [lock, *(analyses[m] for m in MODELS)],
          "Synthesis lineage differs")
    inventories = {}
    for model in MODELS:
        analysis = store.json(analyses[model], "body.json", "p3_analysis")
        check((analysis["model"], analysis["lock"], analysis["scores"], analysis["cohort"])
              == (model, lock, scores[model], cohort)
              and store.marker(analyses[model], "p3_analysis")[2]["upstream_artifacts"] == [lock, scores[model], cohort],
              f"{model}: analysis lineage differs")
        inventories[model] = verify_scores(store, lock, plan, model, scores[model], rows)
        print(f"{model}: verified {len(rows)} score rows and chunk inventory", flush=True)
    verifier = file_sha256(Path(__file__))
    body = dict(schema="postlim.p4.replay_inputs.v1", lock=lock, dataset=dataset,
                scores=scores, cohort=cohort, models=inventories, support=support,
                bootstrap=dict(payload="bootstrap.npy", counts_sha256=plan["bootstrap_hash"], shape=[20000, 720]),
                categories=plan["categories"], primary=plan["primary"], design=plan["design"],
                inference=plan["inference"], implementation=plan["implementation"], verifier_sha256=verifier,
                comparison=COMPARISON)
    reconciliation = dict(synthesis=synthesis, analyses=analyses)
    metadata = run_metadata(KIND, store.protocol, SOURCE_COMMIT, store.dataset, "persistent-drive")
    metadata["upstream_artifacts"] = [lock, dataset, cohort, *(scores[m] for m in MODELS)]
    folder = publish(store.root, f"postlim/p4/stage1/{metadata['run_id']}", metadata,
                     {"body.json": json_bytes(body), "reconciliation.json": json_bytes(reconciliation)})
    reader = Store(store.root, store.protocol)
    ref = reader.ref(folder / "_COMPLETE.json")
    check(reader.json(ref, "body.json", KIND) == body
          and reader.json(ref, "reconciliation.json", KIND) == reconciliation,
          "Replay receipt readback differs")
    return ref


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-root", required=True)
    parser.add_argument("--settings", type=json.loads, required=True)
    args = parser.parse_args()
    store = Store(phase1_root(args.phase1_root), read(ROOT / "configs/protocol.json"))
    print("P4_INPUTS =", json.dumps(preflight(store, **args.settings)), flush=True)


if __name__ == "__main__":
    main()
