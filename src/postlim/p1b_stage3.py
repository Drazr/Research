"""Verify P1 Part B SCREEN metadata and publish deterministic cohort locks."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from src.common.contracts import LANGUAGES, TargetRecord, fingerprint, require_sha256
from src.common.storage import phase1_root, within
from src.postlim.aya_setup import read
from src.postlim.p1b_stage1 import DESIGN, MODELS, PLAN_KIND, POOLS, READY_KIND, check, publish_body
from src.postlim.p1b_stage2 import CELLS, HEAD_ORDER, CHUNK_KIND, RELEASE_KIND, emit, existing, tokenize_draws
from src.stage3.artifacts import Store

REPO = Path(__file__).resolve().parents[2]
COHORT_KIND = "p1b_screen_cohort_lock"
LENGTH_FIELDS = ("image_id", "language", "caption_id", "caption_tokens", "eligible")


def load_plan(store, plan_ref):
    _, _, marker = store.marker(plan_ref, PLAN_KIND)
    store.dataset = marker["dataset_fingerprint"]
    plan = store.json(plan_ref, "body.json", PLAN_KIND)
    ids = plan["screen_ids"]
    protocol = store.protocol
    check(plan["schema"] == "p1b.screen_protocol.v1" and plan["dataset_fingerprint"] == store.dataset
          and plan["identity"] == fingerprint({k: v for k, v in plan.items() if k != "identity"})
          and plan["design"] == dict(DESIGN, minimum_support=protocol["minimum_positive_and_negative"]["SCREEN"])
          and plan["categories"] == protocol["category_order"] and plan["primary"] == protocol["primary_categories"]
          and ids == sorted(set(ids)) and len(ids) == protocol["split_sizes"]["SCREEN"],
          "Wrong frozen P1B plan")
    check([(r["image_id"], r["language"]) for r in plan["screen_views"]]
          == [(i, lang) for i in ids for lang in LANGUAGES], "Wrong frozen caption order")
    return plan


def load_targets_and_bootstrap(store, plan):
    ref = plan["dataset"]
    ids = plan["screen_ids"]
    splits = store.json(ref, "splits.json", "stage1_dataset")
    check(sorted(splits["SCREEN"]) == ids, "Stage 1 SCREEN order or split changed")
    targets = {}
    for row in store.rows(ref, "targets.jsonl"):
        if row["split"] != "SCREEN":
            continue
        target = TargetRecord(row["image_id"], row["split"], tuple(row["values"]))
        check(target.image_id not in targets, "Duplicate SCREEN target")
        targets[target.image_id] = target.values
    check(set(targets) == set(ids) and
          fingerprint([list(targets[i]) for i in ids]) == plan["known_targets_fingerprint"],
          "SCREEN labels or known mask changed")
    unknown = {(i, plan["categories"][k]) for i, bits in targets.items()
               for k, bit in enumerate(bits) if bit is None}
    expected = {(cell["image_id"], cell["category"]) for cell in store.protocol["invalid_cells"]
                if cell["partition"] == "SCREEN"}
    check(unknown == expected, "Unexpected SCREEN unknown cells")
    bootstrap = plan["bootstrap"]
    check(bootstrap["artifact"] == plan["stage4_plan"] and bootstrap["file"] == "bootstrap.npy",
          "Wrong bootstrap reference")
    stage4 = store.json(bootstrap["artifact"], "body.json", "stage4_plan")
    check(stage4["screen_ids"] == ids, "Bootstrap image axis changed")
    draws = store.array(bootstrap["artifact"], bootstrap["file"], "<i8",
                        (DESIGN["bootstrap_draws"], len(ids)))
    check(sha256(draws.tobytes()).hexdigest() == bootstrap["values_sha256"]
          and draws.min() >= 0 and draws.max() < len(ids), "Invalid SCREEN bootstrap")
    return targets


def declared_scores(store, folder, marker, names):
    for name in names:
        check(name in marker["files"] and within(folder, name).is_file(),
              f"Declared score payload is missing: {folder.name}/{name}")
        # Store.marker already validates the declared SHA-256 syntax.
        # Numeric payload checks belong to the Stage 4 reader.


def check_routes(store, plan, release, ready, parity, parity_images):
    routes = release["route_map"]
    check(routes == parity["routes"] and [tuple(r["cell"]) for r in routes] == list(CELLS)
          and parity["status"] == "passed" and parity["images"] == parity_images,
          "Changed anchor route map or parity receipt")
    repeats = parity["repeat_checks"]
    check({x["language"] for x in repeats if x["repeat"] is True} == set(LANGUAGES)
          and all(x["image_id"] in parity_images and x["language"] in LANGUAGES for x in repeats)
          and any(x["max_abs_pair_error"] is not None for x in repeats), "Missing repeat or affine parity evidence")
    errors = {tuple(x["cell"]): x for x in parity["cache_checks"]}
    check(len(errors) == len(parity["cache_checks"]), "Duplicate cached parity cell")
    candidates = {(r["head_pool"], b["target_pool"], r["source_language"], b["target_language"]): (b, r)
                  for b in ready["anchor_reuse_candidates"] for r in b["routes"]}
    for r in routes:
        if r["kind"] == "fresh":
            continue
        cell = tuple(r["cell"])
        check(r["kind"] == "stage4" and cell in candidates and cell in errors, "Unbound reused route")
        candidate, route = candidates[cell]
        error = errors[cell]
        check(r["reference"] == candidate["reference"] and r["rows_fingerprint"] == candidate["rows_fingerprint"]
              and r["route_id"] == route["route_id"] and error["accepted"] is True
              and 0 <= error["max_abs_logit_difference"] <= 1e-9, "Missing exact-match Stage 4 parity")
        ref = r["reference"]
        _, folder, marker = store.marker(ref, "stage4_prediction_block")
        declared_scores(store, folder, marker, ("logits.npy", "estimable.npy"))
        body = store.json(ref, "body.json", "stage4_prediction_block")
        slot = r["route_slot"]
        block = body["block"]
        check(body["plan"] == plan["stage4_plan"] and body["block_id"] == candidate["block_id"]
              and block["split"] == "SCREEN" and block["owner"] == release["model"]
              and fingerprint(body["rows"]) == r["rows_fingerprint"]
              and type(slot) is int and 0 <= slot < len(block["routes"])
              and block["routes"][slot] == {k: route[k] for k in ("route_id", "source_group")},
              "Reused anchor does not match its frozen route slot")
        head = ready["heads"][cell[0]][cell[2]]
        check(route["source_group"] == head["group"] and body["scalers"][slot] == head["scaler"]
              and body["provenance"]["sources"][slot] == {k: head[k] for k in ("selection", "candidate", "C")},
              "Reused anchor head/scaler changed")


def read_model(root, protocol, plan_ref, plan, model, readiness_ref, release_ref):
    store = Store(root, protocol, budget=32*1024**2)
    store.dataset = plan["dataset_fingerprint"]
    ready = store.json(readiness_ref, "body.json", READY_KIND)
    _, _, rm = store.marker(readiness_ref, READY_KIND)
    check(ready["schema"] == "p1b.model_readiness.v1" and ready["model"] == model
          and ready["protocol"] == plan_ref and ready["protocol_identity"] == plan["identity"]
          and ready["confirm_excluded"] is True and ready["dataset"] == plan["dataset"]
          and fingerprint(ready["checkpoint_configuration"]) == rm["model_fingerprint"]
          and set(ready["heads"]) == set(POOLS)
          and all(set(ready["heads"][p]) == set(LANGUAGES) for p in POOLS),
          "Wrong readiness lineage for " + model)
    release = store.json(release_ref, "body.json", RELEASE_KIND)
    _, _, marker = store.marker(release_ref, RELEASE_KIND)
    model_fp = fingerprint(ready["execution_identity"])
    ids = plan["screen_ids"]
    check(release["schema"] == "p1b.screen_score_release.v1" and release["model"] == model
          and release["plan"] == plan_ref and release["readiness"] == readiness_ref
          and release["model_fingerprint"] == marker["model_fingerprint"] == model_fp
          and release["screen_inventory"] == fingerprint(plan["screen_views"])
          and release["confirm_excluded"] is True and release["screen_ids"] == ids
          and release["row_count"] == len(ids) * len(LANGUAGES)
          and release["bundle_sha256"] == marker["worker_bundle_sha256"]
          and release["head_order"] == [list(x) for x in HEAD_ORDER], "Incompatible SCREEN release: " + model)
    require_sha256(release["bundle_sha256"])
    masks = release["estimable"]
    primary_idx = [plan["categories"].index(root_name) for root_name in plan["primary"]]
    check(len(masks) == 8 and all(len(mask) == 25 and all(type(v) is bool for v in mask)
             and all(mask[k] for k in primary_idx) for mask in masks), "Invalid frozen head masks")
    for mask, (pool, lang) in zip(masks, HEAD_ORDER):
        head = ready["heads"][pool][lang]
        if model == "aya":
            head_body = store.json(head["candidate"], "head.json", "postlim_aya_selected_head")
            check(head_body["pool"] == pool and head_body["language"] == lang
                  and head_body["feature_release"] == plan["aya"]["features"], "Wrong Aya head lineage")
            records = head_body["convergence"][str(float(head["C"]))]
        else:
            head_body = store.json(head["candidate"], "body.json", "stage3_candidate")
            records = head_body["records"]
            check(head_body["group_id"] == head["group"] and head_body["assignment_id"] == "true",
                  "Wrong frozen ordinary candidate")
        check(mask == [row["status"] == "fitted" for row in records], "Head mask differs from frozen fit")
        stats = head_body["scaler"] if model == "aya" else head_body["statistics"]
        check(stats == head["scaler"], "Frozen head/scaler pairing changed")

    first = sorted(ids, key=lambda i: sha256(f"p1b-parity-v1|{i}".encode()).digest())[:8]
    rest = [i for i in ids if i not in set(first)]
    batches = [first] + [rest[i:i+32] for i in range(0, len(rest), 32)]
    chunks = release["chunks"]
    check(len(chunks) == len(batches) and len({r["path"] for r in chunks}) == len(chunks)
          and chunks[0] == release["parity"], "Wrong score chunk coverage")
    base = {k: release[k] for k in ("plan", "readiness", "model", "model_fingerprint", "bundle_sha256", "screen_inventory")}
    parity = store.json(chunks[0], "body.json", CHUNK_KIND)["parity"]
    check_routes(store, plan, release, ready, parity, first)
    check(release["run_identity"] == fingerprint({"base": base, "parity": parity}), "Wrong score run identity")
    routes = release["route_map"]
    expected_upstream = [plan_ref, readiness_ref, *chunks, *[r["reference"] for r in routes if r["kind"] == "stage4"]]
    check(marker["upstream_artifacts"] == expected_upstream, "Score release upstream list changed")
    expected_fresh = [r["cell"] for r in routes if r["kind"] == "fresh"]
    caption_ids = {(r["image_id"], r["language"]): r["caption_id"] for r in plan["screen_views"]}
    lengths = {}
    for index, (ref, batch) in enumerate(zip(chunks, batches)):
        chunk = store.json(ref, "body.json", CHUNK_KIND)
        _, folder, meta = store.marker(ref, CHUNK_KIND)
        declared_scores(store, folder, meta, ("singletons.npy", "fresh_anchors.npy"))
        check(chunk["schema"] == "p1b.screen_score_chunk.v1" and chunk["chunk"] == index
              and chunk["image_ids"] == batch and chunk["fresh_cells"] == expected_fresh
              and chunk["run_identity"] == release["run_identity"]
              and all(chunk[k] == v for k, v in base.items())
              and meta["model_fingerprint"] == model_fp and meta["worker_bundle_sha256"] == release["bundle_sha256"]
              and meta["upstream_artifacts"] == [plan_ref, readiness_ref]
              and chunk["parity"] == (parity if index == 0 else None), "Wrong chunk metadata")
        keys = [(i, lang) for i in batch for lang in LANGUAGES]
        check([(row["image_id"], row["language"]) for row in chunk["rows"]] == keys,
              "Invalid chunk row order or coverage")
        for row, key in zip(chunk["rows"], keys):
            n = row["caption_tokens"]
            check(type(n) is int and n > 0 and row["caption_id"] == caption_ids[key] and key not in lengths,
                  "Invalid or duplicate score row")
            require_sha256(row["token_ids_sha256"])
            positions, slots = tokenize_draws(key[0], n)
            check(row["unique_positions"] == positions and row["pair_slots"] == slots
                  and row["eligible"] is bool(slots), "Changed position samples or eligibility")
            lengths[key] = {k: row[k] for k in LENGTH_FIELDS}
    ordered = [lengths[(i, lang)] for i in ids for lang in LANGUAGES]
    check(release["token_counts"] == ordered, "Token length inventory differs from its chunks")
    return ordered


def summarize_scope(plan, targets, indices):
    ids = plan["screen_ids"]
    images = [ids[j] for j in indices]
    support = {}
    minimum = plan["design"]["minimum_support"]
    deficits = []
    for k, name in enumerate(plan["categories"]):
        values = [targets[i][k] for i in images]
        positive, negative, unknown = values.count(1), values.count(0), values.count(None)
        support[name] = {"positive": positive, "negative": negative, "unknown": unknown}
        if name in plan["primary"] and min(positive, negative) < minimum:
            deficits.append(name)
    return {"image_ids": images, "screen_indices": indices, "image_count": len(images), "support": support,
            "primary_status": "unresolved_low_support" if deficits else "supported",
            "insufficient_primary_categories": deficits}


def build_cohorts(plan, targets, inventories):
    ids = plan["screen_ids"]
    minimum = plan["design"]["minimum_caption_tokens"]
    check(set(inventories) == set(MODELS), "Require all model SCREEN inventories")
    full = summarize_scope(plan, targets, list(range(len(ids))))
    check(full["support"] == plan["full_screen_support"], "Full anchor support changed")
    exclusions, scopes, eligible = {}, {}, {}
    expected = {(i, lang) for i in ids for lang in LANGUAGES}
    for model in MODELS:
        items = inventories[model]
        lengths = {(r["image_id"], r["language"]): r["caption_tokens"] for r in items}
        check(len(items) == len(expected) and set(lengths) == expected, "Incomplete cohort view grid")
        excluded = []
        keep = []
        for j, image in enumerate(ids):
            fail = {lang: lengths[(image, lang)] for lang in LANGUAGES if lengths[(image, lang)] < minimum}
            if fail:
                excluded.append({"image_id": image, "failing_languages": fail})
            else:
                keep.append(j)
        exclusions[model] = excluded
        eligible[model] = set(keep)
        scopes[model] = summarize_scope(plan, targets, keep)
    common = sorted(set.intersection(*eligible.values()))
    return {"full_anchor": full, "model_matched": scopes,
            "shared_matched": summarize_scope(plan, targets, common)}, exclusions


def lock(root, protocol, plan_ref, readiness_refs, release_refs):
    check(set(readiness_refs) == set(release_refs) == set(MODELS)
          and len({r["path"] for r in readiness_refs.values()}) == len(MODELS)
          and len({r["path"] for r in release_refs.values()}) == len(MODELS), "Require three distinct model references")
    store = Store(root, protocol)
    plan = load_plan(store, plan_ref)
    targets = load_targets_and_bootstrap(store, plan)

    def read_lane(model):
        result = read_model(root, protocol, plan_ref, plan, model, readiness_refs[model], release_refs[model])
        emit("p1b_inventory_verified", model=model, views=len(result))
        return result

    with ThreadPoolExecutor(max_workers=len(MODELS)) as workers:
        inventories = dict(zip(MODELS, workers.map(read_lane, MODELS)))
    scopes, exclusions = build_cohorts(plan, targets, inventories)
    body = {"schema": "p1b.screen_cohort_lock.v1", "plan": plan_ref, "protocol_identity": plan["identity"],
            "dataset": plan["dataset"], "readiness": readiness_refs, "screen_releases": release_refs,
            "categories": plan["categories"], "primary": plan["primary"],
            "known_targets_fingerprint": plan["known_targets_fingerprint"], "bootstrap": plan["bootstrap"],
            "bootstrap_method": "shared_screen_multiplicities_restricted_by_cohort",
            "eligibility": {"minimum_caption_tokens": plan["design"]["minimum_caption_tokens"],
                            "required_languages": list(LANGUAGES),
                            "minimum_support_per_known_class": plan["design"]["minimum_support"]},
            "exclusions": exclusions, "cohorts": scopes, "confirm_excluded": True}
    body["identity"] = fingerprint(body)
    area = "cache/shared/p1b-cohorts/" + body["identity"][:16]
    ref = existing(store, area)
    if ref is None:
        upstream = [plan_ref, plan["dataset"], plan["bootstrap"]["artifact"],
                    *[readiness_refs[m] for m in MODELS], *[release_refs[m] for m in MODELS]]
        ref = publish_body(root, protocol, store.dataset, area, COHORT_KIND, body, upstream)
    # New reader independent of the publication/read cache.
    reader = Store(root, protocol)
    reader.dataset = store.dataset
    check(reader.json(ref, "body.json", COHORT_KIND) == body, "Cohort readback mismatch")
    def compact(x):
        return {"images": x["image_count"], "primary_status": x["primary_status"],
                "insufficient_primary_categories": x["insufficient_primary_categories"]}
    emit("p1b_cohorts_locked", full_anchor=compact(scopes["full_anchor"]),
         model_matched={m: compact(v) for m,v in scopes["model_matched"].items()},
         shared_matched=compact(scopes["shared_matched"]))
    return ref


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phase1-root", required=True)
    cli.add_argument("--plan", required=True, type=json.loads)
    cli.add_argument("--readiness", required=True, type=json.loads)
    cli.add_argument("--screen", required=True, type=json.loads)
    args = cli.parse_args()
    ref = lock(phase1_root(args.phase1_root), read(REPO / "configs/protocol.json"),
               args.plan, args.readiness, args.screen)
    print("P1B_COHORTS =", json.dumps(ref), flush=True)


if __name__ == "__main__":
    main()
