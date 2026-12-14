"""Publish the frozen P1 Part B protocol and CPU-only per-model readiness."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import re

import numpy as np

from src.common.contracts import LANGUAGES, ModelInput, TargetRecord, fingerprint
from src.common.data import json_bytes, run_metadata
from src.common.storage import file_sha256, phase1_root, publish
from src.phase2.inputs import PHASE1_STAGE4_RELEASE, bind_phase1, midpoint_groups
from src.stage2.schema import check, plain
from src.stage3.artifacts import Store
from src.stage3.engine import choose
from src.stage3.readouts import _body, expected_rows, stats_identity
from src.postlim.aya_setup import POOLS, SOURCE_COMMIT, read
from src.stage3.data import runtime

REPO = Path(__file__).resolve().parents[2]
MODELS = ("qwen", "gemma", "aya")
AREA = "cache/shared/p1b-plans"
PLAN_KIND = "p1b_screen_protocol"
READY_KIND = "p1b_model_readiness"
AYA_FEATURES = {
    "path": "features/aya_8ce4a960e4e1_aba700bcf4f2/indexes/20261121T225310Z-3ae006b3da4d430aa074713b2487b163/_COMPLETE.json",
    "sha256": "eefed9ab5c336dc66066f2f6c7840258eac5d7ffee285c8462cfc8f6b5e90fed",
}
AYA_HEADS = {
    "path": "checkpoints/aya_3a41b7b2b33ab1f2/selections/20261121T235512Z-c5dfc8a182b94350b72de45ef1dd7368/_COMPLETE.json",
    "sha256": "bf233cbb6a15ab52251fb6fa4046e69db5bea64452cd61c064770b0957950ac9",
}
DESIGN = {
    "split": "SCREEN", "confirm_excluded": True, "condition": "image_caption", "site": "decoder_midpoint",
    "caption_draw": 0, "minimum_caption_tokens": 4, "token_draws": 16,
    "sampling_seed": "p1b-token-draw-v1", "sampling_rule": "sha256-u64-multiply-high.v1",
    "scope": ["full_anchor", "model_matched", "shared_matched"],
    "metric": "absolute_primary_macro_AUROC", "transfer_routes": 12, "bootstrap_draws": 2000,
    "minimum_valid_draws": 1900, "interval": [0.025, 0.975],
    "consequential": 0.015, "negligible": 0.005, "sampled_pair_arithmetic": "float64_mean_logit",
    "primary_tests": ["anchor_interaction_and_last_head_gain", "last_head_late_minus_early_singleton",
                      "last_head_mean_pair_minus_mean_singleton_auroc"],
}


def sample_indices(image_id, count, draw):
    """Return paired local caption-token indices in the early and late halves."""
    check(re.fullmatch("[a-f0-9]{16}", image_id) and count >= DESIGN["minimum_caption_tokens"]
          and 0 <= draw < DESIGN["token_draws"], "Invalid token draw inputs")
    half = count // 2
    first = half // 2
    local = []
    for subregion, start, size in ((0, 0, first), (1, first, half-first)):
        seed = f"{DESIGN['sampling_seed']}|{image_id}|{draw}|{subregion}"
        number = int.from_bytes(sha256(seed.encode()).digest()[:8], "big")
        local.append(start + ((number * size) >> 64))
    return {"early": local, "late": [count-half+j for j in local]}


def screen_grid(store, dataset, screen_ids, protocol, fit_targets):
    splits = store.json(dataset, "splits.json", "stage1_dataset")
    check(len(screen_ids) == len(set(screen_ids)) == protocol["split_sizes"]["SCREEN"]
          and set(screen_ids) == set(splits["SCREEN"]), "SCREEN grid does not match frozen splits")
    expected = {(image, language) for image in screen_ids for language in LANGUAGES}
    rows, targets = {}, {}
    for raw in store.rows(dataset, "records.jsonl"):
        if raw["split"] != "SCREEN":
            continue
        row = ModelInput(**raw)
        key = row.image_id, row.language
        check(key in expected and key not in rows, "Unexpected or duplicate SCREEN caption")
        rows[key] = {"image_id": row.image_id, "language": row.language, "caption_id": row.caption_id,
                     "caption_sha256": sha256(row.caption_text.encode("utf-8")).hexdigest(),
                     "image_sha256": row.image_sha256}
    for raw in store.rows(dataset, "targets.jsonl"):
        if raw["split"] != "SCREEN":
            continue
        target = TargetRecord(raw["image_id"], raw["split"], tuple(raw["values"]))
        check(target.image_id in screen_ids and target.image_id not in targets
              and list(target.values) == list(fit_targets[target.image_id]["values"]),
              "SCREEN target does not match accepted fit lineage")
        targets[target.image_id] = target.values
    check(set(rows) == expected and set(targets) == set(screen_ids), "Incomplete SCREEN grid")
    check(all(len({rows[(image, language)]["image_sha256"] for language in LANGUAGES}) == 1
              for image in screen_ids), "Image identity differs across caption languages")
    support = {}
    minimum = protocol["minimum_positive_and_negative"]["SCREEN"]
    for idx, name in enumerate(protocol["category_order"]):
        values = [targets[image][idx] for image in screen_ids]
        support[name] = {"positive": values.count(1), "negative": values.count(0), "unknown": values.count(None)}
        if name in protocol["primary_categories"]:
            check(min(values.count(1), values.count(0)) >= minimum, "Insufficient full SCREEN support: " + name)
    expected_unknown = {(cell["image_id"], protocol["category_order"].index(cell["category"]))
                        for cell in protocol["invalid_cells"] if cell["partition"] == "SCREEN"}
    check({(i, k) for i, values in targets.items() for k, v in enumerate(values) if v is None} == expected_unknown,
          "SCREEN unknown mask changed")
    ordered = [rows[(image, lang)] for image in screen_ids for lang in LANGUAGES]
    return ordered, support, fingerprint([list(targets[image]) for image in screen_ids])


def legacy_inventory(binding, model):
    plan = binding.stage4_plan
    fit, store = plan.fit, plan.store
    groups, heads = {}, {}
    for pool in POOLS:
        groups[pool] = plain(midpoint_groups(binding, model, pooling=pool))
        heads[pool] = {}
        for lang, gid in groups[pool].items():
            ordinary = plain(plan["ordinary"][gid])
            selection, _ = _body(fit, ordinary["selection"], "selection", store)
            body, _ = _body(fit, ordinary["candidate"], "candidate", store)
            check(selection["assignment_id"] == body["assignment_id"] == "true"
                  and selection["group_id"] == body["group_id"] == gid
                  and selection["selected"] == ordinary["candidate"]
                  and ordinary["C"] == body["C"] == selection["selected_C"] == choose(selection["scores"]),
                  "Wrong frozen selection lineage")
            source_rows = expected_rows(fit, gid, "FIT", store)
            check(body["fit_rows"] == fingerprint(source_rows), "Selected head source rows changed")
            heads[pool][lang] = dict(ordinary, group=gid, scaler=body["statistics"],
                                    stats_identity=stats_identity(fit, gid, source_rows),
                                    width=fit["groups"][gid]["dimension"])
    by_gid = {gid: (pool, lang) for pool, per_lang in groups.items() for lang, gid in per_lang.items()}
    anchors = []
    for bid, block in plan["blocks"].items():
        if block["owner"] != model or block["split"] != "SCREEN" or block["target_group"] not in by_gid:
            continue
        reference = binding.stage4_release["predictions"].get(bid)
        if reference is None:
            continue
        pool, lang = by_gid[block["target_group"]]
        targets = expected_rows(fit, block["target_group"], "SCREEN", store)
        routes = [dict(plain(route), head_pool=by_gid[route["source_group"]][0],
                       source_language=by_gid[route["source_group"]][1])
                  for route in block["routes"] if route["source_group"] in by_gid]
        anchors.append({"reference": plain(reference), "block_id": bid, "target_pool": pool,
                        "target_language": lang, "rows_fingerprint": fingerprint(targets), "routes": routes})
    model_plan = binding.model_plan_refs[model]
    model_body = store.json(model_plan, "plan.json", "stage2_model_plan")
    check(model_body["model"] == model and model_body["model_config"]["adapter"] == model, "Wrong model plan")
    return plain({"model_plan": model_plan, "heads": heads, "anchors": anchors,
                  "depth": binding.midpoints[model], "configuration": model_body["model_config"],
                  "execution_identity": model_body["execution_identity"]})


def publish_body(root, protocol, dataset, namespace, kind, body, refs, model=None):
    meta = run_metadata(kind, protocol, SOURCE_COMMIT, dataset, "persistent-drive")
    meta.update(model_fingerprint=model, upstream_artifacts=refs, software_versions=runtime(),
                worker_sha256=file_sha256(Path(__file__)))
    store = Store(root, protocol)
    store.dataset = dataset
    directory = publish(root, f"{namespace}/{meta['run_id']}", meta, {"body.json": json_bytes(body)})
    item = store.ref(directory / "_COMPLETE.json")
    check(store.json(item, "body.json", kind) == body, "P1B publication readback failed")
    return item


def prepare(root, protocol):
    binding = bind_phase1(root, protocol)
    plan = binding.stage4_plan
    ids = list(plan["screen_ids"])
    check(binding.bootstrap_shape == (DESIGN["bootstrap_draws"], len(ids)), "Wrong frozen bootstrap shape")
    rows, support, targets_digest = screen_grid(plan.store, binding.dataset_ref, ids, protocol, plan.fit["targets"])
    legacy = {}
    for model in MODELS[:2]:
        legacy[model] = legacy_inventory(binding, model)
        print(json.dumps({"event": "legacy_inputs_bound", "model": model}), flush=True)
    body = plain({
        "schema": "p1b.screen_protocol.v1", "design": dict(DESIGN, minimum_support=protocol["minimum_positive_and_negative"]["SCREEN"]),
        "dataset": binding.dataset_ref, "dataset_fingerprint": binding.dataset_fingerprint,
        "stage4_release": PHASE1_STAGE4_RELEASE, "stage4_plan": plan.reference,
        "registry": binding.stage3_registry_ref, "g0": binding.g0_gate_ref,
        "bootstrap": {"artifact": plan.reference, "file": "bootstrap.npy", "values_sha256": binding.bootstrap_sha256},
        "screen_ids": ids, "screen_views": rows, "known_targets_fingerprint": targets_digest,
        "full_screen_support": support, "categories": protocol["category_order"], "primary": protocol["primary_categories"],
        "models": legacy, "aya": {"features": AYA_FEATURES, "heads": AYA_HEADS},
    })
    body["identity"] = fingerprint(body)
    return publish_body(root, protocol, binding.dataset_fingerprint, AREA + "/protocols", PLAN_KIND, body,
                        [body["stage4_release"], body["registry"], body["g0"], body["dataset"]])


def check_parameters(coef, intercept, valid, mean, variance, scale, width, primary):
    check(all(a.dtype == np.dtype("<f8") and np.isfinite(a).all()
              for a in (coef, intercept, mean, variance, scale))
          and coef.shape == (25, width) and intercept.shape == valid.shape == (25,)
          and mean.shape == variance.shape == scale.shape == (width,)
          and valid.dtype == bool and np.all(valid[primary]), "Invalid or unestimable probe arrays")
    check(np.all(variance >= 0) and np.array_equal(scale, np.sqrt(np.where(variance <= 1e-12, 1., variance)))
          and np.all(coef[~valid] == 0) and np.all(intercept[~valid] == 0), "Invalid scaler or masked probe padding")


def load_scaler(store, reference, kind, width):
    store.marker(reference, kind)
    return tuple(store.array(reference, name + ".npy", "<f8", (width,)) for name in ("mean", "variance", "scale"))


def legacy_head(store, item, primary):
    ref, scaler = item["candidate"], item["scaler"]
    b = store.json(ref, "body.json", "stage3_candidate")
    s = store.json(scaler, "body.json", "stage3_statistics")
    width = item["width"]
    check(b["group_id"] == item["group"] and b["assignment_id"] == "true" and b["C"] == item["C"]
          and b["statistics"] == scaler and s["center"] is True
          and s["input_identity"] == item["stats_identity"], "Head or FIT scaler lineage mismatch")
    coef = store.array(ref, "coefficients.npy", "<f8", (25, width))
    intercept = store.array(ref, "intercepts.npy", "<f8", (25,))
    valid = store.array(ref, "estimable.npy", "|b1", (25,))
    check(len(b["records"]) == 25 and all(not flag or (row["status"] == "fitted" and row["attempts"][-1]["converged"])
                                          for flag, row in zip(valid, b["records"])), "Invalid fitted status")
    check_parameters(coef, intercept, valid, *load_scaler(store, scaler, "stage3_statistics", width), width, primary)
    return dict(item, kind="stage3_candidate", center=True)


def aya_head(store, reference, cfg, features, pool, lang, cats, primary, model_id):
    _, _, marker = store.marker(reference, "postlim_aya_selected_head")
    b = store.json(reference, "head.json", "postlim_aya_selected_head")
    check(marker["model_fingerprint"] == model_id and b["feature_release"] == features
          and b["category_order"] == cats and b["pool"] == pool and b["language"] == lang
          and b["selected_C"] == choose(b["DEV-S_scores"])
          and b["scaler_policy"] == "source FIT; centered population variance",
          "Wrong Aya selected head identity")
    scaler = b["scaler"]
    _, _, scaler_meta = store.marker(scaler, "postlim_aya_fit_statistics")
    check(scaler_meta["model_fingerprint"] == model_id and scaler_meta["upstream_artifacts"] == [features]
          and marker["upstream_artifacts"] == [features, scaler], "Wrong Aya head/scaler reference")
    width = cfg["width"]
    data = store.payload(reference, "head.npz", "postlim_aya_selected_head")
    with np.load(io.BytesIO(data), allow_pickle=False) as a:
        check(set(a.files) == {"coefficients", "intercepts", "estimable"}, "Unexpected Aya head axes")
        check_parameters(a["coefficients"], a["intercepts"], a["estimable"],
                         *load_scaler(store, scaler, "postlim_aya_fit_statistics", width), width, primary)
        records = b["convergence"][str(float(b["selected_C"]))]
        check(len(records) == 25 and all(not valid or (r["status"] == "fitted" and r["attempts"][-1]["converged"])
                                        for valid, r in zip(a["estimable"], records)), "Invalid Aya fit status")
    return {"kind": "postlim_aya_selected_head", "candidate": reference, "scaler": scaler,
            "width": width, "C": b["selected_C"], "center": True}


def aya_inputs(store, p, primary):
    features, heads = p["aya"]["features"], p["aya"]["heads"]
    f = store.json(features, "release.json", "postlim_aya_features")
    h = store.json(heads, "release.json", "postlim_aya_heads")
    _, _, fm = store.marker(features, "postlim_aya_features")
    _, _, hm = store.marker(heads, "postlim_aya_heads")
    cfg = f["configuration"]
    identity = fingerprint(cfg)
    check(f["dataset"] == h["dataset"] == p["dataset"] and h["features"] == features
          and cfg == h["configuration"] and h["model"] == f["model"] == identity
          and fm["model_fingerprint"] == hm["model_fingerprint"] == identity
          and cfg["checkpoint"] == "CohereLabs/aya-vision-8b"
          and re.fullmatch("[a-f0-9]{40}", cfg["revision"]) and cfg["condition"] == DESIGN["condition"]
          and cfg["depth"] == (cfg["decoder_blocks"] + 1) // 2 and cfg["dtype"] == "bfloat16"
          and f["pools"] == list(POOLS) and set(f["chunks"]) == {"FIT", "DEV-S"}
          and f["smoke"]["status"] == "passed"
          and {row["row"][2] for row in f["smoke"]["rows"] if row["row"][0] == "FIT"} == set(LANGUAGES)
          and h["feature_fit_split"] == "FIT" and h["selection_split"] == "DEV-S"
          and h["confirm_excluded"] is True, "Aya setup scope or execution identity differs")
    check(set(h["heads"]) == set(POOLS) and all(set(h["heads"][pool]) == set(LANGUAGES) for pool in POOLS),
          "Incomplete Aya head inventory")
    refs = [features, *[h["heads"][pool][lang] for pool in POOLS for lang in LANGUAGES]]
    check(hm["upstream_artifacts"] == refs and fm["upstream_artifacts"] == [p["dataset"]],
          "Aya release upstream references differ")
    selected = {pool: {lang: aya_head(store, h["heads"][pool][lang], cfg, features, pool, lang,
                                     p["categories"], primary, identity) for lang in LANGUAGES} for pool in POOLS}
    return cfg, cfg["depth"], {"aya_configuration_fingerprint": identity}, selected, []


def anchor_inventory(store, p, m):
    usable, deferred = [], []
    for item in m["anchors"]:
        try:
            b = store.json(item["reference"], "body.json", "stage4_prediction_block")
            block = b["block"]
            check(b["schema"] == "stage4.prediction.v1" and b["plan"] == p["stage4_plan"]
                  and b["block_id"] == item["block_id"] and block["split"] == "SCREEN"
                  and fingerprint(b["rows"]) == item["rows_fingerprint"], "Wrong anchor rows or plan")
            routes = plain(block["routes"])
            for r in item["routes"]:
                i = routes.index({"route_id": r["route_id"], "source_group": r["source_group"]})
                head = m["heads"][r["head_pool"]][r["source_language"]]
                check(b["provenance"]["sources"][i] == {k: head[k] for k in ("selection", "candidate", "C")}
                      and b["scalers"][i] == head["scaler"], "Anchor source lineage changed")
            usable.append(item)
        except (OSError, ValueError, KeyError) as exc:
            deferred.append({"block_id": item["block_id"], "reason": str(exc)})
    return usable, deferred


def ready(root, protocol, plan_ref, model):
    store = Store(root, protocol)
    _, _, meta = store.marker(plan_ref, PLAN_KIND)
    store.dataset = meta["dataset_fingerprint"]
    p = store.json(plan_ref, "body.json", PLAN_KIND)
    check(p["schema"] == "p1b.screen_protocol.v1" and p["dataset_fingerprint"] == store.dataset
          and p["identity"] == fingerprint({k: v for k, v in p.items() if k != "identity"})
          and p["design"] == dict(DESIGN, minimum_support=protocol["minimum_positive_and_negative"]["SCREEN"]),
          "Expected the frozen P1B protocol")
    primary = [p["categories"].index(k) for k in p["primary"]]
    if model == "aya":
        configuration, depth, execution, heads, anchors = aya_inputs(store, p, primary)
        upstream, deferred = list(p["aya"].values()), []
    else:
        m = p["models"][model]
        configuration, depth, execution = m["configuration"], m["depth"], m["execution_identity"]
        heads = {pool: {lang: legacy_head(store, m["heads"][pool][lang], primary)
                        for lang in LANGUAGES} for pool in POOLS}
        anchors, deferred = anchor_inventory(store, p, m)
        upstream = [m["model_plan"], p["registry"], p["g0"]]
    all_cells = {(fit_pool, eval_pool, source, target)
                 for fit_pool in POOLS for eval_pool in POOLS for source in LANGUAGES for target in LANGUAGES}
    candidates = {(route["head_pool"], block["target_pool"], route["source_language"], block["target_language"])
                  for block in anchors for route in block["routes"]}
    check(candidates <= all_cells, "Unexpected reusable anchor")
    check(len({h["width"] for group in heads.values() for h in group.values()}) == 1, "Inconsistent midpoint width")
    body = {"schema": "p1b.model_readiness.v1", "protocol": plan_ref, "protocol_identity": p["identity"],
            "dataset": p["dataset"], "model": model, "checkpoint_configuration": configuration,
            "execution_identity": execution, "depth": depth, "heads": heads,
            "anchor_cell_fields": ["head_pool", "feature_pool", "source_language", "target_language"],
            "anchor_reuse_candidates": anchors, "anchor_unavailable": deferred,
            "anchor_compute_cells": [list(x) for x in sorted(all_cells-candidates)],
            "required_stage2_checks": ["caption_alignment", "same_forward_mean_parity", "reused_anchor_logit_parity"],
            "confirm_excluded": True}
    links = [plan_ref, *upstream, *[h[key] for group in heads.values()
                                  for h in group.values() for key in ("candidate", "scaler")]]
    return publish_body(root, protocol, store.dataset, AREA + "/readiness/" + model, READY_KIND,
                        body, links, fingerprint(configuration))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phase1-root", required=True)
    sub = cli.add_subparsers(dest="task", required=True)
    sub.add_parser("prepare")
    probe = sub.add_parser("ready")
    probe.add_argument("--plan", required=True, type=json.loads)
    probe.add_argument("--model", required=True, choices=MODELS)
    args = cli.parse_args()
    root = phase1_root(args.phase1_root)
    protocol = read(REPO / "configs" / "protocol.json")
    ref = prepare(root, protocol) if args.task == "prepare" else ready(root, protocol, args.plan, args.model)
    print(("P1B_PLAN = " if args.task == "prepare" else "P1B_READINESS = ") + json.dumps(ref), flush=True)


if __name__ == "__main__":
    main()
