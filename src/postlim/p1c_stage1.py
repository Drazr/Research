"""Lock the Part C SCREEN protocol and inventory the three model lanes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from src.common.contracts import LANGUAGES, ContractError, fingerprint
from src.common.storage import file_sha256, phase1_root, within
from src.postlim.aya_setup import read
from src.postlim.p1b_stage1 import MODELS, POOLS, READY_KIND, check, publish_body
from src.postlim.p1b_stage2 import emit, existing
from src.postlim.p1b_stage3 import (
    COHORT_KIND, declared_scores, load_plan, load_targets_and_bootstrap, read_model, summarize_scope,
)
from src.stage2.plans import planned_rows
from src.stage3.artifacts import Store
from src.stage3.data import _plan

REPO = Path(__file__).resolve().parents[2]
AREA = "cache/shared/p1c-plans"
PLAN_KIND = "p1c_screen_protocol"
READY = "p1c_model_readiness"
CONDITION = "image_caption"
PRECURSOR_KINDS = {"E30": "phase2_analysis_block", "E40": "phase3_analysis_block"}


def publish_once(store, namespace, kind, body, parents, model_fp=None):
    identity = fingerprint(body)
    namespace = f"{namespace}/{identity}"
    ref = existing(store, namespace)
    if ref is None:
        ref = publish_body(store.root, store.protocol, store.dataset, namespace, kind, body, parents, model_fp)
    reader = Store(store.root, store.protocol)
    reader.dataset = store.dataset
    _, _, marker = reader.marker(ref, kind)
    check(reader.json(ref, "body.json", kind) == body and marker["upstream_artifacts"] == parents
          and marker["model_fingerprint"] == model_fp, "Part C readback mismatch")
    return ref


def shared_inputs(store, synthesis_ref):
    _, _, marker = store.marker(synthesis_ref, "p1b_screen_synthesis")
    store.dataset = marker["dataset_fingerprint"]
    synthesis = store.json(synthesis_ref, "body.json", "p1b_screen_synthesis")
    identity_fields = ("cohorts", "plan", "analyses", "bootstrap", "implementation_sha256", "confirm_excluded")
    check(synthesis["schema"] == "p1b.screen_synthesis.v1" and synthesis["confirm_excluded"] is True
          and set(synthesis["analyses"]) == set(synthesis["models"]) == set(MODELS)
          and synthesis["identity"] == fingerprint({k: synthesis[k] for k in identity_fields}),
          "Wrong Part B synthesis")
    cohort_ref = synthesis["cohorts"]
    plan_ref = synthesis["plan"]
    refs = [synthesis["analyses"][model] for model in MODELS]
    check(marker["upstream_artifacts"] == [cohort_ref, plan_ref, *refs]
          and len({ref["path"] for ref in refs}) == len(MODELS), "Wrong synthesis parents")
    lock = store.json(cohort_ref, "body.json", COHORT_KIND)
    plan = load_plan(store, plan_ref)
    check(store.dataset == marker["dataset_fingerprint"]
          and lock["schema"] == "p1b.screen_cohort_lock.v1" and lock["confirm_excluded"] is True
          and lock["identity"] == fingerprint({k: v for k, v in lock.items() if k != "identity"})
          and lock["plan"] == plan_ref and lock["protocol_identity"] == plan["identity"]
          and set(lock["readiness"]) == set(lock["screen_releases"]) == set(MODELS)
          and synthesis["bootstrap"] == plan["bootstrap"]
          and all(lock[k] == plan[k] for k in ("dataset", "bootstrap", "categories", "primary",
                                             "known_targets_fingerprint")), "Wrong Part B cohort lineage")
    targets = load_targets_and_bootstrap(store, plan)
    scopes = lock["cohorts"]
    matched = scopes["model_matched"]
    check(set(matched) == set(MODELS), "Wrong model-matched scopes")
    for scope in (scopes["full_anchor"], scopes["shared_matched"], *matched.values()):
        indices = scope["screen_indices"]
        check(indices == sorted(set(indices)) and all(type(i) is int and 0 <= i < len(targets) for i in indices)
              and summarize_scope(plan, targets, indices) == scope, "Cohort membership or support changed")
    check(scopes["full_anchor"]["screen_indices"] == list(range(len(targets)))
          and scopes["full_anchor"]["support"] == plan["full_screen_support"]
          and scopes["shared_matched"]["screen_indices"] ==
          sorted(set.intersection(*(set(matched[m]["screen_indices"]) for m in MODELS))),
          "Wrong full or common cohort")
    for model in MODELS:
        ref = synthesis["analyses"][model]
        report = store.json(ref, "body.json", "p1b_screen_analysis")
        check(report["schema"] == "p1b.screen_analysis.v1" and report["model"] == model
              and report["cohorts"] == cohort_ref and report["plan"] == plan_ref
              and report["readiness"] == lock["readiness"][model]
              and report["screen_release"] == lock["screen_releases"][model]
              and report["bootstrap"] == plan["bootstrap"] and report["confirm_excluded"] is True
              and report["scope_support"] == {"full_anchor": scopes["full_anchor"],
                   "shared_matched": scopes["shared_matched"], "model_matched": matched[model]},
              f"Wrong Part B analysis lineage for {model}")
    return synthesis, lock, plan


def legacy_features(store, plan, ready, model):
    stage4 = store.json(plan["stage4_plan"], "body.json", "stage4_plan")
    fit_ref = stage4["fit_plan"]
    fit = store.json(fit_ref, "body.json", "stage3_plan")
    model_ref = plan["models"][model]["model_plan"]
    model_plan = _plan(store, model_ref, "stage2_model_plan")
    check(fit["model_plans"][model] == model_ref and model_plan["model"] == model
          and model_plan["model_config"] == ready["checkpoint_configuration"]
          and model_plan["execution_identity"] == ready["execution_identity"], "Wrong feature model plan")
    groups = fit["groups"]
    sites = [f"decoder:{ready['depth']}:{pool}" for pool in POOLS]
    refs = []
    for pool, site in zip(POOLS, sites):
        for lang in LANGUAGES:
            head = ready["heads"][pool][lang]
            group = groups[head["group"]]
            check(group["model"] == model and group["language"] == lang and group["site"] == site
                  and group["condition"] == CONDITION and group["model_plan"] == model_ref
                  and group["dimension"] == head["width"], "Wrong head feature group")
            refs.append(group["releases"]["SCREEN"])
    check(all(r == refs[0] for r in refs), "Pools do not share their SCREEN feature release")
    ref = refs[0]
    release = store.json(ref, "release.json", "stage2_feature_release")
    batches = [u for u in model_plan["work_units"] if u["split"] == "SCREEN"]
    check(release["plan"] == model_ref and release["condition"] == CONDITION and release["split"] == "SCREEN"
          and release["plan_fingerprint"] == model_plan["plan_fingerprint"]
          and set(sites) <= set(release["sites"]) and len(release["chunks"]) == len(batches)
          and release["row_count"] == len(plan["screen_views"]), "Wrong SCREEN feature release")
    rows = []
    missing = []
    for chunk_ref, batch in zip(release["chunks"], batches):
        _, folder, marker = store.marker(chunk_ref, "stage2_feature_chunk")
        chunk = store.json(chunk_ref, "chunk.json", "stage2_feature_chunk")
        records = store.rows(chunk_ref)
        check(chunk["plan"] == model_ref and chunk["split"] == "SCREEN" and chunk["condition"] == CONDITION
              and chunk["chunk_id"] == batch["chunk_id"]
              and chunk["execution_identity"] == model_plan["execution_identity"]
              and records == planned_rows(model_plan, batch["chunk_id"], CONDITION), "Wrong cached feature rows")
        for site in sites:
            spec = chunk["sites"][site]
            file = spec["file"]
            check(spec["dimension"] == model_plan["dimensions"][site]
                  and spec["spec"] == model_plan["execution_identity"]["site_specs"][site]
                  and file in marker["files"], "Wrong feature site metadata")
            if not within(folder, file).is_file():
                missing.append({"chunk": chunk_ref, "site": site,
                                "image_ids": sorted({r["image_id"] for r in records})})
        rows.extend((r["image_id"], r["language"], r["caption_id"]) for r in records)
    expected = [(r["image_id"], r["language"], r["caption_id"]) for r in plan["screen_views"]]
    check(sorted(rows) == sorted(expected), "Cached feature and SCREEN rows differ")
    return {"status": "needs_extraction" if missing else "cached", "release": ref, "missing": missing}


def precursor_inputs(store, model, ready, refs):
    bound = {}
    for experiment, ref in refs.items():
        kind = PRECURSOR_KINDS[experiment]
        report = store.json(ref, "body.json", kind)
        check(report["experiment"] == experiment and report["model"] == model
              and report["confirm_excluded"] is True, f"Wrong {experiment} model or split")
        if experiment == "E30":
            check(report["midpoint_depth"] == ready["depth"] and report["condition"] == CONDITION,
                  "Wrong E30 midpoint or condition")
            matched = report["matched_block_refs"]
            crossed = report["crossed_block_refs"]
            check(set(matched) == {"last_on_last", "mean_on_mean"}
                  and set(crossed) == {"head_last_on_mean", "head_mean_on_last"}
                  and all(set(arm) == set(LANGUAGES) for arm in (*matched.values(), *crossed.values())),
                  "Wrong E30 arm inventory")
            blocks = [r for arm in (*matched.values(), *crossed.values()) for r in arm.values()]
            check(len(blocks) == 16 and len({r["path"] for r in blocks}) == 16, "Incomplete E30 block inventory")
            for item in (r for arm in matched.values() for r in arm.values()):
                store.marker(item, "stage4_prediction_block")
            for item in (r for arm in crossed.values() for r in arm.values()):
                store.marker(item, "phase2_prediction_block")
        bound[experiment] = ref
    return bound


def inventory(root, protocol, shared_ref, synthesis, lock, plan, model, precursors):
    store = Store(root, protocol)
    store.dataset = plan["dataset_fingerprint"]
    ready_ref, score_ref = lock["readiness"][model], lock["screen_releases"][model]
    # Reuse the Part B row, sampling, mask, head and score-manifest validator.
    lengths = read_model(root, protocol, lock["plan"], plan, model, ready_ref, score_ref)
    ready = store.json(ready_ref, "body.json", READY_KIND)
    widths = {h["width"] for pools in ready["heads"].values() for h in pools.values()}
    check(len(widths) == 1 and min(widths) > 0 and type(ready["depth"]) is int and ready["depth"] > 0,
          "Inconsistent midpoint or head width")
    emit("p1c_score_inventory_verified", model=model, caption_rows=len(lengths))
    parents = [shared_ref, ready_ref, score_ref, synthesis["analyses"][model]]
    try:
        previous = precursor_inputs(store, model, ready, precursors)
        audit = {"status": "ready", "precursors": previous}
        parents.extend(previous.values())
    except (ContractError, OSError, ValueError, KeyError, TypeError) as exc:
        audit = {"status": "blocked", "reason": str(exc), "precursors": {}}
    try:
        for groups in ready["heads"].values():
            for head in groups.values():
                ref = head["scaler"]
                kind = "postlim_aya_fit_statistics" if model == "aya" else "stage3_statistics"
                _, folder, marker = store.marker(ref, kind)
                declared_scores(store, folder, marker, ("mean.npy", "scale.npy", "variance.npy"))
        if model == "aya":
            released = store.json(plan["aya"]["features"], "release.json", "postlim_aya_features")
            check(released["dataset"] == plan["dataset"]
                  and released["configuration"] == ready["checkpoint_configuration"]
                  and set(released["chunks"]) == {"FIT", "DEV-S"}, "Unexpected Aya feature inventory")
            features = {"status": "needs_extraction", "release": None,
                        "missing": [{"split": "SCREEN", "image_ids": plan["screen_ids"]}]}
            parents.append(plan["aya"]["features"])
        else:
            features = legacy_features(store, plan, ready, model)
            parents.append(features["release"])
    except FileNotFoundError as exc:
        features = {"status": "blocked", "reason": f"Missing cache metadata: {exc.filename}"}
    except (ContractError, OSError, ValueError, KeyError, TypeError) as exc:
        features = {"status": "blocked", "reason": str(exc)}
    body = {"schema": "p1c.model_readiness.v1", "plan": shared_ref, "model": model,
            "part_b_model_readiness": ready_ref, "screen_scores": score_ref,
            "checkpoint_configuration": ready["checkpoint_configuration"],
            "execution_identity": ready["execution_identity"], "depth": ready["depth"],
            "width": next(iter(widths)), "heads": ready["heads"], "endpoint_audit": audit,
            "token_analysis": {"status": "ready", "caption_rows": len(lengths)},
            "scaling_features": features, "confirm_excluded": True}
    ref = publish_once(store, f"{AREA}/readiness/{model}", READY, body, parents,
                       fingerprint(ready["execution_identity"]))
    return ref, audit["status"], features["status"]


def prepare(root, protocol, synthesis_ref, precursors):
    store = Store(root, protocol)
    synthesis_ref = store.ref(synthesis_ref)
    check(set(precursors) == {"qwen", "gemma"} and all(
        "E30" in refs and set(refs) <= set(PRECURSOR_KINDS) for refs in precursors.values()),
        "Use explicit E30 references and optional E40 references for Qwen and Gemma")
    synthesis, lock, p = shared_inputs(store, synthesis_ref)
    rules = p["design"]
    body = {
        "schema": "p1c.screen_protocol.v1", "part_b_synthesis": synthesis_ref,
        "part_b_cohorts": synthesis["cohorts"], "part_b_plan": synthesis["plan"],
        "part_b_analyses": synthesis["analyses"], "part_b_scores": lock["screen_releases"],
        "part_b_readiness": lock["readiness"], "dataset": p["dataset"], "bootstrap": p["bootstrap"],
        "categories": p["categories"], "primary": p["primary"], "scope_lock": lock["identity"],
        "known_targets_fingerprint": p["known_targets_fingerprint"], "screen_ids": p["screen_ids"],
        "screen_views_sha256": fingerprint(p["screen_views"]), "score_split": "SCREEN", "fit_split": "FIT",
        "condition": CONDITION, "precursors": precursors,
        "worker_sha256": file_sha256(Path(__file__)), "frozen_part_b_rules": rules,
        "endpoints": {"orientation": "last_caption_head_minus_caption_mean_head",
                      "delta": "mean_minus_last_evaluation_pool", "interaction_gap": "I_transfer_minus_I_diagonal",
                      "preserve_part_b_positive_gate": True},
        "scaling": {"arms": ["original", "alternate_source_fit", "mean_only"],
                    "primary_direction": "caption_mean_head_on_last_caption",
                    "scale_floor_variance": 1e-12, "keep_head_fixed": True},
        "aggregation": {"primary_head_pool": POOLS[0], "comparison": "mean_minus_later_singleton",
                        "halves": ["early", "late"], "pairings": [[[0, 1], [2, 3]], [[0, 2], [1, 3]]],
                        "four_token_requires": ["adequate_common_support", "stage2_decision_relevant_question",
                                                "explicit_scope_and_discriminating_contrast"],
                        "metric": "sigmoid_tied_rank_auroc", "bootstrap_unit": "image"},
        "confirm_excluded": True,
    }
    parents = [synthesis_ref, synthesis["cohorts"], synthesis["plan"], p["dataset"],
               p["bootstrap"]["artifact"], *synthesis["analyses"].values()]
    ref = publish_once(store, AREA + "/protocols", PLAN_KIND, body, parents)
    print("P1C_PLAN =", json.dumps(ref), flush=True)
    results = {}
    with ThreadPoolExecutor(max_workers=len(MODELS)) as pool:
        futures = {model: pool.submit(inventory, root, protocol, ref, synthesis, lock, p,
                                      model, precursors.get(model, {})) for model in MODELS}
        for model, future in futures.items():
            try:
                ready_ref, audit, scaling = future.result()
                results[model] = {"reference": ready_ref, "endpoint_audit": audit,
                                  "token_analysis": "ready", "scaling_features": scaling}
            except (ContractError, OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                results[model] = {"status": "blocked", "reason": str(exc)}
            emit("p1c_model_preflight", model=model, **results[model])
    refs = {m: row["reference"] for m, row in results.items() if "reference" in row}
    print("P1C_READINESS =", json.dumps(refs), flush=True)
    complete = len(refs) == len(MODELS) and all(
        row["endpoint_audit"] == "ready" and row["scaling_features"] != "blocked" for row in results.values())
    emit("p1c_stage1_finished", stage1_complete=complete, part_c_complete=False)
    return ref, results, complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-root", required=True)
    parser.add_argument("--synthesis", required=True, type=json.loads)
    parser.add_argument("--precursors", required=True, type=json.loads)
    args = parser.parse_args()
    _, _, complete = prepare(phase1_root(args.phase1_root), read(REPO / "configs/protocol.json"),
                             args.synthesis, args.precursors)
    return 0 if complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
