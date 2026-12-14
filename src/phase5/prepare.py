"""CPU-only Phase 5 root initialization and plan publication."""

import argparse
from collections import Counter
import json
from pathlib import Path

from src.common.data import json_bytes, run_metadata
from src.common.storage import file_sha256, phase1_root, publish, within
from src.phase2.inputs import bind_phase1
from src.phase3.cpu_plan import CERTIFIED_PHASE2_FOR_PHASE3_CPU
from src.stage2.schema import check, plain
from src.stage3.artifacts import Store

from . import prompts
from .contracts import (AYA, CUE_SEED, FOLD_SEED, GATES, LANGUAGES, MODELS, NAMESPACES, PINS,
                        ROOT, balanced_cells, fit_folds)

BASE_COMMIT = "0656bc5968dd2e2b2b10bbe10cee4236a18a9d09"


def initialize(root):
    check(root.is_dir(), "Mount the existing Phase 1 root first")
    path = within(root, "phase5")
    path.mkdir(exist_ok=True)
    emit(event="p5_root_initialized", path=str(path))


def emit(**values):
    print(json.dumps(values, ensure_ascii=False), flush=True)


def bind(root, protocol):
    check(within(root, "phase5").is_dir(), "Run init-p5 once before A1 and B1")
    release = bind_phase1(root, protocol)
    plan = release.stage4_plan
    store = plan.store
    store.dataset = release.dataset_fingerprint
    splits = store.json(release.dataset_ref, "splits.json", "stage1_dataset")
    ids = {key: splits[key] for key in ("FIT", "DEV-S", "DEV-C", "SCREEN")}
    check({k: len(v) for k, v in ids.items()} == {k: protocol["split_sizes"][k] for k in ids}
          and len(set(i for rows in ids.values() for i in rows)) == sum(map(len, ids.values()))
          and set(ids["SCREEN"]) == set(plan["screen_ids"]), "Wrong frozen population")
    ids["SCREEN"] = list(plan["screen_ids"])
    targets = {i: row for i, row in plan.fit["targets"].items() if row["split"] in ids}
    check(set(targets) == {i for rows in ids.values() for i in rows}, "Wrong target inventory")
    for cell in protocol["invalid_cells"]:
        check(targets[cell["image_id"]]["values"][protocol["category_order"].index(cell["category"])] is None,
              "Frozen unknown cell mismatch")
    common = dict(dataset=plain(release.dataset_ref), stage4_release=plain(release.stage4_release_ref),
                  stage4_plan=plain(plan.reference), stage3_registry=plain(release.stage3_registry_ref),
                  stage2_suite=plain(release.suite_ref), model_plans=plain(release.model_plan_refs),
                  lineage=release.lineage_identity, midpoints=plain(release.midpoints) | {"aya": AYA["midpoint"]},
                  bootstrap=dict(shape=list(release.bootstrap_shape), seed=2026111804,
                                 counts_input_sha256=release.bootstrap_sha256),
                  ids=ids, categories=protocol["primary_categories"], languages=list(LANGUAGES),
                  confirm_excluded=True)
    return release, store, targets, common


def optional(load):
    try:
        return {"status": "ready", "value": load()}
    except (OSError, ValueError, KeyError, ImportError, RuntimeError) as exc:
        return {"status": "blocked", "reason": str(exc)}


def checked_refs(store, value):
    """Authenticate embedded manifest pointers without opening numeric payloads."""
    if isinstance(value, dict):
        if set(value) == {"path", "sha256"} and value["path"].endswith("/_COMPLETE.json"):
            store.marker(value)
        else:
            for child in value.values():
                checked_refs(store, child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            checked_refs(store, child)
    return value


def analysis(store, ref, experiment, model):
    body = store.json(ref, "body.json")
    check(body["experiment"] == experiment and body["model"] == model and body["confirm_excluded"] is True,
          f"Unexpected {experiment}/{model} analysis")
    return body


def bind_aya(store, common, heads=False):
    ref = PINS["aya"]["features"]
    body = store.json(ref, "release.json", "postlim_aya_features")
    config = body["configuration"]
    check(config["revision"] == AYA["revision"] and config["checkpoint"] == AYA["checkpoint_id"]
          and config["depth"] == AYA["midpoint"] and config["condition"] == "image_caption"
          and body["dataset"] == common["dataset"] and set(body["chunks"]) == {"FIT", "DEV-S"}
          and body["pools"] == ["last_caption", "caption_mean"],
          "Aya feature release does not match the frozen configuration")
    result = {"features": ref, "configuration": config, "splits": ["FIT", "DEV-S"],
              "poolings": ["last_caption", "caption_mean"]}
    if heads:
        h = PINS["aya"]["heads"]
        selected = store.json(h, "release.json", "postlim_aya_heads")
        check(selected["features"] == ref and selected["configuration"] == config,
              "Aya head lineage differs")
        result.update(heads=h, selected=checked_refs(store, selected["heads"]))
    return result


def e46_inputs(store, common, model):
    refs = PINS["e46"]
    plan = store.json(refs["plan"], "body.json", "phase3_e46_plan")
    store.json(refs["synthesis"], "body.json", "phase3_e46_synthesis")
    store.json(refs[model], "body.json", "phase3_e46_analysis")
    report = analysis(store, PINS["e07"][model], "E07", model)
    check(plan["screen_ids"] == common["ids"]["SCREEN"] and plan["inputs"]["dataset"] == common["dataset"]
          and plan["inputs"]["stage4_plan"] == common["stage4_plan"]
          and plan["inputs"]["e07_reports"][model] == PINS["e07"][model]
          and plan["confirm_excluded"] is True
          and report["draw0_parity_check"]["passed"] is True, "E46/E07 lineage differs")
    blocks = plan["blocks"][model]
    for by_lang in blocks.values():
        for pair in by_lang.values():
            changed = store.json(pair["changed"], "body.json")
            check(changed["draw0_block_ref"] == pair["draw0"] and changed["confirm_excluded"] is True,
                  "E07 changed-view anchor differs from E46")
    return dict(e46=refs, e07=PINS["e07"][model], audit=plan["inputs"]["e07_audit"],
                blocks=checked_refs(store, blocks))


def a_plan(binding, store, common):
    plan = binding.stage4_plan
    definitions = plan["blocks"]
    blocks = plain(binding.stage4_release["predictions"])
    lexical = checked_refs(store, {k: blocks[k] for k, v in definitions.items()
                                   if v["owner"] == "e03" and v["split"] == "SCREEN"})

    def e23(model):
        ref = PINS["e23"][model]
        body = analysis(store, ref, "E23", model)
        selected = {k: body[k] for k in ("predictions_ref", "plan", "release_ref", "stage4_authentic_block_refs")}
        pred = store.json(selected["predictions_ref"], "body.json")
        check(pred.get("confirm_excluded") is True, "E23 prediction scope differs")
        return {"analysis": ref, "raw_lineage": checked_refs(store, selected),
                "prediction_upstream": checked_refs(store, store.marker(selected["predictions_ref"])[2]["upstream_artifacts"])}

    def modality(model):
        refs = {k: blocks[k] for k, v in definitions.items()
                if v["owner"] == model and v["split"] == "SCREEN"}
        return dict(e23=e23(model), stage4_scores=checked_refs(store, refs), e03=lexical)

    def calibration(model):
        upstream = plain(CERTIFIED_PHASE2_FOR_PHASE3_CPU["models"][model])
        refs = {name: upstream[f"{name}_analysis"] for name in ("e11", "e17")}
        refs["e41"] = PINS["e41"][model]
        raw = {}
        for name, ref in refs.items():
            body = analysis(store, ref, name.upper(), model)
            raw[name] = checked_refs(store, {k: v for k, v in body.items()
                                             if k.endswith(("_ref", "_refs")) or k == "reused_phase2_refs"})
        return dict(analyses=refs, raw_lineage=raw)

    def imitation(model):
        ref = PINS["e12"][model]
        body = analysis(store, ref, "E12", model)
        return dict(analysis=ref, **checked_refs(store, {k: body[k] for k in ("maps_ref", "predictions_ref")}))

    lanes = {}
    for model in MODELS[:2]:
        lanes[model] = {
            "dir1_logit_norm_e20": optional(lambda: calibration(model)),
            "dir2_source_stratify": optional(lambda: modality(model)),
            "dir2_e33_langid": {"status": "ready", "value": common["model_plans"][model]},
            "dir4_nuisance_subspace": {"status": "ready", "value": common["model_plans"][model]},
            "dir4_e13_imitation": optional(lambda: imitation(model)),
            "dir5_e46_concordance": optional(lambda: e46_inputs(store, common, model)),
            "dir5_consistency_probe": {"status": "ready", "value": common["model_plans"][model]},
        }
    aya = optional(lambda: bind_aya(store, common, heads=True))
    if aya["status"] == "ready":
        aya["status"] = "fit_only"
    lanes["aya"] = {"dir5_consistency_probe": aya}
    return dict(lanes=lanes, gates=GATES, fit_folds=fit_folds(common["ids"]["FIT"]),
                fold_seed=FOLD_SEED, fold_rules=dict(count=5, group="image_id", c_policy="reselect_on_inner_fit",
                    selection="inner_four_fold_image_group_cv", c_grid=[.01, .1, 1., 10.],
                    criterion="macro_AUROC", tie_break="smaller_C", scaling="training_rows_only",
                    audit="each_outer_FIT_prediction_is_out_of_fold", applied_to=["E20", "E13"]))


def cpu_token_audit(model, cfg, categories, fixtures):
    from transformers import AutoProcessor

    loader = AutoProcessor.from_pretrained(cfg["checkpoint_id"], revision=cfg["processor_revision"])
    tokens = loader.tokenizer
    records = []
    for name, caption, category, cue in fixtures:
        rendered = loader.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text",
              "text": prompts.prompt(categories, caption, category, cue)}]}],
            tokenize=False, add_generation_prompt=True,
        )
        check(isinstance(rendered, str) and bool(rendered), "Model template failed to render")
        records.append(dict(fixture=name, choices=prompts.continuation_ids(tokens, rendered) if category else None))
    return dict(rendering="passed", fixture_rows=records, first_step="validate_again_after_image_expansion_on_L4")


def b_plan(store, targets, common):
    categories = common["categories"]
    protocol_categories = store.protocol["category_order"]
    indices = {category: protocol_categories.index(category) for category in categories}
    prompts.fixtures(categories)
    ids = common["ids"]
    fit = balanced_cells(targets, ids["FIT"], indices, CUE_SEED)
    visual = balanced_cells(targets, ids["SCREEN"], indices, "P5-E38-SCREEN-visual-v1")
    counts = {role: sum(len(group["members"]["0"]) + len(group["members"]["1"])
                        for group in rows if group["ready"]) * len(LANGUAGES)
              for role, rows in (("fit", fit), ("visual_screen", visual))}
    check(counts["fit"] * 2 <= 5376 and counts["visual_screen"] <= 2688, "Cue panel exceeds frozen cap")
    models = json.loads((ROOT / "configs/models.json").read_text(encoding="utf-8"))["models"]
    fit_rows = [r for r in store.rows(common["dataset"], "records.jsonl") if r["split"] == "FIT"]
    sample = {lang: min((r for r in fit_rows if r["language"] == lang),
                        key=lambda r: r["image_id"]) for lang in LANGUAGES}
    category = categories[0]
    fixtures = [(f"{lang}_neutral", row["caption_text"], category, None) for lang, row in sample.items()]
    fixtures += [("image_only_binary", None, category, None), ("image_only_joint", None, None, None),
                 ("joint", sample["en"]["caption_text"], None, None),
                 ("cue_present", sample["en"]["caption_text"], category, True),
                 ("cue_absent", sample["en"]["caption_text"], category, False)]
    aya = optional(lambda: bind_aya(store, common))
    if aya["status"] == "ready":
        models["aya"] = AYA | {"processor_revision": AYA["revision"], "adapter": "p5_aya"}
    tokenizer = {model: optional(lambda: cpu_token_audit(model, cfg, categories, fixtures))
                 for model, cfg in models.items()}
    jobs = {}
    owners = {model: tokenizer.get(model, aya)["status"] for model in MODELS}
    for model in MODELS:
        jobs.update({f"e35/{model}": owners[model], f"e38/{model}": owners[model]})
    # Canonical extraction depends on Aya's provenance and its own L4 smoke, not on binary-token availability.
    jobs.update({f"aya/{lane}": aya["status"] for lane in ("midpoint", "e31", "e23")})
    return dict(models=models, aya=aya, tokenizer_fixtures=tokenizer,
                fit_smoke_seed_rows={lang: row["image_id"] for lang, row in sample.items()},
                lanes={key: "awaiting_l4_fit_smoke" if status == "ready" else "blocked"
                       for key, status in jobs.items()},
                prompt_contract=dict(digest=file_sha256(Path(prompts.__file__)), ids="exact_csv_keys",
                    binary_max_new_tokens=prompts.BINARY_TOKENS, joint_max_new_tokens=prompts.JOINT_TOKENS,
                    decode="greedy", shared_neutral_owner="e35_binary_screen", prefixes=list(prompts.PREFIXES)),
                e38=dict(fit_panels=fit, fit_seed=CUE_SEED, fit_folds=fit_folds(ids["FIT"]), fit_counts=counts,
                         fit_forward_cap={"neutral": 2688, "both_added_cues": 5376}, pooled_languages=list(LANGUAGES),
                         regularization_c=1.0, site="decoder_midpoint:last_nonpadding_prompt_token",
                         screen_visual_fallback=visual, retain_full_sequence=False),
                expected_coverage=dict(e35_binary_upper=360 * 5 * len(categories), e35_joint=360 * 5,
                                       e38_screen_cued_upper=360 * 4 * len(categories) * 2,
                                       e38_screen_neutral_owner="e35_binary_screen"),
                e36=dict(bank_role="FIT", query_role="SCREEN", model_specific_image_encoder=True,
                         aya_lane="B2-3d", scheduling="independent_optional_before_B4", k=[2, 4]),
                parity_references={e: {m: optional(lambda: checked_refs(store, PINS[e][m]))
                                       for m in MODELS[:2]} for e in ("e23", "e31")},
                l4_smoke=dict(required=True, aya_min_headroom_gib=2, opens_confirm=False,
                              cover=["all_caption_languages", "image_only", "binary", "joint", "both_cues",
                                     "longest_fit_sequence", "max_fit_visual_tokens", "verified_hook_and_parity"]))


def run(root, track):
    protocol = json.loads((ROOT / "configs/protocol.json").read_text(encoding="utf-8"))
    binding, store, targets, common = bind(root, protocol)
    body = a_plan(binding, store, common) if track == "a" else b_plan(store, targets, common)
    for subdir in NAMESPACES[track]:
        within(root, f"phase5/track_{track}/{subdir}").mkdir(parents=True, exist_ok=True)
    kind = f"p5_track_{track}_plan"
    body.update(schema=f"phase5.track_{track}.plan.v1", common=common,
                source_sha256={name: file_sha256(Path(__file__).with_name(name))
                               for name in ("prepare.py", "contracts.py", "prompts.py", "references.json")},
                p5_document_sha256=file_sha256(ROOT / "P5.md"))
    meta = run_metadata(kind, protocol, BASE_COMMIT, store.dataset, "persistent-drive")
    meta["upstream_artifacts"] = [common["stage4_release"], common["dataset"]]
    directory = publish(root, f"phase5/track_{track}/plans/{meta['run_id']}", meta, {"body.json": json_bytes(body)})
    reader = Store(root, protocol)
    result = reader.ref(directory / "_COMPLETE.json")
    check(reader.json(result, "body.json", kind) == body, "Plan readback differs")
    emit(event="p5_plan_published", track=track, lanes={
        key: ({k: row["status"] for k, row in value.items()} if isinstance(value, dict) else value)
        for key, value in body["lanes"].items()})
    print(f"P5_TRACK_{track.upper()}_PLAN = {json.dumps(result)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("init-p5", "a1", "b1"))
    parser.add_argument("--phase1-root", required=True)
    args = parser.parse_args()
    root = phase1_root(args.phase1_root)
    if args.task == "init-p5":
        initialize(root)
    else:
        run(root, args.task[0])


if __name__ == "__main__":
    main()
