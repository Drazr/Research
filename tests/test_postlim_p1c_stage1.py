"""Fixture acceptance for the Part C protocol and model handoff."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.common.contracts import ContractError, fingerprint
from src.common.data import json_bytes, run_metadata
from src.common.storage import publish
from src.postlim import p1c_stage1 as stage


class PartCStage1Tests(unittest.TestCase):
    def test_shared_lineage_and_independent_lanes(self):
        with TemporaryDirectory() as tmp:
            self.exercise_prepare(Path(tmp))

    def exercise_prepare(self, root):
        categories = [f"root{i}" for i in range(25)]
        protocol = {"category_order": categories, "primary_categories": categories[:14], "split_seed": 17}
        dataset = "b" * 64
        store = stage.Store(root, protocol)
        store.dataset = dataset

        def put(name, kind, body, parents=(), files=None):
            meta = run_metadata(kind, protocol, "a" * 40, dataset, "persistent-drive")
            meta["upstream_artifacts"] = list(parents)
            files = {"body.json": json_bytes(body)} if files is None else files
            folder = publish(root, name + "/" + meta["run_id"], meta, files)
            return store.ref(folder / "_COMPLETE.json")

        fake = {"path": "fixtures/_COMPLETE.json", "sha256": "1" * 64}
        ids = ["a", "b"]
        plan = {"identity": "frozen", "dataset": fake, "dataset_fingerprint": dataset,
                "categories": categories, "primary": categories[:14], "screen_ids": ids,
                "known_targets_fingerprint": "known-mask", "design": {"minimum_support": 1},
                "bootstrap": {"artifact": fake}, "screen_views": []}
        targets = {"a": (1,) * 25, "b": (0,) * 25}
        scope = stage.summarize_scope(plan, targets, [0, 1])
        plan["full_screen_support"] = scope["support"]
        scaler_files = {f"{name}.npy": b"metadata-only fixture" for name in ("mean", "scale", "variance")}
        legacy_scaler = put("legacy_scaler", "stage3_statistics", {}, files=scaler_files)
        aya_scaler = put("aya_scaler", "postlim_aya_fit_statistics", {}, files=scaler_files)
        aya_cfg = {"model": "aya"}
        plan["aya"] = {"features": put("ayafeatures", "postlim_aya_features", {},
                       files={"release.json": json_bytes({"dataset": fake, "configuration": aya_cfg,
                                                         "chunks": {"FIT": [], "DEV-S": []}})})}
        ready, scores = {}, {}
        for model in stage.MODELS:
            ref = aya_scaler if model == "aya" else legacy_scaler
            heads = {pool: {lang: {"width": 4, "scaler": ref} for lang in stage.LANGUAGES} for pool in stage.POOLS}
            ready[model] = put(f"ready/{model}", stage.READY_KIND, {"heads": heads, "depth": 1,
                              "checkpoint_configuration": {"model": model}, "execution_identity": {"model": model}})
            scores[model] = put(f"scores/{model}", "p1b_screen_score_release", {})
        plan_ref = put("plan", "p1b_screen_protocol", plan)
        lock = {k: plan[k] for k in ("dataset", "bootstrap", "categories", "primary", "known_targets_fingerprint")}
        lock.update(schema="p1b.screen_cohort_lock.v1", confirm_excluded=True, plan=plan_ref,
                    protocol_identity=plan["identity"], screen_releases=scores, readiness=ready,
                    cohorts={"full_anchor": scope, "shared_matched": scope,
                             "model_matched": {m: scope for m in stage.MODELS}})
        lock["identity"] = fingerprint(lock)
        lock_ref = put("cohorts", stage.COHORT_KIND, lock)

        def analysis(model, scopes=None):
            return put("analysis/" + model, "p1b_screen_analysis", {
                "schema": "p1b.screen_analysis.v1", "model": model, "cohorts": lock_ref, "plan": plan_ref,
                "bootstrap": plan["bootstrap"], "confirm_excluded": True,
                "scope_support": scopes if scopes is not None else
                {k: scope for k in ("full_anchor", "model_matched", "shared_matched")},
                "readiness": ready[model], "screen_release": scores[model],
            })

        def synthesis(items):
            body = {"cohorts": lock_ref, "plan": plan_ref, "analyses": items, "bootstrap": plan["bootstrap"],
                    "implementation_sha256": "2" * 64, "confirm_excluded": True}
            body.update(identity=fingerprint(body), schema="p1b.screen_synthesis.v1",
                        models={model: {} for model in stage.MODELS})
            return put("synthesis", "p1b_screen_synthesis", body, [lock_ref, plan_ref, *items.values()])

        analyses = {m: analysis(m) for m in stage.MODELS}
        good = synthesis(analyses)
        wrong_model = synthesis(dict(analyses, qwen=analysis("gemma")))
        wrong_scope = synthesis(dict(analyses, aya=analysis("aya", {})))
        precursors = {m: {"E30": fake} for m in ("qwen", "gemma")}
        with (patch.object(stage, "load_plan", return_value=plan),
              patch.object(stage, "load_targets_and_bootstrap", return_value=targets),
              patch.object(stage, "read_model", return_value=[0] * 8),
              patch.object(stage, "precursor_inputs", side_effect=lambda s, m, r, refs: refs),
              patch.object(stage, "legacy_features", return_value={"status": "cached", "release": fake})):
            plan_ptr, lanes, complete = stage.prepare(root, protocol, good, precursors)
            self.assertTrue(complete)
            self.assertEqual(lanes["aya"]["token_analysis"], "ready")
            self.assertEqual(lanes["aya"]["scaling_features"], "needs_extraction")
            self.assertEqual(lanes["gemma"]["scaling_features"], "cached")
            self.assertEqual(stage.prepare(root, protocol, good, precursors)[:2], (plan_ptr, lanes))
            for bad in (wrong_model, wrong_scope):
                with self.assertRaisesRegex(ContractError, "analysis lineage"):
                    stage.prepare(root, protocol, bad, precursors)
            with patch.object(stage, "read_model", side_effect=ContractError("Changed position samples")):
                _, blocked, complete = stage.prepare(root, protocol, good, precursors)
                self.assertFalse(complete)
                self.assertTrue(all(row["status"] == "blocked" for row in blocked.values()))

    def test_precursor_arms_are_per_language(self):
        refs = {lang: {"path": f"{lang}/_COMPLETE.json"} for lang in stage.LANGUAGES}
        matched = {arm: {lang: {"path": arm + "/" + r["path"]} for lang, r in refs.items()}
                   for arm in ("last_on_last", "mean_on_mean")}
        crossed = {arm: {lang: {"path": arm + "/" + r["path"]} for lang, r in refs.items()}
                   for arm in ("head_last_on_mean", "head_mean_on_last")}
        body = dict(experiment="E30", model="qwen", confirm_excluded=True, condition="image_caption",
                    midpoint_depth=18, matched_block_refs=matched, crossed_block_refs=crossed)
        with patch.object(stage.Store, "json", return_value=body), patch.object(stage.Store, "marker") as marker:
            pointer = {"E30": {"path": "e30/_COMPLETE.json"}}
            self.assertEqual(stage.precursor_inputs(stage.Store(".", {}), "qwen", {"depth": 18}, pointer), pointer)
            self.assertEqual(marker.call_count, 16)
            body["confirm_excluded"] = False
            with self.assertRaises(ContractError):
                stage.precursor_inputs(stage.Store(".", {}), "qwen", {"depth": 18}, pointer)
