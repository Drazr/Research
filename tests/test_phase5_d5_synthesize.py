"""Score-only reconciliation and immutable D5 readback checks."""
import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from src.common.contracts import ContractError, fingerprint
from src.common.data import json_bytes
from src.phase5 import d5_synthesize as d5
from src.phase5.confirm_v2.plan import design
from src.stage3.artifacts import Store


class D5Tests(TestCase):
    def test_score_receipts_fail_closed_without_array_reads(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            store = Store(root, {"split_seed": "fixture"})
            store.dataset = "f" * 64
            for kind in ("p5_d4_checkpoint", "p5_d3_score", "p5_d2_localize_score", "p5_e3_checkpoint",
                         "p5_b3_checkpoint", "p5_d4_score"):
                with self.subTest(kind=kind):
                    folder = root / kind
                    folder.mkdir()
                    data = json_bytes({"model": "qwen"})
                    marker = folder / "_COMPLETE.json"
                    marker.write_bytes(json_bytes(dict(schema_version="stage1.v1", status="passed",
                        protocol_fingerprint=fingerprint(store.protocol), dataset_fingerprint=store.dataset,
                        kind=kind, files={"body.json": sha256(data).hexdigest(), "final.npy": "0" * 64})))
                    ref = store.ref(marker)
                    reader = d5.Reader(store)
                    with self.assertRaises(FileNotFoundError):
                        reader.body(ref, kind, model="qwen")
                    body = folder / "body.json"
                    body.write_bytes(b"{}")
                    with self.assertRaisesRegex(ContractError, "corrupt payload"):
                        reader.body(ref, kind, model="qwen")
                    body.write_bytes(data)
                    with self.assertRaisesRegex(ContractError, "inconsistent model"):
                        reader.body(ref, kind, model="aya")
                    self.assertEqual(reader.body(ref, kind, model="qwen"), {"model": "qwen"})
                    self.assertFalse((folder / "final.npy").exists())

    def test_adjusted_gates_and_strict_point_floor(self):
        metric = dict(estimate=.07, valid_draws=20_000)
        saved = dict(adjusted_lower=.02, threshold=0., point_floor=.05, passed=True)
        self.assertEqual(d5.bound_decision(metric, saved, 0., point_floor=.05), saved)
        with self.assertRaisesRegex(ContractError, "pass flag"):
            d5.bound_decision(dict(metric, estimate=.05), saved, 0., point_floor=.05)
        with self.assertRaisesRegex(ContractError, "support disagree"):
            d5.bound_decision(dict(metric, valid_draws=18_999), saved, 0., point_floor=.05)

    def test_h1_inventory_is_model_specific(self):
        options = design(False)
        counts = {}
        for model in d5.MODELS:
            floors = {"truth_auc_c": .85, "cue_conf_auc": .8}
            if model in ("qwen", "aya"):
                floors["auroc_drop"] = .15
            if model == "qwen":
                floors["flip_asymmetry"] = 0.
            base = {k: dict(adjusted_lower=floor+.02, threshold=floor, point_floor=None, passed=True)
                    for k, floor in floors.items()}
            stats = {k: dict(estimate=floor+.04, valid_draws=20_000) for k, floor in floors.items()}
            h2 = {}
            if model in ("qwen", "aya"):
                h2 = {lang: dict(
                    rescue_gain=dict(adjusted_lower=.06, threshold=.05, point_floor=None, passed=True),
                    specificity=dict(adjusted_lower=.01, threshold=0., point_floor=.05, passed=True),
                    neutral_safety=dict(adjusted_lower=-.01, threshold=-.01, point_floor=None, passed=True),
                    all_random_matched=True) for lang in d5.LANGUAGES}
                stats.update({k: dict(estimate=.08, valid_draws=20_000)
                              for k in ("rescue_gain", "specificity", "neutral_safety")})
            h1, checked_h2 = d5.reconcile_confirm(model, dict(
                languages={l: stats for l in d5.LANGUAGES}, h1_components={l: base for l in d5.LANGUAGES},
                h2_descriptive=h2, random_unmatched={l: 0 for l in d5.LANGUAGES}), options)
            counts[model] = sum(map(len, h1.values()))
            self.assertEqual(checked_h2, h2)
        self.assertEqual(sum(counts.values()), 36)

    def test_geometry_ratio_reconstructed_from_cosines(self):
        values = dict(cue_polarity_cosine=-.6, absolute_cue_polarity=.6, truth_cosines=[.1, -.2],
                      mean_absolute_truth=.15, cue_to_truth_ratio=4.)
        pair = dict(yes=11, no=22, screen_frequency=20, norm_weighted=values)
        raw = dict(geometry=[pair], behavior={})
        saved = dict(dominant_tokens={k: pair[k] for k in ("yes", "no", "screen_frequency")},
                     token_pair_count=1, norm_weighted={"cue_to_truth_ratio": 4.})
        self.assertEqual(d5.geometry_report(raw, saved)["norm_weighted"]["cue_to_truth_ratio"], 4.)
        values["cue_to_truth_ratio"] = 5.
        with self.assertRaisesRegex(ContractError, "ratio mismatch"):
            d5.geometry_report(raw, saved)

    def test_core_checkpoint_parity_rejects_foreign_child(self):
        lock = {"ids": [str(i) for i in range(720)], "design": d5.execution({})}
        external = {"design": d5.execution({})}
        joined = dict(plan_ref={}, audit={}, d2={}, d3={}, confirm_lock={}, amendment={}, external_lock={},
                      core_checkpoint={}, track_e={}, confirm_scores={"aya": "expected"})
        core = dict(joined, track_e=None, confirm_scores={"aya": "foreign"})
        del core["core_checkpoint"]
        reader = Mock()
        reader.body.side_effect = (lock, external, {}, core)
        with patch.object(d5, "amendment_body", return_value={}):
            with self.assertRaisesRegex(ContractError, "Integrated and core D4 bodies differ"):
                d5.examine_d4(reader, joined, {}, {"common": {"ids": {}}})

    def test_e1b_stays_excluded_when_diagnostic_is_available(self):
        stats = {"estimate": .30, "lower": .19, "valid_draws": 2000}
        metrics = dict.fromkeys(("no_cue_auroc", "contradictory_auroc", "auroc_drop", "positive_flip", "negative_flip"),
                                stats)
        rows = dict.fromkeys(d5.LANGUAGES, metrics)
        gates = dict.fromkeys(d5.LANGUAGES, {"auroc_drop": {"passed": True}, "truth_auc_c": {"passed": True}})
        ref = {"path": "fixture/_COMPLETE.json", "sha256": "a" * 64}
        model_refs = dict.fromkeys(d5.MODELS, ref)
        tables = {
            "table1_e38_confirm_and_external": {"models": dict.fromkeys(d5.MODELS, dict(
                confirm=rows, external=rows, h1=gates))},
            "table3_e1a_unembedding_geometry": dict.fromkeys(d5.MODELS,
                {"norm_weighted": {"cue_to_truth_ratio": 4.}}),
            "table4_d3_confirm_causal_rescue": dict.fromkeys(d5.MODELS,
                {"confirm": {"gates": {}}, "d3": {"verdict": "partial_rescue"}}),
            "table5_d1_format_decoupling": dict.fromkeys(d5.MODELS, {"e36_gate": "skip_no_multi_object_drop"}),
            "table6_e2_abstain_screen_vs_confirm": dict.fromkeys(d5.MODELS, {
                "confirm": {"verdict": "not_confirmed"}, "e1b_excluded": {"confirm_scope": "diagnostic"}}),
        }
        lineup = dict(d1=ref, d2=ref, e3=ref, d4_confirm=model_refs, d4_external=model_refs, d2_scores=model_refs,
                      c1_scores=model_refs, d3_scores=model_refs, d4_track_e=model_refs,
                      e3_children={"geometry": model_refs, "offset": model_refs})
        claims = {item["claim_id"]: item for item in d5.claim_register(tables, lineup)}
        self.assertEqual(claims["C6_excluded_e1b_offset"]["status"], "excluded")
        self.assertEqual(claims["C6_excluded_e1b_offset"]["authoritative_receipts"], [ref])

    def test_fresh_subprocess_detects_tampered_paper_table(self):
        with TemporaryDirectory() as temp:
            store = Store(temp, {"split_seed": "fixture"})
            store.dataset = "f" * 64
            result = {"reconciled_tables": {"one": [1, 2]}}
            with patch.object(d5, "review", return_value=b"Fixture review"):
                ref = d5.publish_report(store, dict(result, independent_readback=dict(verified=False, method=d5.REPLAY)),
                                        d5.CANDIDATE, [])
            command = """
import json, sys
from types import SimpleNamespace
from unittest.mock import patch
from src.phase5 import d5_synthesize as d5
from src.stage3.artifacts import Store
store = Store(sys.argv[1], {"split_seed": "fixture"})
store.dataset = "f" * 64
with patch.object(d5, "review", return_value=b"Fixture review"):
    d5.verify_release(SimpleNamespace(release=json.loads(sys.argv[2])), store,
                      {"reconciled_tables": {"one": [1, 2]}})
"""
            args = [sys.executable, "-c", command, temp, json.dumps(ref)]
            self.assertEqual(subprocess.run(args, capture_output=True).returncode, 0)
            (store.root / ref["path"]).with_name("paper_tables.json").write_text("{}")
            failed = subprocess.run(args, capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("corrupt payload", failed.stderr)
