"""Fixture coverage for the Phase 5 A4 receipt-only coordinator."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from src.common.contracts import ContractError
from src.common.data import json_bytes, run_metadata
from src.common.storage import file_sha256, publish
from src.phase5 import a2_run, a3_run, a4_synthesize as a4
from src.phase5.contracts import GATES, LANGUAGES, ROOT, fit_folds
from src.phase5.prepare import BASE_COMMIT
from src.stage3.artifacts import Store


class A4Tests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.protocol = json.loads((ROOT / "configs/protocol.json").read_text(encoding="utf-8"))
        self.store = Store(self.root, self.protocol)
        self.store.dataset = "a" * 64
        ids = {split: [f"{split}-{i}" for i in range(self.protocol["split_sizes"][split])]
               for split in ("FIT", "DEV-S", "DEV-C", "SCREEN")}
        plan = {
            "schema": "phase5.track_a.plan.v1",
            "common": dict(confirm_excluded=True, ids=ids, categories=self.protocol["primary_categories"],
                           languages=list(LANGUAGES)),
            "gates": GATES,
            "fit_folds": fit_folds(ids["FIT"]),
            "lanes": {model: dict.fromkeys(a2_run.WORKERS, {"status": "ready"}) for model in a4.CPU_MODELS},
            "source_sha256": {name: file_sha256(ROOT / "src/phase5" / name)
                              for name in ("prepare.py", "contracts.py", "prompts.py", "references.json")},
            "p5_document_sha256": file_sha256(ROOT / "P5.md"),
        }
        self.plan = self.put("plans", "p5_track_a_plan", plan)
        self.routing_body = dict(schema="phase5.a2.routing.v1", plan_ref=self.plan,
                                 plan_sha256=self.plan["sha256"], models=list(a4.CPU_MODELS),
                                 confirm_excluded=True, results=[], routing={})
        for worker in a2_run.WORKERS:
            decision = "advance" if worker == "dir2_source_stratify" else "park"
            self.routing_body["routing"][worker] = {"example": {
                "model_decisions": [decision] * 2, "decision": decision}}
            for model in a4.CPU_MODELS:
                body = dict(a2_run.identity(self.plan, worker, model), lane_status="evaluated",
                            primary_gate_contrasts={"example": {"decision": decision}},
                            support={}, parity_checks={})
                ref = self.put(f"results/a2/{worker}/{model}", a2_run.KIND, body, numeric=True)
                self.routing_body["results"].append(ref)
        self.routing = self.put("plans/a2_routing", "p5_a2_routing", self.routing_body)
        self.results = [self.a3(worker, model) for worker in ("dir2_e32", "dir2_e37")
                        for model in a4.CPU_MODELS] + [self.a3("dir2_aya_e33", "aya")]

    def put(self, path, kind, body, numeric=False):
        meta = run_metadata(kind, self.protocol, BASE_COMMIT, self.store.dataset)
        files = {"body.json": json_bytes(body)}
        if numeric:
            files["never_read.npy"] = b"fixture numeric sentinel"
        directory = publish(self.root, f"phase5/track_a/{path}/{meta['run_id']}", meta, files)
        if numeric:
            (directory / "never_read.npy").unlink()
        return self.store.ref(directory / "_COMPLETE.json")

    def a3(self, worker, model, confirm_excluded=True):
        body = dict(schema="phase5.a3.result.v1", plan_ref=self.plan, plan_sha256=self.plan["sha256"],
                    routing_ref=self.routing, confirm_excluded=confirm_excluded,
                    source_sha256={name: file_sha256(ROOT / "src/phase5" / name) for name in a3_run.SOURCES},
                    a3_plan_sha256=file_sha256(ROOT / "docs/phase5_stage3_a3_plan.md"),
                    worker=worker, model=model, gate_branches=[["dir2_source_stratify", "example"]],
                    lane_status="evaluated", blocker=None, support={}, parity_checks={}, primary_contrasts={})
        return self.put(f"results/a3/{worker}/{model}", a3_run.KIND, body)

    def assemble(self, results=None, routing=None, pending=False):
        return a4.assemble(self.root, self.plan, routing or self.routing,
                           self.results if results is None else results, None, pending)

    def test_a2_inventory_and_routing_rejections(self):
        for mutation, error in (("missing", "Missing A2"), ("duplicate", "Duplicate A2"),
                                ("verdict", "Routing verdict")):
            with self.subTest(mutation):
                body = copy.deepcopy(self.routing_body)
                if mutation == "missing":
                    body["results"].pop()
                elif mutation == "duplicate":
                    body["results"].append(body["results"][0])
                else:
                    body["routing"]["dir2_source_stratify"]["example"]["decision"] = "park"
                with self.assertRaisesRegex(ContractError, error):
                    self.assemble(routing=self.put("plans/a2_routing", "p5_a2_routing", body))

    def test_a3_inventory_and_confirm_rejections(self):
        cases = [
            (self.results[1:], "Missing triggered"),
            (self.results + self.results[:1], "Duplicate A3"),
            (self.results + [self.a3("dir4_e22", "qwen")], "not triggered"),
            (self.results[:-1] + [self.a3("dir2_aya_e33", "aya", False)], "Wrong lineage"),
            (self.results[:-1], "Missing triggered"),
        ]
        for results, error in cases:
            with self.subTest(error):
                with self.assertRaisesRegex(ContractError, error):
                    self.assemble(results)
        _, body, _ = self.assemble(self.results[:-1], pending=True)
        self.assertEqual(body["integrity_checks"]["pending_aya"], [["dir2_aya_e33", "aya"]])
        self.assertEqual(body["direction_register"][1]["disposition"], "inconclusive_or_blocked")

    def test_dispositions(self):
        def gate(decision):
            return {"decision": decision}

        positive = dict(estimate=.03, lower=.02, upper=.04, valid_draws=2000)
        a3 = {"dir4_e22": {model: {"category_minus_permuted_categories": {"auroc": positive}}
                          for model in a4.CPU_MODELS}}
        cases = [
            (1, {"dir1_logit_norm_e20": {"correctness": gate("park")}}, {}, "park"),
            (1, {"dir1_logit_norm_e20": {"correctness": gate("inconclusive")}}, {}, "inconclusive_or_blocked"),
            (2, {"dir2_source_stratify": {"e02_image_gain": gate("advance")}}, {}, "merge_into_track_b"),
            (4, {"dir4_nuisance_subspace": {"subspace_removal": gate("advance")}}, {}, "revise_scope"),
            (4, {"dir4_e13_imitation": {"functional_imitation": gate("advance")}}, a3, "advance_standalone"),
        ]
        for direction, gates, followups, expected in cases:
            self.assertEqual(a4.direction_evidence(direction, gates, followups)[0], expected)

    def test_fresh_subprocess_readback_and_tamper(self):
        command = [sys.executable, "-m", "src.phase5.a4_synthesize", "--phase1-root", str(self.root)]
        result = subprocess.run([*command, "synthesize", "--plan", json.dumps(self.plan),
                                 "--routing", json.dumps(self.routing), "--a3-results", json.dumps(self.results)],
                                cwd=ROOT, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        reference = json.loads(result.stdout.strip().splitlines()[-1].split(" = ", 1)[1])
        body = self.store.json(reference, "body.json", a4.KIND)
        self.assertEqual(len(body["a3_summary"]), 5)
        self.assertEqual(body["independent_readback"], a4.readback(21))
        self.assertEqual(body["track_b_handoff"][0]["direction"], 2)
        (self.root / reference["path"]).with_name("track_a_review.md").write_text("tampered", encoding="utf-8")
        result = subprocess.run([*command, "verify-release", "--release", json.dumps(reference)],
                                cwd=ROOT, text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Changed/corrupt payload", result.stderr)
