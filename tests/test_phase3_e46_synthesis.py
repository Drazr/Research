import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from src.common.contracts import ContractError, canonical_bytes, fingerprint
from src.common.storage import MARKER, file_sha256, publish
from src.phase3.run_e46 import run
from src.phase3.synthesize_e46 import DECISION, build, decide, synthesize, verify_result
from test_phase3_e46 import fixture


def save(root, namespace, marker, body):
    folder = publish(root, namespace, marker, {"body.json": canonical_bytes(body)})
    return {"path": (folder / MARKER).relative_to(root).as_posix(), "sha256": file_sha256(folder / MARKER)}


class E46SynthesisTests(unittest.TestCase):
    def test_decision_rules_and_boundaries(self):
        def verdict(w, b, gap):
            return decide({key: {"interval": dict(zip(("lower", "upper"), bounds))}
                           for key, bounds in zip(("disagreement_within", "disagreement_between", "gap"),
                                                  (w, b, gap))}, DECISION)

        self.assertEqual(verdict((.06, .10), (.06, .09), (-.03, .03)), "caption_view_robustness")
        self.assertEqual(verdict((.06, .10), (.01, .04), (-.09, -.04)), "caption_view_robustness")
        self.assertEqual(verdict((.01, .04), (.07, .09), (.04, .06)), "caption_context_portability")
        self.assertEqual(verdict((.01, .04), (.01, .03), (-.02, .02)), "low_turnover")
        self.assertEqual(verdict((.05, .09), (.05, .09), (-.03, .03)), "inconclusive")
        self.assertEqual(verdict((.01, .04), (.07, .09), (.03, .06)), "inconclusive")
        self.assertEqual(verdict((.01, .05), (.01, .03), (-.02, .02)), "inconclusive")
        self.assertEqual(verdict((None, None), (.01, .03), (-.01, .01)), "insufficient_evidence")

    def test_compact_synthesis_readback_and_rejections(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            original, inventory = fixture(root)
            marker_path = root / original["path"]
            marker = json.loads(marker_path.read_bytes())
            plan = json.loads(marker_path.with_name("body.json").read_bytes())
            plan.pop("identity")
            plan["blocks"]["gemma"] = {
                pool: {language: dict(entry, model_fingerprint="f" * 64) for language, entry in entries.items()}
                for pool, entries in inventory.items()}
            plan = dict(plan, identity=fingerprint(plan))
            plan_ref = save(root, "phase3/plans/e46/fixture", marker, plan)
            qwen = run(root, plan_ref, "qwen", "e" * 64, "local-development")
            qwen_path = root / qwen["path"]
            q_meta = json.loads(qwen_path.read_bytes())
            gemma_body = json.loads(qwen_path.with_name("body.json").read_bytes())
            gemma_body.update(model="gemma", model_fingerprint="f" * 64, midpoint_depth=17)
            gemma_meta = dict(q_meta, model_fingerprint="f" * 64)
            # Supply a separate valid decision interval to exercise mixed-model handling.
            primary = gemma_body["summaries"]["overall"]["caption_mean"]
            primary["gap"]["interval"].update(lower=None, upper=None, valid_draws=0)
            gemma = save(root, "phase3/results/e46/gemma/fixture", gemma_meta, gemma_body)
            analyses = {"qwen": qwen, "gemma": gemma}
            synthesis = synthesize(root, plan_ref, analyses, "local-development")
            body = verify_result(root, synthesis)
            self.assertTrue(body["e46_complete"])
            self.assertEqual(body["joint_verdict"], "model_specific")
            child = subprocess.run([sys.executable, "-X", "utf8", "-m", "src.phase3.synthesize_e46", "--phase1-root",
                                    str(root), "verify", "--synthesis", json.dumps(synthesis)],
                                   check=True, capture_output=True, text=True, encoding="utf-8")
            self.assertTrue(json.loads(child.stdout.splitlines()[-1])["e46_complete"])
            with self.assertRaises(ContractError):
                build(root, plan_ref, {"qwen": qwen, "gemma": qwen})
            bad = save(root, "phase3/results/e46/gemma/wrong-plan", gemma_meta,
                       dict(gemma_body, plan_identity="wrong"))
            with self.assertRaisesRegex(ValueError, "identity"):
                build(root, plan_ref, dict(analyses, gemma=bad))
            incomplete = save(root, "phase3/results/e46/gemma/incomplete", gemma_meta,
                              dict(gemma_body, strata=gemma_body["strata"][:-1]))
            with self.assertRaisesRegex(ValueError, "coverage"):
                build(root, plan_ref, dict(analyses, gemma=incomplete))
            (root / gemma["path"]).with_name("body.json").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                verify_result(root, synthesis)


if __name__ == "__main__":
    unittest.main()
