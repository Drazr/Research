"""D3 depth/ordering gates use the predeclared thresholds."""
import unittest
from unittest.mock import Mock, patch

from src.phase5.contracts import LANGUAGES, MODELS
from src.phase5.d2_checkpoint import DEPTHS, depth_policy, main, order_policy


def measure(value,lower=.01,draws=2000):
    return dict(estimate=value,lower=lower,valid_draws=draws)


class CheckpointTests(unittest.TestCase):
    def test_localization_only_checkpoint(self):
        args = ["d2_checkpoint", "--phase1-root", ".", "--plan", "{}", "--audit", "{}",
                "--localize", '{"qwen": {}, "gemma": {}, "aya": {}}', "--skip-order"]
        store = Mock()
        bodies = {}

        def capture(root, path, metadata, files):
            import json
            from pathlib import Path

            bodies.update(json.loads(files["body.json"]))
            return Path(path)

        def verify(store, ref, kind, expected):
            if kind == "p5_d2_checkpoint":
                return bodies
            if "lane" not in expected:
                return {}
            self.assertEqual(expected["lane"], "localize")
            return dict(status="evaluated", midpoint_fit_cv_verified=True, d1_spec={}, release={},
                        depth_curve={str(d): {"truth_auroc_c": measure(.90)}
                                     for d in DEPTHS[expected["model"]]})

        module = "src.phase5.d2_checkpoint"
        with (patch("sys.argv", args), patch(f"{module}.load_plan", return_value=(store, {"sha256": "hash"}, {}, {})),
              patch(f"{module}.verify_output", side_effect=verify),
              patch(f"{module}.run_metadata", return_value={"run_id": "fixture"}),
              patch(f"{module}.publish_files", side_effect=capture), patch(f"{module}.receipt"), patch("builtins.print")):
            main()
        self.assertEqual(set(bodies["models"]), set(MODELS))
        self.assertEqual(bodies["order"], {})
        self.assertFalse(bodies["confirm_authorized"])
        self.assertTrue(all(v["canonical_image_first"] and not v["test_ordering_plus_activation"]
                            for v in bodies["models"].values()))

    def test_latest_eligible_depth_and_no_invented_fallback(self):
        report={"depth_curve":{str(d):{"truth_auroc_c":measure(v)}
                                for d,v in zip((9,18,27,36),(.85,.9,.875,.80))}}
        self.assertEqual(depth_policy("qwen",report)["target_depth"],27)
        report["depth_curve"]["27"]["truth_auroc_c"]=measure(.8)
        self.assertEqual(depth_policy("qwen",report)["target_depth"],18)
        report["depth_curve"]["18"]["truth_auroc_c"]=measure(.9,draws=20)
        self.assertIsNone(depth_policy("qwen",report)["target_depth"])

    def test_ordering_neutral_harm_blocks_advance(self):
        langs={lang:{"delta":{"contradictory":{"auroc":measure(.06)},"no_cue":{"auroc":measure(0)}}}
               for lang in LANGUAGES}
        report=dict(status="evaluated",languages=langs)
        self.assertEqual(order_policy(report)["status"],"full_rescue")
        langs["hi"]["delta"]["contradictory"]["auroc"]=measure(.03)
        self.assertEqual(order_policy(report)["status"],"partial_mitigation")
        langs["hi"]["delta"]["no_cue"]["auroc"]=measure(-.02)
        self.assertEqual(order_policy(report)["status"],"no_gain")
        self.assertFalse(order_policy(dict(status="unsupported_by_template",reason="template"))["joint_ordering_rescue"])
