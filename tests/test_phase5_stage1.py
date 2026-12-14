import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.common.contracts import ContractError
from src.phase5 import prepare, prompts
from src.phase5.contracts import NAMESPACES, ROOT, balanced_cells, fit_folds
from src.stage3.artifacts import Store


class Phase5Stage1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = json.loads((ROOT / "configs/protocol.json").read_text(encoding="utf-8"))

    def test_image_folds_are_order_invariant_and_balanced(self):
        ids = list(map(str, range(43)))
        folds = fit_folds(ids)
        self.assertEqual(folds, fit_folds(ids[::-1]))
        self.assertEqual(sorted(list(folds.values()).count(i) for i in range(5)), [8, 8, 9, 9, 9])
        with self.assertRaises(ContractError):
            fit_folds(ids + ids[:1])

    def test_cue_panels_cap_and_exclude_unknown(self):
        targets = {str(i): {"values": [i % 2 if i < 120 else None]} for i in range(130)}
        panel, = balanced_cells(targets, list(targets), {"vehicle.n.01": 0}, "fixture")
        self.assertTrue(panel["ready"])
        self.assertEqual([len(v) for v in panel["members"].values()], [24, 24])
        for label, ids in panel["members"].items():
            self.assertTrue(all(targets[i]["values"][0] == int(label) for i in ids))

    def test_prompt_parsers_and_continuation_boundary(self):
        prompts.fixtures(self.protocol["primary_categories"])

        class Tokenizer:
            all_special_ids = [9]

            def encode(self, text, add_special_tokens):
                return {"P": [1], "PYes": [5, 6], "PNo": [1, 9],
                        "P Yes": [1, 2], "P No": [1, 3]}[text]

        self.assertEqual(prompts.continuation_ids(Tokenizer(), "P"),
                         {"prefix": " ", "ids": {"Yes": 2, "No": 3}})

    def test_init_and_independent_publication(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepare.initialize(root)
            prepare.initialize(root)
            self.assertEqual(list((root / "phase5").iterdir()), [])
            store = Store(root, self.protocol)
            store.dataset = "a" * 64
            ref = {"path": "fixture/_COMPLETE.json", "sha256": "b" * 64}
            common = {"stage4_release": ref, "dataset": ref}
            with patch.object(prepare, "bind", return_value=(None, store, {}, common)), \
                 patch.object(prepare, "a_plan", return_value={"lanes": {"aya": {"d5": {"status": "fit_only"}}}}), \
                 patch.object(prepare, "b_plan", return_value={"lanes": {"e35/aya": "awaiting_l4_fit_smoke"}}):
                for track in ("a", "b"):
                    prepare.run(root, track)
                    path = root / "phase5" / f"track_{track}"
                    self.assertEqual({p.name for p in path.iterdir()}, set(NAMESPACES[track]))
                    receipt, = (path / "plans").glob("*/_COMPLETE.json")
                    body = store.json(receipt, "body.json", f"p5_track_{track}_plan")
                    self.assertEqual(body["schema"], f"phase5.track_{track}.plan.v1")
                    self.assertEqual(body["common"], common)


if __name__ == "__main__":
    unittest.main()
