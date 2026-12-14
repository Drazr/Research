"""Exercise the pre-collection guard and held-out policy comparisons."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from src.common.contracts import ContractError, fingerprint
from src.phase5 import track_e_confirm as worker


class D4TrackETests(TestCase):
    def test_prebinding_rejects_existing_confirm_chunk_but_accepts_fit_smoke(self):
        args = SimpleNamespace(lock={}, amendment={})
        lock = {"implementation": "frozen"}
        amendment = {"implementation": "amended"}
        with TemporaryDirectory() as root:
            store = SimpleNamespace(root=Path(root))
            identity = worker.revised_identity(worker.model_args(args, "qwen"), lock, amendment)
            folder = store.root / "phase5/track_d/outputs/d4_confirm_v2/qwen" / fingerprint(identity)
            smoke = folder / "smoke" / "fixture"
            smoke.mkdir(parents=True)
            (smoke / "_COMPLETE.json").touch()
            worker.assert_unstarted(args, store, lock, amendment)
            chunk = folder / "no_cue" / "00000" / "run"
            chunk.mkdir(parents=True)
            (chunk / "_COMPLETE.json").touch()
            with self.assertRaisesRegex(ContractError, "qwen already has CONFIRM"):
                worker.assert_unstarted(args, store, lock, amendment)

    def test_margin_matches_retention_and_breaks_ties_in_canonical_order(self):
        retained = worker.matched_margin(np.array([True, True, False, True]),
                                         np.array([1., 1., 9., 0.]), np.array([False, True, False, False]))
        np.testing.assert_array_equal(retained, [True, False, False, False])

    def test_e2_uses_shared_image_draws_within_each_language(self):
        ids = ["a", "b"]
        lock = {"categories": ["root"], "panels": {"root": ids}}
        mass = np.array([[1., 1.], [2., 0.], [0., 2.]])
        targets = {"a": {"root": 1}, "b": {"root": 0}}
        cells = {"no_cue": {}, "contradictory": {}}
        for lang in worker.LANGUAGES:
            for iid, label in zip(ids, (True, False), strict=True):
                sign = 1 if label else -1
                cells["no_cue"][iid, lang, "root"] = ({"logits": {"yes_minus_no": sign}}, [-2.])
                cells["contradictory"][iid, lang, "root"] = ({"logits": {"yes_minus_no": -2 * sign}}, [2.])
        arrays = {key: np.asarray(value) for key, value in(
            ("coef", [[1.]]), ("bias", [0.]), ("mean", [[0.]]), ("scale", [[1.]]))}
        pair = {"conflict": .5, "margin": 1.5}
        params = {"cutoffs": {"mixture": {"0.75": pair}, "neutral": {"0.95": pair}}}
        with patch.object(worker, "MIN_DRAWS", 2):
            qwen = worker.score_abstain(SimpleNamespace(model="qwen"), lock, cells, targets,
                                        {"a": 0, "b": 1}, mass, params, arrays)
            gemma = worker.score_abstain(SimpleNamespace(model="gemma"), lock, cells, targets,
                                         {"a": 0, "b": 1}, mass, params, arrays)
        self.assertEqual(qwen["verdict"], "confirmed")
        self.assertEqual(gemma["verdict"], "diagnostic")
        for values in qwen["languages"].values():
            self.assertEqual(values["contrasts"][worker.DESIGN["e2_primary"]]["estimate"], 1.)
            self.assertEqual(values["policies"]["matched_count_margin"]["coverage"]["estimate"], .5)
