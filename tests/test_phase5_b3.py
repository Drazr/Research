"""Check B3 semantic scoring and read-only receipt handoffs on small fixtures."""
from types import SimpleNamespace
import unittest

import numpy as np

from src.phase5.b3_checkpoint import decide
from src.phase5.b3_common import score_arrays, visual_oof
from src.phase5.b3_e35 import confusion, joint_values
from src.phase5.b3_e38 import cue_flip, predict, train
from src.phase5.contracts import LANGUAGES, MODELS


class B3Tests(unittest.TestCase):
    def test_invalid_binary_outputs_and_known_mask(self):
        counts = np.array([[1, 1, 1, 1], [1, 2, 1, 0]])
        y = np.array([1, 1, 0, 0])
        z = np.array([1., np.nan, np.nan, 1.])
        mask = np.array([True, True, True, False])
        strict = confusion(y, z, mask, counts, strict=True)
        conditional = confusion(y, z, mask, counts)
        np.testing.assert_allclose(strict["accuracy"], [1/3, 1/4])
        np.testing.assert_allclose(conditional["accuracy"], [1, 1])
        self.assertEqual(strict["specificity"][0], 0)
        self.assertTrue(np.isnan(conditional["specificity"][0]))

    def test_joint_unknown_cell_and_cue_denominators(self):
        counts = np.array([[1, 1, 1], [2, 0, 1]])
        y = np.array([[1, 0], [1, 1], [0, 1]])
        z = np.array([[1., 0.], [1., 0.], [0., 1.]])
        mask = np.array([[1, 1], [1, 0], [1, 1]], dtype=bool)
        ctx = SimpleNamespace(y=y, known=mask, counts=counts)
        joint = joint_values(ctx, z, np.ones(3, bool))
        np.testing.assert_allclose(joint["exact_set_accuracy"], [1, 1])
        neutral = y.astype(float)
        contradiction = neutral.copy()
        contradiction[1, 1] = 0
        contradiction[0, 0] = 0
        contradiction[2, 0] = np.nan
        rates, supports = cue_flip(y, mask, neutral, contradiction, counts)
        self.assertEqual(supports["overall"], {"eligible": 4, "flipped": 1})
        self.assertAlmostEqual(rates["positive"][0], 1/3)

    def test_pooled_training_and_visual_oof(self):
        y = np.tile([0, 1], 30).astype(np.int8)
        x = np.stack([y, np.arange(len(y))/len(y)], axis=1)
        z = predict(train(x, y, np.full(len(y), .25), 1.0), x)
        self.assertTrue(np.all((z > 0) == y))
        y_full = np.repeat(y[:, None], 25, axis=1)
        ctx = SimpleNamespace(ids=list(range(len(y))), y=y[:, None], primary=[0],
                              y_full=y_full, known_full=np.ones(y_full.shape, bool))
        scores, valid = visual_oof(ctx, x)
        self.assertTrue(valid[0])
        counts = np.ones((2, len(y)), np.int64)
        values, _, support = score_arrays(ctx.y, scores, ctx.known_full[:, :1], counts)
        np.testing.assert_allclose(values["auroc"], [1., 1.])
        self.assertEqual(support[0], {"positive": 30, "negative": 30})

    def test_checkpoint_does_not_authorize_unlocked_rescue(self):
        negative = {"lower": -.2, "upper": -.1, "estimate": -.15, "valid_draws": 2000}
        positive = {"lower": .1, "upper": .2, "estimate": .15, "valid_draws": 2000}
        row = dict(routing={"e31/midpoint_visual_mean": {"auroc_drop": positive}},
                   binary=dict(format_compliance={"estimate": 1.}, constrained_logits={}),
                   joint=dict(summary={"format_compliance": {}}, by_multiplicity={},
                              multi_minus_singleton_recall=negative))
        behaviors = {m: {"contexts": dict.fromkeys(LANGUAGES, row),
                         "paired_contrasts": {"auroc": {"indic_minus_en": negative}}} for m in MODELS}
        cues = {m: {"languages": {l: {"conditional_flip": {"overall": positive}} for l in LANGUAGES},
                    "indic_minus_en": {"overall": positive}} for m in MODELS[:2]}
        plan = {"e36": {"k": [2,4]}, "common": {"midpoints": dict.fromkeys(MODELS,16)}}
        _, locks = decide(plan, behaviors, cues, {"e31": {"attention_status": "unavailable"}})
        self.assertTrue(locks["qwen"]["e36"]["authorized"])
        self.assertTrue(locks["qwen"]["visual_routing"]["eligible"])
        self.assertFalse(locks["qwen"]["visual_routing"]["authorized"])
        self.assertFalse(locks["aya"]["visual_routing"]["eligible"])
