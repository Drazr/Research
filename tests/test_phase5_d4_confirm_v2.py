"""Verify CONFIRM amendment parity, draw extension and token compatibility."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from src.common.contracts import ContractError
from src.phase5.confirm_v2.gpu import LegacyRunner, Runner, exact_prefix
from src.phase5.confirm_v2.plan import design, draws, lanes
from src.phase5.confirm_v2.score import bound, first_decision
from src.phase5.d4_shared import bootstrap


class RevisedD4Tests(TestCase):
    def test_resumes_legacy_chunk_using_original_identity(self):
        runner=Runner.__new__(Runner)
        runner.path="outputs/new"
        runner.old_path="outputs/old"
        runner.old_identity={"token_mode":"legacy"}
        runner.legacy_smoke={"path":"old-smoke"}
        chunk={"lane":"no_cue","offset":0,"rows":256,"request_sha256":"inventory","rescue_refs":[]}
        revised=dict(chunk,token_mode="new",smoke={"path":"new-smoke"})
        legacy=dict(chunk,token_mode="legacy",smoke=runner.legacy_smoke)
        with patch.object(LegacyRunner,"existing",side_effect=[(None,None),({"path":"old-chunk"},legacy)]) as read:
            self.assertEqual(runner.existing("outputs/new/no_cue/00000","chunk",revised),
                             ({"path":"old-chunk"},legacy))
            read.assert_called_with("outputs/old/no_cue/00000","chunk",legacy)
        with patch.object(LegacyRunner,"existing",side_effect=[({"path":"new-chunk"},revised),
                                                                ({"path":"old-chunk"},legacy)]):
            with self.assertRaisesRegex(ContractError,"same revised and legacy chunk"):
                runner.existing("outputs/new/no_cue/00000","chunk",revised)

    def test_draws_extend_original_sequence(self):
        old=bootstrap(20)
        extended=draws(20,20_000)
        self.assertEqual(extended.shape,(20_000,20))
        np.testing.assert_array_equal(extended[:len(old)],old)
        np.testing.assert_array_equal(extended.sum(1),20)

    def test_schedule_and_explicit_conflict_negative(self):
        options=design(False)
        self.assertEqual(lanes(options,"aya"),["no_cue","contradictory","rescue","random","neutral"])
        self.assertEqual(lanes(options,"gemma"),["no_cue","contradictory"])
        self.assertEqual(options["conflict_negative_arm"],"no_cue")
        self.assertEqual(design(True)["conflict_negative_arm"],"consistent")

    def test_prefix_reuse_ignores_suffix_and_full_answer_parse(self):
        old=dict(generated_token_ids=[7,8],logits={"yes_minus_no":1.},key=[],
                 cue=None,processed_ids_sha256="fixture",options={"ids":{"Yes":7,"No":4}},diagnostics=[],
                 parsed=None)
        new=dict(old,generated_token_ids=[7],parsed=True)
        values={"pre_answer":np.array([1.,2.])}
        exact_prefix(old,new,values,values)
        self.assertEqual(first_decision(old),first_decision(new))
        with self.assertRaises(ContractError):
            exact_prefix(old,dict(new,logits={"yes_minus_no":1.01}),values,values)
        with self.assertRaises(ContractError):
            exact_prefix(old,new,values,{"pre_answer":np.array([1.,3.])})

    def test_bound_requires_19000_draws_and_positive_margin(self):
        self.assertFalse(bound(np.full(19000,.2),.15)["passed"])
        self.assertTrue(bound(np.full(19001,.2),.15)["passed"])
        self.assertFalse(bound(np.full(19001,.04),0.,point_floor=.05)["passed"])
