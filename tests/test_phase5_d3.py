"""D3 recipe selection, control geometry and durable chunk reuse."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from src.common.contracts import ContractError
from src.phase5.contracts import LANGUAGES
from src.phase5.d3_checkpoint import verdict
from src.phase5.d3_rescue_gpu import Runner
from src.phase5.d3_rescue_spec import controls
from src.phase5.d3_score import norm_matches
from src.phase5.d3_shared import choose_candidate, final_layer_recipes, perturbation, recipes


class D3Tests(TestCase):
    def test_replan_requires_final_layer_and_has_eleven_recipes(self):
        for model, depth in {"qwen":36,"gemma":34,"aya":32}.items():
            grid = final_layer_recipes(model,depth)
            self.assertEqual(len(grid),11)
            self.assertEqual(grid[0]["name"],"baseline")
            self.assertTrue(all(recipe["layers"] == [depth] for recipe in grid[1:]))
            with self.assertRaises(ContractError):
                final_layer_recipes(model,depth//2)

    def test_recipe_grid_ties_and_safety(self):
        grid = recipes([36, 27, 18])
        self.assertEqual(len(grid), 37)
        self.assertEqual(len(recipes([32,24,16,8])),47)
        self.assertEqual(grid[-1]["layers"], [18,27,36])

        def item(i, auc, neutral=.8, compliant=1.):
            return dict(recipe=grid[i],metrics={"no_cue":{"auroc":neutral,"format":compliant},
                                               "contradictory":{"auroc":auc}})
        baseline = item(0,.6)
        self.assertEqual(choose_candidate([baseline,item(1,.6)])[0], grid[0])
        selected, gain = choose_candidate([baseline,item(1,.72),item(2,.75,neutral=.75),
                                          item(3,.79,compliant=.85),item(36,.72)])
        self.assertEqual(selected,grid[1])
        self.assertAlmostEqual(gain,.12)

    def test_multilayer_scaling_and_control_geometry(self):
        eye = np.eye(8)
        arrays = dict(v_cat=eye[[4]],u_cue=eye[:,:4],mu_no_cue=eye[0],b_raw=np.array([.5]))
        h = np.arange(8,dtype=float)
        delta = perturbation(h,arrays,0,dict(rank=4,alpha=2.,layers=[18,27]))
        np.testing.assert_allclose(delta,[1.,-1.,-2.,-3.,4.5,0.,0.,0.])
        np.testing.assert_array_equal(perturbation(h,arrays,0,dict(rank=0,alpha=0.,layers=[])),np.zeros(8))
        with self.assertRaises(ContractError):
            # Four independent controls require at least four dimensions outside the guide.
            controls(arrays,"qwen",18,["root"])
        eye = np.eye(10)
        a = dict(v_cat=eye[[4]],u_cue=eye[:,:4])
        r = controls(a,"qwen",18,["root"])[0]
        np.testing.assert_allclose(eye[:,:5].T@r,0.,atol=1e-12)
        np.testing.assert_array_equal(r,controls(a,"qwen",18,["root"])[0])
        self.assertFalse(np.array_equal(r,controls(a,"qwen",27,["root"])[0]))

    def test_random_matches_realized_treatment_per_layer(self):
        key = ("SCREEN","image")
        treatment = {key:dict(diagnostics=[dict(layer=18,delta_l2_norm=1.),
                                          dict(layer=27,delta_l2_norm=2.)])}
        rows = {key:dict(diagnostics=[
            dict(layer=18,delta_l2_norm=1.01,matched_rescue_l2=1.,random_match_status="matched"),
            dict(layer=27,delta_l2_norm=1.96,matched_rescue_l2=2.,random_match_status="matched_extended_bracket")])}
        self.assertEqual(norm_matches(treatment,rows),(set(),{key}))
        rows[key]["diagnostics"][1]["matched_rescue_l2"] = 1.9
        with self.assertRaises(ContractError):
            norm_matches(treatment,rows)
        rows[key]["diagnostics"][1].update(matched_rescue_l2=2.,delta_l2_norm=None,
                                           random_match_status="unavailable_bf16_norm")
        rows[key].update(logits=None,parsed=None,raw_text=None,generated_token_ids=[],format_status="unavailable")
        self.assertEqual(norm_matches(treatment,rows),({key},set()))

    def test_completed_chunk_does_not_forward(self):
        runner = Runner.__new__(Runner)
        runner.ctx = SimpleNamespace(model="aya")
        runner.identity, runner.path = {}, "fixture"
        job = SimpleNamespace(key=["FIT","one"])
        record = dict(key=job.key)
        ref = dict(path="fixture",sha256="fixture")
        runner.existing = Mock(return_value=(ref,dict(rows=[record])))
        runner.evaluate = Mock(side_effect=AssertionError("recomputed a chunk"))
        with patch("builtins.print"):
            self.assertEqual(runner.chunks("sweep_00",[job],recipes([18])[0],"DEV-S",[]),([ref],[record]))
        runner.evaluate.assert_not_called()

    def test_d4_verdicts(self):
        def metric(lower, draws=2000):
            return dict(lower=lower,valid_draws=draws)
        languages = {lang:dict(rescue=dict(auroc=metric(.01),positive_recall=metric(.02)),
                              specificity=dict(auroc=metric(.01)),neutral_safety=dict(auroc=metric(-.01)),
                              cells=dict(random_unmatched=0)) for lang in LANGUAGES}
        report = dict(status="evaluated",languages=languages)
        self.assertEqual(verdict(report)[0],"causal_rescue_pass")
        languages["hi"]["cells"]["random_unmatched"] = 1
        self.assertEqual(verdict(report)[0],"partial_rescue")
        for row in languages.values():
            row["specificity"]["auroc"] = metric(.01,1899)
        self.assertEqual(verdict(report)[0],"no_go_or_downstream_locked")
        self.assertEqual(verdict(dict(status="no_go_dev_s"))[0],"no_go_or_downstream_locked")
