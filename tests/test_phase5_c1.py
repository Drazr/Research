"""C1 fixture coverage for parsing, learning, hook scope, and decision gates."""
from contextlib import nullcontext
from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np

from src.phase5.b2_adapter import P5Adapter
from src.phase5.b4_audit import parse_joint_relaxed
from src.phase5.b4_checkpoint import decision
from src.phase5.b4_rescue_gpu import CANDIDATES, choose_candidate, extend_random_match, perturbation
from src.phase5.b4_rescue_spec import learn
from src.phase5.contracts import LANGUAGES


class Tensor(np.ndarray):
    device = "cpu"

    def clone(self):
        return self.copy()


class Decoder:
    def __init__(self):
        self.hooks = []

    def register_forward_hook(self, fun):
        self.hooks.append(fun)
        return SimpleNamespace(remove=lambda: self.hooks.remove(fun))

    def __call__(self, data):
        result = (data, "unchanged cache")
        for fun in self.hooks:
            result = fun(self, (), result) or result
        return result


class C1Tests(unittest.TestCase):
    def test_quantized_norm_recovery_preserves_frozen_tolerance(self):
        def delayed(scale):
            return scale, round(scale / 4) / 4

        best = extend_random_match(delayed, 1., delayed(2), .05)
        self.assertEqual(best[1], 1.)
        def gap(scale):
            return scale, 2. if scale >= 6 else 0.

        self.assertIsNone(extend_random_match(gap, 1., gap(2), .05))

    def test_relaxed_keeps_known_set_without_redefining_strict(self):
        cats=["bike.n.01","car.n.01"]
        self.assertEqual(parse_joint_relaxed("[bike.n.01, car.n.01]",cats)[:2],
                         (cats,"unquoted_valid"))
        self.assertEqual(parse_joint_relaxed('["car.n.01","car.n.01"]',cats)[:2],
                         (["car.n.01"],"duplicate_valid"))
        self.assertEqual(parse_joint_relaxed("\x60\x60\x60json\n[]\n\x60\x60\x60",cats)[:2],([],"markdown_fenced"))
        self.assertEqual(parse_joint_relaxed("[bike.n.01, other.n.99]",cats),(None,"unparseable",["bike.n.01"]))
        self.assertIsNone(parse_joint_relaxed("[bike.n.01] [car.n.01]",cats)[0])

    def test_fit_directions_and_orthogonal_control(self):
        rng = np.random.default_rng(19)
        cat="bike.n.01"
        targets={i:{cat:i%2} for i in range(48)}
        records,vectors={},{}
        for image,lang in product(targets,LANGUAGES):
            y=bool(targets[image][cat])
            h=rng.normal(size=12)
            h[0]+=6*int(y)
            for arm,cue in (("no_cue",None),("consistent",y),("contradictory",not y)):
                key=("FIT",image,lang,None,None,"image_caption",cat,arm)
                records[key]={"cue":cue}
                x=h.copy()
                x[1]+=0 if cue is None else (3 if cue else -3)
                vectors[key]=x+rng.normal(size=12)*.1
        ctx=SimpleNamespace(categories=[cat],targets=targets,model="qwen")
        arrays,support=learn(ctx,records,vectors)
        self.assertEqual(support[cat],{"images":48,"present_images":24})
        r=arrays["control"][0]
        np.testing.assert_allclose(r.T@r,np.eye(4),atol=1e-10)
        np.testing.assert_allclose(arrays["truth"]@r,0,atol=1e-10)
        np.testing.assert_allclose(arrays["rank4"].T@r,0,atol=1e-10)
        h=vectors[next(iter(vectors))]
        np.testing.assert_allclose(perturbation(h,arrays,0,CANDIDATES[0]),0)
        delta=perturbation(h,arrays,0,CANDIDATES[2])
        np.testing.assert_allclose(arrays["rank4"].T@(h+delta-arrays["neutral"][0]),0,atol=1e-10)

    def test_hook_mutates_only_prefill_final_position(self):
        adapter=object.__new__(P5Adapter)
        block=Decoder()
        adapter.blocks=[block]
        adapter.midpoint=1
        adapter.torch=SimpleNamespace(inference_mode=nullcontext,isfinite=np.isfinite)
        adapter.device_inputs=lambda _: {}
        adapter.processor=SimpleNamespace(tokenizer=SimpleNamespace(decode=lambda *args,**kwargs:"Yes"))
        prefix=np.arange(6).reshape(1,3,2).astype(float).view(Tensor)
        original=prefix.copy()
        decode=np.zeros((1,1,2)).view(Tensor)
        trace=[]
        def generate(**_):
            trace.extend((block(prefix),block(decode)))
            return SimpleNamespace(sequences=np.array([[0,1,2,3]]))
        adapter.model=SimpleNamespace(generate=generate)
        prepared=SimpleNamespace(ids=[0,1,2],last=2)
        zero=adapter.behavior(prepared,choices=None,limit=8,intervention={1:lambda _:None})
        rescued=adapter.behavior(prepared,choices=None,limit=8,intervention={1:lambda x:x+2})
        self.assertEqual(zero,rescued)
        np.testing.assert_array_equal(trace[0][0],original)
        np.testing.assert_array_equal(prefix,original)
        np.testing.assert_array_equal(trace[2][0][0,:2],original[0,:2])
        np.testing.assert_array_equal(trace[2][0][0,2],original[0,2]+2)
        np.testing.assert_array_equal(trace[3][0],decode)
        self.assertEqual(trace[2][1],"unchanged cache")
        self.assertEqual(block.hooks,[])

    def test_dev_lock_rejects_harm_and_ties_favor_baseline(self):
        def row(i,neutral,contradictory,fmt=1):
            return dict(recipe=CANDIDATES[i],metrics=dict(no_cue=dict(auroc=neutral,format=fmt),
                                                         contradictory=dict(auroc=contradictory,format=1)))
        reports=[row(0,.9,.6),row(1,.88,.95),row(2,.9,.85,.89),row(3,.9,.7)]
        best,gain=choose_candidate(reports)
        self.assertEqual(best,CANDIDATES[3])
        self.assertAlmostEqual(gain,.1)
        self.assertEqual(choose_candidate([reports[0],row(1,.9,.6)])[0],CANDIDATES[0])

    def test_checkpoint_needs_causal_specificity_and_safety(self):
        positive={"lower":.01,"valid_draws":2000}
        zero={"lower":0.,"valid_draws":2000}
        row=dict(rescue=dict(auroc=positive,positive_recall=positive),specificity=dict(auroc=positive),
                 neutral_safety=dict(auroc=zero))
        report=dict(status="evaluated",locked_recipe=CANDIDATES[3],languages={l:row for l in LANGUAGES})
        self.assertTrue(decision(report)["advance"])
        report["languages"]["hi"]=dict(row,specificity=dict(auroc=zero))
        self.assertFalse(decision(report)["advance"])
        report["languages"]["hi"]=dict(row,cells={"random_unmatched":1})
        self.assertFalse(decision(report)["advance"])
