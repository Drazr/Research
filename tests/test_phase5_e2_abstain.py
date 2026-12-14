"""Check E2 split boundaries, paired risk and frozen parameters."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from src.common.contracts import ContractError
from src.phase5.contracts import LANGUAGES
from src.phase5.e2_abstain import ARMS, evaluations, fit_detector, probabilities, thresholds


class E2Tests(TestCase):
    def test_calibration_uses_fit_and_grouped_folds(self):
        with self.assertRaisesRegex(ContractError,"FIT only"):
            fit_detector(None,{("SCREEN",):{}},{("SCREEN",):[1.]})
        vectors,rows={},{}
        for image in range(10):
            for lang in LANGUAGES:
                for arm in ARMS:
                    key=("FIT",str(image),lang,"caption",None,"image_caption","root",arm)
                    vectors[key]=np.array([arm=="contradictory",image],dtype=np.float32)
                    rows[key]=dict(logits={"yes_minus_no":float(image+1)})
        ctx=SimpleNamespace(categories=["root"],plan={"e38":{"fit_folds":{str(i):i%5 for i in range(10)}}})
        calls=[]
        def train(x,y,weights,c):
            calls.append(set(x[:,1]))
            np.testing.assert_allclose(weights,np.where(y==1,1/4,1/8))
            self.assertEqual(c,1.)
            return dict(mean=np.zeros(2),scale=np.ones(2),center=True),np.array([2.,0.]),0.,True
        with patch("src.phase5.e2_abstain.train",side_effect=train):
            arrays,report=fit_detector(ctx,rows,vectors)
        self.assertEqual(calls[:5],[set(range(10))-{f,f+5} for f in range(5)])
        self.assertEqual(calls[-1],set(range(10)))
        self.assertEqual(report["fit_rows"],120)
        evaluated=probabilities(ctx.categories,arrays,vectors)
        self.assertEqual(evaluated,probabilities(ctx.categories,{k:v.copy() for k,v in arrays.items()},vectors))

    def test_monotonic_frozen_cutoffs(self):
        v=np.arange(20,dtype=float)/20
        results=thresholds(v,2*v,np.ones(20,bool))
        self.assertGreaterEqual(results["neutral"]["0.95"]["conflict"],results["neutral"]["0.9"]["conflict"])
        for low,high in (("0.5","0.75"),("0.75","0.9")):
            self.assertLessEqual(results["mixture"][low]["conflict"],results["mixture"][high]["conflict"])
            self.assertGreaterEqual(results["mixture"][low]["margin"],results["mixture"][high]["margin"])

    def test_conflict_policy_improves_risk_on_overconfident_false_cues(self):
        rows,scores={},{}
        images=[str(i) for i in range(40)]
        targets={iid:{"root":int(iid)%2} for iid in images}
        for iid in images:
            truth=targets[iid]["root"]
            for lang in LANGUAGES:
                for arm in ARMS:
                    contradictory=arm=="contradictory"
                    decision=(1-truth) if contradictory else truth
                    key=("SCREEN",iid,lang,"caption",None,"image_caption","root",arm)
                    rows[key]=dict(parsed=bool(decision),logits={"yes_minus_no":(2*decision-1)*(5 if contradictory else 1)})
                    scores[key]=.9 if contradictory else .1
        ctx=SimpleNamespace(counts=np.ones((3,40),dtype=int),targets=targets,
                            index={iid:i for i,iid in enumerate(images)})
        result,_=evaluations(ctx,rows,scores,{"mixture":{"0.5":{"conflict":.5,"margin":3.}}})
        row=result["en"]["mixture"]["0.5"]
        self.assertEqual(row["conflict"]["retained_error"][0],0.)
        self.assertEqual(row["margin"]["retained_error"][0],1.)
        self.assertEqual(row["conflict"]["erasure_capture"][0],1.)
        self.assertAlmostEqual(row["random_expected"]["retained_error"][0],1/3)
