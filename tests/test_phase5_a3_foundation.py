
"""Regression fixtures for A3 routing, annotation provenance, and paired contrasts."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from src.common.contracts import ContractError
from src.phase5.a3_common import advancing, fit_selected, screen_metrics
from src.phase5.a3_dir2 import root_mentions
from src.phase5.a3_dir4 import penalty_fit, prototypes
from src.phase5.a3_dir5 import turnover


class A3Tests(TestCase):
    def test_only_a_joint_advance_opens_follow_up(self):
        route={"dir2_source_stratify":{
            "e02_image_gain":{"decision":"advance","model_decisions":["advance","advance"]}},
            "dir2_e33_langid":{"language_projection":{"decision":"park","model_decisions":["park","park"]}}}
        self.assertEqual(advancing(route,"dir2_e32"),[("dir2_source_stratify","e02_image_gain")])
        route["dir2_source_stratify"]["e02_image_gain"]["model_decisions"][1]="park"
        self.assertEqual(advancing(route,"dir2_aya_e33"),[])

    def test_proxy_hierarchy_and_cycle_guard(self):
        synsets=[[0,1,"bird","child",0]]
        self.assertEqual(root_mentions(synsets,{"child":"branch","branch":"root"},["root"]),{"root"})
        with self.assertRaises(ContractError):
            root_mentions(synsets,{"child":"branch","branch":"child"},["root"])

    def test_same_example_caps_in_bootstrap(self):
        y=np.array([[0],[0],[1],[1]]*10)
        ctx=SimpleNamespace(y=y,known=np.ones_like(y,dtype=bool),primary=[0],counts=np.ones((2,len(y)),dtype=int))
        z=8*y.astype(float)-4
        scores=screen_metrics(ctx,(z,np.ones(1,dtype=bool)))
        np.testing.assert_array_equal(scores["auroc"],np.ones(2))
        np.testing.assert_array_equal(scores["ap"],np.ones(2))
        self.assertTrue((scores["nll"]<.02).all())

    def test_fit_selected_uses_explicit_dev_s_only(self):
        x=np.arange(12,dtype=float).reshape(6,2)
        y=np.zeros((6,25),dtype=int)
        mask=np.ones_like(y,dtype=bool)
        valid=np.ones(25,dtype=bool)
        with patch("src.phase5.a3_common.fit_heads",return_value=(np.zeros((25,2)),np.zeros(25),valid,[])), \
             patch("src.phase5.a3_common.metrics",return_value={"selection_score":.6}) as evaluate:
            _,detail=fit_selected(x,y,mask,[("hi",x,y,mask)],primary=[0])
        self.assertEqual(detail["C"],.01)
        self.assertTrue(all(v.args[4]==["hi"]*6 for v in evaluate.call_args_list))

    def test_penalty_shrinks_pooling_difference(self):
        x=np.array([[-2.,-1.],[-1.,-1.],[1.,1.],[2.,1.]]*10)
        y=np.zeros((len(x),25),dtype=int)
        y[:,0]=x[:,0]>0
        known=np.ones_like(y,dtype=bool)
        dx=np.tile([1.,1.],(len(x),1))
        baseline,*_=penalty_fit(x,dx,y,known,1.,0.,[0])
        penalized,*_=penalty_fit(x,dx,y,known,1.,1.,[0])
        self.assertLess(np.mean((dx@penalized[0])**2),np.mean((dx@baseline[0])**2))

    def test_category_anchor_and_turnover(self):
        y=np.array([[0],[1]]*22)
        known=np.ones_like(y,dtype=bool)
        x=np.column_stack([y[:,0],y[:,0]*2])
        np.testing.assert_array_equal(prototypes(x,y,known,[0]),[[1,2]])
        rates=turnover(np.array([[1,-1],[-1,-1],[1,-1],[1,1]]),
                       np.array([True,False]),np.ones((1,2)))
        np.testing.assert_array_equal(rates[:,0],[.5,.5,0.,.25])
