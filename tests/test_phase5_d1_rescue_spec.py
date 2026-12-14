"""D1 FIT-only replay, geometry, and deterministic control fixtures."""
from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np

from src.common.contracts import ContractError
from src.phase5.b3_e38 import probes
from src.phase5.contracts import LANGUAGES
from src.phase5.d1_rescue_spec import fit_spec


class SpecTests(unittest.TestCase):
    def test_fit_only_replay_and_orthogonal_controls(self):
        rng=np.random.default_rng(184)
        cat="food.n.01"
        targets={i:{cat:i%2} for i in range(50)}
        context=SimpleNamespace(model="gemma",categories=[cat],columns={cat:0},targets=targets,
            y=np.empty((0,1)),plan={"e38":dict(pooled_languages=list(LANGUAGES),regularization_c=1.,
                                              fit_folds={i:i%5 for i in targets})})
        rows,vectors={},{}
        for iid,lang in product(targets,LANGUAGES):
            y=bool(targets[iid][cat])
            base=rng.normal(size=14)+np.eye(14)[0]*int(y)*4
            for arm,cue in (("no_cue",None),("consistent",y),("contradictory",not y)):
                key=("FIT",iid,lang,None,None,"image_caption",cat,arm)
                rows[key]=dict(cue=cue)
                vectors[key]=base+np.eye(14)[1]*(0 if cue is None else 2 if cue else -2)+rng.normal(size=14)*.15
        _,reference=probes(context,vectors,{})
        arrays,info=fit_spec(context,rows,vectors,reference)
        second,_=fit_spec(context,rows,vectors,reference)
        self.assertTrue(info["fit_cv_accuracy_parity"])
        self.assertEqual(arrays["r_ctrl"].shape,(1,14,4))
        np.testing.assert_array_equal(arrays["r_ctrl"],second["r_ctrl"])
        np.testing.assert_allclose(np.linalg.norm(arrays["v_cat"],axis=1),1,atol=1e-10)
        np.testing.assert_allclose(arrays["v_cat_orth"]@arrays["u_cue"],0,atol=1e-10)
        controls=arrays["r_ctrl"][0]
        np.testing.assert_allclose(controls.T@controls,np.eye(4),atol=1e-10)
        np.testing.assert_allclose(arrays["u_cue"].T@controls,0,atol=1e-10)
        np.testing.assert_allclose(arrays["v_cat"]@controls,0,atol=1e-10)
        bad=("SCREEN",*next(iter(rows))[1:])
        with self.assertRaisesRegex(ContractError,"entirely from FIT"):
            fit_spec(context,dict(rows,**{})|{bad:{}},vectors|{bad:np.zeros(14)},reference)
