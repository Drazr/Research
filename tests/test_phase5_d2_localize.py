"""D2 localization split and baseline parity checks."""
from types import SimpleNamespace
import unittest

import numpy as np

from src.common.contracts import ContractError
from src.phase5.d2_score_localize import depth_curve, shifts
from src.phase5.d2_shared import parity


class LocalizationTests(unittest.TestCase):
    def test_screen_features_never_train(self):
        key=("SCREEN","a","en","caption",None,"image_caption","cat","no_cue")
        with self.assertRaisesRegex(ContractError,"FIT and SCREEN"):
            depth_curve(None,{key:{}},{},{key:np.zeros(3)},{},{})

    def test_paired_shifts_and_baseline_tolerance(self):
        key=("SCREEN","a","en","caption",None,"image_caption","cat","no_cue")
        ctx=SimpleNamespace(ids=["a"],index={"a":0},counts=np.array([[1],[1]]))
        shifts_for_en=shifts(ctx,{key:np.array([0.,0.]),(*key[:-1],"contradictory"):np.array([3.,4.])},"en")
        self.assertEqual(shifts_for_en["contradictory"]["l2"]["estimate"],5.)
        record=dict(key=[],cue=False,options={},processed_ids_sha256="hash",rendered_sha256="hash",
                    pre_answer_index=1,tokens=2,visual_tokens=1,generated_token_ids=[3],parsed=False,
                    format_status="valid",logits={"yes_minus_no":-.5})
        self.assertEqual(parity(record,record,atol=0.,rtol=0.),0.)
        with self.assertRaisesRegex(ContractError,"logits differ"):
            parity(record,dict(record,logits={"yes_minus_no":-.4}),atol=0.,rtol=0.)
