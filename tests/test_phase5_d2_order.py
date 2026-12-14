"""Verify pairing uses a shared known-cell population."""
import unittest

import numpy as np

from src.phase5.b3_common import Lane
from src.phase5.contracts import LANGUAGES
from src.phase5.d2_score_order import contrasts


class OrderTests(unittest.TestCase):
    def test_improved_rank_and_paired_cue_flip(self):
        ctx=object.__new__(Lane)
        ctx.ids=[str(i) for i in range(40)]
        ctx.index={i:int(i) for i in ctx.ids}
        ctx.columns={"cat":0}
        ctx.y=np.repeat([0,1],20).reshape(-1,1)
        ctx.known=np.ones((40,1),bool)
        ctx.counts=np.ones((2,40),np.int64)
        base,ordered={},{}
        for lang in LANGUAGES:
            for i,y in enumerate(ctx.y[:,0]):
                for arm in ("no_cue","contradictory"):
                    key=("SCREEN",str(i),lang,"caption",None,"image_caption","cat",arm)
                    bad=not bool(y) if arm=="contradictory" else bool(y)
                    row=dict(key=list(key),cue=None if arm=="no_cue" else not bool(y),visual_tokens=10)
                    base[key]=dict(row,parsed=bad,logits={"yes_minus_no":1. if bad else -1.})
                    ordered[key]=dict(row,parsed=bool(y),logits={"yes_minus_no":1. if y else -1.})
        result=contrasts(ctx,ordered,base)
        delta=result["languages"]["hi"]["delta"]
        self.assertEqual(delta["contradictory"]["auroc"]["estimate"],1.)
        self.assertEqual(delta["paired_cue_flip"]["positive"]["estimate"],-1.)
        self.assertEqual(delta["no_cue"]["auroc"]["estimate"],0.)
