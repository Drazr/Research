"""Verify D2 hooks and ordered prompt invariants without GPU weights."""
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np

from src.phase5.b2_adapter import P5Adapter, UnsupportedOrderedPrompt


class Tensor(np.ndarray):
    def detach(self): return self
    def float(self): return self
    def cpu(self): return self
    def numpy(self): return np.asarray(self)


class Block:
    def __init__(self):
        self.hooks=[]

    def register_forward_hook(self,hook):
        self.hooks.append(hook)
        return SimpleNamespace(remove=lambda:self.hooks.remove(hook))

    def __call__(self,matrix):
        for hook in self.hooks:
            hook(self,(),(matrix,))
        return matrix


class Mask:
    def __getitem__(self,_):
        return self

    def nonzero(self):
        return np.arange(7)


class AdapterTests(unittest.TestCase):
    def test_prefill_captures_four_depths_and_leaves_decode_alone(self):
        adapter=object.__new__(P5Adapter)
        adapter.blocks=[Block() for _ in range(4)]
        adapter.midpoint=2
        adapter.torch=SimpleNamespace(inference_mode=nullcontext,isfinite=np.isfinite)
        adapter.device_inputs=lambda _: {}
        adapter.processor=SimpleNamespace(tokenizer=SimpleNamespace(decode=lambda *args,**kwargs:"Yes"))
        prefix=np.arange(6).reshape(1,3,2).astype(np.float32).view(Tensor)
        tail=np.zeros((1,1,2),np.float32).view(Tensor)
        def generate(**_):
            for i,block in enumerate(adapter.blocks,1): block(prefix+i)
            for block in adapter.blocks: block(tail)
            return SimpleNamespace(sequences=np.array([[0,1,2,3]]))
        adapter.model=SimpleNamespace(generate=generate)
        prepared=SimpleNamespace(ids=[0,1,2],last=2)
        baseline=adapter.behavior(prepared,choices=None,limit=8)
        new=adapter.behavior(prepared,choices=None,limit=8,state=True,state_depths=(1,2,3,4))
        self.assertEqual((baseline[0],baseline[1],baseline[3]),(new[0],new[1],new[3]))
        np.testing.assert_array_equal(new[2]["pre_answer"],[6,7])
        for i in range(1,5):
            np.testing.assert_array_equal(new[2][f"d{i}_pre_answer"],[4+i,5+i])
        self.assertTrue(all(not block.hooks for block in adapter.blocks))

    def test_ordered_prompt_validates_positions(self):
        adapter=object.__new__(P5Adapter)
        adapter.key="qwen"
        adapter.config={"max_input_tokens":100}
        adapter.image_ids=[99]
        adapter.image=lambda _:object()
        adapter.encode=lambda *_:dict(input_ids=np.array([[1,2,99,99,3,4,5]]),attention_mask=Mask())
        def template(messages,**_):
            self.assertEqual([segment["type"] for segment in messages[0]["content"]],["text","image","text"])
            return "a bc [image] question"
        tokenizer=lambda *_a,**_k:{"input_ids":[1,2,99,3,4,5],
                                    "offset_mapping":[(0,1),(2,4),(5,12),(13,16),(16,20),(0,0)]}
        adapter.processor=SimpleNamespace(apply_chat_template=template,tokenizer=tokenizer)
        row=SimpleNamespace(split="SCREEN")
        canonical=SimpleNamespace(image=[1,2])
        jinja=ModuleType("jinja2.exceptions")
        jinja.TemplateError=type("TemplateError",(Exception,),{})
        with patch.dict(sys.modules,{"jinja2.exceptions":jinja}):
            prepared=adapter.prepare_ordered(row,"a bc ","question",order="caption_cue_first",
                                             purpose="preliminary_features",canonical=canonical)
            self.assertEqual(prepared.image,[2,3])
            adapter.encode=lambda *_:dict(input_ids=np.array([[99,99,1,2,3,4,5]]),attention_mask=Mask())
            with self.assertRaises(UnsupportedOrderedPrompt):
                adapter.prepare_ordered(row,"a bc ","question",order="caption_cue_first",
                                        purpose="preliminary_features",canonical=canonical)
