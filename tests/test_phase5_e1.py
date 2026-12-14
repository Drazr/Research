"""E1 numerical geometry, leakage guards and decision controls."""
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from src.common.contracts import ContractError
from src.phase5.e1_offset_recovery import choose_offsets, fit_gate, gated, neutral_support, threshold
from src.phase5.e1_readout_geometry import alignment, select_output_tensor, tensor_slice, unit


class E1Tests(TestCase):
    def test_neutral_support_is_json_serializable(self):
        rows={("DEV-S","a","en","id",None,"image_caption","root","no_cue"):
              dict(logits={"yes_minus_no":0.}),
              ("DEV-S","b","en","id",None,"image_caption","root","no_cue"):dict(logits=None)}
        counts=neutral_support(rows)
        self.assertEqual(counts,{"en":1,"hi":0,"bn":0,"te":0})
        self.assertEqual(json.loads(json.dumps(counts)),counts)

    def test_output_tensor_requires_resolved_tying(self):
        self.assertEqual(select_output_tensor({"lm_head.weight": "shard"}, "config.json"),
                         ("lm_head.weight", "stored_lm_head"))
        mapping={"model.language_model.embed_tokens.weight":"text", "vision.embed_tokens.weight":"vision"}
        decoder=SimpleNamespace(tie_word_embeddings=True)
        config=Mock()
        config.get_text_config.return_value=decoder
        loader=Mock(return_value=config)
        with patch.dict("sys.modules", {"transformers":SimpleNamespace(AutoConfig=SimpleNamespace(from_pretrained=loader))}):
            self.assertEqual(select_output_tensor(mapping,"config.json"),
                             ("model.language_model.embed_tokens.weight","tied_text_embeddings"))
            loader.assert_called_once_with("config.json",local_files_only=True,trust_remote_code=False)
            config.get_text_config.assert_called_once_with(decoder=True)
            decoder.tie_word_embeddings=False
            with self.assertRaisesRegex(ContractError,"disables weight tying"):
                select_output_tensor(mapping,"config.json")

    def test_bf16_weight_slice_and_cosine(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"test.safetensors"
            source=np.array([[0.,1.,2.],[3.,4.,5.]],dtype=np.float32)
            payload=(source.view(np.uint32)>>16).astype("<u2").tobytes()
            meta=json.dumps({"head":{"shape":[2,3],"dtype":"BF16","data_offsets":[0,len(payload)]}}).encode()
            path.write_bytes(struct.pack("<Q",len(meta))+meta+payload)
            np.testing.assert_array_equal(tensor_slice(path,"head",1),source[1])
        basis=np.eye(4)
        axis=unit(np.array([3.,4.,0.,0.]))
        result=alignment(axis,basis[0],dict(v_cat=basis[1:3],u_cue=basis))
        self.assertAlmostEqual(result["cue_to_truth_ratio"],1.5)
        self.assertEqual(result["rank4_projection"],1.)

    def test_split_guards_and_false_trigger(self):
        with self.assertRaises(ContractError):
            fit_gate(None,{("SCREEN",):np.array([1.])})
        with self.assertRaises(ContractError):
            choose_offsets({("SCREEN",):{}},None)
        scores=np.array([.1]*19+[.6])
        self.assertEqual(threshold(scores,.05),.1)
        self.assertEqual(threshold(scores,.01),.6)

    def test_gate_keeps_neutral_and_uses_strict_cutoff(self):
        offsets={"present":-4.,"absent":4.}
        self.assertEqual(gated(-2.,2.,None,.99,.5,offsets),-2.)
        self.assertEqual(gated(-2.,2.,False,.5,.5,offsets),-2.)
        self.assertEqual(gated(-2.,2.,False,.51,.5,offsets),6.)

    def test_offset_grid_prefers_smallest_tied_offset(self):
        cat="root"
        ctx=SimpleNamespace(categories=[cat],targets={"a":{cat:1},"b":{cat:0}})
        rows={("DEV-S","a","en","id",None,"image_caption",cat,"contradictory"):
                  dict(cue=False,logits={"yes_minus_no":-1.}),
              ("DEV-S","b","en","id",None,"image_caption",cat,"contradictory"):
                  dict(cue=True,logits={"yes_minus_no":1.})}
        self.assertEqual(choose_offsets(rows,ctx)[0],{"absent":1.5,"present":-1.})

    def test_sparse_optional_categories_keep_pooled_offsets(self):
        categories=["root","missing","one_sign"]
        ctx=SimpleNamespace(categories=categories,targets={"a":{"root":1,"one_sign":1},"b":{"root":0}})
        rows={("DEV-S","a","en","id",None,"image_caption","root","contradictory"):
                  dict(cue=False,logits={"yes_minus_no":-1.}),
              ("DEV-S","b","en","id",None,"image_caption","root","contradictory"):
                  dict(cue=True,logits={"yes_minus_no":1.}),
              ("DEV-S","a","en","id",None,"image_caption","one_sign","contradictory"):
                  dict(cue=False,logits={"yes_minus_no":-1.})}
        pooled,_,diagnostic=choose_offsets(rows,ctx)
        self.assertEqual(pooled,{"absent":1.5,"present":-1.})
        self.assertEqual(diagnostic["missing"]["offsets"],{"absent":None,"present":None})
        self.assertEqual(diagnostic["one_sign"]["offsets"],{"absent":1.5,"present":None})
        self.assertEqual(diagnostic["one_sign"]["support"]["present"]["rows"],0)
        with self.assertRaisesRegex(ContractError,"No pooled DEV-S support"):
            choose_offsets({key:row for key,row in rows.items() if row["cue"] is False},ctx)
