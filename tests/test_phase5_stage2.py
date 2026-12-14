
"""Focused regression checks for Phase 5 Phase A2/B2 handoffs."""
import json
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import Mock, call, patch

import numpy as np
from sklearn.metrics import roc_auc_score

from src.common.contracts import ContractError, ModelInput
from src.stage3.artifacts import Store
from src.phase5 import prompts
from src.phase5.a2_cached import flip_excess
from src.phase5.a2_common import CpuLane, auc_draws, random_orthogonal_bases
from src.phase5.a2_consistency import paired_indexes
from src.phase5.b2_adapter import Prepared, attention_partitions, select_decoder_offload
from src.phase5.b2_run import Request, behavior_requests, canonical_requests, compare_aya_fit_features, fit_inventory, smoke, verify_chunk, CHUNK_KIND
from src.phase5.contracts import LANGUAGES, ROOT
from src.phase5.stage2 import publish_body


def fixture_row(i, l, split):
    return ModelInput(i, "data/a.jpg", "a"*64, l, f"{i}/{l}", "a b", split)


class Stage2Tests(TestCase):
    def test_aya_fit_parity_distinguishes_token_and_feature_differences(self):
        anchor = np.array([[1.,2.],[3.,4.]],dtype="<f4")
        pools = ["last_caption","caption_mean"]
        tokens = compare_aya_fit_features(anchor,anchor,4,5,pools)
        self.assertFalse(tokens["exact"])
        self.assertTrue(all(item["equal"] for item in tokens["pools"].values()))
        changed = anchor.copy()
        changed[0,0] += .125
        features = compare_aya_fit_features(changed,anchor,5,5,pools)
        self.assertFalse(features["exact"])
        self.assertEqual(features["pools"]["last_caption"]["max_abs_difference"],.125)
        self.assertTrue(features["pools"]["caption_mean"]["equal"])

    def test_e31_fit_audit_reuses_inventory_and_rechecks_extrema(self):
        protocol = json.loads((ROOT/"configs/protocol.json").read_text(encoding="utf-8"))
        jobs = [Request(fixture_row(f"{i:016x}","en","FIT"),"image_caption") for i in range(9)]
        plan = {"path":"phase5/test/_COMPLETE.json","sha256":"a"*64}
        adapter = Mock(config={"revision":"fixed"})
        calls = []

        def encode(adapter,job,categories,smoke):
            count = int(job.row.image_id,16) + 1
            calls.append(count)
            return Mock(ids=[0]*count,image=[0])

        with tempfile.TemporaryDirectory() as directory, patch("src.phase5.b2_run.prepare_request", new=encode):
            store=Store(directory,protocol)
            store.dataset="1"*64
            largest, shortest, ref=fit_inventory(adapter,jobs,[],store=store,plan_ref=plan)
            self.assertEqual(len(calls),9)
            calls.clear()
            cached_largest,cached_shortest,_=fit_inventory(adapter,jobs,[],store=store,plan_ref=plan,resume=ref)
            self.assertEqual((cached_largest,cached_shortest),(largest,shortest))
            self.assertEqual(len(calls),2)

    def test_e31_offload_selects_only_enough_decoder_blocks(self):
        parameter = Mock(device=Mock(type="cuda"))
        parameter.numel.return_value = 1024
        parameter.element_size.return_value = 2
        block = Mock()
        block.parameters.return_value = [parameter]
        self.assertEqual(select_decoder_offload([block]*4, 5000), ([3,2,1],6144))
        with self.assertRaises(ContractError):
            select_decoder_offload([block]*2, 5000)

    def test_e31_smoke_retries_visual_oom_with_exact_parity(self):
        class OOM(RuntimeError):
            pass

        short, long = ("0"*15 + n for n in "12")
        fit = {(i, l):fixture_row(i,l,"FIT") for i in (short,long) for l in LANGUAGES}
        plan = {"common":{"categories":["vehicle.n.01","plant.n.02"]},
                "fit_smoke_seed_rows":dict.fromkeys(LANGUAGES, short)}
        cuda = Mock(OutOfMemoryError=OOM)
        cuda.max_memory_reserved.return_value = 0
        adapter = Mock(torch=Mock(cuda=cuda), config={"repeat_atol":0., "repeat_rtol":0.})
        offload = {"decoder_blocks":[31,32], "parameter_bytes":4096, "execution_device":"cuda:0"}
        adapter.enable_e31_weight_offload.return_value = offload

        def extract(adapter, job, categories, lane, attention, smoke):
            if job.row.image_id == long and adapter.enable_e31_weight_offload.call_count < 2:
                raise OOM("fixture")
            self.assertFalse(attention)
            return {"key":job.key}, {"d8_visual_mean":np.array([1.],dtype="<f4")}

        def prepare(adapter, job, categories, smoke):
            return Mock(ids=[0,1] if job.row.image_id == long else [0], image=[0])

        with patch("src.phase5.b2_run.prepare_request", side_effect=prepare), \
             patch("src.phase5.b2_run.check_fit_aya", return_value={}), \
             patch("src.phase5.b2_run.run_canonical", side_effect=extract):
            receipt = smoke(adapter,None,plan,"aya_e31","aya",fit,{})
        self.assertEqual(receipt["visual_backend"],"eager_cpu_weight_offload")
        self.assertEqual(receipt["weight_offload"],offload)
        self.assertEqual(adapter.enable_e31_weight_offload.call_args_list,
                         [call(4 * 1024**3),call(6 * 1024**3)])
        self.assertEqual(receipt["attention_status"],"unavailable")
        self.assertTrue(receipt["visual_backend_parity"]["exact"])

    def test_cpu_lane_selects_vlm_groups_without_model_on_e03(self):
        plan = {"lanes": {"qwen": {"dir1": {"status": "ready"}}},
                "common": {"categories": ["category"], "midpoints": {"qwen": 16},
                           "ids": {"SCREEN": ["01", "02"]}}}
        fit = {"groups": {"text": {"source": "e03"},
                          "gemma": {"source": "vlm", "model": "gemma"},
                          "selected": {"source": "vlm", "model": "qwen",
                                       "condition": "image_caption", "site": "decoder:16:caption_mean",
                                       "language": "en"}},
               "targets": {"01": {"values": [1]}, "02": {"values": [None]}}}
        stage4 = Mock()
        stage4.fit = fit
        stage4.__getitem__ = Mock(return_value=["category"])
        binding = Mock(stage4_plan=stage4)
        with patch("src.phase5.a2_common.load_plan", return_value=(None, {}, plan, binding)), \
             patch("src.phase5.a2_common.load_bootstrap", return_value=np.array([[0, 1]])):
            lane = CpuLane(None, {}, "dir1", "qwen")
        self.assertEqual(lane.groups, {("image_caption", "decoder:16:caption_mean", "en"): "selected"})
        np.testing.assert_array_equal(lane.known, [[True], [False]])

    def test_auc_ties_and_paired_weights(self):
        y = np.array([0,1,0,1,0,1])
        score = np.array([.1,.2,.3,.2,.6,.7])
        known = np.array([True,True,True,True,False,True])
        weights = np.array([[1,1,1,1,1,1],[2,0,1,2,2,0],[1,0,1,0,0,0]])
        actual = auc_draws(y, score, known, weights)
        expected = [roc_auc_score(y[known], score[known],sample_weight=w[known]) for w in weights[:2]]
        np.testing.assert_allclose(actual[:2],expected)
        self.assertTrue(np.isnan(actual[-1]))

    def test_controls_and_same_label_matching(self):
        kwargs = dict(seed_key="qwen|screen",n_controls=8)
        controls = random_orthogonal_bases(25,3,**kwargs)
        self.assertEqual(len(controls),8)
        for left,right in zip(controls,random_orthogonal_bases(25,3,**kwargs)):
            np.testing.assert_array_equal(left,right)
            np.testing.assert_allclose(left.T@left,np.eye(3),atol=1e-14)
        y = np.array([0,0,1,1,1])
        a,b = paired_indexes([str(i) for i in range(len(y))],y,"different_image","en-te")
        self.assertTrue(np.all(a!=b))
        np.testing.assert_array_equal(y[a],y[b])

    def test_concordance_directionality_and_support(self):
        before = np.zeros((20,2),bool)
        after = before.copy()
        after[:10] = True
        observed,support = flip_excess(before,after,np.ones((1,20),dtype=int))
        np.testing.assert_allclose(observed,[.25])
        self.assertEqual(support,[{"flips":10,"nonflips":10}]*2)
        after[:2] = False
        below,_ = flip_excess(before,after,np.ones((1,20),dtype=int))
        self.assertTrue(np.isnan(below).all())

    def test_neutral_sharing_cues_unknown_and_aya_split_ownership(self):
        a,b,c = ("000000000000000"+i for i in "123")
        cat,missing = "vehicle.n.01","plant.n.02"
        rows = {(i,l):fixture_row(i,l,split) for i,split in ((a,"FIT"),(b,"DEV-C"),(c,"SCREEN")) for l in LANGUAGES}
        plan = {"common":{"ids":{"FIT":[a],"DEV-C":[b],"SCREEN":[c]},"categories":[cat,missing]},
                "e38":{"screen_visual_fallback":[],"fit_panels":[{"ready":True,"members":{"1":[a]},"category":cat}]},
                "expected_coverage":{"e35_binary_upper":10,"e35_joint":5,"e38_screen_cued_upper":8}}
        targets={a:{cat:1,missing:1},c:{cat:0,missing:None}}
        e35=behavior_requests(plan,"e35",rows,targets)
        e38=behavior_requests(plan,"e38",rows,targets)
        self.assertEqual(len(e35["neutral"]),4)
        self.assertEqual(len(e38["fit"]),12)
        self.assertEqual(len(e38["screen_cued"]),8)
        for base in e35["neutral"]:
            self.assertEqual(base.arm,"no_cue")
            choices=[r for r in e38["screen_cued"] if r.row.row_key==base.row.row_key]
            self.assertEqual({r.category for r in choices},{cat})
            text=prompts.prompt([cat,missing],base.row.caption_text,cat)
            for choice in choices:
                cue=prompts.CUE.format(category=cat,value="present" if choice.cue else "absent")
                actual=prompts.prompt([cat,missing],choice.row.caption_text,choice.category,choice.cue)
                self.assertEqual(actual.replace(cue,"",1),text)
                self.assertEqual(choice.cue,choice.arm=="contradictory")
        parts,_=canonical_requests(None,plan,"aya_midpoint",rows)
        self.assertEqual(list(parts),["dev-c_image_caption","screen_image_caption","dev-c_caption_only","screen_caption_only"])
        self.assertTrue(all(len(views)==4 for views in parts.values()))

    def test_decoder_positions_and_attention(self):
        attention=Mock()
        attention.nonzero.return_value.flatten.return_value.tolist.return_value=[0,1,2,3]
        p=Prepared({"attention_mask":[attention]},"a",[10,11,12,13],[1],[2])
        self.assertEqual(p.last,3)
        attention.nonzero.return_value.flatten.return_value.tolist.return_value=[0,2,3]
        with self.assertRaises(ContractError):
            _=p.last
        np.testing.assert_allclose(attention_partitions(np.array([.1,.4,.45,.05]),[2],[1]),[.4,.45,.15])
        with self.assertRaises(ContractError):
            attention_partitions(np.array([.1,.2,.25,.05]),[2],[1])

    def test_chunk_rejects_foreign_missing_and_corrupt_payload(self):
        protocol=json.loads((ROOT/"configs/protocol.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as directory:
            store=Store(directory,protocol)
            store.dataset="1"*64
            key=["SCREEN","0000000000000001",None]
            identity={"worker":"e35","model":"gemma"}
            ref=publish_body(store,"track_b/outputs/b2/example",CHUNK_KIND,
                  dict(identity,rows=[{"key":key}],feature_rows={"state":[0]}),[],
                  {"state":np.ones((1,3),dtype="<f4")})
            verify_chunk(store,ref,identity,[key],{"state":[0]})
            with self.assertRaises(ContractError):
                verify_chunk(store,ref,dict(identity,model="aya"),[key])
            with self.assertRaises(ContractError):
                verify_chunk(store,ref,identity,[key],{})
            (Path(directory)/ref["path"]).with_name("state.npy").write_bytes(b"wrong")
            fresh=Store(directory,protocol)
            with self.assertRaises(ContractError):
                verify_chunk(fresh,ref,identity,[key])
