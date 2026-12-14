"""E3 gate coverage, lineage checks and durable checkpoint readback."""
from copy import deepcopy
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from src.common.contracts import ContractError
from src.stage3.artifacts import Store
from src.phase5.contracts import LANGUAGES, MODELS
from src.phase5.e3_checkpoint import (INPUT_KINDS, KIND, abstain_decision, make_body, offset_decision,
                                      refs_checked, save, verify_reports)


def metric(lower=.02,draws=2000):
    return dict(lower=lower,valid_draws=draws,estimate=lower)


def offset_fixture():
    paired=dict(positive_recall=metric(),balanced_accuracy=metric())
    balanced={f"conflict_gated_offset_minus_{name}":deepcopy(paired)
              for name in ("baseline","d3_raw","random_ctrl_offset")}
    full={f"unconditional_offset_minus_{name}":deepcopy(paired) for name in ("baseline","d3_raw")}
    return dict(status="evaluated",diagnostic_only=False,
                screen=dict(balanced={lang:dict(differences=deepcopy(balanced)) for lang in LANGUAGES},
                            full={lang:dict(differences=deepcopy(full)) for lang in LANGUAGES}),
                random_unmatched=dict.fromkeys(LANGUAGES,0),
                no_cue_invariance={lang:dict(identical_logits=True) for lang in LANGUAGES})


def abstain_fixture():
    def language():
        return dict(detection=dict(contradictory=dict(conflict=metric(.85)),
                                   error=dict(conflict_minus_margin=metric(.02))),
                    neutral={"0.95":dict(contrast=dict(base_minus_conflict_risk=metric(.02)))},
                    mixture={"0.75":dict(contrast=dict(margin_minus_conflict_risk=metric(.02)),
                                          conflict=dict(coverage=metric(.73)),margin=dict(coverage=metric(.75)))})
    return dict(status="evaluated",screen={lang:language() for lang in LANGUAGES})


class E3Tests(TestCase):
    def test_complete_distinct_receipts_and_lineage(self):
        groups={kind:{model:dict(path=f"{kind}/{model}/_COMPLETE.json",sha256="b"*64) for model in MODELS}
                for kind in INPUT_KINDS}
        self.assertEqual(len(refs_checked(groups)),9)
        missing=deepcopy(groups)
        del missing["offset"]["aya"]
        with self.assertRaisesRegex(ContractError,"all three"):
            refs_checked(missing)
        duplicate=deepcopy(groups)
        duplicate["geometry"]["aya"]=groups["offset"]["aya"]
        with self.assertRaisesRegex(ContractError,"Duplicate"):
            refs_checked(duplicate)
        base=dict(plan_ref="frozen-plan",model="aya",confirm_excluded=True)
        d3={"path":"p","sha256":"b"*64}
        def verify_fixture(store,ref,kind,fields):
            self.assertEqual(fields["plan_ref"],base["plan_ref"])
            self.assertEqual(fields["d3"],d3)
            self.assertEqual(fields["model"],"aya")
            if kind==INPUT_KINDS["abstain"][0]:
                raise ContractError("Wrong E2 lineage")
            return fields
        with patch("src.phase5.e3_checkpoint.verify_output",side_effect=verify_fixture):
            with self.assertRaisesRegex(ContractError,"Wrong E2 lineage"):
                verify_reports(Mock(),base,d3,groups,"aya")

    def test_offset_decisions_and_unmatched_gate(self):
        report=offset_fixture()
        self.assertEqual(offset_decision("aya",report)["verdict"],"advance_to_d4_confirm")
        report["random_unmatched"]["hi"]=1
        self.assertEqual(offset_decision("aya",report)["verdict"],"screen_partial")
        for item in report["no_cue_invariance"].values():
            item["identical_logits"]=False
        for item in report["screen"]["full"].values():
            item["differences"]["unconditional_offset_minus_baseline"]["positive_recall"]=metric(0.)
        self.assertEqual(offset_decision("aya",report)["verdict"],"park_offset")
        report["diagnostic_only"]=True
        self.assertEqual(offset_decision("gemma",report)["verdict"],"park_offset")

    def test_abstention_decisions_require_supported_intervals(self):
        report=abstain_fixture()
        self.assertEqual(abstain_decision(report)["verdict"],"advance_to_d4_confirm")
        for item in report["screen"].values():
            item["detection"]["error"]["conflict_minus_margin"]=metric(-.01)
        self.assertEqual(abstain_decision(report)["verdict"],"advance_to_d4_confirm")
        report["screen"]["hi"]["mixture"]["0.75"]["contrast"]["margin_minus_conflict_risk"]=metric(.02,1899)
        self.assertEqual(abstain_decision(report)["verdict"],"screen_partial")
        for item in report["screen"].values():
            item["neutral"]["0.95"]["contrast"]["base_minus_conflict_risk"]=metric(-.01)
        self.assertEqual(abstain_decision(report)["verdict"],"park_abstain")

    def test_checkpoint_readback_has_no_confirm_authority(self):
        geometry={model:{"norm_weighted":{"cue_to_truth_ratio":1.,"absolute_cue_polarity":.5}} for model in MODELS}
        offset={model:dict(verdict="park_offset") for model in MODELS}
        abstain={model:dict(verdict="advance_to_d4_confirm") for model in MODELS}
        params={model:dict(e2={"reference":model}) for model in MODELS}
        body=make_body({}, {},geometry,offset,abstain,params,{"path":"legacy-confirm-lock"})
        self.assertFalse(body["confirm_authorized"])
        self.assertTrue(body["confirm_excluded"])
        self.assertFalse(body["d4_confirm_bindings"]["applies_to_existing_confirm_lock"])
        self.assertTrue(body["d4_confirm_bindings"]["e2_all_models_pass"])
        with TemporaryDirectory() as directory:
            store=Store(directory,{"split_seed":"fixture"})
            store.dataset="a"*64
            ref,review=save(store,body,[])
            self.assertEqual(store.json(ref,"body.json",KIND),body)
            self.assertEqual(store.payload(ref,"e3_review.md",KIND),review.encode())
            self.assertEqual(save(store,body,[])[0],ref)
