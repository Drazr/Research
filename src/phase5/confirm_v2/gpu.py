"""Apply one-token decoding after FIT parity and reuse compatible D4 chunks."""
import json
from pathlib import Path

import numpy as np

from src.common.contracts import fingerprint
from src.stage2.schema import check

from .. import prompts
from ..b4_shared import inventory
from ..d2_shared import fit_requests, parity
from ..d4_gpu import Runner as LegacyRunner
from ..d4_shared import RECIPE, STEP, eval_inputs, jobs, publish, read
from ..stage2 import receipt
from .plan import args_for, bind, chunk_fields, lanes, legacy_identity, read_marker, revised_identity


AYA_RUN_KEY = "a1ef31c96b7e1d207eb1d8baf3cc5ca82db8e56d936433bcc5b8c98890820aa2"
AYA_NEUTRAL_LAST = {"path":f"phase5/track_d/outputs/d4_confirm/aya/{AYA_RUN_KEY}/no_cue/02560/"
                          "20261205T093057Z-28a6c17e51604a2489638640454f47d8/_COMPLETE.json",
                    "sha256":"99c535a7d44cc13a64ed35e1be733b530240e89d29235d8c88c5c5a456dc06bb"}


def exact_prefix(long, short, long_states, short_states):
    check(short["logits"]==long["logits"] and
          short["generated_token_ids"]==long["generated_token_ids"][:1] and
          len(short["generated_token_ids"])==1 and
          all(short[key]==long[key] for key in ("key","cue","processed_ids_sha256","options","diagnostics")) and
          set(long_states)==set(short_states) and all(np.array_equal(long_states[k],short_states[k]) for k in long_states),
          "One-token CONFIRM decode differs from the legacy first step on FIT")


class Runner(LegacyRunner):
    def __init__(self,args):
        super().__init__(args)
        _,_,_,self.amendment=bind(args)
        self.old_identity=legacy_identity(args,self.body)
        self.old_path=self.path
        self.legacy_smoke,_=self.existing(self.old_path+"/smoke","smoke",
                                         dict(self.old_identity,split="FIT",verified=True))
        if args.model=="aya":
            check(self.key==AYA_RUN_KEY and self.legacy_smoke is not None,
                  "Aya legacy run identity or smoke differs from the saved pass")
            ref,_,_=self.store.marker(AYA_NEUTRAL_LAST,"p5_d4_chunk")
            check(ref==AYA_NEUTRAL_LAST,"Aya saved no_cue receipt differs")
        self.identity=revised_identity(args,self.body,self.amendment)
        self.key=fingerprint(self.identity)
        self.path=f"outputs/d4_confirm_v2/{args.model}/{self.key}"
        self.sources.extend([args.amendment])

    def evaluate(self,job,recipe,*,targets=None,capture=(),limit=1):
        original=prompts.BINARY_TOKENS
        try:
            prompts.BINARY_TOKENS=limit
            return super().evaluate(job,recipe,targets=targets,capture=capture)
        finally:
            prompts.BINARY_TOKENS=original

    def smoke(self):
        namespace=self.path+"/smoke"
        expected=dict(self.identity,split="FIT",verified=True,prefix_parity=True,legacy_smoke=self.legacy_smoke)
        ref,_=self.existing(namespace,"smoke",expected)
        if ref:
            return ref
        ctx=self.ctx
        fixtures=fit_requests(ctx)
        data,_,b2=ctx.read(self.base["e38"],"e38",selected=("fit",),planned_requests={"fit":fixtures})
        indexed={tuple(job.key):job for job in fixtures}
        examples={name:indexed[tuple(b2["observations"][name]["key"])]
                  for name in ("longest_fit_sequence","max_fit_visual_tokens")}
        for lang in ctx.plan["fit_smoke_seed_rows"]:
            for arm in ("no_cue","consistent","contradictory"):
                if arm in lanes(self.amendment["design"],ctx.model):
                    examples[f"{lang}/{arm}"]=next(j for j in fixtures if j.row.language==lang and j.arm==arm)
        report={}
        zero=dict(name="baseline",rank=0,alpha=0.,layers=[])
        for label,job in examples.items():
            old,states=self.evaluate(job,zero,capture=[self.depth],limit=8)
            current,same=self.evaluate(job,zero,capture=[self.depth])
            exact_prefix(old,current,states,same)
            hooked,hooked_states=self.evaluate(job,dict(zero,layers=[self.depth]),capture=[self.depth])
            exact_prefix(old,{**hooked,"diagnostics":[]},states,hooked_states)
            check(current["logits"] is not None and hooked["diagnostics"][0]["delta_l2_norm"]==0,
                  "D4 FIT continuation or zero-hook check failed")
            cfg=self.model().config
            difference=parity(old,data["fit"][0][tuple(job.key)],atol=cfg["repeat_atol"],rtol=cfg["repeat_rtol"])
            if "rescue" in lanes(self.amendment["design"],ctx.model):
                treatment=dict(RECIPE,layers=[self.depth])
                long_treated,long_states=self.evaluate(job,treatment,limit=8,capture=[self.depth])
                short_treated,short_states=self.evaluate(job,treatment,capture=[self.depth])
                exact_prefix(long_treated,short_treated,long_states,short_states)
                check(short_treated["diagnostics"][0]["delta_l2_norm"]>0,"D4 FIT intervention did not move")
            report[label]=dict(key=job.key,b2_logit_diff=difference)
        refs=[*self.sources,*([self.legacy_smoke] if self.legacy_smoke else [])]
        return publish(self.store,namespace,"smoke",dict(expected,fixtures=report),refs)

    def existing(self,namespace,artifact,expected):
        ref,body=super().existing(namespace,artifact,expected)
        if artifact!="chunk" or not getattr(self,"legacy_smoke",None) or not namespace.startswith(self.path+"/"):
            return ref,body
        old_namespace=self.old_path+namespace[len(self.path):]
        legacy_expected=dict(self.old_identity,**{key:expected[key] for key in
                      ("lane","offset","rows","request_sha256","rescue_refs")},smoke=self.legacy_smoke)
        legacy,legacy_body=super().existing(old_namespace,"chunk",legacy_expected)
        check(not (ref and legacy),"Two workers committed the same revised and legacy chunk")
        return (legacy,legacy_body) if legacy else (ref,body)

    def run(self):
        ctx=self.ctx
        active=lanes(self.amendment["design"],ctx.model)
        smoke=self.smoke()
        receipt(f"P5_D4_CONFIRM_SMOKE_{ctx.model.upper()}",smoke)
        if self.args.smoke_only:
            return
        namespace=f"plans/d4_confirm_v2_release/{ctx.model}/{self.key}"
        expected=dict(self.identity,smoke=smoke,legacy_smoke=self.legacy_smoke)
        ref,_=self.existing(namespace,"release",expected)
        if not ref:
            rows,targets=eval_inputs(self.store,self.body)
            self.authorized_rows.update(rows)
            components={}
            norms=None
            for lane in active:
                requests=jobs(self.body,rows,targets,ctx.model,lane)
                if ctx.model=="aya" and lane=="no_cue":
                    for offset in range(0,len(requests),STEP):
                        subset=requests[offset:offset+STEP]
                        old=chunk_fields(self.old_identity,lane,offset,subset,self.legacy_smoke,[])
                        marker,_=read_marker(self.store,f"{self.old_path}/{lane}/{offset:05d}","chunk",old)
                        check(marker is not None,"Aya saved no_cue chunk missing. Check Drive before resuming.")
                    print("Verified and reusing all saved Aya no_cue chunks.",flush=True)
                refs,observed=self.process(lane,requests,smoke,
                    rescue_refs=components["rescue"]["chunks"] if lane=="random" else (),
                    norms=norms if lane=="random" else None)
                components[lane]=dict(rows=len(requests),inventory=inventory(requests),chunks=refs)
                if lane=="rescue":
                    norms=observed
            upstream=[*self.sources,smoke,*[r for c in components.values() for r in c["chunks"]]]
            if self.legacy_smoke:
                upstream.append(self.legacy_smoke)
            ref=publish(self.store,namespace,"release",dict(expected,components=components),upstream)
        receipt(f"P5_D4_CONFIRM_RELEASE_{ctx.model.upper()}",ref)


def main():
    parser=args_for(__doc__,amendment=True,model=True)
    parser.add_argument("--smoke-only",action="store_true")
    parser.add_argument("--cache",type=Path,default=Path("/content/p5-d3-hf"))
    Runner(parser.parse_args()).run()


if __name__=="__main__":
    main()
