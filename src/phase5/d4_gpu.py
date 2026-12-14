"""Resumable frozen D4 evaluation on L4."""
import json
from pathlib import Path

import numpy as np

from src.common.contracts import LockedConfirmInput, fingerprint
from src.common.storage import within
from src.stage2.schema import check

from .b2_adapter import P5Adapter
from .b3_common import Lane, worker_cli
from .b4_shared import inventory
from .d2_shared import fit_requests, parity
from .d3_rescue_gpu import Runner as InterventionRunner
from .d3_shared import load_spec
from .d4_shared import DEPTHS, RECIPE, STEP, eval_inputs, jobs, lanes, load_eval, publish, read
from .stage2 import receipt


class LockedAdapter(P5Adapter):
    def prepare(self, row, condition, *, text=None, generation=False, purpose):
        if row.split=="CONFIRM":
            check(self.authorized_rows.get((row.image_id,row.language))==row and condition=="image_caption"
                  and generation, "Unauthorized D4 CONFIRM row")
            purpose=LockedConfirmInput(row)
        return super().prepare(row,condition,text=text,generation=generation,purpose=purpose)


class Runner(InterventionRunner):
    def __init__(self,args):
        self.args=args
        self.store,self.plan,self.body=load_eval(args)
        self.ctx=Lane(args.phase1_root,args.plan,args.model,roles=("FIT",))
        source=self.body["models"][args.model]
        self.base={k:v for k,v in source.items() if k!="spec"}
        _, self.arrays=load_spec(self.ctx,source["spec"],self.base)
        self.depth=DEPTHS[args.model]
        self.identity=dict(lock=args.lock,model=args.model,mode=args.mode,depth=self.depth,
                           prompt_order="image_first",implementation=self.body["implementation"])
        self.key=fingerprint(self.identity)
        self.path=f"outputs/d4_{args.mode}/{args.model}/{self.key}"
        self.sources=[args.lock,source["spec"]]
        self.adapter=None
        self.authorized_rows={}

    def model(self):
        if self.adapter is None:
            ctx=self.ctx
            adapter=LockedAdapter(ctx.model,ctx.store,ctx.plan,self.args.cache)
            check(fingerprint(adapter.config)==self.base["config_identity"] and len(adapter.blocks)==self.depth,
                  "D4 runtime differs from verified D3 configuration")
            adapter.authorized_rows=self.authorized_rows
            self.adapter=adapter
        return self.adapter

    def existing(self,namespace,artifact,expected):
        paths=list(within(self.store.root,"phase5/track_d/"+namespace).glob("*/_COMPLETE.json"))
        check(len(paths)<=1,"Multiple D4 commits for the same chunk; use one writer per mode and model")
        if not paths:
            return None,None
        ref=self.store.ref(paths[0])
        return ref,read(self.store,ref,artifact,expected)

    def smoke(self):
        namespace=self.path+"/smoke"
        expected=dict(self.identity,split="FIT",verified=True)
        ref,_=self.existing(namespace,"smoke",expected)
        if ref:
            return ref
        ctx=self.ctx
        fixtures=fit_requests(ctx)
        data,_,b2=ctx.read(self.base["e38"],"e38",selected=("fit",),planned_requests={"fit":fixtures})
        records=data["fit"][0]
        index={tuple(job.key):job for job in fixtures}
        examples={name:index[tuple(b2["observations"][name]["key"])]
                  for name in ("longest_fit_sequence","max_fit_visual_tokens")}
        for lang in ctx.plan["fit_smoke_seed_rows"]:
            for arm in ("no_cue","contradictory"):
                examples[f"{lang}/{arm}"]=next(j for j in fixtures if j.row.language==lang and j.arm==arm)
        report={}
        zero=dict(name="baseline",rank=0,alpha=0.,layers=[])
        for label,job in examples.items():
            original,states=self.evaluate(job,zero,capture=[self.depth])
            hooked,same=self.evaluate(job,dict(zero,layers=[self.depth]),capture=[self.depth])
            key=f"d{self.depth}_pre_answer"
            check(original["logits"] is not None and
                  original=={**hooked,"diagnostics":[]} and np.array_equal(states[key],same[key]),
                  "D4 zero hook changed the FIT result")
            cfg=self.model().config
            diff=parity(original,records[tuple(job.key)],atol=cfg["repeat_atol"],rtol=cfg["repeat_rtol"])
            treated,_=self.evaluate(job,dict(RECIPE,layers=[self.depth]))
            check(treated["logits"] is not None and treated["processed_ids_sha256"]==original["processed_ids_sha256"]
                  and treated["diagnostics"][0]["delta_l2_norm"]>0,"D4 final-layer FIT hook failed")
            report[label]=dict(key=job.key,b2_logit_diff=diff)
        return publish(self.store,namespace,"smoke",dict(expected,fixtures=report),self.sources)

    def process(self,lane,requests,smoke,rescue_refs=(),norms=None):
        refs, norms_out=[],{}
        is_base=lane in ("no_cue","consistent","contradictory")
        recipe=(dict(RECIPE,layers=[self.depth]) if lane in ("rescue","neutral","random")
                else dict(name="baseline",layers=[],alpha=0.,rank=0))
        for offset in range(0,len(requests),STEP):
            subset=requests[offset:offset+STEP]
            expected=dict(self.identity,lane=lane,offset=offset,rows=len(subset),request_sha256=inventory(subset),smoke=smoke,
                          rescue_refs=list(rescue_refs))
            namespace=f"{self.path}/{lane}/{offset:05d}"
            ref,chunk=self.existing(namespace,"chunk",expected)
            resumed=bool(ref)
            if not ref:
                predictions,vectors=[],[]
                for job in subset:
                    row,features=self.evaluate(job,recipe,targets=None if norms is None else norms[tuple(job.key)],
                                               capture=[self.depth] if is_base else ())
                    predictions.append(row)
                    if is_base:
                        vectors.append(features[f"d{self.depth}_pre_answer"])
                arrays={"final":np.stack(vectors).astype("<f4")} if is_base else None
                chunk=dict(expected,predictions=predictions)
                ref=publish(self.store,namespace,"chunk",chunk,[*self.sources,smoke,*rescue_refs],arrays)
            check([r["key"] for r in chunk["predictions"]]==[job.key for job in subset],"D4 saved request order differs")
            if lane=="rescue":
                norms_out.update({tuple(r["key"]):{self.depth:r["diagnostics"][0]["delta_l2_norm"]}
                                  for r in chunk["predictions"]})
            refs.append(ref)
            print(json.dumps(dict(event="p5_d4_chunk",model=self.ctx.model,mode=self.args.mode,lane=lane,
                                  completed=offset+len(subset),total=len(requests),reference=ref,resumed=resumed)),flush=True)
        return refs,norms_out

    def run(self):
        mode,model=self.args.mode,self.ctx.model
        token="CONFIRM" if mode=="confirm" else "EXT"
        smoke=self.smoke()
        receipt(f"P5_D4_{token}_SMOKE_{model.upper()}",smoke)
        if self.args.smoke_only:
            return
        namespace=f"plans/d4_{mode}_release/{model}/{self.key}"
        expected=dict(self.identity,smoke=smoke)
        ref,_=self.existing(namespace,"release",expected)
        if not ref:
            rows,targets=eval_inputs(self.store,self.body)
            self.authorized_rows.update(rows)
            components={}
            norms=None
            for lane in lanes(self.body,model):
                requests=jobs(self.body,rows,targets,model,lane)
                refs, observed=self.process(lane,requests,smoke,
                    rescue_refs=components["rescue"]["chunks"] if lane=="random" else (),
                    norms=norms if lane=="random" else None)
                components[lane]=dict(rows=len(requests),inventory=inventory(requests),chunks=refs)
                if lane=="rescue":
                    norms=observed
            ref=publish(self.store,namespace,"release",dict(expected,components=components),
                        [*self.sources,smoke,*[r for c in components.values() for r in c["chunks"]]])
        receipt(f"P5_D4_{token}_RELEASE_{model.upper()}",ref)


def main():
    parser=worker_cli(__doc__,[(n,True) for n in ("audit","d2","d3","lock")])
    parser.add_argument("--mode",choices=("external","confirm"),required=True)
    parser.add_argument("--smoke-only",action="store_true")
    parser.add_argument("--cache",type=Path,default=Path("/content/p5-d3-hf"))
    Runner(parser.parse_args()).run()


if __name__=="__main__":
    main()
