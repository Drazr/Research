"""Run authenticated D2 GPU smoke checks and resume deterministic D2 chunks."""
from pathlib import Path

import numpy as np

from src.common.contracts import decoder_depths, fingerprint
from src.stage2.schema import check

from . import prompts
from .b2_adapter import P5Adapter, UnsupportedOrderedPrompt, prompt_identity
from .b2_run import Request, dataset_rows, prepare_request
from .b3_common import worker_cli
from .d2_shared import ARMS, STEP, bind, execution_identity, existing, fit_requests, inventory, kind, parity, prompt_parts, publish, report_progress, schema, screen_requests
from .stage2 import receipt, verify_output


class Runner:
    def __init__(self,args,lane):
        self.args,self.lane=args,lane
        self.ctx,base,self.b2=bind(args,lane,roles=("FIT",))
        ctx=self.ctx
        self.identity=execution_identity(base)
        self.run_key=fingerprint(self.identity)
        self.outputs=f"outputs/d2_{lane}/{ctx.model}/{self.run_key}"
        self.features=f"features/d2_{lane}/{ctx.model}/{self.run_key}"
        self.adapter=P5Adapter(ctx.model,ctx.store,ctx.plan,args.cache)
        self.depths=self.identity["depths"]
        check(self.depths==list(decoder_depths(len(self.adapter.blocks))) and
              fingerprint(self.adapter.config)==base["config_identity"],"D2 GPU runtime differs from frozen model")
        self.atol=float(self.adapter.config["repeat_atol"])
        self.rtol=float(self.adapter.config["repeat_rtol"])

    def evaluate(self,job,*,ordered=False):
        adapter=self.adapter
        prepared=prepare_request(adapter,job,self.ctx.categories,smoke=job.row.split=="FIT")
        if ordered:
            prefix,question=prompt_parts(self.ctx,job)
            prepared=adapter.prepare_ordered(job.row,prefix,question,order="caption_cue_first",
                                            purpose="stage1_smoke" if job.row.split=="FIT" else "preliminary_features",
                                            canonical=prepared)
        choices=adapter.options(prepared,job.row,"image_caption")
        if ordered and choices is None:
            raise UnsupportedOrderedPrompt("Ordered prompt lacks exact Yes/No continuation tokens")
        raw,logits,features,tokens=adapter.behavior(prepared,choices=choices,limit=prompts.BINARY_TOKENS,
                                                   state_depths=self.depths if self.lane=="localize" else None)
        parsed=prompts.parse_binary(raw)
        return dict(key=job.key,cue=job.cue,raw_text=raw,parsed=parsed,options=choices,logits=logits,
                    generated_token_ids=tokens,format_status="valid" if parsed is not None else "invalid",
                    **prompt_identity(prepared)),features

    def smoke(self):
        ctx=self.ctx
        namespace=f"plans/d2_{self.lane}_smoke/{ctx.model}/{self.run_key}"
        expected=dict(self.identity,split="FIT",atol=self.atol,rtol=self.rtol)
        ref,body=existing(ctx,namespace,self.lane,"smoke",expected)
        if ref:
            return ref,body
        fit=fit_requests(ctx)
        data,_,b2_smoke=ctx.read(self.args.e38,"e38",selected=("fit",),
                                sites=("pre_answer",) if self.lane=="localize" else (),
                                planned_requests={"fit":fit})
        baseline,vectors=data["fit"]
        by_key={tuple(r.key):r for r in fit}
        fixtures={}
        for lang,image in ctx.plan["fit_smoke_seed_rows"].items():
            if self.lane=="order":
                cat=next((c for c in ctx.categories if ctx.targets[image][c] is not None),None)
                check(cat is not None,"D2 order FIT seed row lacks known targets")
                row=ctx.rows[image,lang]
                for arm,cue in (("no_cue",None),("contradictory",not bool(ctx.targets[image][cat]))):
                    fixtures[f"{lang}/{arm}"]=Request(row,"image_caption",cat,arm,cue)
                continue
            for arm in ARMS:
                candidates=[job for job in fit if job.row.language==lang and job.arm==arm]
                preferred=[job for job in candidates if job.row.image_id==image]
                check(bool(candidates),"D2 FIT fixture missing")
                fixtures[f"{lang}/{arm}"]=(preferred or candidates)[0]
        for name in ("longest_fit_sequence","max_fit_visual_tokens"):
            saved=b2_smoke["observations"][name]
            key=tuple(saved["key"])
            if self.lane=="order" and key[-1]=="consistent":
                key=(*key[:-1],"contradictory")
            fixtures[name]=by_key[key]
        reports={}
        status="passed"
        blocker=None
        for name,job in fixtures.items():
            key=tuple(job.key)
            try:
                result,states=self.evaluate(job,ordered=self.lane=="order")
                second,repeat=self.evaluate(job,ordered=self.lane=="order")
            except UnsupportedOrderedPrompt as exc:
                status,blocker="unsupported_by_template",f"{name}: {exc}"
                break
            check(result["logits"] is not None,"D2 FIT smoke requires finite continuation logits")
            repeat_diff=parity(result,second,atol=self.atol,rtol=self.rtol)
            checks=dict(key=job.key,repeat_max_logit_diff=repeat_diff,visual_tokens=result["visual_tokens"])
            if self.lane=="localize":
                checks["b2_max_logit_diff"]=parity(result,baseline[key],atol=self.atol,rtol=self.rtol)
                midpoint=f"d{self.depths[1]}_pre_answer"
                check(np.allclose(states[midpoint],vectors["pre_answer"][key],atol=self.atol,rtol=self.rtol),
                      "D2 midpoint vector differs from saved B2 FIT")
                checks["midpoint_max_abs_diff"]=float(np.max(np.abs(states[midpoint]-vectors["pre_answer"][key])))
                check(set(states)==set(repeat)=={f"d{d}_pre_answer" for d in self.depths} and
                      all(np.allclose(states[k],repeat[k],atol=self.atol,rtol=self.rtol) for k in states),
                      "D2 multi-depth FIT repeat differs")
            elif key in baseline:
                check(result["visual_tokens"]==baseline[key]["visual_tokens"],"D2 ordered visual span differs from B2")
            reports[name]=checks
        body=dict(expected,status=status,reason=blocker,fixtures=reports)
        ref=publish(ctx,namespace,self.lane,"smoke",body,ctx.inputs)
        return ref,body

    def component(self,name,requests,smoke):
        ctx=self.ctx
        refs=[]
        for start in range(0,len(requests),STEP):
            jobs=requests[start:start+STEP]
            expected=dict(self.identity,component=name,offset=start,inventory=inventory(jobs),smoke=smoke)
            path=f"{self.outputs}/{name}/{start:05d}"
            ref,body=existing(ctx,path,self.lane,"chunk",expected)
            resumed=ref is not None
            if not resumed:
                rows,outputs=[],{}
                for job in jobs:
                    row,states=self.evaluate(job,ordered=self.lane=="order")
                    rows.append(row)
                    for site,value in states.items():
                        outputs.setdefault(site,[]).append(value)
                feature=None
                if self.lane=="localize":
                    check(set(outputs)=={f"d{d}_pre_answer" for d in self.depths},"D2 lost vector sites")
                    arrays={site:np.ascontiguousarray(values,dtype="<f4") for site,values in outputs.items()}
                    width=next(iter(arrays.values())).shape[1]
                    check(all(a.shape==(len(jobs),width) and np.isfinite(a).all() for a in arrays.values()),
                          "Invalid D2 vector shard")
                    fit=dict(expected,rows=len(jobs),width=width,sites=sorted(arrays))
                    directory=f"{self.features}/{name}/{start:05d}"
                    feature,_=existing(ctx,directory,self.lane,"features",fit)
                    if feature is None:
                        feature=publish(ctx,directory,self.lane,"features",fit,[*ctx.inputs,smoke],arrays)
                    else:
                        for site,value in arrays.items():
                            old=ctx.store.array(feature,site+".npy","<f4",value.shape)
                            check(np.allclose(old,value,atol=self.atol,rtol=self.rtol),"D2 orphan vector shard differs")
                body=dict(expected,rows=rows,feature=feature)
                ref=publish(ctx,path,self.lane,"chunk",body,[*ctx.inputs,smoke,*([feature] if feature else [])])
            check([r["key"] for r in body["rows"]]==[job.key for job in jobs],"D2 resumed chunk row keys differ")
            if self.lane=="localize":
                sites=sorted(f"d{d}_pre_answer" for d in self.depths)
                verify_output(ctx.store,body["feature"],kind(self.lane,"features"),
                              dict(expected,schema=schema(self.lane,"features"),sites=sites,rows=len(jobs)))
            else:
                check(body["feature"] is None,"D2 order shard must be behavior-only")
            refs.append(ref)
            report_progress(ctx,self.lane,name,min(start+STEP,len(requests)),len(requests),ref,resumed)
        return dict(rows=len(requests),inventory=inventory(requests),chunks=refs)

    def run(self):
        ctx=self.ctx
        args=self.args
        name=f"P5_D2_{self.lane.upper()}"
        smoke,result=self.smoke()
        receipt(f"{name}_SMOKE_{ctx.model.upper()}",smoke)
        if args.smoke_only and result["status"]=="passed":
            return
        namespace=f"plans/d2_{self.lane}_release/{ctx.model}/{self.run_key}"
        expected=dict(self.identity,smoke=smoke,atol=self.atol,rtol=self.rtol)
        ref,body=existing(ctx,namespace,self.lane,"release",expected)
        if args.resume:
            check(ref==args.resume,"The supplied D2 release differs from the deterministic run")
        if ref is None:
            status=result["status"]
            blocker=result["reason"]
            components={}
            if status=="passed":
                if self.lane=="localize":
                    components["fit"]=self.component("fit",fit_requests(ctx),smoke)
                ctx.rows,ctx.targets=dataset_rows(ctx.store,ctx.common,{"SCREEN"})
                try:
                    components["screen_balanced"]=self.component("screen_balanced",screen_requests(ctx,self.lane),smoke)
                except UnsupportedOrderedPrompt as exc:
                    check(self.lane=="order","Invalid unsupported lane")
                    status,blocker="unsupported_by_template",f"SCREEN prompt: {exc}"
            body=dict(expected,status="evaluated" if status=="passed" else status,
                      reason=blocker,components=components)
            chunks=[r for component in components.values() for r in component["chunks"]]
            ref=publish(ctx,namespace,self.lane,"release",body,[*ctx.inputs,smoke,*chunks])
        print(f"D2 {self.lane} {ctx.model}: {body['status']}",flush=True)
        receipt(f"{name}_RELEASE_{ctx.model.upper()}",ref)


def gpu_main(lane):
    parser=worker_cli(__doc__,[(key,True) for key in ("audit","spec","e35","e38")]+[("resume",False)])
    parser.add_argument("--cache",type=Path,default=Path("/content/p5-d2-hf"))
    parser.add_argument("--smoke-only",action="store_true")
    Runner(parser.parse_args(),lane).run()
