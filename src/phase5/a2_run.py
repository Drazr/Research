
"""Run an explicit Phase 5 A2 lane or reduce completed Qwen/Gemma decisions."""
import json
from pathlib import Path

from src.common.contracts import ContractError
from src.common.storage import file_sha256
from src.stage2.schema import check

from .a2_cached import concordance, modality
from .a2_common import CpuLane
from .a2_consistency import run_consistency
from .a2_geometry import e33, pooling_subspace
from .a2_learning import OOF_KIND, calibration, imitation, source_oof
from .contracts import LANGUAGES, MODELS
from .prepare import emit
from .stage2 import cli, load_plan, publish_body, receipt, verify_output

WORKERS = {
    "dir2_source_stratify": modality,
    "dir2_e33_langid": e33,
    "dir4_nuisance_subspace": pooling_subspace,
    "dir4_e13_imitation": imitation,
    "dir1_logit_norm_e20": calibration,
    "dir5_e46_concordance": concordance,
    "dir5_consistency_probe": run_consistency,
}
KIND="p5_a2_lane_result"


def identity(ref, worker, model):
    files=("a2_run.py","a2_common.py","a2_cached.py","a2_consistency.py",
           "a2_geometry.py","a2_learning.py","stage2.py")
    return dict(schema="phase5.a2.result.v1",plan_ref=ref,plan_sha256=ref["sha256"],
                worker=worker,model=model,confirm_excluded=True,
                source_sha256={n:file_sha256(Path(__file__).with_name(n)) for n in files})


def read_oof(ctx, indexed):
    result={}
    for r in indexed:
        body=verify_output(ctx.store,r,OOF_KIND,{"plan_ref":ctx.ref,"model":ctx.model,
                                                "worker_identity":ctx.identity["source_sha256"]})
        k=body["source"],body["pool"]
        check(k not in result and k[0] in LANGUAGES and k[1] in ("last_caption","caption_mean"),"Invalid OOF inventory")
        result[k]=r
    return result


def run(root, ref, worker, model, resume, oof):
    store,r,plan,_=load_plan(root,"a",ref)
    lane=plan["lanes"].get(model,{}).get(worker)
    check(lane is not None,"A1 did not authorize this worker/model")
    expect=identity(r,worker,model)
    name=f"P5_A2_RESULT_{worker.upper()}_{model.upper()}"
    if resume is not None:
        verify_output(store,resume,KIND,expect)
        receipt(name,resume)
        return
    if lane["status"]=="blocked":
        gates={"unavailable":{"decision":"blocked","reason":lane["reason"]}}
        panels,arrays,support,parity,refs={},{},{},{},[]
        status="blocked"
    else:
        status=lane["status"]
        check(status=="ready" or (status=="fit_only" and (worker,model)==("dir5_consistency_probe","aya")),
              "Unexpected A1 lane status")
        ctx=CpuLane(root,r,worker,model)
        ctx.identity=expect
        ctx.oof_resume=read_oof(ctx,oof)
        try:
            gates,panels,arrays=WORKERS[worker](ctx)
        except (ContractError, OSError) as exc:
            gates,panels,arrays={"unavailable":{"decision":"blocked","reason":str(exc)}},{},{}
            status="blocked"
            emit(event="p5_a2_lane_blocked",worker=worker,model=model,reason=str(exc))
        parity,refs=ctx.parity,ctx.inputs
        support={} if model=="aya" else ctx.support()
        status="evaluated" if status=="ready" else status
    unique=list({(v["path"],v["sha256"]):v for v in refs}.values())
    body=dict(expect,lane_status=status,upstream_refs=unique,parity_checks=parity,
              primary_gate_contrasts=gates,descriptive_panels=panels,support=support)
    out=publish_body(store,f"track_a/results/a2/{worker}/{model}",KIND,body,[r,*unique],arrays)
    receipt(name,out)


def warm_oof(root,ref,model,resume):
    check(model in MODELS[:2],"OOF is only scheduled for Qwen/Gemma")
    ctx=CpuLane(root,ref,"dir4_e13_imitation",model)
    check(ctx.lane["status"]=="ready","A1 did not authorize E13")
    ctx.identity=identity(ctx.ref,ctx.worker,model)
    ctx.oof_resume=read_oof(ctx,resume)
    for lang in LANGUAGES:
        source_oof(ctx,lang,"caption_mean")
    emit(event="p5_a2_oof_complete",model=model)


def reduce(root, ref, references):
    store,r,plan,_=load_plan(root,"a",ref)
    results={}
    for item in references:
        body=verify_output(store,item,KIND,{"plan_ref":r,"schema":"phase5.a2.result.v1","confirm_excluded":True})
        worker,model=body["worker"],body["model"]
        check(worker in WORKERS and model in MODELS and worker in plan["lanes"].get(model,{}),
              "Foreign A2 lane")
        check((worker,model) not in results,"Duplicate A2 lane")
        verify_output(store,item,KIND,identity(r,worker,model))
        results[worker,model]=body
    required={(w,m) for w in WORKERS for m in MODELS[:2]}
    check(required <= set(results),"Routing requires one result or blockage receipt per Qwen/Gemma lane")
    routing={}
    for worker in WORKERS:
        panels={m:{b:p["decision"] for b,p in results[worker,m]["primary_gate_contrasts"].items()}
                for m in MODELS[:2]}
        keys=set(panels["qwen"])|set(panels["gemma"])
        routing[worker]={}
        for key in sorted(keys):
            states=[panels[m].get(key,"blocked") for m in MODELS[:2]]
            decision="advance" if states==["advance"]*2 else "park" if states==["park"]*2 else (
                "blocked" if "blocked" in states else "inconclusive")
            routing[worker][key]={"model_decisions":states,"decision":decision}
    out=publish_body(store,"track_a/plans/a2_routing","p5_a2_routing",dict(schema="phase5.a2.routing.v1",
                     plan_ref=r,plan_sha256=r["sha256"],models=list(MODELS[:2]),results=references,
                     routing=routing,confirm_excluded=True),[r,*references])
    receipt("P5_A2_ROUTING",out)


def main():
    parser=cli(__doc__)
    parser.add_argument("--worker",choices=[*WORKERS,"fit_oof","reduce"],required=True)
    parser.add_argument("--model",choices=MODELS)
    parser.add_argument("--resume",type=json.loads)
    parser.add_argument("--results",type=json.loads,default=[])
    parser.add_argument("--oof",type=json.loads,default=[])
    args=parser.parse_args()
    if args.worker=="reduce":
        reduce(args.phase1_root,args.plan,args.results)
    elif args.worker=="fit_oof":
        warm_oof(args.phase1_root,args.plan,args.model,args.oof)
    else:
        run(args.phase1_root,args.plan,args.worker,args.model,args.resume,args.oof)


if __name__=="__main__":
    main()
