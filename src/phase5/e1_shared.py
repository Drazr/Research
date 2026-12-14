"""Authenticated FIT, DEV-S and balanced SCREEN readers for E1."""
from pathlib import Path

from src.common.storage import file_sha256
from src.stage2.schema import check

from .b2_run import dataset_rows
from .b3_common import Lane, worker_cli
from .b4_shared import inventory
from .d1_common import unique_refs
from .d2_shared import fit_requests, kind, read_data, schema, screen_requests
from .d3_shared import SWEEP_SCOPE, STEP, context, dev_jobs, final_layer_recipes, read
from .stage2 import publish_body, receipt, verify_output


def cli(description):
    return worker_cli(description,[(name,True) for name in ("audit","d2","d3")])


def begin(args, roles):
    ctx=Lane(args.phase1_root,args.plan,args.model,roles=roles)
    base,_=context(ctx,args.audit,args.d2)
    final_layer_recipes(ctx.model,base["target_depth"])
    d3=read(ctx.store,args.d3,"checkpoint",dict(plan_ref=ctx.ref,d1_audit=args.audit,d2_checkpoint=args.d2,
                 confirm_excluded=True,confirm_authorized=False,sweep_scope=SWEEP_SCOPE,prompt_order="image_first"))
    model=d3["models"][ctx.model]
    release=read(ctx.store,model["release"],"release",dict(base,sweep_scope=SWEEP_SCOPE,
                 spec=model["spec"],dev_s_lock=model["dev_s_lock"],locked_recipe=model["recipe"]))
    ctx.inputs.extend([args.d3,model["score"],model["release"],model["spec"],release["smoke"],release["dev_s_lock"]])
    return ctx,base,model,release


def localization(ctx,base,component):
    names=("d1_audit","d1_spec","e35","e38","config_identity")
    release=verify_output(ctx.store,base["localize_release"],kind("localize","release"),dict(
        plan_ref=ctx.ref,model=ctx.model,confirm_excluded=True,lane="localize",status="evaluated",
        schema=schema("localize","release"),**{key:base[key] for key in names}))
    requests=fit_requests(ctx) if component=="fit" else screen_requests(ctx,"localize")
    rows,features=read_data(ctx,release,"localize",component,requests,arrays=True)
    return rows,features[f'd{base["target_depth"]}_pre_answer']


def dev_rows(ctx,base,model,release):
    scope=dict(base,sweep_scope=SWEEP_SCOPE,spec=release["spec"],e38_b3=release["e38_b3"],
               source_sha256=release["source_sha256"])
    lock=read(ctx.store,release["dev_s_lock"],"dev_s_lock",
              dict(scope,split="DEV-S",smoke=release["smoke"],winner=release["locked_recipe"]))
    grid=final_layer_recipes(ctx.model,base["target_depth"])
    check([c["recipe"] for c in lock["candidates"]]==grid,"Unexpected E1 DEV-S recipe inventory")
    _,_,marker=ctx.store.marker(release["dev_s_lock"],"p5_d3_dev_s_lock")
    ctx.rows,ctx.targets=dataset_rows(ctx.store,ctx.common,{"DEV-S"})
    jobs=dev_jobs(ctx)
    check(lock["inventory"]==inventory(jobs),"DEV-S inventory differs from the D3 lock")
    def component(number):
        lane=f"sweep_{number:02d}"
        refs={}
        for ref in marker["upstream_artifacts"]:
            p=Path(ref["path"])
            if p.parts[-4]==lane and p.parts[-5]=="dev-s":
                offset=int(p.parts[-3])
                check(offset not in refs,"Duplicate E1 DEV-S chunk")
                refs[offset]=ref
        check(set(refs)==set(range(0,len(jobs),STEP)),"Incomplete E1 DEV-S chunks")
        out={}
        for offset,ref in sorted(refs.items()):
            subset=jobs[offset:offset+STEP]
            chunk=read(ctx.store,ref,"chunk",dict(scope,lane=lane,split="DEV-S",recipe=grid[number],
                       offset=offset,row_inventory=inventory(subset),dependencies=[release["smoke"]]))
            check([r["key"] for r in chunk["rows"]]==[j.key for j in subset],"DEV-S chunk rows differ")
            out.update((tuple(r["key"]),r) for r in chunk["rows"])
        ctx.inputs.extend(refs.values())
        return out
    chosen=grid.index(model["recipe"])
    baseline=component(0)
    treated=component(chosen) if chosen else baseline
    return baseline,treated


def sources(*names):
    return {name:file_sha256(Path(__file__).with_name(name)) for name in names}


def emit(ctx,base,args,kind,body,arrays=None):
    registration=dict(base,d3=args.d3,schema="phase5.e1."+kind+".v1", **body)
    ref=publish_body(ctx.store,f"track_e/results/e1_{kind}/{ctx.model}","p5_e1_"+kind,
                     registration,unique_refs(ctx.inputs),arrays)
    receipt(f"P5_E1_{'GEOM' if kind=='geometry' else 'OFFSET'}_{ctx.model.upper()}",ref)
