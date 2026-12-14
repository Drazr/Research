"""CPU scoring primitives for paired D2 panels."""
import numpy as np

from src.stage2.schema import check

from .b3_common import paired_ratio, score_arrays, summarize, worker_cli
from .d2_shared import bind, kind, schema, publish
from .stage2 import receipt, verify_output


def open_score(args,lane):
    ctx,base,_=bind(args,lane,roles=("FIT","SCREEN"))
    body=verify_output(ctx.store,args.release,kind(lane,"release"),dict(base,schema=schema(lane,"release")))
    smoke=verify_output(ctx.store,body["smoke"],kind(lane,"smoke"),
                        dict(base,schema=schema(lane,"smoke"),split="FIT",source_sha256=body["source_sha256"],
                             atol=body["atol"],rtol=body["rtol"]))
    check(body["status"] in ("evaluated","unsupported_by_template")
          and (lane=="order" or body["status"]=="evaluated")
          and (body["status"]!="evaluated" or smoke["status"]=="passed"),"D2 release and smoke disagree")
    ctx.inputs.extend([args.release,body["smoke"]])
    return ctx,base,body


def scorer_args(description):
    return worker_cli(description,[(name,True) for name in ("audit","spec","e35","e38","release")]).parse_args()


def split_arms(rows,arms):
    return {arm:{key:row for key,row in rows.items() if key[-1]==arm} for arm in arms}


def panel_mask(ctx,rows,lang):
    result=np.zeros(ctx.y.shape,dtype=bool)
    for key in rows:
        if key[2]==lang:
            result[ctx.index[key[1]],ctx.columns[key[-2]]]=True
    return result & ctx.known


def measures(ctx,parsed,z,population,*,rank_mask=None):
    valid_score=population & np.isfinite(z)
    if rank_mask is not None:
        valid_score &= rank_mask
    metrics,_,support=score_arrays(ctx.y,np.nan_to_num(z),valid_score,ctx.counts)
    valid=population & np.isfinite(parsed)
    denom=population.sum(1)
    metrics.update(parsed_accuracy=paired_ratio(ctx.counts,((parsed==ctx.y)&population).sum(1),denom),
                   format_compliance=paired_ratio(ctx.counts,valid.sum(1),denom))
    return metrics,support


def prediction(z):
    return np.where(np.isfinite(z),z>0,np.nan)


def close(ctx,base,release,lane,result):
    body=dict(base,release=release,status=result["status"],**{k:v for k,v in result.items() if k!="status"})
    ref=publish(ctx,f"results/d2_{lane}/{ctx.model}",lane,"score",body,ctx.inputs)
    receipt(f"P5_D2_{lane.upper()}_SCORE_{ctx.model.upper()}",ref)
    return ref


def report_metrics(values,support):
    return dict(metrics=summarize(values),class_support=support)
