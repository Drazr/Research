"""Score the ordered prompt on the matched balanced SCREEN panel."""
import numpy as np

from src.stage2.schema import check

from .b3_common import summarize
from .b3_e38 import cue_flip
from .contracts import LANGUAGES
from .d2_score_common import close, measures, open_score, panel_mask, scorer_args, split_arms
from .d2_shared import read_data, screen_requests, sides

ARMS=("no_cue","contradictory")


def contrasts(ctx,ordered,baseline):
    check(set(ordered)==set(baseline),"Order and baseline keys differ")
    for key,row in ordered.items():
        base=baseline[key]
        check(row["key"]==base["key"] and row["cue"]==base["cue"] and
              row["visual_tokens"]==base["visual_tokens"],"Ordered SCREEN row differs in cue or visual coverage")
    data={name:split_arms(rows,ARMS) for name,rows in (("image_first",baseline),("caption_cue_first",ordered))}
    output,draws={},{}
    for lang in LANGUAGES:
        panels={name:{arm:ctx.binary_panel(rows,lang) for arm,rows in arm_rows.items()} for name,arm_rows in data.items()}
        populations={arm:panel_mask(ctx,data["image_first"][arm],lang) for arm in ARMS}
        metrics={name:{} for name in data}
        supports={}
        for arm in ARMS:
            common_score=np.logical_and.reduce([np.isfinite(panels[name][arm][1]) for name in data])
            for name in data:
                values,ns=measures(ctx,*panels[name][arm],populations[arm],rank_mask=common_score)
                metrics[name][arm]=values
                supports[arm]=ns
        both=populations["contradictory"] & populations["no_cue"]
        common=both.copy()
        for name in data:
            p0=panels[name]["no_cue"][0]
            pc=panels[name]["contradictory"][0]
            common &= np.isfinite(p0) & np.isfinite(pc) & (p0==ctx.y)
        flips={}
        per_arm={}
        denominators={}
        for name in data:
            neutral,contradiction=[panels[name][arm][0] for arm in ARMS]
            flips[name],denominators[name]=cue_flip(ctx.y,common,neutral,contradiction,ctx.counts)
            values,ns=cue_flip(ctx.y,both,neutral,contradiction,ctx.counts)
            per_arm[name]=dict(rate=summarize(values),support=ns)
        a,b=metrics["caption_cue_first"],metrics["image_first"]
        draws[lang]={arm:{m:a[arm][m]-b[arm][m] for m in a[arm]} for arm in ARMS}
        draws[lang]["paired_cue_flip"]={k:flips["caption_cue_first"][k]-v for k,v in flips["image_first"].items()}
        output[lang]=dict(delta={scope:summarize(values) for scope,values in draws[lang].items()},
                          arms={name:{arm:summarize(values) for arm,values in d.items()} for name,d in metrics.items()},
                          class_support=supports,native_cue_flip=per_arm,
                          paired_cue_flip={name:dict(metrics=summarize(flips[name]),support=denominators[name]) for name in data})
    indic={scope:summarize({m:np.mean([draws[l][scope][m] for l in LANGUAGES[1:]],axis=0)-val
                            for m,val in values.items()}) for scope,values in draws["en"].items()}
    return dict(status="evaluated",languages=output,indic_minus_en=indic)


def main():
    args=scorer_args(__doc__)
    ctx,base,release=open_score(args,"order")
    if release["status"]=="unsupported_by_template":
        check(not release["components"],"Unsupported D2 order has scored components")
        result=dict(status=release["status"],reason=release["reason"])
    else:
        requests=screen_requests(ctx,"order")
        rows,_=read_data(ctx,release,"order","screen_balanced",requests,arrays=False)
        source=sides(ctx,args.e35,args.e38)
        check(set(rows)<=set(source),"Missing D2 ordered baselines")
        result=contrasts(ctx,rows,{key:source[key] for key in rows})
    close(ctx,base,args.release,"order",result)


if __name__ == "__main__":
    main()
