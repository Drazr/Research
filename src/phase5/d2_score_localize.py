"""D2 layer-wise cue localization using FIT-trained probes and matched SCREEN evaluation."""
from itertools import product

import numpy as np
from scipy.special import expit

from src.stage2.schema import check
from src.stage4.metrics import bootstrap_binary_metrics

from .b3_common import interval, paired_ratio, score_arrays, summarize
from .b3_e38 import cue_flip, predict, probes, train
from .contracts import GATES, LANGUAGES
from .d1_rescue_spec import load_spec
from .d2_score_common import close, measures, open_score, panel_mask, prediction, scorer_args, split_arms
from .d2_shared import ARMS, fit_requests, parity, read_data, screen_requests, sides
from .stage2 import verify_output

CUE_ARMS=("consistent","contradictory")


def signal_curves(ctx,fit_rows,fit_vectors,screen_rows,screen_vectors):
    check(all(key[0]=="FIT" for key in fit_rows) and all(key[0]=="SCREEN" for key in screen_rows),
          "Wrong D2 signal-probe splits")
    out={lang:{} for lang in LANGUAGES}
    for task in ("cue_polarity","cue_conflict"):
        by_language={lang:[] for lang in LANGUAGES}
        supports={lang:{} for lang in LANGUAGES}
        def label(key,rows):
            return int(rows[key]["cue"] if task=="cue_polarity" else key[-1]=="contradictory")
        for cat in ctx.categories:
            train_keys=[k for k in fit_vectors if k[-2]==cat and k[-1] in CUE_ARMS]
            check(train_keys and len(train_keys)==8*len({k[1] for k in train_keys}),
                  "Incomplete D2 FIT paired cue views")
            y=np.array([label(k,fit_rows) for k in train_keys],np.int8)
            x=np.stack([fit_vectors[k] for k in train_keys])
            head=train(x,y,np.full(len(y),1/8),1.)
            check(head[-1],"Unestimable D2 FIT cue head")
            for lang in LANGUAGES:
                keys=[k for k in screen_vectors if k[2]==lang and k[-2]==cat and k[-1] in CUE_ARMS]
                truth=np.array([label(k,screen_rows) for k in keys],np.int8)
                support=dict(positive=int(truth.sum()),negative=int(len(truth)-truth.sum()))
                supports[lang][cat]=support
                if min(support.values())<GATES["class_min"]:
                    by_language[lang].append(np.full(len(ctx.counts),np.nan))
                    continue
                scores=predict(head,np.stack([screen_vectors[k] for k in keys]))
                counts=ctx.counts[:,[ctx.index[k[1]] for k in keys]]
                by_language[lang].append(bootstrap_binary_metrics(truth,expit(scores),np.ones(len(keys),bool),
                                                                 counts)["auroc"])
        for lang in LANGUAGES:
            out[lang][task]=dict(auroc=interval(np.mean(by_language[lang],axis=0)),class_support=supports[lang])
    return out


def shifts(ctx,vectors,lang):
    values={arm:np.zeros(len(ctx.ids),float) for arm in CUE_ARMS}
    denominators={arm:np.zeros(len(ctx.ids),int) for arm in CUE_ARMS}
    for k,h in vectors.items():
        if k[2]!=lang or k[-1] not in CUE_ARMS:
            continue
        ref=(*k[:-1],"no_cue")
        i=ctx.index[k[1]]
        values[k[-1]][i]+=np.linalg.norm(h.astype(float)-vectors[ref].astype(float))
        denominators[k[-1]][i]+=1
    return {arm:dict(l2=interval(paired_ratio(ctx.counts,values[arm],denominators[arm])),
                     cells=int(denominators[arm].sum())) for arm in CUE_ARMS}


def language_behavior(ctx,rows):
    arms=split_arms(rows,ARMS)
    output={}
    for lang in LANGUAGES:
        arrays={arm:ctx.binary_panel(arms[arm],lang) for arm in ARMS}
        pop={arm:panel_mask(ctx,arms[arm],lang) for arm in ARMS}
        raw={arm:measures(ctx,*arrays[arm],pop[arm]) for arm in ARMS}
        flip,support=cue_flip(ctx.y,pop["no_cue"] & pop["contradictory"],arrays["no_cue"][0],
                              arrays["contradictory"][0],ctx.counts)
        output[lang]=dict(arms={a:dict(metrics=summarize(v),class_support=ns) for a,(v,ns) in raw.items()},
                          flip=summarize(flip),flip_support=support)
    return output


def depth_curve(ctx,fit_rows,screen_rows,fit_vectors,screen_vectors,base_raw):
    check(set(fit_rows)==set(fit_vectors) and set(screen_rows)==set(screen_vectors)
          and all(k[0]=="FIT" for k in fit_vectors) and all(k[0]=="SCREEN" for k in screen_vectors),
          "D2 depth feature keys differ from the FIT and SCREEN receipts")
    heads,cv=probes(ctx,fit_vectors,screen_vectors)
    signals=signal_curves(ctx,fit_rows,fit_vectors,screen_rows,screen_vectors)
    arms=split_arms(screen_rows,ARMS)
    result,curves={},[]
    for lang in LANGUAGES:
        pop={arm:panel_mask(ctx,arms[arm],lang) for arm in ARMS}
        base_z=ctx.binary_panel(base_raw["contradictory"],lang)[1]
        reports={}
        for head,values in heads.items():
            tests={}
            for arm in ARMS:
                logits=values[lang,arm]
                known=pop[arm]&np.isfinite(logits)
                metrics,_,support=score_arrays(ctx.y,np.nan_to_num(logits),known,ctx.counts)
                tests[arm]=dict(metrics=summarize(metrics),class_support=support)
            z0,zc=(values[lang,a] for a in ("no_cue","contradictory"))
            rate,ns=cue_flip(ctx.y,pop["no_cue"]&pop["contradictory"],prediction(z0),prediction(zc),ctx.counts)
            mask=pop["contradictory"]&np.isfinite(zc)&np.isfinite(base_z)
            truth=score_arrays(ctx.y,np.nan_to_num(zc),mask,ctx.counts)[0]["auroc"]
            behavior=score_arrays(ctx.y,np.nan_to_num(base_z),mask,ctx.counts)[0]["auroc"]
            reports[head]=dict(arms=tests,truth_flip=summarize(rate),flip_support=ns,
                               cue_truth_minus_behavior_auroc=interval(truth-behavior))
            if head=="cue_invariant":
                curves.append(score_arrays(ctx.y,np.nan_to_num(zc),pop["contradictory"]&np.isfinite(zc),
                                           ctx.counts)[0]["auroc"])
        result[lang]=dict(probes=reports,signals=signals[lang],representation_shift=shifts(ctx,screen_vectors,lang))
    return dict(languages=result,truth_auroc_c=interval(np.mean(curves,axis=0)),fit_cv=cv)


def main():
    args=scorer_args(__doc__)
    ctx,base,release=open_score(args,"localize")
    check(set(release["components"])=={"fit","screen_balanced"},"Wrong D2 localization component coverage")
    fit,fit_values=read_data(ctx,release,"localize","fit",fit_requests(ctx),arrays=True)
    screen,screen_values=read_data(ctx,release,"localize","screen_balanced",screen_requests(ctx,"localize"),arrays=True)
    baseline=sides(ctx,args.e35,args.e38)
    check(set(screen)<=set(baseline),"Missing D2 localization B2 baselines")
    baseline={key:baseline[key] for key in screen}
    maximum=max(parity(row,baseline[key],atol=release["atol"],rtol=release["rtol"]) for key,row in screen.items())
    behavior=language_behavior(ctx,screen)
    base_raw=split_arms(baseline,ARMS)
    curves={}
    for depth in release["depths"]:
        key=f"d{depth}_pre_answer"
        curves[str(depth)]=depth_curve(ctx,fit,screen,fit_values.pop(key),screen_values.pop(key),base_raw)
    spec,_=load_spec(ctx,args.spec)
    prior=verify_output(ctx.store,spec["e38_b3"],"p5_b3_e38_result",
                        dict(model=ctx.model,plan_ref=ctx.ref,confirm_excluded=True))
    midpoint=str(release["depths"][1])
    check(curves[midpoint]["fit_cv"]==prior["fit_cv"],"D2 midpoint FIT CV differs from B3")
    ctx.inputs.append(spec["e38_b3"])
    close(ctx,base,args.release,"localize",dict(status="evaluated",behavior=behavior,depth_curve=curves,
                                                max_b2_logit_diff=maximum,midpoint_fit_cv_verified=True))


if __name__ == "__main__":
    main()
