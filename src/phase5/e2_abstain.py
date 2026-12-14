"""FIT-calibrated conflict abstention and paired SCREEN replay."""
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from src.stage2.schema import check
from src.stage4.metrics import bootstrap_binary_metrics

from .b3_common import Lane, interval
from .b3_e38 import predict, train
from .contracts import GATES, LANGUAGES
from .d1_common import unique_refs
from .d3_shared import context
from .e1_readout_geometry import logit
from .e1_shared import begin, cli, localization, sources
from .stage2 import publish_body, receipt, verify_output

ARMS=("no_cue","consistent","contradictory")
COVERAGES={"neutral":(.90,.95),"mixture":(.50,.75,.90)}
ARRAYS=("coef","bias","mean","scale")
KIND="p5_e2_abstain"


def thresholds(score,margin,neutral):
    check(np.isfinite(score).all() and np.isfinite(margin).all() and neutral.any(),
          "E2 calibration requires finite paired FIT observations")
    groups={"neutral":neutral,"mixture":np.ones(len(score),bool)}
    return {group:{str(c):dict(conflict=float(np.quantile(score[mask],c,method="higher")),
                              margin=float(np.quantile(margin[mask],1-c,method="lower")))
                   for c in COVERAGES[group]} for group,mask in groups.items()}


def fit_detector(ctx,rows,vectors):
    check(bool(vectors) and set(rows)==set(vectors) and all(k[0]=="FIT" for k in vectors),
          "E2 detector and cutoffs require FIT only")
    params={name:[] for name in ARRAYS}
    oof={}
    fold_map=ctx.plan["e38"]["fit_folds"]
    expected={(lang,arm) for lang in LANGUAGES for arm in ARMS}
    for cat in ctx.categories:
        keys=[key for key in vectors if key[-2]==cat]
        by_image={}
        for key in keys:
            by_image.setdefault(key[1],set()).add((key[2],key[-1]))
        check(bool(keys) and len(keys)==12*len(by_image) and all(v==expected for v in by_image.values()),
              "Incomplete grouped FIT cue views")
        x=np.stack([vectors[key] for key in keys])
        fold=np.asarray([fold_map[key[1]] for key in keys])
        y=np.asarray([key[-1]=="contradictory" for key in keys],np.int8)
        weight=np.where(y==1,1/4,1/8)
        check(set(fold)==set(range(5)),"Missing E2 FIT image folds")
        scores=np.full(len(keys),np.nan)
        for f in range(5):
            held=fold==f
            model=train(x[~held],y[~held],weight[~held],1.)
            scores[held]=expit(predict(model,x[held]))
        check(np.isfinite(scores).all(),"Unestimable E2 OOF conflict head")
        oof.update(zip(keys,scores,strict=True))
        stats,coef,bias,valid=train(x,y,weight,1.)
        check(valid,"Unestimable full-FIT E2 conflict head")
        for name,value in (("coef",coef),("bias",bias),("mean",stats["mean"]),("scale",stats["scale"])):
            params[name].append(value)
    # Neutral preservation covers every OOF neutral row. The matched mixture comparison uses paired finite FIT logits.
    keys=list(oof)
    score=np.array([oof[key] for key in keys])
    margin=np.abs([logit(rows[key]) for key in keys])
    neutral=np.array([key[-1]=="no_cue" for key in keys],bool)
    paired=np.isfinite(margin)
    rules=thresholds(score[paired],margin[paired],neutral[paired])
    coverage={}
    for group,cutoffs in rules.items():
        mask=neutral if group=="neutral" else paired
        coverage[group]={}
        for nominal,cut in cutoffs.items():
            cut["conflict"]=float(np.quantile(score[mask],float(nominal),method="higher"))
            coverage[group][nominal]=dict(conflict=float((score[mask]<=cut["conflict"]).mean()),
                 margin=float((margin[mask&paired]>=cut["margin"]).mean()))
    return ({name:np.asarray(value,dtype="<f8") for name,value in params.items()},
            dict(cutoffs=rules,fit_rows=len(keys),finite_margin_fit_rows=int(paired.sum()),
                 neutral_oof_rows=int(neutral.sum()),fit_coverage=coverage,folds=5))


def probabilities(categories, arrays, vectors):
    out={}
    for i,cat in enumerate(categories):
        keys=[key for key in vectors if key[-2]==cat]
        x=np.stack([vectors[key] for key in keys]).astype(float)
        z=((x-arrays["mean"][i])/arrays["scale"][i])@arrays["coef"][i]+arrays["bias"][i]
        out.update(zip(keys,expit(z),strict=True))
    return out


def ratio(mass, numerator, denominator):
    a=mass @ numerator.astype(float)
    b=mass @ denominator.astype(float)
    return np.divide(a,b,out=np.full(len(a),np.nan),where=b>0)


def auc(mass,y,score,valid):
    if min(np.count_nonzero(valid&y),np.count_nonzero(valid&~y))<GATES["class_min"]:
        return np.full(len(mass),np.nan)
    p=np.full(len(y),.5)
    p[valid]=rankdata(score[valid],method="dense")/(valid.sum()+1)
    return bootstrap_binary_metrics(y,p,valid,mass)["auroc"]


def policy(mass, retained, valid, errors, parsed, y, neutral, consistent, contra, nominal):
    overall=ratio(mass,retained,valid)
    rejected=valid&~retained
    erasure=contra&y&errors
    parsed_keep=retained&np.isfinite(parsed)
    return dict(coverage=overall,coverage_drift=np.abs(overall-nominal),
                neutral_coverage=ratio(mass,retained&neutral,valid&neutral),
                consistent_coverage=ratio(mass,retained&consistent,valid&consistent),
                contradictory_coverage=ratio(mass,retained&contra,valid&contra),
                retained_error=ratio(mass,errors&retained,retained),
                retained_positive_erasure=ratio(mass,erasure&retained,contra&y&retained),
                erasure_capture=ratio(mass,erasure&rejected,erasure&valid),
                contradictory_capture=ratio(mass,rejected&contra,valid&contra),
                neutral_false_abstention=ratio(mass,rejected&neutral,valid&neutral),
                parsed_retained_error=ratio(mass,(parsed!=y)&parsed_keep,parsed_keep),
                parsed_retained_format=ratio(mass,parsed_keep,retained))


def evaluations(ctx,rows,conflict,calibrated):
    check(set(rows)==set(conflict) and all(k[0]=="SCREEN" for k in rows),"Expected matched SCREEN-only rows")
    base=ctx.counts
    out={}
    support={}
    for lang in LANGUAGES:
        keys=[key for key in rows if key[2]==lang]
        check(bool(keys),"Missing E2 SCREEN language")
        mass=base[:,[ctx.index[k[1]] for k in keys]]
        targets=[ctx.targets[k[1]][k[-2]] for k in keys]
        check(all(y in (0,1) for y in targets),"E2 SCREEN target is unknown")
        y=np.array(targets,bool)
        contra=np.array([k[-1]=="contradictory" for k in keys],bool)
        neutral=np.array([k[-1]=="no_cue" for k in keys],bool)
        consistent=~(neutral|contra)
        z=np.array([logit(rows[k]) for k in keys])
        score=np.array([conflict[k] for k in keys])
        margin=np.abs(z)
        valid=np.isfinite(z)&np.isfinite(score)
        parsed=np.array([np.nan if rows[k]["parsed"] is None else float(rows[k]["parsed"]) for k in keys])
        errors=(z>0)!=y
        erasure=contra&y&errors
        neutral_ref=np.array([logit(rows[(*k[:-1],"no_cue")]) for k in keys])
        flip_supported=valid&contra&np.isfinite(neutral_ref)&((neutral_ref>0)==y)
        detection={}
        for label,target,mask in (("contradictory",contra,valid),("error",errors,valid),("flip",errors,flip_supported)):
            a=auc(mass,target,score,mask)
            b=auc(mass,target,-margin,mask)
            detection[label]=dict(conflict=a,negative_margin=b,conflict_minus_margin=a-b)
        out[lang]={"detection":detection}
        support[lang]=dict(rows=len(keys),paired_finite=int(valid.sum()),
                           neutral_correct_contradictory=int(flip_supported.sum()),
                           contradictory_positive=int((contra&y&valid).sum()))
        for scope,rules in calibrated.items():
            metrics={}
            for name,cutoffs in rules.items():
                nominal=float(name)
                arms={}
                for arm,retained in (("conflict",valid&(score<=cutoffs["conflict"])),
                                     ("margin",valid&(margin>=cutoffs["margin"]))):
                    stats=policy(mass,retained,valid,errors,parsed,y,neutral,consistent,contra,nominal)
                    if scope=="neutral":
                        stats["coverage_drift"]=np.abs(stats["neutral_coverage"]-nominal)
                    arms[arm]=stats
                risk=ratio(mass,errors&valid,valid)
                erasure_risk=ratio(mass,erasure&valid,contra&y&valid)
                actual=arms["conflict"]["coverage"]
                metrics[name]=dict(**arms,random_expected=dict(coverage=actual,
                     retained_error=np.where(actual>0,risk,np.nan),
                     retained_positive_erasure=np.where(actual>0,erasure_risk,np.nan),
                     erasure_capture=np.where(np.isfinite(erasure_risk),1-actual,np.nan)),
                     contrast=dict(base_minus_conflict_risk=risk-arms["conflict"]["retained_error"],
                                   margin_minus_conflict_risk=arms["margin"]["retained_error"]-arms["conflict"]["retained_error"],
                                   conflict_minus_margin_coverage=actual-arms["margin"]["coverage"]))
            out[lang][scope]=metrics
    return out,support


def summarize(tree, others=None):
    if isinstance(tree,dict):
        return {key:summarize(value,None if others is None else [other[key] for other in others])
                for key,value in tree.items()}
    return interval(tree if others is None else np.mean(others,axis=0)-tree)


def main():
    args=cli(__doc__).parse_args()
    ctx,base,_,_=begin(args,("FIT",))
    fit_rows,fit_vectors=localization(ctx,base,"fit")
    arrays,calibration=fit_detector(ctx,fit_rows,fit_vectors)
    del fit_rows,fit_vectors
    screen=Lane(args.phase1_root,args.plan,args.model,roles=("SCREEN",))
    screen_rows,screen_vectors=localization(screen,base,"screen_balanced")
    scores=probabilities(screen.categories,arrays,screen_vectors)
    result,support=evaluations(screen,screen_rows,scores,calibration["cutoffs"])
    _,anchor=context(ctx,args.audit,args.d2)
    reference=anchor["depth_curve"][str(base["target_depth"])]["languages"]
    report=dict(base,d3=args.d3,schema="phase5.e2.abstain.v1",categories=ctx.categories,
                calibration=calibration,screen={lang:summarize(result[lang]) for lang in LANGUAGES},
                indic_minus_en=summarize(result["en"],[result[lang] for lang in LANGUAGES[1:]]),
                support=support,d2_cued_only_reference={lang:reference[lang]["signals"]["cue_conflict"]["auroc"]
                                                        for lang in LANGUAGES},
                source_sha256=sources("e2_abstain.py","e1_shared.py","e1_readout_geometry.py"),
                scope="FIT-calibrated policy comparisons include achieved SCREEN coverage.",
                status="evaluated")
    ref=publish_body(ctx.store,f"track_e/results/e2_abstain/{ctx.model}",KIND,report,
                     unique_refs([*ctx.inputs,*screen.inputs]),arrays)
    check(verify_output(ctx.store,ref,KIND,report)==report,"E2 report readback differs")
    readback={name:ctx.store.array(ref,name+".npy","<f8",array.shape) for name,array in arrays.items()}
    observed=probabilities(screen.categories,readback,screen_vectors)
    check(set(observed)==set(scores) and all(abs(observed[key]-value)<=1e-12 for key,value in scores.items()),
          "E2 frozen head readback scores differ")
    receipt(f"P5_E2_ABSTAIN_{ctx.model.upper()}",ref)


if __name__=="__main__":
    main()
