"""Fit the E1 conflict gate and offsets on FIT/DEV-S, then replay SCREEN on CPU."""
import numpy as np
from scipy.special import expit

from src.stage2.schema import check

from .b3_common import interval
from .b3_e38 import predict, train
from .b4_score import check_alignment
from .contracts import LANGUAGES
from .d3_score import norm_matches, read_screen
from .d3_shared import SWEEP_SCOPE
from .e1_readout_geometry import logit
from .e1_shared import begin, cli, dev_rows, emit, localization, sources

OFFSET_GRID=np.linspace(-8.,8.,33)


def neutral_support(rows):
    return {lang:sum(1 for key,row in rows.items()
                     if key[2]==lang and key[-1]=="no_cue" and np.isfinite(logit(row)))
            for lang in LANGUAGES}


def threshold(scores, max_false_rate):
    check(len(scores)>0 and np.isfinite(scores).all(),"Missing neutral OOF scores")
    candidates=np.unique(np.r_[0.,scores,1.])
    return next(float(t) for t in candidates if (scores>t).mean()<=max_false_rate)


def fit_gate(ctx, features):
    keys=list(features)
    check(bool(keys) and all(k[0]=="FIT" for k in keys),"E1 gate fits FIT only")
    fold=np.array([ctx.plan["e38"]["fit_folds"][k[1]] for k in keys])
    check(set(fold)==set(range(5)),"Incomplete FIT folds")
    y=np.array([k[-1]=="contradictory" for k in keys],np.int8)
    neutral=np.array([k[-1]=="no_cue" for k in keys])
    x=np.stack([features[k] for k in keys])
    weight=np.full(len(y),1/12)
    oof=np.full(len(keys),np.nan)
    for f in range(5):
        selected=fold==f
        model=train(x[~selected],y[~selected],weight[~selected],1.)
        oof[selected]=expit(predict(model,x[selected]))
    check(np.isfinite(oof).all(),"E1 conflict gate OOF predictions are unestimable")
    scores=oof[neutral]
    cutoffs={name:threshold(scores,rate) for name,rate in (("five_percent",.05),("one_percent",.01))}
    model=train(x,y,weight,1.)
    check(model[-1],"Full FIT conflict gate is unestimable")
    stats,coef,bias,_=model
    raw=coef/stats["scale"]
    return raw,float(bias-stats["mean"]@raw),dict(thresholds=cutoffs,
         false_trigger={name:float((scores>cut).mean()) for name,cut in cutoffs.items()},
         fit_rows=len(keys),neutral_oof=int(neutral.sum()),folds=5)


def choose_offsets(rows, ctx):
    check(bool(rows) and all(k[0]=="DEV-S" for k in rows),"E1 offset selection uses DEV-S only")
    def fit(category=None):
        offsets, diagnostics={},{}
        for cue,name in ((False,"absent"),(True,"present")):
            groups={}
            for key,row in rows.items():
                if key[-1]!="contradictory" or row["cue"] is not cue or (category and key[-2]!=category):
                    continue
                target=ctx.targets[key[1]][key[-2]]
                check(target==int(not cue),"Wrong contradictory DEV-S codings")
                value=logit(row)
                if np.isfinite(value):
                    groups.setdefault((key[2],key[-2]),[]).append(value)
            if not groups:
                check(category is not None,"No pooled DEV-S support for an offset stratum")
                offsets[name]=None
                diagnostics[name]=dict(rows=0,groups=0,baseline_accuracy=None,selected_accuracy=None,
                                       status="unavailable_no_finite_dev_s_logits")
                continue
            values=[np.array(group) for group in groups.values()]
            def separated_accuracy(delta):
                return float(np.mean([((g+delta>0)==(not cue)).mean() for g in values]))
            chosen=max(OFFSET_GRID,key=lambda d:(separated_accuracy(d),-abs(d),-d))
            offsets[name]=float(chosen)
            diagnostics[name]=dict(rows=sum(map(len,values)),groups=len(values),
                     baseline_accuracy=separated_accuracy(0.),selected_accuracy=separated_accuracy(chosen))
        return offsets,diagnostics
    offsets,support=fit()
    diagnostic={}
    for cat in ctx.categories:
        values,coverage=fit(cat)
        diagnostic[cat]=dict(offsets=values,support=coverage)
    return offsets,support,diagnostic


def offset(cue, offsets):
    if cue is None:
        return 0.
    return offsets["present" if cue else "absent"]


def dev_f1(rows,ctx,offsets):
    groups={}
    for key,row in rows.items():
        if key[-1]=="contradictory" and np.isfinite(logit(row)):
            groups.setdefault((key[2],key[-2]),[]).append((ctx.targets[key[1]][key[-2]],logit(row),row["cue"]))
    output={}
    for name,parameters in (("raw",dict(absent=0.,present=0.)),("offset",offsets)):
        values=[]
        for group in groups.values():
            truth=np.array([label for label,_,_ in group],bool)
            pred=np.array([z+offset(cue,parameters)>0 for _,z,cue in group])
            if truth.any() and not truth.all():
                values.append(np.mean([2*np.count_nonzero((truth==side)&(pred==side)) /
                                       (np.count_nonzero(truth==side)+np.count_nonzero(pred==side))
                                       for side in (True,False)]))
        output[name]=dict(macro_f1=float(np.mean(values)) if values else None,groups=len(values))
    return output


def gated(base,rescued,cue,p,cut,offsets):
    return rescued+offset(cue,offsets) if cue is not None and p>cut else base


def screen_stats(ctx, language, keys, arms, neutral):
    groups={}
    for i,key in enumerate(keys):
        groups.setdefault(key[-2],[]).append(i)
    y=np.array([ctx.targets[k[1]][k[-2]] for k in keys],np.int8)
    mass=ctx.counts[:,[ctx.index[k[1]] for k in keys]]
    shared=np.logical_and.reduce([np.isfinite(v) for v in arms.values()])
    check(bool(groups) and set(groups)<=set(ctx.categories),"Invalid E1 SCREEN category coverage")
    by_arm={}
    for arm,z in arms.items():
        metrics=[]
        for cat,idx in groups.items():
            m=mass[:,idx]
            known=shared[idx]
            yn=y[idx]==1
            pred=z[idx]>0
            pos,neg=known&yn,known&~yn
            def ratio(num,den):
                numerator=m@num.astype(float)
                denominator=m@den.astype(float)
                return np.divide(numerator,denominator,out=np.full(len(m),np.nan),where=denominator>0)
            tp,tn,fp,fn=pred&pos,~pred&neg,pred&neg,~pred&pos
            sensitivity,specificity=ratio(tp,pos),ratio(tn,neg)
            f1_pos=ratio(2*tp,2*tp+fp+fn)
            f1_neg=ratio(2*tn,2*tn+fp+fn)
            metrics.append(dict(positive_recall=sensitivity,negative_specificity=specificity,
                                balanced_accuracy=(sensitivity+specificity)/2,macro_f1=(f1_pos+f1_neg)/2))
        draws={name:np.mean([v[name] for v in metrics],axis=0) for name in metrics[0]}
        population=shared&np.isfinite(neutral)&((neutral>0)==y)
        for label,mask in (("overall",population),("positive",population&(y==1)),("negative",population&(y==0))):
            den=mass@mask.astype(float)
            num=mass@(mask&((z>0)!=y)).astype(float)
            draws[f"flip_{label}"]=np.divide(num,den,out=np.full(len(mass),np.nan),where=den>0)
        by_arm[arm]=draws
    differences={}
    for arm,metrics in by_arm.items():
        for ref in ("baseline","d3_raw","random_ctrl_offset"):
            if ref in by_arm and ref!=arm:
                differences[f"{arm}_minus_{ref}"]={
                    ("reduction_"+name if name.startswith("flip_") else name):
                    by_arm[ref][name]-draws if name.startswith("flip_") else draws-by_arm[ref][name]
                    for name,draws in metrics.items()}
    return by_arm,differences,dict(cells=len(keys),shared_finite=int(shared.sum()),
          categories=list(groups),missing_primary_categories=[cat for cat in ctx.categories if cat not in groups],
          positive=int((shared&(y==1)).sum()),negative=int((shared&(y==0)).sum()))


def evaluate(ctx,base,release,axis,bias,thresholds,offsets):
    # The SCREEN readout matrices and paired draws are created only after FIT/DEV-S fitting.
    screen=type(ctx)(ctx.store.root,ctx.ref,ctx.model)
    source=dict(base,sweep_scope=SWEEP_SCOPE,spec=release["spec"],e38_b3=release["e38_b3"],
                source_sha256=release["source_sha256"])
    chunks=read_screen(screen,source,release,release["locked_recipe"])
    unmatched,_=norm_matches(chunks["rescue"],chunks["random"])
    neutral,_,_=screen.read(base["e35"],"e35",selected=("neutral",))
    cued,_,_=screen.read(base["e38"],"e38",selected=("screen_cued",))
    no=neutral["neutral"][0]
    baseline=cued["screen_cued"][0]
    check_alignment(baseline,chunks["rescue"])
    check_alignment(baseline,chunks["random"])
    check_alignment(no,chunks["neutral"])
    local_rows,features=localization(screen,base,"screen_balanced")
    scores={k:float(expit(h@axis+bias)) for k,h in features.items()}
    cut=thresholds["five_percent"]
    check(set(chunks["random"])=={key for key in scores if key[-1]=="contradictory"},
          "D2 and D3 balanced cohorts differ")
    report,draws={},{}
    for scope in ("full","balanced"):
        report[scope],draws[scope]={},{}
        for lang in LANGUAGES:
            members=chunks["rescue"] if scope=="full" else chunks["random"]
            keys=[k for k in members if k[2]==lang]
            b=np.array([logit(baseline[k]) for k in keys])
            unmodified=np.array([logit(chunks["rescue"][k]) for k in keys])
            applied=np.array([offset(baseline[k]["cue"],offsets) for k in keys])
            arms=dict(baseline=b,d3_raw=unmodified,unconditional_offset=unmodified+applied)
            if scope=="balanced":
                random=chunks["random"]
                arms.update(conflict_gated_offset=np.array([gated(b[i],unmodified[i],baseline[k]["cue"],
                             scores[k],cut,offsets) for i,k in enumerate(keys)]),
                             random_ctrl_offset=np.array([logit(random[k]) for k in keys])+applied)
            ns=np.array([logit(no[(*k[:-1],"no_cue")]) for k in keys])
            values,deltas,support=screen_stats(screen,lang,keys,arms,ns)
            draws[scope][lang]=deltas
            report[scope][lang]=dict(arms={a:{metric:interval(d) for metric,d in m.items()} for a,m in values.items()},
                differences={a:{metric:interval(d) for metric,d in m.items()} for a,m in deltas.items()},
                support=support)
    indic={}
    for scope, by_lang in draws.items():
        indic[scope]={name:{metric:interval(np.mean([by_lang[l][name][metric] for l in LANGUAGES[1:]],axis=0)-d)
                            for metric,d in values.items()} for name,values in by_lang["en"].items()}
    trigger={}
    for lang in LANGUAGES:
        trigger[lang]={}
        for arm in ("no_cue","consistent","contradictory"):
            keys=[k for k in local_rows if k[2]==lang and k[-1]==arm]
            index=[screen.index[k[1]] for k in keys]
            mass=screen.counts[:,index]
            decisions=np.array([scores[k]>cut for k in keys])
            rate=(mass@decisions.astype(float))/mass.sum(1)
            trigger[lang][arm]=interval(rate)
    invariance={}
    for lang in LANGUAGES:
        keys=[k for k in local_rows if k[2]==lang and k[-1]=="no_cue"]
        finite=[k for k in keys if np.isfinite(logit(no[k]))]
        check(bool(finite) and all(gated(logit(no[k]),0.,None,scores[k],cut,offsets)==logit(no[k]) for k in finite),
              "E1 no-cue invariance failed")
        zero=interval(np.zeros(len(screen.counts)))
        invariance[lang]=dict(known=len(finite),delta_balanced_accuracy=zero,delta_fpr=zero,identical_logits=True)
    ctx.inputs.extend(screen.inputs)
    return dict(screen=report,indic_minus_en=indic,gate_trigger_rate=trigger,no_cue_invariance=invariance,
                random_unmatched={lang:sum(key[2]==lang for key in unmatched) for lang in LANGUAGES})


def main():
    args=cli(__doc__).parse_args()
    ctx,base,model,release=begin(args,("FIT",))
    if ctx.model in ("qwen","aya"):
        check(release["locked_recipe"]==dict(name="truth_steer",rank=0,alpha=8.,layers=[base["target_depth"]]),
              "Primary E1 offset analysis requires the planned D3 truth-steer recipe")
    _,features=localization(ctx,base,"fit")
    axis,bias,gate=fit_gate(ctx,features)
    del features
    baseline,treated=dev_rows(ctx,base,model,release)
    check_alignment(baseline,treated)
    offsets,support,diagnostic=choose_offsets(treated,ctx)
    dev_s_neutral=neutral_support(baseline)
    check(all(dev_s_neutral.values()),"DEV-S neutral baseline is unavailable")
    # On the frozen contradictory arm, cue sign encodes the inverse class by design.
    # Keep this diagnostic distinct from an intervention that can infer correctness in deployment.
    report=dict(status="evaluated" if release["status"]=="evaluated" else "unavailable_no_d3_rescue",
                fit_gate=dict(gate,bias=bias),offsets=offsets,dev_s_support=support,dev_s_neutral_rows=dev_s_neutral,
                dev_s_macro_f1=dev_f1(treated,ctx,offsets),
                per_category_diagnostic=diagnostic,locked_recipe=release["locked_recipe"],
                diagnostic_only=ctx.model=="gemma",offset_grid=OFFSET_GRID.tolist(),
                scope="Known contradictory cues define an inverse-class shortcut, including for the random control.",
                source_sha256=sources("e1_offset_recovery.py","e1_shared.py","e1_readout_geometry.py"))
    if release["status"]=="evaluated":
        report.update(evaluate(ctx,base,release,axis,bias,gate["thresholds"],offsets))
    emit(ctx,base,args,"offset",report,{"conflict_axis":axis})


if __name__=="__main__":
    main()
