
"""Nested FIT teacher scores, E13 soft-label students, and E20 correctness."""
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from src.common.contracts import ContractError, fingerprint
from src.phase3.run_e41 import apply_calibrator, apply_e11_diag_transform
from src.stage2.schema import check
from src.stage3.engine import fit_heads, statistics, transform
from src.stage4.plan import DEPTHS

from .a2_common import auc_draws, average, combined, contrast, interval
from .contracts import GATES, LANGUAGES
from .prepare import emit
from .stage2 import publish_body, receipt, verify_output

C_GRID = (.01,.1,1.,10.)
OOF_KIND = "p5_a2_fit_oof"


def mean_auc(y, known, score, categories):
    values = [roc_auc_score(y[known[:,k],k],score[known[:,k],k]) if
              len(np.unique(y[known[:,k],k]))==2 else np.nan for k in categories]
    return float(np.mean(values))


@lru_cache(maxsize=8)
def source_oof(ctx, source, pool):
    gid = ctx.gid("image_caption",ctx.depth,pool,source)
    ids = ctx.common["ids"]["FIT"]
    ident = dict(schema="phase5.a2.fit_oof.v1",plan_ref=ctx.ref,plan_sha256=ctx.ref["sha256"],
                 group=gid,model=ctx.model,source=source,pool=pool,ids_sha256=fingerprint(ids),
                 worker_identity=ctx.identity["source_sha256"],rules=ctx.plan["fold_rules"])
    cached = ctx.oof_resume.get((source,pool))
    if cached is not None:
        verify_output(ctx.store,cached,OOF_KIND,ident)
        ctx.inputs.append(cached)
        return ctx.store.array(cached,"logits.npy","<f8",(len(ids),25))
    x = ctx.matrix(gid,"FIT")
    y,known = ctx.labels("FIT")
    known[:,[k for k in range(y.shape[1]) if k not in ctx.primary]] = False
    fold = np.array([ctx.plan["fit_folds"][i] for i in ids])
    logits = np.empty(y.shape,dtype="f8")
    selection = []
    for outer in range(5):
        cv = {c:[] for c in C_GRID}
        for inner in range(5):
            if inner==outer:
                continue
            train = (fold!=outer)&(fold!=inner)
            test = fold==inner
            xf = x[train]
            stat = statistics(xf,np.ones(len(xf)))
            xf,xv = transform(xf,stat),transform(x[test],stat)
            for c in C_GRID:
                w,b,ok,_ = fit_heads(xf,y[train],known[train],np.ones(len(xf)),c)
                check(ok[ctx.primary].all(),"Unestimable nested teacher head")
                cv[c].append(mean_auc(y[test],known[test],xv@w.T+b,ctx.primary))
        scores = {c:float(np.mean(v)) for c,v in cv.items()}
        check(np.isfinite(list(scores.values())).all(),"Unestimable nested FIT validation")
        chosen = max(C_GRID,key=lambda c:(scores[c],-c))
        train,test = fold!=outer,fold==outer
        stat = statistics(x[train],np.ones(train.sum()))
        xf = transform(x[train],stat)
        w,b,ok,_ = fit_heads(xf,y[train],known[train],np.ones(len(xf)),chosen)
        check(ok[ctx.primary].all(),"Unestimable final outer FIT teacher")
        logits[test] = transform(x[test],stat)@w.T+b
        selection.append(dict(fold=outer,C=chosen,auc={str(c):v for c,v in scores.items()}))
        emit(event="p5_a2_oof_fold",model=ctx.model,source=source,pool=pool,fold=outer,C=chosen)
    ref = publish_body(ctx.store,f"track_a/checkpoints/fit_oof/{ctx.model}/{pool}/{source}",OOF_KIND,
                       dict(ident,selection=selection),[ctx.ref,*ctx.inputs],{"logits":logits})
    ctx.inputs.append(ref)
    receipt("P5_A2_FIT_OOF",ref)
    return logits


def soft_fit(x, y, known, c):
    weights, intercepts = [],[]
    for k in range(y.shape[1]):
        xx,yy = x[known[:,k]],y[known[:,k],k]
        check(len(yy)>0,"Empty soft-label head")

        def loss(beta):
            w,b=beta[:-1],beta[-1]
            z=xx@w+b
            e=expit(z)-yy
            return float(np.sum(np.logaddexp(0,z)-yy*z)+w@w/(2*c)), np.r_[xx.T@e+w/c,e.sum()]

        fit = minimize(loss,np.zeros(x.shape[1]+1),jac=True,method="L-BFGS-B",
                       options={"maxiter":5000,"gtol":1e-8,"ftol":1e-12})
        check(fit.success and np.isfinite(fit.x).all(),"Soft-label fit did not converge")
        weights.append(fit.x[:-1]); intercepts.append(fit.x[-1])
    return np.stack(weights),np.array(intercepts)


def imitation(ctx):
    refs=ctx.lane["value"]
    ctx.inputs.extend(refs.values())
    m,p,a=(refs[k] for k in ("maps_ref","predictions_ref","analysis"))
    maps=ctx.store.json(m,"body.json")
    pred=ctx.store.json(p,"body.json")
    published=ctx.store.json(a,"body.json")
    check(pred["maps_ref"]==m and published["predictions_ref"]==p and published["maps_ref"]==m
          and pred["confirm_excluded"] is True and pred["model"]==ctx.model and maps["model"]==ctx.model
          and pred["image_ids_sha256"]==fingerprint(ctx.common["ids"]["SCREEN"]), "E12 identities differ")
    arrays={n:ctx.store.array(m,n+".npy") for n in ("pca_means","pca_bases","pca_stats_scale",
                "head_coefs","head_intercepts","head_estimable","procrustes_q","ridge_w")}
    accepted=ctx.store.array(p,"arm_logits.npy","<f8")
    valid=ctx.store.array(p,"arm_estimable.npy","|b1")
    gids={l:ctx.gid("image_caption",ctx.depth,"caption_mean",l) for l in LANGUAGES}
    cand,gold,student,diagnostics={}, {}, [], {}
    ft_y,ft_k=ctx.labels("FIT")
    _,dv_k=ctx.labels("DEV-S")
    for s,t in product(LANGUAGES,repeat=2):
        if s==t:
            continue
        key=f"{s}->{t}"
        source=LANGUAGES.index(s)
        rank=maps["source_pca"][s]["rank"]
        basis=arrays["pca_bases"][source,:,:rank]
        ix=pred["routes"].index(key)
        xc={r:ctx.matrix(gids[t],r).astype("f8") for r in ("FIT","DEV-S","SCREEN")}
        xc_mu=xc["FIT"].mean(0)
        scale=arrays["pca_stats_scale"][source,:rank]
        coords={r:(x-xc_mu)@basis for r,x in xc.items()}
        comparators={"identity_centered":coords["SCREEN"],
                     "orthogonal_procrustes":coords["SCREEN"]@arrays["procrustes_q"][ix,:rank,:rank],
                     "ridge_linear":coords["SCREEN"]@arrays["ridge_w"][ix,:rank,:rank]}
        for arm,x in comparators.items():
            arm_idx=pred["arms"].index(arm)
            expected=accepted[arm_idx,ix]
            actual=x/scale@arrays["head_coefs"][source,:,:rank].T+arrays["head_intercepts"][source]
            check(np.array_equal(valid[arm_idx,ix],arrays["head_estimable"][source]),"E12 estimability differs")
            deviation=float(np.max(np.abs(actual-expected)))
            check(deviation <= 1e-12,"E12 mapped scores differ")
            ctx.parity[f"E12/{key}/{arm}"]=deviation
            auc=ctx.macro(expected,valid[arm_idx,ix])
            ref_auc=published["arms"][arm]["by_route"][key]["auroc"]["value"]
            check(np.isfinite(auc[0]) and abs(auc[0]-ref_auc)<=1e-12,"E12 route AUROC replay differs")
            cand.setdefault(arm,[]).append(auc)
        oof=source_oof(ctx,s,"caption_mean")
        teacher,ok=ctx.score(gids[s], ctx.matrix(gids[s],"DEV-S"))
        indices=ctx.primary
        check(ok[indices].all(),"Unsupported E13 teacher")
        labels=expit(oof[:,indices])
        dev_p=expit(teacher[:,indices])
        x_fit,x_dev,x_screen=[coords[r]/scale for r in ("FIT","DEV-S","SCREEN")]
        attempts=[]
        for c in C_GRID:
            w,b=soft_fit(x_fit,labels,ft_k[:,indices],c)
            z=x_dev@w.T+b
            loss=np.logaddexp(0,z)-dev_p*z
            dloss=float(np.mean([(loss[:,k][dv_k[:,cat]]).mean() for k,cat in enumerate(indices)]))
            attempts.append((dloss,c,w,b))
        loss,c,w,b=min(attempts,key=lambda r:(r[0],r[1]))
        z=np.zeros((len(x_screen),25),dtype="f8")
        z[:,indices]=x_screen@w.T+b
        student.append(ctx.macro(z,ok))
        frozen,ok=ctx.accepted(gids[s],gids[t])
        gold[ key ]=dict(teacher_auc=interval(ctx.macro(frozen,ok)),
                        target_auc=interval(ctx.macro(*ctx.accepted(gids[t],gids[t]))))
        diagnostics[key]=dict(selected_C=c,DEV_S_teacher_cross_entropy=loss,
            screen_agreement=float(np.mean(((z>=0)==(frozen>=0))[:,indices][ctx.known[:,indices]])),
            screen_projected_identity_mse=float(np.mean((coords["SCREEN"] -
                (ctx.matrix(gids[s],"SCREEN")-arrays["pca_means"][source])@basis)**2)))
        emit(event="p5_a2_e13_route",model=ctx.model,route=key)
    gates=GATES["dir4"]
    student=average(student)
    vs_proc=contrast(student-average(cand["orthogonal_procrustes"]),gates["imitation_vs_procrustes"])
    margin=-gates["ridge_noninferiority"]
    vs_ridge=contrast(student-average(cand["ridge_linear"]),margin,lower=np.nextafter(margin,-np.inf))
    return {"functional_imitation":{"decision":combined([vs_proc,vs_ridge]),"vs_procrustes":vs_proc,
            "vs_ridge":vs_ridge}}, {"student":interval(student),"comparators":{k:interval(average(v)) for k,v in cand.items()},
            "reference_routes":gold,"student_routes":diagnostics}, {}


def logit_match(source, target):
    mean_s,mean_t=source.mean(0),target.mean(0)
    s,t=np.sqrt(np.maximum(source.var(0),1e-12)),np.sqrt(np.maximum(target.var(0),1e-12))
    return (lambda z: mean_s+s*((z-mean_t)/t))


def correctness_fit(x, margin, y, known, c):
    """One logistic correctness head with per-category offsets."""
    d,n=x.shape[1],y.shape[1]
    m=known.sum()

    def loss(beta):
        w,b,scale,base=beta[:d],beta[d:d+n],beta[-2],beta[-1]
        z=(x@w)[:,None]+b+scale*margin+base
        e=np.where(known,expit(z)-y,0)
        cost=np.where(known,np.logaddexp(0,z)-y*z,0).sum()/m + beta[:-1]@beta[:-1]/(2*c)
        grad=np.r_[x.T@e.sum(1),e.sum(0),np.sum(margin*e),e.sum()]/m
        grad[:-1]+=beta[:-1]/c
        return float(cost),grad

    res=minimize(loss,np.zeros(d+n+2),jac=True,method="L-BFGS-B",options={"maxiter":5000,"gtol":1e-8})
    check(res.success,"E20 correctness model did not converge")
    w,b,scale,base=res.x[:d],res.x[d:d+n],res.x[-2],res.x[-1]
    return lambda x,margin:(x@w)[:,None]+b+scale*margin+base


def correctness(ctx):
    pool="caption_mean"
    gids={l:ctx.gid("image_caption",ctx.depth,pool,l) for l in LANGUAGES}
    limits=GATES["dir1"]
    floor=limits["pooled_distinct_image_min_per_outcome"]
    indexes=ctx.primary
    a,ak=ctx.labels("FIT")
    d,dk=ctx.labels("DEV-S")
    a,d,ak,dk=a[:,indexes],d[:,indexes],ak[:,indexes],dk[:,indexes]
    arms={k:[] for k in ("feature","margin","raw")}
    support={}

    def counts(y, known):
        return {str(v):int(np.any(known & (y==v),axis=1).sum()) for v in (False,True)}

    for s,g in gids.items():
        oof=source_oof(ctx,s,pool)[:,indexes]
        fs,ds=[ctx.matrix(g,r) for r in ("FIT","DEV-S")]
        stats=statistics(fs,np.ones(len(fs)))
        fit,dev=transform(fs,stats),transform(ds,stats)
        z,est=ctx.score(g,ds)
        good=(oof>=0)==a
        dev_good=(z[:,indexes]>=0)==d
        fknown,dknown=ak&est[indexes],dk&est[indexes]
        support[s]={"FIT":counts(good,fknown)}
        if min(support[s]["FIT"].values()) < floor or len(np.unique(dev_good[dknown]))<2:
            return {"correctness":{"decision":"inconclusive","reason":"insufficient FIT or DEV-S correctness support"}},support
        predict={}
        for label,ft,dt in (("feature",fit,dev),("margin",fit[:,:0],dev[:,:0])):
            runs=[]
            fit_margin,dev_margin=np.abs(oof),np.abs(z[:,indexes])
            if label=="feature":
                fit_margin,dev_margin=np.zeros_like(fit_margin),np.zeros_like(dev_margin)
            for c in C_GRID:
                model=correctness_fit(ft,fit_margin,good,fknown,c)
                runs.append((roc_auc_score(dev_good[dknown],model(dt,dev_margin)[dknown]),c,model))
            score,c,predict[label]=max(runs,key=lambda r:(r[0],-r[1]))
            support[s][label]={"C":c,"DEV_S_AUROC":float(score)}
        for t,h in gids.items():
            if s==t:
                continue
            x=transform(ctx.matrix(h,"SCREEN"),stats)
            logits,est=ctx.accepted(g,h)
            m=np.abs(logits[:,indexes])
            labels=(logits[:,indexes]>=0)==ctx.y[:,indexes]
            known=ctx.known[:,indexes]&est[indexes]
            support[s][t]={"images":counts(labels,known),"per_category_correct":np.sum(labels & known,axis=0).tolist(),
                           "per_category_incorrect":np.sum(~labels & known,axis=0).tolist()}
            if min(support[s][t]["images"].values()) < floor:
                return {"correctness":{"decision":"inconclusive","reason":"insufficient SCREEN correctness support"}},support
            for name, scores in (("feature",predict["feature"](x,np.zeros_like(m))),
                                 ("margin",predict["margin"](x[:,:0],m)),("raw",expit(m))):
                y,k,z=labels.ravel(),known.ravel(),scores.ravel()
                arms[name].append(np.concatenate([auc_draws(y,z,k,np.repeat(rows,len(indexes),axis=1))
                    for j in range(0,len(ctx.counts),64) for rows in [ctx.counts[j:j+64]]]))
    base={k:average(v) for k,v in arms.items()}
    exams=[contrast(base["feature"]-base[v],limits["correctness_auc_gain"]) for v in ("margin","raw")]
    return {"correctness":{"decision":combined(exams),"vs_margin":exams[0],"vs_raw":exams[1]}},support


def calibration_panel(ctx):
    a=ctx.lane["value"]["analyses"]
    e41=ctx.store.json(a["e41"],"body.json")
    check(e41["model"]==ctx.model and e41["confirm_excluded"] is True,"Wrong accepted E41 model")
    calref=e41["calibrators_ref"]
    cal=ctx.store.json(calref,"body.json")
    ctx.inputs.extend([*a.values(),calref])
    panels,gates={},{}
    for depth,pool in product((ctx.depth,DEPTHS[ctx.model][-1]),("last_caption","caption_mean")):
        key=f"{depth}:{pool}"
        gids={l:ctx.gid("image_caption",depth,pool,l) for l in LANGUAGES}
        feature,logit,target=[],[],[]
        refs={"E11_diag+source_dev_c":"feature","target_dev_c":"target"}
        pub=e41["cells"][key]["summaries"]
        cals=cal["cells"][key]
        for s,t in product(LANGUAGES,repeat=2):
            if s==t:
                continue
            g,h=gids[s],gids[t]
            fit_s,fit_t=ctx.matrix(g,"FIT"),ctx.matrix(h,"FIT")
            screen=ctx.matrix(h,"SCREEN")
            ctx.match(g,h,screen)
            raw,valid=ctx.accepted(g,h)
            ss,ts=ctx.head(g)[3],ctx.head(h)[3]
            adapted,_=ctx.score(g,apply_e11_diag_transform(screen,ss,ts,"mean_scale"))
            src=cals["source_dev_c"][s]["temp_intercept"]
            dest=cals["target_dev_c"][f"{s}->{t}"]["temp_intercept"]
            match=logit_match(ctx.score(g,fit_s)[0],ctx.score(g,fit_t)[0])
            arms={"feature":apply_calibrator(adapted,src),"target":apply_calibrator(raw,dest),
                  "logit":apply_calibrator(match(raw),src)}
            for name, values in (("feature",feature),("logit",logit),("target",target)):
                values.append(ctx.macro(arms[name],valid,metric="nll"))
            for arm,name in refs.items():
                picked=next(r for r in pub[arm]["routes"] if r["route"]==f"{s}->{t}")
                observed={"nll":ctx.macro(arms[name],valid,metric="nll")[0],
                          "auroc":ctx.macro(arms[name],valid,rank_logits=True)[0]}
                for metric,val in observed.items():
                    expected=picked["primary_macro"][metric]["point"]
                    check(expected is not None and abs(expected-val)<=1e-12,"E41 comparator replay differs")
                    ctx.parity[f"E41/{key}/{s}->{t}/{name}/{metric}"]=float(abs(expected-val))
        f,l,t=map(average,(feature,logit,target))
        limit=GATES["dir1"]
        left=contrast(l-f,limit["nll_gain"])
        right=contrast(t-f,0.)
        eq=limit["target_nll_equivalence"]
        right["equivalent"]=(right["valid_draws"]>=GATES["draws_min"] and
                             right["lower"]>=-eq and right["upper"]<=eq)
        if right["equivalent"]:
            right["decision"]="advance"
        elif right["decision"]=="park" and right["upper"]>=-eq:
            right["decision"]="inconclusive"
        panels[key]={"feature_NLL":interval(f),"logit_NLL":interval(l),"target_NLL":interval(t)}
        gates[key]={"decision":combined([left,right]),"vs_logit":left,"vs_target":right}
        emit(event="p5_a2_calibration_setting",model=ctx.model,setting=key)
    key=f"{ctx.depth}:caption_mean"
    return {"rank_preserving_calibration":gates[key]},panels


def calibration(ctx):
    branches = {}
    panels = {}
    for label, analyze in (("rank_preserving_calibration", calibration_panel), ("correctness", correctness)):
        try:
            results, detail = analyze(ctx)
            branches.update(results)
            panels[label] = detail
        except (ContractError, OSError) as exc:
            branches[label] = {"decision":"blocked","reason":str(exc)}
            emit(event="p5_a2_branch_blocked",model=ctx.model,branch=label,reason=str(exc))
    return branches,panels,{}
