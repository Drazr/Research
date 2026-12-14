
"""Three-source probes with paired or same-label mismatched consistency."""
from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from src.common.contracts import fingerprint
from src.stage2.schema import check
from src.stage3.engine import fit_heads, statistics, transform

from .a2_common import average, combined, contrast, interval
from .contracts import GATES, LANGUAGES, seed_order
from .prepare import emit

C_GRID = (.01, .1, 1., 10.)


def paired_indexes(ids, y, mode, label):
    a = np.arange(len(y))
    if mode == "matched":
        return a, a
    b = a.copy()
    for value in (0, 1):
        group = [i for i in a if y[i] == value]
        ordered = sorted(group, key=lambda i: seed_order(f"P5-A2-mismatched-v1|{label}|{value}", ids[i]))
        check(len(ordered) >= 2, "Unsupported same-label different-image pairing")
        b[ordered] = np.roll(ordered, 1)
    check(np.all(a != b) and np.array_equal(y[a],y[b]),"Invalid different-image control")
    return a,b


def consistency_fit(matrices, y, known, ids, primary, languages, c, weight, mode):
    n = len(y)
    blocks = [matrices[l] for l in languages]
    x = np.concatenate(blocks)
    scale = statistics(x,np.ones(len(x))/len(languages))
    transformed = transform(x,scale).reshape(len(languages),n,-1)
    d = x.shape[1]
    w,b = np.zeros((25,d)), np.zeros(25)
    valid=np.zeros(25,dtype=bool)
    mask = np.zeros_like(known)
    mask[:,primary]=known[:,primary]
    if weight == 0:
        w,b,valid,_ = fit_heads(transformed.reshape(-1,d),np.tile(y,(len(languages),1)),
                               np.tile(mask,(len(languages),1)),np.ones(len(x))/len(languages),c)
        return w,b,valid,scale
    for k in primary:
        xx=transformed[:,known[:,k]]
        yy=y[known[:,k],k]
        if len(np.unique(yy)) != 2:
            continue
        valid[k]=True
        selected=np.array(ids)[known[:,k]]
        diffs=[]
        for i,j in combinations(range(len(languages)),2):
            a,z=paired_indexes(selected,yy,mode,f"{languages[i]}|{languages[j]}|{k}")
            diffs.append(xx[i,a]-xx[j,z])
        diff = np.concatenate(diffs)
        flat=xx.reshape(-1,d)
        labels=np.tile(yy,len(languages))

        def loss(beta):
            ww,bb=beta[:-1],beta[-1]
            score=flat@ww+bb
            r=expit(score)-labels
            shift=diff@ww
            norm = len(yy)*c
            cost = np.mean(np.logaddexp(0,score)-labels*score) + ww@ww/(2*norm) + weight*np.mean(shift*shift)
            grad = flat.T@r/len(flat) + ww/norm + 2*weight*(diff.T@shift)/len(diff)
            return float(cost),np.r_[grad,r.mean()]

        result=minimize(loss,np.zeros(d+1),jac=True,method="L-BFGS-B",
                        options={"gtol":1e-8,"ftol":1e-12,"maxiter":5000})
        check(result.success and np.isfinite(result.x).all(),"Consistency solver did not converge")
        w[k],b[k]=result.x[:-1],result.x[-1]
    return w,b,valid,scale


def scores(model, arrays):
    w,b,valid,scale=model
    return {l:transform(x,scale)@w.T+b for l,x in arrays.items()},valid


def read_aya(ctx):
    lineage=ctx.lane["value"]
    ref=lineage["features"]
    meta=ctx.store.json(ref,"release.json","postlim_aya_features")
    ctx.inputs += [ref,lineage["heads"]]
    check(meta["dataset"]==ctx.common["dataset"] and "caption_mean" in meta["pools"]
          and set(meta["chunks"])=={"FIT","DEV-S"} and meta["configuration"]["depth"]==ctx.depth,
          "Wrong Aya FIT-only feature lineage")
    width=meta["configuration"]["width"]
    result={}
    pool=meta["pools"].index("caption_mean")
    for split in ("FIT","DEV-S"):
        by_id={}
        for part in meta["chunks"][split]:
            info=ctx.store.json(part,"rows.json","postlim_aya_feature_chunk")
            array=ctx.store.array(part,"features.npy","<f4",(len(info),2,width))
            for row,x in zip(info,array,strict=True):
                scope,i,l,_=row["key"]
                check(scope==split and (i,l) not in by_id,"Duplicate or foreign Aya feature")
                by_id[i,l]=x[pool]
            ctx.inputs.append(part)
        ids=ctx.common["ids"][split]
        check(set(by_id)=={(i,l) for i in ids for l in LANGUAGES},"Incomplete Aya feature grid")
        result[split]={l:np.stack([by_id[i,l] for i in ids]) for l in LANGUAGES}
    return result


def dev_metrics(z,valid,held,sources,y,known,primary):
    ret=[]
    for k in primary:
        mask=known[:,k]&valid[k]
        target=y[mask,k]
        if len(np.unique(target))!=2:
            return np.full(3,np.nan)
        test=z[held][mask,k]
        au=roc_auc_score(target,test)
        ac=np.mean((test>=0)==target)
        turnout=np.mean([np.mean((test>=0)!=(z[l][mask,k]>=0)) for l in sources])
        ret.append((au,ac,turnout))
    return average(ret)


def screen_metrics(ctx, forecasts, valid, held, sources):
    au = ctx.macro(forecasts[held],valid)
    ac = ctx.macro(forecasts[held],valid,metric="acc")
    turnout, presence = [],[]
    for k in ctx.primary:
        mask = ctx.known[:,k]&valid[k]
        if min(int(ctx.y[mask,k].sum()),int((1-ctx.y[mask,k]).sum()))<GATES["class_min"]:
            turnout.append(np.full(len(ctx.counts),np.nan))
            presence.append(np.full(len(ctx.counts),np.nan))
            continue
        weights=ctx.counts[:,mask]
        mass=weights.sum(1)
        test=forecasts[held][mask,k]>=0
        turnout.append(average([weights @ (test!=(forecasts[l][mask,k]>=0))/mass for l in sources]))
        presence.append(weights @ test/mass)
    return au,ac,average(turnout),average(presence)


def run_consistency(ctx):
    data=read_aya(ctx) if ctx.model=="aya" else {split:{l:ctx.matrix(
             ctx.gid("image_caption",ctx.depth,"caption_mean",l),split) for l in LANGUAGES}
             for split in ("FIT","DEV-S")}
    fy,fk=ctx.labels("FIT")
    dy,dk=ctx.labels("DEV-S")
    ids=ctx.common["ids"]["FIT"]
    gate=GATES["dir5"]
    arms=("baseline","matched","different_image")
    panels,models,selected={}, {}, {}
    screen=None
    if ctx.model!="aya":
        screen={l:ctx.matrix(ctx.gid("image_caption",ctx.depth,"caption_mean",l),"SCREEN") for l in LANGUAGES}

    def fitted(sources, c, lam, mode):
        return consistency_fit(data["FIT"],fy,fk,ids,ctx.primary,sources,c,lam,mode)

    for held in LANGUAGES:
        sources=[l for l in LANGUAGES if l!=held]
        selected[held]={}
        def rotation(c,lam,mode):
            values=[]
            for pseudo in sources:
                train=[l for l in sources if l!=pseudo]
                trained=fitted(train,c,lam,mode)
                z,v=scores(trained,{l:data["DEV-S"][l] for l in sources})
                values.append(dev_metrics(z,v,pseudo,train,dy,dk,ctx.primary))
            result=average(values)
            check(np.isfinite(result).all(),"Unestimable consistency DEV-S rotation")
            return result

        c_and_baseline=[(c,rotation(c,0.,"matched")) for c in C_GRID]
        c,baseline=max(c_and_baseline,key=lambda v:(v[1][0],-v[0]))
        mode_results={"baseline":(0.,baseline)}
        for mode in arms[1:]:
            candidates=[(0.,baseline)]+[(lam,rotation(c,lam,mode)) for lam in gate["lambda_grid"] if lam>0]
            eligible=[v for v in candidates if (v[1][:2]>=baseline[:2]-gate["noninferiority"]).all()]
            mode_results[mode]=min(eligible,key=lambda found:(found[1][2],found[0]))
        for mode,(lam,dv) in mode_results.items():
            model=fitted(sources,c,lam,mode)
            w,b,valid,stats=model
            prefix=f"{held}_{mode}"
            models.update({prefix+"_coef":w,prefix+"_bias":b,prefix+"_estimable":valid,
                           prefix+"_mean":stats["mean"],prefix+"_scale":stats["scale"]})
            selected[held][mode]=dict(C=c,weight=lam,DEV_S_AUROC=float(dv[0]),
                                      DEV_S_accuracy=float(dv[1]),DEV_S_B=float(dv[2]))
            if screen is not None:
                z,v=scores(model,screen)
                panels[held,mode]=screen_metrics(ctx,z,v,held,sources)
        emit(event="p5_a2_consistency_holdout",model=ctx.model,language=held)
    ctx.parity["lambda_zero"]="identical canonical weighted FIT engine for both zero-penalty arms"
    detail={"dev_s_selection":selected,"within_context_available":False,"analysis":"FIT/DEV-S" if screen is None else "SCREEN"}
    if screen is None:
        return {"consistency":{"decision":"fit_only"}},detail,models
    detail["screen"]={f"{l}/{m}":{k:interval(v) for k,v in zip(("AUROC","accuracy","B","positive_rate"),p,strict=True)}
                      for (l,m),p in panels.items()}
    tests=[]
    for comparator in ("baseline","different_image"):
        standard=average([panels[l,comparator] for l in LANGUAGES])
        new=average([panels[l,"matched"] for l in LANGUAGES])
        tests.append(contrast(standard[2]-new[2],gate["turnover_reduction"]))
        loss=-gate["noninferiority"]
        tests += [contrast(new[i]-standard[i],loss,lower=np.nextafter(loss,-np.inf)) for i in range(2)]
    return {"consistency":{"decision":combined(tests),"comparison_order":["baseline","different_image"],"tests":tests}},detail,models
