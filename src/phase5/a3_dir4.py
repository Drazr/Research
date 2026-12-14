
"""Direction 4 A3 alignment and pooling-invariance follow-ups."""
from itertools import product

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from src.phase3.cpu_plan import CERTIFIED_PHASE2_FOR_PHASE3_CPU
from src.phase3.run_e12 import _fit_pca_basis, _fit_orthogonal_procrustes
from src.stage2.schema import check,plain
from src.stage3.engine import fit_heads,metrics,statistics,transform

from .a2_common import average,interval
from .a2_geometry import crossed_e30
from .a3_common import C_GRID,delta,fit_selected,macro_summaries,score_head,screen_metrics,summaries
from .contracts import LANGUAGES,seed_order
from .prepare import emit

GAMMA=(0., .01, .1, 1., 10.)


def prototypes(x,y,known,primary):
    out=[]
    for k in primary:
        plus=known[:,k]&(y[:,k]==1)
        minus=known[:,k]&(y[:,k]==0)
        check(min(plus.sum(),minus.sum())>=20,"Insufficient category prototype support")
        out.append(x[plus].mean(0)-x[minus].mean(0))
    return np.stack(out)


def run_e22(ctx,args,refs):
    gids={l:ctx.gid("image_caption",ctx.depth,"caption_mean",l) for l in LANGUAGES}
    y,k=ctx.labels("FIT")
    vy,vk=ctx.labels("DEV-S")
    fits={l:ctx.matrix(g,"FIT").astype("f8") for l,g in gids.items()}
    stats, all_routes, details, arrays = {}, {}, {}, {}
    e12ref=ctx.lane["value"]["analysis"]
    e12=ctx.store.json(e12ref,"body.json","phase3_analysis_block")
    check(e12["experiment"]=="E12" and e12["model"]==ctx.model and e12["confirm_excluded"] is True,
          "Wrong accepted E12 comparison")
    ctx.inputs.append(e12ref)
    for source,g in gids.items():
        mu,basis,source_rank,r=_fit_pca_basis(fits[source],max_rank=min(16,len(ctx.primary)-1))
        sx=(fits[source]-mu)@basis
        sv=(ctx.matrix(g,"DEV-S")-mu)@basis
        head,selected=fit_selected(sx,y,k,[(source,sv,vy,vk)],primary=ctx.primary)
        a=prototypes(sx,y,k,ctx.primary)
        src_screen=ctx.matrix(g,"SCREEN")
        stats[source]={"rank":r,"source_rank":source_rank,"selection":selected}
        arrays[f"{source}_basis"],arrays[f"{source}_mean"]=basis,mu
        for target,h in gids.items():
            if target==source:
                continue
            target_mu=fits[target].mean(0)
            tx=(fits[target]-target_mu)@basis
            tv=(ctx.matrix(h,"DEV-S")-target_mu)@basis
            ts=(ctx.matrix(h,"SCREEN")-target_mu)@basis
            b=prototypes(tx,y,k,ctx.primary)
            category_map=_fit_orthogonal_procrustes(b,a)
            image_map=_fit_orthogonal_procrustes(tx,sx)
            key=f"{source}->{target}"
            order=sorted(range(len(a)),key=lambda j:seed_order(f"P5-E22-anchor-null-v1/{key}",str(j)))
            permutation=np.empty(len(a),dtype=int)
            permutation[order]=np.roll(order,1)
            null_map=_fit_orthogonal_procrustes(b,a[permutation])
            target_head,target_selection=fit_selected(tx,y,k,[(target,tv,vy,vk)],primary=ctx.primary)
            xs={"identity_centered":ts,"category_procrustes":ts@category_map,
                "image_procrustes":ts@image_map,"permuted_categories":ts@null_map}
            values={arm:screen_metrics(ctx,score_head(head,features)) for arm,features in xs.items()}
            values["target_supervised"]=screen_metrics(ctx,score_head(target_head,ts))
            baseline=ctx.accepted(g,h)
            ctx.match(g,h,ctx.matrix(h,"SCREEN"))
            values["full_space_source_only"]=screen_metrics(ctx,baseline)
            all_routes[key]=values
            reference=(src_screen-mu)@basis
            details[key]={"metrics":{n:summaries(v) for n,v in values.items()},
                          "reconstruction_mse":{n:float(np.mean((features-reference)**2)) for n,features in xs.items()},
                          "target_supervised_selection":target_selection,
                          "anchor_permutation":permutation.tolist()}
            for label,rotation in (("category",category_map),("image",image_map),("null",null_map)):
                arrays[f"{source}_{target}_{label}_map"]=rotation
            emit(event="p5_a3_e22_route",model=ctx.model,source=source,target=target,rank=r)
    pooled={arm:macro_summaries([v[arm] for v in all_routes.values()]) for arm in next(iter(all_routes.values()))}
    contrasts={f"category_minus_{n}":summaries(delta(pooled["category_procrustes"],pooled[n]))
               for n in ("identity_centered","image_procrustes","permuted_categories","target_supervised")}
    return contrasts,{"source_pca":stats,"per_route":details,"aggregate":{n:summaries(v) for n,v in pooled.items()},
                      "category_anchor_supervision":"target_fit_supervised"},arrays


def penalty_fit(x, scaled_delta, y, known, c, gamma, primary):
    active=np.zeros_like(known)
    active[:,primary]=known[:,primary]
    if gamma==0:
        coef,bias,valid,_=fit_heads(x,y,active,np.ones(len(x)),c)
        return coef,bias,valid
    n,d=x.shape
    coef,bias,valid=np.zeros((25,d)),np.zeros(25),np.zeros(25,dtype=bool)
    for k in primary:
        rows=known[:,k]
        xx,yy=x[rows],y[rows,k]
        check(len(np.unique(yy))==2,"No supported FIT classes for pooling penalty")
        count=len(xx)
        def loss(beta):
            w,b=beta[:-1],beta[-1]
            z=xx@w+b
            error=expit(z)-yy
            shift=scaled_delta@w
            value=np.mean(np.logaddexp(0,z)-yy*z)+w@w/(2*c*count)+gamma*np.mean(shift**2)
            grad=xx.T@error/count+w/(c*count)+(2*gamma/n)*(scaled_delta.T@shift)
            return float(value),np.r_[grad,error.mean()]
        fit=minimize(loss,np.zeros(d+1),jac=True,method="L-BFGS-B",options={"gtol":1e-8,"ftol":1e-12,"maxiter":5000})
        check(fit.success and np.isfinite(fit.x).all(),"Pooling penalty optimizer did not converge")
        coef[k],bias[k],valid[k]=fit.x[:-1],fit.x[-1],True
    return coef,bias,valid


def run_pool_reg(ctx,args,refs):
    mean={l:ctx.gid("image_caption",ctx.depth,"caption_mean",l) for l in LANGUAGES}
    last={l:ctx.gid("image_caption",ctx.depth,"last_caption",l) for l in LANGUAGES}
    y,k=ctx.labels("FIT")
    vy,vk=ctx.labels("DEV-S")
    e30_ref=plain(CERTIFIED_PHASE2_FOR_PHASE3_CPU["models"][ctx.model]["e30_analysis"])
    e30=ctx.store.json(e30_ref,"body.json")
    check(e30["experiment"]=="E30" and e30["model"]==ctx.model,"Wrong E30 comparison")
    ctx.inputs.append(e30_ref)
    choices, arrays, rows = {},{},{}
    new_heads={}
    for l,g in mean.items():
        x=ctx.matrix(g,"FIT")
        stats=statistics(x,np.ones(len(x)))
        shift=(ctx.matrix(last[l],"FIT").astype("f8")-x)/stats["scale"]
        v=[transform(ctx.matrix(j,"DEV-S"),stats) for j in (g,last[l])]
        xx=transform(x,stats)
        trials=[]
        for c,gamma in product(C_GRID,GAMMA):
            w,b,valid=penalty_fit(xx,shift,y,k,c,gamma,ctx.primary)
            auc=[metrics(z@w.T+b,vy,vk,valid,[l]*len(z),ctx.primary)["selection_score"] for z in v]
            check(all(a is not None for a in auc),"Undefined DEV-S pooling selection")
            trials.append((float(np.mean(auc)),c,gamma,auc,w,b,valid))
            emit(event="p5_a3_pool_reg_candidate",model=ctx.model,source=l,C=c,gamma=gamma)
        best=max(trials,key=lambda v:(v[0],-v[1],-v[2]))
        base=max((v for v in trials if v[2]==0.),key=lambda v:(v[0],-v[1]))
        choices[l]=dict(C=best[1],gamma=best[2],unpenalized_C=base[1],candidates=[
                        dict(C=t[1],gamma=t[2],mean_auc=t[3][0],reverse_swap_auc=t[3][1]) for t in trials])
        new_heads[l]={}
        for label,f in (("regularized",best),("unpenalized_refit",base)):
            new_heads[l][label]=(f[4],f[5],f[6],stats)
            for name,value in zip(("coefficients","intercepts","estimable"),f[4:7],strict=True):
                arrays[f"{l}_{label}_{name}"]=value
        arrays[f"{l}_mean"],arrays[f"{l}_scale"]=stats["mean"],stats["scale"]
    for t in LANGUAGES:
        xl,xm=ctx.matrix(last[t],"SCREEN"),ctx.matrix(mean[t],"SCREEN")
        ml=crossed_e30(ctx,t,last[t],"head_mean_on_last",e30)
        lm=crossed_e30(ctx,t,mean[t],"head_last_on_mean",e30)
        for s in LANGUAGES:
            key=f"{s}->{t}"
            ctx.match(last[s],last[t],xl)
            ctx.match(mean[s],mean[t],xm)
            for name,frozen,redo in (("mean_on_last",ml[s],ctx.score(mean[s],xl)),
                                      ("last_on_mean",lm[s],ctx.score(last[s],xm))):
                error=float(np.max(np.abs(frozen[0]-redo[0])))
                check(error<=1e-12 and np.array_equal(frozen[1],redo[1]),"E30 swap parity differs")
                ctx.parity[f"{key}/{name}"]=error
            predictions={"last_on_last":ctx.accepted(last[s],last[t]),"last_on_mean":lm[s],
                         "mean_on_last":ml[s],"mean_on_mean":ctx.accepted(mean[s],mean[t])}
            for label,head in new_heads[s].items():
                predictions[f"{label}_on_mean"]=score_head(head,xm)
                predictions[f"{label}_on_last"]=score_head(head,xl)
            rows[key]={n:screen_metrics(ctx,h) for n,h in predictions.items()}
    diag,transfer=(list(rows[f"{s}->{t}"] for s,t in product(LANGUAGES,repeat=2) if (s==t)==is_diag)
                   for is_diag in (True,False))
    pooled={n:macro_summaries([r[n] for r in transfer]) for n in next(iter(rows.values()))}
    contrasts={}
    for ref in ("mean","unpenalized_refit"):
        on_last=pooled["regularized_on_last"]["auroc"]-pooled[f"{ref}_on_last"]["auroc"]
        on_mean=pooled["regularized_on_mean"]["auroc"]-pooled[f"{ref}_on_mean"]["auroc"]
        contrasts[ref]=dict(reverse_swap_improvement=interval(on_last),native_mean_change=interval(on_mean),
                            net_gap_recovery=interval(on_last-on_mean))
    return contrasts,{"DEV-S_selection":choices,"transfer":{n:summaries(v) for n,v in pooled.items()},
                    "diagonal":{n:summaries(macro_summaries([r[n] for r in diag])) for n in pooled},
                    "routes":{k:{n:summaries(v) for n,v in r.items()} for k,r in rows.items()}},arrays
