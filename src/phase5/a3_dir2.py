
"""Direction 2 A3 workers for source portfolios, mention proxies, and Aya E33."""
from itertools import product
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from src.common.storage import file_sha256
from src.stage2.schema import check
from src.stage3.engine import metrics,statistics,transform
from src.stage4.plan import DEPTHS

from .a2_common import average,contrast,interval,project,random_orthogonal_bases
from .a3_common import (C_GRID, AyaLane, delta, fit_selected, macro_summaries, score_head,
                        screen_metrics,summaries)
from .contracts import GATES,LANGUAGES
from .prepare import emit

INDIC = LANGUAGES[1:]
PROXY_LANG=("en","hi")
PROXY_HASHES={
    "xm3600_en.json":"71132cd5c28f0b480c7b524456aa61bcddbe341d2bb96e586415b9df859001f1",
    "xm3600_hi.json":"438acd3993049b7c1237e64b085c6002315cec1b72aed587599774fc462bc0be",
    "synsets_c2p.json":"869daead5af0d38b9696c24931ed225a33d760b223968344ce3deefa166f5637",
}
PROXY_PANEL=("vehicle.n.01","building.n.01","furniture.n.01","body_of_water.n.01",
             "plant.n.02","sky.n.01","mountain.n.01","person.n.01")


def logreg(c):
    return LogisticRegression(C=c,solver="lbfgs",tol=1e-8,max_iter=5000)


def trained_logreg(c,x,y,weights=None):
    model=logreg(c)
    with warnings.catch_warnings():
        warnings.simplefilter("error",ConvergenceWarning)
        model.fit(x,y,sample_weight=weights)
    return model


def consensus(heads, x, y, known, primary):
    """Estimate raw-coordinate SVD consensus using only supplied source inputs."""
    direction=np.zeros((y.shape[1],x.shape[1]))
    bias=np.zeros(y.shape[1])
    valid=np.zeros(y.shape[1],dtype=bool)
    for k in primary:
        if not all(h[2][k] for h in heads):
            continue
        raw=np.stack([h[0][k]/h[3]["scale"] for h in heads])
        _,s,basis=np.linalg.svd(raw,full_matrices=False)
        check(s[0] > 0,"No consensus direction")
        u=basis[0,:]
        domain=known[:,k]
        scalar=trained_logreg(1.,(x[domain]@u)[:,None],y[domain,k],
                              np.full(domain.sum(),1/len(heads)))
        direction[k]=scalar.coef_[0,0]*u
        bias[k]=scalar.intercept_[0]
        valid[k]=True
    return direction,bias,valid


def run_e32(ctx, args, refs):
    settings, contrasts = {}, {}
    fit_y,fit_k=ctx.labels("FIT")
    dev_y,dev_k=ctx.labels("DEV-S")
    for depth,pool in product((ctx.depth,DEPTHS[ctx.model][-1]),("last_caption","caption_mean")):
        tag=f"{depth}/{pool}"
        gids={l:ctx.gid("image_caption",depth,pool,l) for l in LANGUAGES}
        panel={}
        results={}
        for target in LANGUAGES:
            sources=[s for s in LANGUAGES if s!=target]
            xt=ctx.matrix(gids[target],"SCREEN")
            dev_targets={s:ctx.matrix(gids[s],"DEV-S") for s in sources}
            x=np.concatenate([ctx.matrix(gids[s],"FIT") for s in sources])
            y,known=np.tile(fit_y,(len(sources),1)),np.tile(fit_k,(len(sources),1))
            dev=[(l,v,dev_y,dev_k) for l,v in dev_targets.items()]
            chosen,selection=fit_selected(x,y,known,dev,primary=ctx.primary,weights=np.ones(len(x))/len(sources))
            frozen=[ctx.head(gids[s]) for s in sources]
            w,b,valid=consensus(frozen,x,y,known,ctx.primary)
            screen={s:ctx.accepted(gids[s],gids[target]) for s in sources}
            for s in sources:
                ctx.match(gids[s],gids[target],xt)
            source_dev={s:float(np.mean([metrics(*with_labels(ctx,gids[s],xdev,dev_y,dev_k,l),ctx.primary)
                                          ["selection_score"] for l,xdev in dev_targets.items() if l!=s]))
                        for s in sources}
            best=max(sources,key=lambda s:source_dev[s])
            # Target-access supervision is confined to the separately labeled oracle.
            oracle_dev=ctx.matrix(gids[target],"DEV-S")
            oracle=max(sources,key=lambda s:metrics(*with_labels(ctx,gids[s],oracle_dev,dev_y,dev_k,target),
                                                   ctx.primary)["selection_score"])
            logits,validity=zip(*screen.values())
            pred={"lolo_pooled":score_head(chosen,xt),"equal_logit_ensemble":(average(logits),np.all(validity,axis=0)),
                  "svd_consensus":(xt@w.T+b,valid),"source_dev_s_selected":screen[best],
                  "target_dev_s_oracle":screen[oracle]}
            values={k:screen_metrics(ctx,v) for k,v in pred.items()}
            singles={s:screen_metrics(ctx,v) for s,v in screen.items()}
            values["mean_single_source"]=macro_summaries(list(singles.values()))
            diag=screen_metrics(ctx,ctx.accepted(gids[target],gids[target]))
            results[target]=(values,singles,diag)
            panel[target]=dict(arms={k:summaries(v) for k,v in values.items()},
                               individual_sources={k:summaries(v) for k,v in singles.items()},
                               receiving_diagonal=summaries(diag),source_dev_s=source_dev,
                               source_selected=best,target_dev_s_supervised_oracle=oracle,pooled_fit=selection,
                               vs_source_selected={k:summaries(delta(v,values["source_dev_s_selected"]))
                                  for k,v in values.items() if k not in ("source_dev_s_selected","target_dev_s_oracle")},
                               vs_mean_single={k:summaries(delta(v,values["mean_single_source"]))
                                  for k,v in values.items() if k not in ("mean_single_source","target_dev_s_oracle")})
            emit(event="p5_a3_e32_target",model=ctx.model,setting=tag,target=target)
        original_asym=average([results[l][2]["auroc"]-results[l][1]["en"]["auroc"] for l in INDIC])-average(
                              [results["en"][2]["auroc"]-results["en"][1][l]["auroc"] for l in INDIC])
        direction={}
        for arm in ("lolo_pooled","equal_logit_ensemble","svd_consensus","source_dev_s_selected"):
            asym=average([results[l][2]["auroc"]-results[l][0][arm]["auroc"] for l in INDIC])-(
                          results["en"][2]["auroc"]-results["en"][0][arm]["auroc"])
            direction[arm]=dict(asymmetry=interval(asym),reduction=interval(original_asym-asym))
        settings[tag]={"targets":panel,"svd_slope_C":1.,"oracle_supervision":"target_dev_s_supervised"}
        contrasts[tag]={"original_gap_asymmetry":interval(original_asym),"portfolio_gap_asymmetry":direction}
    return contrasts,settings,{}


def with_labels(ctx,gid,x,y,known,lang):
    z,valid=ctx.score(gid,x)
    return z,y,known,valid,[lang]*len(x)


def root_mentions(synsets,hierarchy,categories):
    roots=set()
    for row in synsets:
        synset=row[3]
        visited=set()
        while synset is not None:
            check(synset not in visited,"Cycle in released synset hierarchy")
            visited.add(synset)
            if synset in categories:
                roots.add(synset)
            synset=hierarchy.get(synset)
    return roots


def read_proxies(ctx,directory):
    check(directory is not None,"E37 needs the explicit English/Hindi released proxy directory")
    data={}
    for filename,sha in PROXY_HASHES.items():
        path=Path(directory)/filename
        check(file_sha256(path)==sha,f"Wrong E37 release hash for {filename}")
        data[filename]=json.loads(path.read_bytes())
    hierarchy=data["synsets_c2p.json"]
    cats=list(ctx.stage4["categories"])
    records={(r["image_id"],r["language"]):r["caption_text"] for r in ctx.store.rows(ctx.common["dataset"],"records.jsonl")
             if r["split"] in ("FIT","DEV-S","SCREEN") and r["language"] in PROXY_LANG}
    by_language={}
    for lang in PROXY_LANG:
        join={}
        for row in data[f"xm3600_{lang}.json"]:
            iid=f"{row['image_id']:016x}"
            key=(iid,lang)
            text=row["orig"] if lang=="hi" else row["caption"]
            if records.get(key)!=text:
                continue
            roots=root_mentions(row["synsets"],hierarchy,cats)
            check(iid not in join or join[iid]==roots,"Conflicting duplicate proxy annotation on joined caption")
            join[iid]=roots
        by_language[lang]=join
    result={}
    for split in ("FIT","DEV-S","SCREEN"):
        ids=ctx.common["ids"][split]
        y,known=ctx.labels(split)
        for l in PROXY_LANG:
            check(set(ids)<=set(by_language[l]),f"Missing exact {l} {split} proxy caption join")
            raw=np.asarray([[c in by_language[l][i] for c in cats] for i in ids],dtype=np.int8)
            result[l,split]={"presence":(y,known),"mention_proxy":(raw*y,known)}
    return result


def support(y,known):
    return np.stack([(y*known).sum(0),((1-y)*known).sum(0)],axis=1)


def ratio_draw(counts,mask,values):
    draws=counts[:,mask]
    n=draws.sum(1)
    return np.divide(draws@values[mask],n,out=np.full(len(n),np.nan),where=n>0)


def run_e37(ctx,args,refs):
    data=read_proxies(ctx,args.proxy_dir)
    cats=list(ctx.stage4["categories"])
    audit={}
    for (l,scope),targets in data.items():
        audit[f"{l}/{scope}"]={k:support(*v).tolist() for k,v in targets.items()}
    plan_support=ctx.store.protocol["minimum_positive_and_negative"]
    primary=[k for k in ctx.primary if all(min(audit[f"{l}/{s}"][arm][k])>=plan_support[s]
           for l,s,arm in product(PROXY_LANG,("FIT","DEV-S"),("presence","mention_proxy")))]
    check(primary,"No E37 categories have shared FIT/DEV-S target support")
    emit(event="p5_a3_e37_support",model=ctx.model,selected_categories=[cats[k] for k in primary],support=audit)
    schemes=[(c,p) for c,p in product(("image_caption","caption_only"),("last_caption","caption_mean"))]
    schemes += [("image_only",site) for site in ("encoder","projector")]
    outputs, chosen={},{}
    for condition,pool in schemes:
        name=f"{condition}/{pool}"
        gids={l:(ctx.groups[condition,f"{pool}:None:visual_mean",None] if condition=="image_only"
                 else ctx.gid(condition,ctx.depth,pool,l)) for l in PROXY_LANG}
        outputs[name],chosen[name]={},{}
        for arm in ("presence","mention_proxy"):
            outputs[name][arm]={}
            for src in PROXY_LANG:
                gid=gids[src]
                y,k=data[src,"FIT"][arm]
                v,vk=data[src,"DEV-S"][arm]
                h,c=fit_selected(ctx.matrix(gid,"FIT"),y,k,[(src,ctx.matrix(gid,"DEV-S"),v,vk)],primary=primary)
                chosen[name][f"{arm}/{src}"]=c
                for tgt in PROXY_LANG:
                    sy,sk=data[tgt,"SCREEN"][arm]
                    outputs[name][arm][src,tgt]=screen_metrics(ctx,score_head(h,ctx.matrix(gids[tgt],"SCREEN")),
                                                              labels=sy,known=sk,indices=primary)
        emit(event="p5_a3_e37_arm",model=ctx.model,setting=name)

    target_delta={}
    gaps={}
    for name,values in outputs.items():
        target_delta[name]={f"{s}->{t}":summaries(delta(values["mention_proxy"][s,t],values["presence"][s,t]))
                            for s,t in product(PROXY_LANG,repeat=2)}
        gaps[name]={f"{s}->{t}":summaries(delta(delta(values["mention_proxy"][t,t],values["mention_proxy"][s,t]),
                delta(values["presence"][t,t],values["presence"][s,t]))) for s,t in (("en","hi"),("hi","en"))}
    modality={}
    for p in ("last_caption","caption_mean"):
        combined,caption=outputs[f"image_caption/{p}"],outputs[f"caption_only/{p}"]
        modality[p]={f"{s}->{t}":summaries(delta(delta(combined["mention_proxy"][s,t],caption["mention_proxy"][s,t]),
                                                delta(combined["presence"][s,t],caption["presence"][s,t])))
                     for s,t in product(PROXY_LANG,repeat=2)}

    panels={}
    panel_indices=[cats.index(c) for c in PROXY_PANEL]
    for cond in ("image_caption","caption_only"):
        for src,tgt in product(PROXY_LANG,repeat=2):
            pred=[]
            for pool in ("last_caption","caption_mean"):
                gs,gt=(ctx.gid(cond,ctx.depth,pool,l) for l in (src,tgt))
                pred.append(ctx.accepted(gs,gt))
            marked,_=data[tgt,"SCREEN"]["mention_proxy"]
            stratums={}
            for k in panel_indices:
                eligible=(ctx.y[:,k]==1)&ctx.known[:,k]
                a=(pred[1][0][:,k]>=0).astype(np.int8)-(pred[0][0][:,k]>=0).astype(np.int8)
                shift=expit(pred[1][0][:,k])-expit(pred[0][0][:,k])
                masks={which: eligible&(marked[:,k]==v) for which,v in (("marked",1),("unmarked",0))}
                labels={which:int(mask.sum()) for which,mask in masks.items()}
                support_ok=min(labels.values())>=20 and all(item[1][k] for item in pred)
                detail={}
                for name,mask in masks.items():
                    detail[name]={"sensitivity_change":interval(ratio_draw(ctx.counts,mask,a)),
                                  "probability_change":interval(ratio_draw(ctx.counts,mask,shift))}
                stratums[cats[k]]=dict(support=labels,eligible=support_ok,by_proxy=detail,
                    sensitivity_difference=interval(ratio_draw(ctx.counts,masks["marked"],a)-ratio_draw(ctx.counts,masks["unmarked"],a)),
                    false_positive_change=interval(ratio_draw(ctx.counts,(ctx.y[:,k]==0)&ctx.known[:,k],a)))
            panels[f"{cond}/{src}->{tgt}"]=stratums
    detail={name:{arm:{f"{s}->{t}":summaries(v) for (s,t),v in r.items()} for arm,r in values.items()}
            for name,values in outputs.items()}
    return {"mention_minus_presence":target_delta,"transfer_gap_shift":gaps,"image_input_gain_shift":modality}, {
        "support":audit,"category_cohort":[cats[k] for k in primary],"released_files":PROXY_HASHES,
        "metrics":detail,"presence_positive_strata":panels,"fit_selection":chosen}, {}


def run_aya_e33(ctx,args,refs):
    aya=AyaLane(ctx,args.aya_screen)
    panels={}
    main=None
    gate=GATES["dir2"]
    for pool in aya.pools:
        train,dev,screen=[aya.matrices(split,pool) for split in ("FIT","DEV-S","SCREEN")]
        heads=aya.heads(pool)
        x,v=np.concatenate(list(train.values())),np.concatenate(list(dev.values()))
        y,vy=np.repeat(LANGUAGES,len(x)//4),np.repeat(LANGUAGES,len(v)//4)
        stat=statistics(x,np.ones(len(x)))
        xx,xy=transform(x,stat),transform(v,stat)
        candidates=[]
        for c in gate["e33_c_grid"]:
            h=trained_logreg(c,xx,y)
            candidates.append((float(balanced_accuracy_score(vy,h.predict(xy))),c,h))
        acc,c,probe=max(candidates,key=lambda v:(v[0],-v[1]))
        raw=(probe.coef_-probe.coef_.mean(0))/stat["scale"]
        _,s,v=np.linalg.svd(raw,full_matrices=False)
        rank=gate["e33_rank"]
        check(s[rank-1]>s[0]*1e-12,"Aya language basis is rank deficient")
        basis=v[:rank].T
        controls=random_orthogonal_bases(x.shape[1],rank,seed_key=f"aya|image_caption/{ctx.depth}/{pool}")
        panel={}
        asym={}
        for src,tgt in [(s,t) for s,t in product(LANGUAGES,repeat=2) if (s=="en")!=(t=="en")]:
            x_t=screen[tgt]
            original=ctx.macro(*score_head(heads[src],x_t))
            projected=ctx.macro(*score_head(heads[src],x_t-project(x_t-stat["mean"],basis)))
            random=[ctx.macro(*score_head(heads[src],x_t-project(x_t-stat["mean"],q))) for q in controls]
            asym[src,tgt]=projected-average(random)
            panel[f"{src}->{tgt}"]=dict(original=interval(original),projected=interval(projected),
                against_controls=interval(asym[src,tgt]),each_control=[interval(projected-z) for z in random])
        if pool=="last_caption":
            main=contrast(average([asym["en",l] for l in INDIC])-average([asym[l,"en"] for l in INDIC]),
                          gate["e33_rescue_asymmetry"])
        overlap={}
        for lang,(coef,_,valid,stats) in heads.items():
            w=coef/stats["scale"]
            denominator=np.linalg.norm(w,axis=1)
            overlap[lang]={ctx.stage4["categories"][k]:float(np.linalg.norm(w[k]@basis)/denominator[k])
                           for k in ctx.primary if valid[k] and denominator[k]>0}
        panels[pool]=dict(setting="image_caption",dev_s_balanced_accuracy=acc,selected_C=c,
                          raw_head_overlap=overlap,transfer=panel)
    return {"language_projection":main}, {"caption_only":"unavailable","pools":panels}, {}
