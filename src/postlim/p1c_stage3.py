"""Part C frozen-readout cross-pool scaling control."""
import argparse
import json
from pathlib import Path
import numpy as np

from src.common.contracts import LANGUAGES, fingerprint
from src.common.data import run_metadata
from src.common.storage import file_sha256, phase1_root, publish
from src.postlim.aya_setup import SOURCE_COMMIT, read
from src.postlim.p1b_stage1 import MODELS, POOLS, check
from src.postlim.p1b_stage2 import CELLS, HEAD_ORDER, Heads, ScreenAdapter, emit, prepare_inputs
from src.postlim.p1b_stage4 import RankScorer, bind, estimate, read_scores, verdict
from src.postlim.p1c_stage1 import PLAN_KIND, READY, publish_once
from src.stage2.plans import planned_rows
from src.stage3.artifacts import Store, array_bytes
from src.stage3.data import _plan, runtime
from src.stage4.metrics import bootstrap_counts

ROOT = Path(__file__).resolve().parents[2]
STAGE2_SHA = "bc37330c265ed0ca4d9dcbb2f37e0a64b5baa8590dd6fda546da1a19cafe8d8a"
KIND = "p1c_screen_scaling"
CHUNK = "p1c_scaling_score_chunk"
ARMS = ("original", "mean_only", "alternate_view")


def crossed_scores(raw, heads, pool):
    out = []
    for head, source in HEAD_ORDER:
        coef, intercept, mean, scale = heads.arrays[HEAD_ORDER.index((head,source))]
        _, _, other_mean, other_scale = heads.arrays[HEAD_ORDER.index((pool,source))]
        x = np.asarray(raw,dtype="<f8")
        out.append(np.stack([((x-m)/s) @ coef.T+intercept
                             for m,s in ((mean,scale),(other_mean,scale),(other_mean,other_scale))]))
    return np.stack(out,axis=2)


def cached_batches(store, p, ready, feature_ref, ids, expected):
    if feature_ref is None:
        return
    release=store.json(feature_ref,"release.json","stage2_feature_release")
    model_ref=p["models"][ready["model"]]["model_plan"]
    mp=_plan(store,model_ref,"stage2_model_plan")
    check(release["plan"]==model_ref and release["split"]=="SCREEN" and release["condition"]=="image_caption"
          and mp["execution_identity"]==ready["execution_identity"],"Wrong cached SCREEN release")
    batches=[u for u in mp["work_units"] if u["split"]=="SCREEN"]
    check(len(batches)==len(release["chunks"]), "Incomplete cached feature index")
    for ref,batch in zip(release["chunks"],batches):
        b=store.json(ref,"chunk.json","stage2_feature_chunk")
        rows=store.rows(ref)
        check(b["plan"]==model_ref and b["split"]=="SCREEN" and b["condition"]=="image_caption"
              and b["execution_identity"]==ready["execution_identity"]
              and rows==planned_rows(mp,batch["chunk_id"],"image_caption"),"Wrong feature chunk")
        keys=[(r["image_id"],r["language"]) for r in rows]
        check(all(expected[key]==r["caption_id"] for key,r in zip(keys,rows)),"Cached captions changed")
        pools=[]
        try:
            for pool in POOLS:
                site=f"decoder:{ready['depth']}:{pool}"
                spec=b["sites"][site]
                check(spec["spec"]==mp["execution_identity"]["site_specs"][site]
                      and spec["dimension"]==mp["dimensions"][site],"Cached site changed")
                a=store.array(ref,spec["file"],"<f4",(len(rows),spec["dimension"]))
                pools.append(a)
        except FileNotFoundError:
            continue
        yield keys,pools


def fill(out, keys, scores, indices):
    for j,(image,lang) in enumerate(keys):
        for axis,(hp,ep,source,target) in enumerate(CELLS):
            if lang==target:
                out[:,axis,indices[image],:]=scores[POOLS.index(ep)][:,j,HEAD_ORDER.index((hp,source)),:]


def load_stage2(store, root, model, ready_ref, ready, explicit):
    plan_ref=ready["plan"]
    original={"plan":plan_ref,"readiness":ready_ref,"model":model,"scores":ready["screen_scores"],
              "implementation_sha256":STAGE2_SHA,"confirm_excluded":True}
    if explicit is None:
        base=root/f"results/postlim/p1c/stage2/{model}/{fingerprint(original)}/report"
        paths=list(base.glob("*/*/_COMPLETE.json"))
        check(len(paths)==1,"Supply the exact P1C_STAGE2 path and hash for this model")
        explicit=store.ref(paths[0])
    report=store.json(explicit,"body.json","p1c_screen_stage2")
    check(report["schema"]=="p1c.screen_stage2.v1" and all(report[k]==v for k,v in original.items())
          and report["endpoint_audit"]["status"]=="passed","Stage 2 endpoint audit must pass for this model")
    return explicit


def run(root,protocol,model,ready_ref,stage2_ref,use_l4):
    store=Store(root,protocol)
    rc=store.json(ready_ref,"body.json",READY)
    pc=store.json(rc["plan"],"body.json",PLAN_KIND)
    check(rc["model"]==model and rc["confirm_excluded"] is True and pc["score_split"]=="SCREEN"
          and pc["confirm_excluded"] is True and pc["part_b_scores"][model]==rc["screen_scores"]
          and pc["part_b_readiness"][model]==rc["part_b_model_readiness"],"Wrong readiness")
    stage2_ref=load_stage2(store,root,model,ready_ref,rc,stage2_ref)
    status=rc["scaling_features"]["status"]
    check(status in {"cached","needs_extraction"},"Scaling feature readiness is blocked")
    check(status=="cached" or use_l4,"This lane needs L4 extraction")
    lock,p,targets,scopes,ready,release=bind(store,pc["part_b_cohorts"],model)
    check(lock["plan"]==pc["part_b_plan"] and lock["identity"]==pc["scope_lock"]
          and ready["heads"]==rc["heads"] and ready["execution_identity"]==rc["execution_identity"]
          and lock["screen_releases"][model]==rc["screen_scores"],"Wrong Part B anchor")
    ids=p["screen_ids"]
    indices={image:i for i,image in enumerate(ids)}
    expected={(r["image_id"],r["language"]):r["caption_id"] for r in p["screen_views"]}
    out=np.full((3,len(CELLS),len(ids),25),np.nan,dtype="<f8")
    seen=set()
    features=rc["scaling_features"]["release"]
    context={"model":model,"stage2":stage2_ref,"readiness":ready_ref,"plan":rc["plan"],
             "anchor":rc["screen_scores"],"implementation_sha256":file_sha256(Path(__file__)),
             "confirm_excluded":True}
    namespace=f"results/postlim/p1c/stage3/{model}/{fingerprint(context)}"
    finished=list((root/namespace/"report").glob("*/*/_COMPLETE.json"))
    check(len(finished)<=1,"Conflicting scaling reports")
    if finished:
        ref=store.ref(finished[0])
        result=store.json(ref,"body.json",KIND)
        check(all(result[k]==v for k,v in context.items()),"Wrong completed report")
        emit("p1c_stage3_reused",model=model)
        print("P1C_STAGE3 =",json.dumps(ref),flush=True)
        return
    anchors,_,valid=read_scores(store,p,ready,release,scopes)
    heads=Heads(store,p,ready)
    check(np.array_equal(valid,heads.valid),"Changed head masks")
    for keys,pools in cached_batches(store,p,ready,features,ids,expected):
        check(not seen.intersection(keys),"Duplicate cached views")
        fill(out,keys,[crossed_scores(x,heads,pool) for pool,x in zip(POOLS,pools)],indices)
        seen.update(keys)
    missing=[key for key in expected if key not in seen]
    chunk_refs=[]
    if missing:
        check(use_l4,"Cached coverage incomplete. Enable the L4 path for missing rows.")
        _,_,_,records=prepare_inputs(root,protocol,lock["plan"],lock["readiness"][model],model)
        adapter=None
        for start in range(0,len(missing),128):
            keys=missing[start:start+128]
            group=f"{namespace}/chunks/{start}-{fingerprint(keys)[:16]}"
            paths=list((root/group).glob("*/_COMPLETE.json"))
            check(len(paths)<=1,"Conflicting scaling score chunks")
            if paths:
                ref=store.ref(paths[0])
            else:
                if adapter is None:
                    adapter=ScreenAdapter(root,ready)
                pools=[[],[]]
                for image,lang in keys:
                    _,canonical,_,_=adapter.capture(records[image,lang])
                    for i in range(2):
                        pools[i].append(canonical[i])
                scores=np.stack([crossed_scores(x,heads,pool) for pool,x in zip(POOLS,pools)])
                check(np.isfinite(scores).all(),"Invalid derived scores")
                for j,(i,t) in enumerate(keys):
                    for axis,(hp,ep,s,lang) in enumerate(CELLS):
                        if t==lang:
                            base=scores[POOLS.index(ep),0,j,HEAD_ORDER.index((hp,s))]
                            check(np.allclose(base,anchors[axis,indices[i]],rtol=0,atol=1e-9),
                                  f"Unadjusted extraction parity failed for {i}/{lang}/{hp}/{ep}/{s}")
                meta=run_metadata(CHUNK,protocol,SOURCE_COMMIT,store.dataset,"persistent-drive")
                meta.update(upstream_artifacts=[stage2_ref,ready_ref],software_versions=runtime())
                folder=publish(root,f"{group}/{meta['run_id']}",meta,{"scores.npy":array_bytes(scores)})
                ref=store.ref(folder/"_COMPLETE.json")
            _,_,marker=store.marker(ref,CHUNK)
            check(marker["upstream_artifacts"]==[stage2_ref,ready_ref],"Wrong score chunk parents")
            scores=store.array(ref,"scores.npy","<f8",(2,3,len(keys),8,25))
            fill(out,keys,scores,indices)
            chunk_refs.append(ref)
            emit("p1c_scaling_chunk",model=model,completed=start+len(keys),total=len(missing))
    check(np.isfinite(out).all() and np.allclose(out[0],anchors,rtol=0,atol=1e-9),"Full anchor replay failed")
    for j,(h,v,source,_) in enumerate(CELLS):
        mask=valid[HEAD_ORDER.index((h,source))]
        check(not out[:,j,:,~mask].any(),"Unestimable columns changed")
        if h==v:
            check(np.array_equal(out[0,j],out[1,j]) and np.array_equal(out[0,j],out[2,j]),"Matched cell changed")
        offset=out[1,j]-out[0,j]
        check(np.allclose(offset,offset[:1],rtol=0,atol=1e-9),"Mean-only shift is not constant")
    draws=store.array(p["bootstrap"]["artifact"],"bootstrap.npy","<i8",(p["design"]["bootstrap_draws"],len(ids)))
    scorer=RankScorer(p,targets,scopes,bootstrap_counts(draws,len(ids)))
    reports={scope:{} for scope in scopes}
    endpoints=("transfer","diagonal","gap_reduction")
    for h,v in (POOLS,POOLS[::-1]):
        for arm_index in (1,2):
            per_scope={scope:{} for scope in scopes}
            for axis,(hp,ep,s,t) in enumerate(CELLS):
                if (hp,ep)!=(h,v):
                    continue
                totals={scope:np.zeros((2,scorer.size)) for scope in scopes}
                for k in scorer.primary:
                    a=scorer.auc(anchors[axis,:,k],k,scopes)
                    b=scorer.auc(out[arm_index,axis,:,k],k,scopes)
                    for scope in scopes:
                        totals[scope][0]+=a[scope]/len(scorer.primary)
                        totals[scope][1]+=b[scope]/len(scorer.primary)
                for scope in scopes:
                    per_scope[scope][s,t]=totals[scope]
            for scope,rows in per_scope.items():
                views={}
                for lang in ("all",*LANGUAGES):
                    routes=[(s,t) for s,t in rows if s!=t and lang in ("all",t)]
                    transfer=np.mean([rows[s,t] for s,t in routes],axis=0)
                    diagonal=np.mean([rows[t,t] for _,t in routes],axis=0)
                    delta=np.stack((transfer[1]-transfer[0],diagonal[1]-diagonal[0]))
                    estimates={k:estimate(x) for k,x in zip(endpoints,(*delta,delta[0]-delta[1]))}
                    views[lang]={"effects":estimates,"original_transfer":estimate(transfer[0]),
                                 "original_diagonal":estimate(diagonal[0]),
                                 "adjusted_transfer":estimate(transfer[1]),"adjusted_diagonal":estimate(diagonal[1]),
                                 "status":{k:verdict(e,p["design"],scopes[scope]["primary_status"],signed=True)
                                           for k,e in estimates.items()}}
                reports[scope][f"{h}|{v}|{ARMS[arm_index]}"]=views
    body=dict(context,schema="p1c.screen_scaling.v1",support=scopes,reports=reports,
              extracted_views=len(missing),feature_release=features,score_chunks=chunk_refs,
              max_anchor_delta=float(np.max(np.abs(out[0]-anchors))))
    parents=[stage2_ref,ready_ref,rc["screen_scores"],*([features] if features else []),*chunk_refs]
    ref=publish_once(store,namespace+"/report",KIND,body,parents)
    emit("p1c_stage3_summary",model=model,results=reports["shared_matched"]["caption_mean|last_caption|alternate_view"]["all"])
    print("P1C_STAGE3 =",json.dumps(ref),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase1-root",required=True)
    p.add_argument("--model",required=True,choices=MODELS)
    p.add_argument("--readiness",required=True,type=json.loads)
    p.add_argument("--stage2",type=json.loads)
    p.add_argument("--l4",action="store_true")
    a=p.parse_args()
    run(phase1_root(a.phase1_root),read(ROOT/"configs/protocol.json"),a.model,a.readiness,a.stage2,a.l4)


if __name__=="__main__":
    main()
