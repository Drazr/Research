"""CPU analysis of the three locked P1 Part B SCREEN tests."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np

from src.common.contracts import LANGUAGES, ModelInput, fingerprint
from src.common.storage import file_sha256, phase1_root
from src.postlim.aya_setup import read
from src.postlim.p1b_stage1 import MODELS, POOLS, READY_KIND, check, publish_body
from src.postlim.p1b_stage2 import CELLS, HEAD_ORDER, CHUNK_KIND, RELEASE_KIND, emit, existing, validate_chunk
from src.postlim.p1b_stage3 import COHORT_KIND, check_routes, load_plan, load_targets_and_bootstrap, summarize_scope
from src.stage3.artifacts import Store
from src.stage4.metrics import bootstrap_counts, bootstrap_interval, probabilities

REPO = Path(__file__).resolve().parents[2]
KIND = "p1b_screen_analysis"
UNIT = "p1b_screen_analysis_unit"
ROUTES = tuple((s,t) for t in LANGUAGES for s in LANGUAGES if s != t)
MATCHED = ("model_matched", "shared_matched")
SCOPES = ("full_anchor", *MATCHED)
VIEWS = ("early_first", "early_second", "early_mean", "late_first", "late_second", "late_mean")
EFFECTS = ("position_singleton", "position_pair_mean", "aggregation_early", "aggregation_late",
           "aggregation_average", "early_mean_minus_later", "late_mean_minus_later", "aggregation_by_half")
TOKEN_METRICS = (*VIEWS, *EFFECTS)


def bind(store, lock_ref, model):
    _, _, marker = store.marker(lock_ref, COHORT_KIND)
    store.dataset = marker["dataset_fingerprint"]
    lock = store.json(lock_ref, "body.json", COHORT_KIND)
    check(lock["schema"] == "p1b.screen_cohort_lock.v1" and lock["confirm_excluded"] is True
          and lock["identity"] == fingerprint({k:v for k,v in lock.items() if k!="identity"})
          and set(lock["screen_releases"]) == set(lock["readiness"]) == set(MODELS), "Wrong cohort lock")
    plan = load_plan(store, lock["plan"])
    check(plan["dataset_fingerprint"] == marker["dataset_fingerprint"]
          and plan["identity"] == lock["protocol_identity"]
          and all(plan[k] == lock[k] for k in ("dataset","bootstrap","categories","primary","known_targets_fingerprint"))
          and lock["eligibility"] == {"minimum_caption_tokens":plan["design"]["minimum_caption_tokens"],
              "required_languages":list(LANGUAGES), "minimum_support_per_known_class":plan["design"]["minimum_support"]}
          and lock["bootstrap_method"] == "shared_screen_multiplicities_restricted_by_cohort",
          "Cohort lock differs from frozen plan")
    targets = load_targets_and_bootstrap(store, plan)
    c = lock["cohorts"]
    scopes = {"full_anchor":c["full_anchor"], "model_matched":c["model_matched"][model], "shared_matched":c["shared_matched"]}
    for scope in scopes.values():
        ix = scope["screen_indices"]
        check(ix == sorted(set(ix)) and all(type(j) is int and 0 <= j < len(targets) for j in ix)
              and summarize_scope(plan, targets, ix) == scope, "Invalid locked scope or support")
    matched = [set(c["model_matched"][m]["screen_indices"]) for m in MODELS]
    check(scopes["shared_matched"]["screen_indices"] == sorted(set.intersection(*matched))
          and scopes["full_anchor"]["screen_indices"] == list(range(len(targets)))
          and scopes["full_anchor"]["support"] == plan["full_screen_support"], "Cohort membership changed")
    rr, sr = lock["readiness"][model], lock["screen_releases"][model]
    ready = store.json(rr, "body.json", READY_KIND)
    release = store.json(sr, "body.json", RELEASE_KIND)
    _, _, rm = store.marker(rr, READY_KIND)
    _, _, sm = store.marker(sr, RELEASE_KIND)
    check(ready["schema"] == "p1b.model_readiness.v1" and ready["dataset"] == plan["dataset"]
          and ready["protocol"] == lock["plan"] and ready["protocol_identity"] == plan["identity"]
          and ready["confirm_excluded"] is True and rm["model_fingerprint"] == fingerprint(ready["checkpoint_configuration"])
          and ready["model"] == release["model"] == model and release["schema"] == "p1b.screen_score_release.v1"
          and release["plan"] == lock["plan"] and release["readiness"] == rr and release["confirm_excluded"] is True
          and release["head_order"] == [list(h) for h in HEAD_ORDER]
          and release["bundle_sha256"] == sm["worker_bundle_sha256"]
          and release["model_fingerprint"] == sm["model_fingerprint"] == fingerprint(ready["execution_identity"])
          and release["screen_inventory"] == fingerprint(plan["screen_views"])
          and release["screen_ids"] == plan["screen_ids"] and release["row_count"] == len(targets)*len(LANGUAGES),
          "Wrong model release or readiness lineage")
    return lock, plan, targets, scopes, ready, release


def screen_records(store, plan):
    expected = {(r["image_id"], r["language"]):r for r in plan["screen_views"]}
    records = {}
    for raw in store.rows(plan["dataset"], "records.jsonl"):
        if raw["split"] != "SCREEN":
            continue
        row = ModelInput(**raw)
        key = row.image_id, row.language
        check(key in expected and key not in records, "Unexpected SCREEN view")
        spec = expected[key]
        check(row.caption_id == spec["caption_id"] and row.image_sha256 == spec["image_sha256"]
              and sha256(row.caption_text.encode()).hexdigest() == spec["caption_sha256"], "SCREEN view changed")
        records[key] = row
    check(set(records) == set(expected), "Incomplete SCREEN inputs")
    return records


def frozen_masks(store, ready, release, plan):
    masks = release["estimable"]
    primary = [plan["categories"].index(k) for k in plan["primary"]]
    check(len(masks) == len(HEAD_ORDER) and all(len(m)==25 and all(type(b) is bool for b in m)
           and all(m[k] for k in primary) for m in masks), "Invalid estimability axes")
    for m,(pool,lang) in zip(masks,HEAD_ORDER):
        item = ready["heads"][pool][lang]
        if ready["model"] == "aya":
            b = store.json(item["candidate"], "head.json", "postlim_aya_selected_head")
            check(b["pool"] == pool and b["language"] == lang and b["scaler"] == item["scaler"]
                  and b["feature_release"] == plan["aya"]["features"], "Wrong frozen Aya head")
            fitted = b["convergence"][str(float(item["C"]))]
        else:
            b = store.json(item["candidate"], "body.json", "stage3_candidate")
            check(b["group_id"] == item["group"] and b["assignment_id"] == "true"
                  and b["statistics"] == item["scaler"], "Wrong frozen ordinary head")
            fitted = b["records"]
        check(m == [r["status"] == "fitted" for r in fitted], "Changed fitted mask")
    return np.asarray(masks,dtype=bool)


def read_scores(store, plan, ready, release, scopes):
    records = screen_records(store, plan)
    ids = plan["screen_ids"]
    ixs = {i:j for j,i in enumerate(ids)}
    first = sorted(ids,key=lambda i:sha256(f"p1b-parity-v1|{i}".encode()).digest())[:8]
    rest = [i for i in ids if i not in set(first)]
    groups = [first]+[rest[i:i+32] for i in range(0,len(rest),32)]
    refs = release["chunks"]
    check(len(refs)==len(groups) and len({r["path"] for r in refs})==len(refs) and refs[0]==release["parity"],
          "Wrong chunk coverage")
    parity = store.json(refs[0],"body.json",CHUNK_KIND)["parity"]
    check_routes(store,plan,release,ready,parity,first)
    base = {k:release[k] for k in ("plan","readiness","model","model_fingerprint","bundle_sha256","screen_inventory")}
    context = dict(base,run_identity=fingerprint({"base":base,"parity":parity}))
    check(context["run_identity"]==release["run_identity"], "Wrong score run identity")
    route_map = release["route_map"]
    valid = frozen_masks(store,ready,release,plan)
    anchors = np.full((len(CELLS),len(ids),25),np.nan)
    axes = {cell:k for k,cell in enumerate(CELLS)}
    tokens, counts = {}, {}
    for index,(ref,group) in enumerate(zip(refs,groups)):
        try:
            _,_,m = store.marker(ref,CHUNK_KIND)
            check(m["model_fingerprint"]==base["model_fingerprint"] and m["worker_bundle_sha256"]==base["bundle_sha256"]
                  and m["upstream_artifacts"]==[base["plan"],base["readiness"]],"Wrong chunk lineage")
            body = store.json(ref,"body.json",CHUNK_KIND)
            single = store.array(ref,"singletons.npy","<f8")
            fresh = store.array(ref,"fresh_anchors.npy","<f8")
            validate_chunk(body,index,group,context,route_map,records,valid,single,fresh)
            check(body["parity"]==(parity if index==0 else None),"Changed parity metadata")
            offset = 0
            for row in body["rows"]:
                key = row["image_id"],row["language"]
                n=len(row["unique_positions"])
                check(key not in tokens,"Duplicate scored row")
                tokens[key] = single[offset:offset+n],np.asarray(row["pair_slots"],dtype=np.intp)
                counts[key] = {k:row[k] for k in ("image_id","language","caption_id","caption_tokens","eligible")}
                offset += n
            for k,cell in enumerate(body["fresh_cells"]):
                anchors[axes[tuple(cell)],[ixs[i] for i in group]] = fresh[k]
            emit("p1b_analysis_chunk_verified",model=release["model"],chunk=index,rows_verified=len(tokens))
        except (OSError,ValueError,KeyError,IndexError) as exc:
            raise ValueError(f"Invalid score chunk {ref['path']}: {exc}") from exc
    check(set(tokens)==set(records) and
          [counts[i,l] for i in ids for l in LANGUAGES]==release["token_counts"], "Token rows changed")
    eligible=[j for j,i in enumerate(ids) if all(counts[i,l]["eligible"] for l in LANGUAGES)]
    check(eligible==scopes["model_matched"]["screen_indices"],"Model cohort differs from score token counts")
    cached={}
    for route in route_map:
        if route["kind"]!="stage4":
            continue
        try:
            ref=route["reference"]
            if ref["path"] not in cached:
                b=store.json(ref,"body.json","stage4_prediction_block")
                n=len(b["block"]["routes"])
                scores=store.array(ref,"logits.npy","<f8",(n,len(ids),25))
                masks=store.array(ref,"estimable.npy","|b1",(n,25))
                by_id={r["image_id"]:(j,r) for j,r in enumerate(b["rows"])}
                check(len(b["rows"])==len(by_id)==len(ids) and set(by_id)==set(ids),"Wrong cache population")
                cached[ref["path"]]=scores,masks,[by_id[i] for i in ids],ref
            scores,masks,rows,exact=cached[ref["path"]]
            hp,ep,source,target=route["cell"]
            slot=route["route_slot"]
            check(exact==ref and np.array_equal(masks[slot],valid[HEAD_ORDER.index((hp,source))])
                  and not scores[slot][:,~masks[slot]].any()
                  and all(r["language"]==target and r["caption_id"]==records[i,target].caption_id
                          for i,(_,r) in zip(ids,rows)),"Wrong cache head mask or caption")
            anchors[axes[hp,ep,source,target]]=scores[slot,[j for j,_ in rows]]
        except (OSError,ValueError,KeyError,IndexError) as exc:
            raise ValueError(f"Invalid reused anchor {route['reference']['path']}: {exc}") from exc
    check(np.isfinite(anchors).all(),"Incomplete anchors")
    return anchors,tokens,valid


class RankScorer:
    """Stable order and ties for point and bootstrap AUROC."""
    def __init__(self,plan,targets,scopes,counts):
        self.plan,self.scopes=plan,scopes
        self.y=np.asarray([[v==1 for v in targets[i]] for i in plan["screen_ids"]],dtype=bool)
        known=np.asarray([[v is not None for v in targets[i]] for i in plan["screen_ids"]],dtype=bool)
        self.mass=np.vstack((np.ones(len(self.y),dtype=np.int16),counts.astype(np.int16)))
        self.size=len(self.mass)
        self.primary=[plan["categories"].index(name) for name in plan["primary"]]
        self.axes={}
        for scope,value in scopes.items():
            selected=np.zeros(len(self.y),dtype=bool)
            selected[value["screen_indices"]]=True
            for k in range(25):
                mask=selected & known[:,k]
                d=2.0*self.mass[:,mask & self.y[:,k]].sum(1)*self.mass[:,mask & ~self.y[:,k]].sum(1)
                self.axes[scope,k]=mask,d

    def auc(self, logits,k,names,valid=True):
        if not valid:
            return {scope:np.full(self.size,np.nan) for scope in names}
        p=probabilities(logits)
        order=np.argsort(-p,kind="stable")
        values,reused={},{}
        for scope in names:
            mask,den=self.axes[scope,k]
            key=mask.tobytes()
            if key not in reused:
                out=np.full(self.size,np.nan)
                if den.any():
                    ix=order[mask[order]]
                    y=self.y[ix,k]
                    starts=np.r_[0,np.flatnonzero(np.diff(p[ix]))+1]
                    for a in range(0,self.size,256):
                        b=min(a+256,self.size)
                        mass=self.mass[a:b,ix]
                        pos=np.add.reduceat(mass*y,starts,axis=1,dtype=np.int32)
                        neg=np.add.reduceat(mass*~y,starts,axis=1,dtype=np.int32)
                        lower=np.cumsum(neg[:,::-1],axis=1,dtype=np.int32)[:,::-1]-neg
                        twice=(pos*(2*lower+neg)).sum(1)
                        np.divide(twice,den[a:b],out=out[a:b],where=den[a:b]>0)
                reused[key]=out
            values[scope]=reused[key]
        return values

def number(x):
    return float(x) if np.isfinite(x) else None


def estimate(x):
    return {"estimate":number(x[0]),**bootstrap_interval(x[1:])}


def verdict(result, design, support, signed=False):
    if support != "supported":
        return "unresolved_low_support"
    if result["estimate"] is None or result["valid_draws"] < design["minimum_valid_draws"]:
        return "unresolved_draws"
    point,low,high = (result[k] for k in ("estimate","lower","upper"))
    margin,equiv = design["consequential"],design["negligible"]
    if point >= margin and low > 0:
        return "consequential_positive"
    if signed and point <= -margin and high < 0:
        return "consequential_negative"
    if -equiv < low and high < equiv:
        return "practically_equivalent"
    return "inconclusive"


def root_status(scores, scope, name, valid):
    support = scores.scopes[scope]["support"][name]
    low = min(support["positive"],support["negative"])
    if not valid:
        return "unestimable"
    if low == 0:
        return "undefined"
    return "supported" if low >= scores.plan["design"]["minimum_support"] else "descriptive_low_support"


def analyze_anchor(scorer, anchors, valid):
    design = scorer.plan["design"]
    values = {s:{} for s in SCOPES}
    report = {s:{"cells":{},"gaps_by_route":{},"by_pool":{},"contrasts":{}} for s in SCOPES}
    for a,cell in enumerate(CELLS):
        hp,_,source,_ = cell
        h = HEAD_ORDER.index((hp,source))
        roots = {s:[] for s in SCOPES}
        for k in range(25):
            for s,x in scorer.auc(anchors[a,:,k],k,SCOPES,valid[h,k]).items():
                roots[s].append(x)
        for s,rows in roots.items():
            macro = np.stack([rows[k] for k in scorer.primary]).mean(0)
            values[s][cell] = macro
            report[s]["cells"]["|".join(cell)] = {"primary":estimate(macro),"roots":{
                name:{**estimate(rows[k]),"status":root_status(scorer,s,name,valid[h,k])}
                for k,name in enumerate(scorer.plan["categories"])}}
        if (a+1)%16 == 0:
            emit("p1b_anchor_progress",cells_complete=a+1,total=len(CELLS))
    for scope,cells in values.items():
        out=report[scope]
        for target in ("all",*LANGUAGES):
            routes=[(s,t) for s,t in ROUTES if target=="all" or target==t]
            diagonals=[t for t in LANGUAGES if target=="all" or target==t]
            panels={}
            for hp in POOLS:
                for ep in POOLS:
                    transfer=np.stack([cells[hp,ep,s,t] for s,t in routes]).mean(0)
                    diagonal=np.stack([cells[hp,ep,t,t] for t in diagonals]).mean(0)
                    gap=[cells[hp,ep,t,t]-cells[hp,ep,s,t] for s,t in routes]
                    panels[hp,ep]=(transfer,diagonal,np.stack(gap).mean(0))
                    if target=="all":
                        for (s,t),x in zip(routes,gap):
                            out["gaps_by_route"]["|".join((hp,ep,s,t))]=estimate(x)
            out["by_pool"][target]={"|".join(key):dict(zip(("absolute_transfer","receiving_diagonal","gap"),
                                                         map(estimate,stats))) for key,stats in panels.items()}
            last=panels[POOLS[0],POOLS[1]][0]-panels[POOLS[0],POOLS[0]][0]
            mean=panels[POOLS[1],POOLS[1]][0]-panels[POOLS[1],POOLS[0]][0]
            allowed=scorer.scopes[scope]["primary_status"]
            c={"last_head_gain":estimate(last),"mean_head_gain":estimate(mean),
               "head_by_pool_interaction":estimate(last-mean)}
            for hp in POOLS:
                c[hp+"_gap_reduction"]=estimate(panels[hp,POOLS[0]][2]-panels[hp,POOLS[1]][2])
            c["last_head_status"]=verdict(c["last_head_gain"],design,allowed)
            c["interaction_status"]=verdict(c["head_by_pool_interaction"],design,allowed)
            c["supports_asymmetry"]=c["last_head_status"]==c["interaction_status"]=="consequential_positive"
            out["contrasts"][target]=c
    return report


def token_views(tokens,ids,eligible,head,target,draws):
    out=np.zeros((draws,6,len(ids),25),dtype="<f8")
    for j in eligible:
        logits, slots=tokens[ids[j],target]
        check(slots.shape==(draws,2,2),"Wrong eligible token slots")
        pair=logits[slots,head,:]
        out[:,0,j],out[:,1,j]=pair[:,0,0],pair[:,0,1]
        out[:,3,j],out[:,4,j]=pair[:,1,0],pair[:,1,1]
        out[:,2,j],out[:,5,j]=pair[:,0].mean(1),pair[:,1].mean(1)
    return out


def token_contrasts(aucs):
    e1,e2,em,l1,l2,lm=aucs
    e,l=(e1+e2)/2,(l1+l2)/2
    eg,lg=em-e,lm-l
    return np.stack([*aucs,l-e,lm-em,eg,lg,(eg+lg)/2,em-e2,lm-l2,lg-eg])


def analyze_tokens(scorer,tokens,valid,pool):
    design=scorer.plan["design"]
    report={s:{"routes":{},"aggregates":{}} for s in MATCHED}
    macros={s:{} for s in MATCHED}
    eligible=scorer.scopes["model_matched"]["screen_indices"]
    profiled=False
    for source,target in ROUTES:
        start=monotonic()
        h=HEAD_ORDER.index((pool,source))
        views=token_views(tokens,scorer.plan["screen_ids"],eligible,h,target,design["token_draws"])
        acc={s:np.zeros((len(TOKEN_METRICS),scorer.size)) for s in MATCHED}
        roots={s:{} for s in MATCHED}
        for k,name in enumerate(scorer.plan["categories"]):
            before=monotonic()
            sums={s:np.zeros((len(VIEWS),scorer.size)) for s in MATCHED}
            memo={}
            for draw in views:
                for v,logits in enumerate(draw[:,:,k]):
                    key=logits.tobytes()
                    if key not in memo:
                        memo[key]=scorer.auc(logits,k,MATCHED,valid[h,k])
                    for s,vec in memo[key].items():
                        sums[s][v]+=vec
            for s,value in sums.items():
                metrics=token_contrasts(value/design["token_draws"])
                if k in scorer.primary:
                    acc[s]+=metrics
                roots[s][name]={"status":root_status(scorer,s,name,valid[h,k]),
                                 "estimates":{key:number(vec[0]) for key,vec in zip(TOKEN_METRICS,metrics)}}
            if not profiled and all(roots[s][name]["status"]=="supported" for s in MATCHED):
                emit("p1b_auc_profile",pool=pool,source=source,target=target,root=name,
                     unique_vectors=len(memo),elapsed_seconds=round(monotonic()-before,3))
                profiled=True
        for s,vec in acc.items():
            macro=vec/len(scorer.primary)
            macros[s][source,target]=macro
            report[s]["routes"][source+"|"+target]={
                "primary":{k:estimate(x) for k,x in zip(TOKEN_METRICS,macro)},"roots":roots[s]}
        emit("p1b_token_route_complete",pool=pool,source=source,target=target,
             elapsed_seconds=round(monotonic()-start,3))
    for s,route in macros.items():
        for target in ("all",*LANGUAGES):
            cells=[x for (_,t),x in route.items() if target=="all" or t==target]
            stats={k:estimate(x) for k,x in zip(TOKEN_METRICS,np.stack(cells).mean(0))}
            status={k:verdict(stats[k],design,scorer.scopes[s]["primary_status"],signed=(k=="position_singleton"))
                    for k in ("position_singleton","aggregation_average","aggregation_early","aggregation_late")}
            report[s]["aggregates"][target]={"metrics":stats,"contrast_status":status}
    return report


def unit(store,area,context,label,calculate):
    namespace=area+"/units/"+label
    marker=existing(store,namespace)
    if marker:
        body=store.json(marker,"body.json",UNIT)
        check(body["schema"]=="p1b.screen_analysis_unit.v1" and body["analysis_identity"]==context["identity"]
              and body["unit"]==label,"Incompatible completed analysis unit")
        emit("p1b_analysis_unit_reused",unit=label)
        return body["result"]
    start=monotonic()
    result=calculate()
    seconds=monotonic()-start
    if seconds>=90:
        body={"schema":"p1b.screen_analysis_unit.v1","analysis_identity":context["identity"],
              "unit":label,"result":result}
        publish_body(store.root,store.protocol,store.dataset,namespace,UNIT,body,
                     [context["cohorts"],context["screen_release"]])
    emit("p1b_analysis_unit_complete",unit=label,elapsed_seconds=round(seconds,2))
    return result


def validate_report(report,context):
    check(report["schema"]=="p1b.screen_analysis.v1" and all(report.get(k)==v for k,v in context.items())
          and set(report["anchor"])==set(SCOPES) and set(report["explanations"])==set(POOLS),
          "Incomplete analysis release")
    for scope in SCOPES:
        r=report["anchor"][scope]
        check(set(r["cells"])=={"|".join(x) for x in CELLS} and
              set(r["contrasts"])=={"all",*LANGUAGES},"Incomplete anchor coverage")
    for r in report["explanations"].values():
        check(set(r)==set(MATCHED),"Wrong explanation scope")
        for scope in r.values():
            check(set(scope["routes"])=={"|".join(x) for x in ROUTES}
                  and set(scope["aggregates"])=={"all",*LANGUAGES},"Incomplete explanation coverage")


def analyze(root,protocol,cohort_ref,model):
    check(model in MODELS,"Unknown model")
    store=Store(root,protocol,budget=96*1024**2)
    lock,plan,targets,scopes,ready,release=bind(store,cohort_ref,model)
    context={"model":model,"cohorts":cohort_ref,"plan":lock["plan"],"screen_release":lock["screen_releases"][model],
             "readiness":lock["readiness"][model],"bootstrap":plan["bootstrap"],"confirm_excluded":True,
             "implementation_sha256":file_sha256(Path(__file__)),"score_bundle_sha256":release["bundle_sha256"],
             "cohort_reader_sha256":file_sha256(Path(__file__).with_name("p1b_stage3.py"))}
    context["identity"]=fingerprint(context)
    area=f"results/postlim/p1b/analysis/{model}/{context['identity'][:16]}"
    marker=existing(store,area+"/indexes")
    if marker:
        validate_report(store.json(marker,"body.json",KIND),context)
        return marker
    anchors,tokens,valid=read_scores(store,plan,ready,release,scopes)
    emit("p1b_analysis_inputs_verified",model=model,chunks=len(release["chunks"]))
    draws=store.array(plan["bootstrap"]["artifact"],"bootstrap.npy","<i8",
                     (plan["design"]["bootstrap_draws"],len(targets)))
    scorer=RankScorer(plan,targets,scopes,bootstrap_counts(draws,len(targets)))
    anchor=unit(store,area,context,"anchor",lambda:analyze_anchor(scorer,anchors,valid))
    explanations={pool:unit(store,area,context,pool,lambda:analyze_tokens(scorer,tokens,valid,pool))
                  for pool in POOLS}
    body=dict(context,schema="p1b.screen_analysis.v1",scope_support=scopes,anchor=anchor,
              explanations=explanations,parity=release["parity"],
              scoring={"metric":"sigmoid_tied_rank_auroc","primary_head_training_pool":POOLS[0],
                       "reused_anchor_routes":sum(x["kind"]=="stage4" for x in release["route_map"])})
    validate_report(body,context)
    reused={x["reference"]["path"]:x["reference"] for x in release["route_map"] if x["kind"]=="stage4"}
    parents=[cohort_ref,context["plan"],context["screen_release"],context["readiness"],
             plan["bootstrap"]["artifact"],*reused.values()]
    ref=publish_body(root,protocol,store.dataset,area+"/indexes",KIND,body,parents)
    reader=Store(root,protocol)
    reader.dataset=store.dataset
    check(reader.json(ref,"body.json",KIND)==body,"Analysis release readback mismatch")
    for scope in MATCHED:
        a=anchor[scope]["contrasts"]["all"]
        t=explanations[POOLS[0]][scope]["aggregates"]["all"]
        emit("p1b_scope_summary",model=model,scope=scope,images=scopes[scope]["image_count"],
             last_head_gain=a["last_head_gain"],interaction=a["head_by_pool_interaction"],
             position=t["metrics"]["position_singleton"],aggregation=t["metrics"]["aggregation_average"],
             statuses=t["contrast_status"])
    return ref


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phase1-root",required=True)
    cli.add_argument("--cohorts",required=True,type=json.loads)
    cli.add_argument("--model",required=True,choices=MODELS)
    args=cli.parse_args()
    result=analyze(phase1_root(args.phase1_root),read(REPO/"configs/protocol.json"),args.cohorts,args.model)
    print("P1B_ANALYSIS =",json.dumps(result),flush=True)


if __name__=="__main__":
    main()
