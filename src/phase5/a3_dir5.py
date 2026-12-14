
"""Replay frozen A2 consistency probes on Aya SCREEN or E07 caption draws."""
import hashlib
from itertools import product

import numpy as np

from src.phase2.schema import KIND_E07_CHUNK, KIND_E07_RELEASE
from src.phase3.prepare_e46 import bind_cohorts
from src.stage2.schema import check

from . import a2_run
from .a2_common import average,combined,contrast,interval
from .a2_consistency import screen_metrics
from .a3_common import AyaLane,score_head
from .contracts import GATES,LANGUAGES
from .prepare import emit
from .stage2 import verify_output

ARMS=("baseline","matched","different_image")
WORKER="dir5_consistency_probe"


def load_heads(ctx,ref):
    expected=a2_run.identity(ctx.ref,WORKER,ctx.model)
    if ref is None:
        check(False,"Supply the Aya A2 FIT-only consistency head receipt")
    body=verify_output(ctx.store,ref,a2_run.KIND,expected)
    status="fit_only" if ctx.model=="aya" else "evaluated"
    check(body["lane_status"]==status,"A2 did not publish usable consistency heads")
    ctx.inputs.append(ref)
    return body

def read_head(ctx,ref,held,arm,width):
    prefix=f"{held}_{arm}"
    names={"coef":("<f8",(25,width)),"bias":("<f8",(25,)),"estimable":("|b1",(25,)),
           "mean":("<f8",(width,)),"scale":("<f8",(width,))}
    values={k:ctx.store.array(ref,f"{prefix}_{k}.npy",dtype,shape)
            for k,(dtype,shape) in names.items()}
    check(np.all(values["scale"]>0),"Invalid A2 consistency scale")
    return values["coef"],values["bias"],values["estimable"],dict(
        mean=values["mean"],scale=values["scale"],center=True)


def consistency_gates(panels):
    gate=GATES["dir5"]
    matched=average([panels[held,"matched"] for held in LANGUAGES])
    comparisons={}
    for arm in ("baseline","different_image"):
        base=average([panels[held,arm] for held in LANGUAGES])
        loss=-gate["noninferiority"]
        tests={"reduction_B":contrast(base[2]-matched[2],gate["turnover_reduction"]),
               "noninferiority_auroc":contrast(matched[0]-base[0],loss,lower=np.nextafter(loss,-np.inf)),
               "noninferiority_accuracy":contrast(matched[1]-base[1],loss,lower=np.nextafter(loss,-np.inf))}
        comparisons[arm]=dict(decision=combined(list(tests.values())),**tests)
    return dict(decision=combined(list(comparisons.values())), comparisons=comparisons)


def run_aya_consistency(ctx,args,refs):
    body=load_heads(ctx,args.aya_heads)
    aya=AyaLane(ctx,args.aya_screen)
    screen=aya.matrices("SCREEN","caption_mean")
    combinations={}
    for held,arm in product(LANGUAGES,ARMS):
        head=read_head(ctx,args.aya_heads,held,arm,aya.width)
        forecast={l:score_head(head,x)[0] for l,x in screen.items()}
        combinations[held,arm]=screen_metrics(ctx,forecast,head[2],held,[l for l in LANGUAGES if l!=held])
    return {"consistency":consistency_gates(combinations)}, {
        "selection":body["descriptive_panels"]["dev_s_selection"],"W":"unavailable","B_minus_W":"unavailable",
        "screen":{f"{l}/{arm}":{k:interval(x) for k,x in zip(("AUROC","accuracy","B","positive_rate"),row,strict=True)}
                  for (l,arm),row in combinations.items()}}, {}


def changed_features(ctx):
    lane=ctx.plan["lanes"][ctx.model]["dir5_e46_concordance"]["value"]
    refs=lane["e46"]
    plan=ctx.store.json(refs["plan"],"body.json","phase3_e46_plan")
    check(plan["screen_ids"]==ctx.common["ids"]["SCREEN"] and plan["confirm_excluded"] is True
          and plan["inputs"]["dataset"]==ctx.common["dataset"]
          and plan["inputs"]["stage4_plan"]==ctx.common["stage4_plan"]
          and plan["inputs"]["e07_audit"]==lane["audit"],"E46 cohorts do not match A1")
    audit=ctx.store.json(lane["audit"],"body.json","phase2_e07_audit")
    check(audit["draw0_verified"] is True and audit["verdict"]=="passed_restricted",
          "E07 draw-0 audit did not pass")
    resolutions=ctx.store.rows(lane["audit"],"draw_resolutions.jsonl")
    targets={i:ctx.fit["targets"][i]["values"] for i in plan["screen_ids"]}
    cohorts,views=bind_cohorts(plan["screen_ids"],plan["categories"],list(ctx.stage4["primary"]),targets,resolutions)
    check(cohorts==plan["cohorts"],"Changed-caption replay cohort differs")
    e07=ctx.store.json(lane["e07"],"body.json","phase2_analysis_block")
    feat=e07["e07_release_ref"]
    release=ctx.store.json(feat,"body.json",KIND_E07_RELEASE)
    check(release["model"]==ctx.model and release["experiment"]=="E07"
          and release["e07_audit_ref"]==lane["audit"] and release["plan"]==e07["plan"]
          and release["midpoint_depth"]==ctx.depth and release["condition"]=="image_caption"
          and release["split"]=="SCREEN" and release["confirm_excluded"] is True
          and release["repeat_check_summary"]["all_passed"] is True,"Wrong E07 feature release")
    ctx.inputs.extend([refs["plan"],lane["e07"],lane["audit"],feat])
    needed={(iid,l,view["selected_text_sha256"]) for (iid,l,d),view in views.items()
            if view["bucket"]=="changed_text_vs_draw0"}
    out={}
    for index,part in enumerate(release["chunks"]):
        ref=part["ref"]
        chunk=ctx.store.json(ref,"body.json",KIND_E07_CHUNK)
        check(chunk["chunk_index"]==index and chunk["plan"]==release["plan"]
              and chunk["split"]=="SCREEN" and chunk["model"]==ctx.model
              and chunk["model_fingerprint"]==release["model_fingerprint"]
              and chunk["execution_fingerprint"]==release["execution_fingerprint"]
              and chunk["e07_audit_ref"]==lane["audit"] and chunk["midpoint_depth"]==ctx.depth,
              "Wrong E07 chunk lineage")
        rows=ctx.store.rows(ref)
        arr=ctx.store.array(ref,"caption_mean.npy","<f4",(len(rows),release["dimension"]))
        check(hashlib.sha256(ctx.store.payload(ref,"rows.jsonl")).hexdigest()==part["rows_sha256"],
              "Wrong E07 chunk row hash")
        for row,vector in zip(rows,arr,strict=True):
            key=row["image_id"],row["language"],row["caption_text_sha256"]
            check(row["split"]=="SCREEN" and key in needed and key not in out
                  and hashlib.sha256(row["caption_text"].encode("utf-8")).hexdigest()==key[-1],
                  "E07 changed row does not match authenticated caption")
            out[key]=vector
        ctx.inputs.append(ref)
    check(set(out)==needed,"Incomplete E07 alternate feature inventory")
    return plan,cohorts,views,out


def turnover(values, labels, counts):
    a0,ak,b0,bk=(z>=0 for z in values)
    w=((a0!=ak).astype(float)+(b0!=bk))/2
    b=((a0!=b0).astype(float)+(ak!=bk))/2
    error=np.mean(np.stack([a0!=labels,ak!=labels,b0!=labels,bk!=labels]),axis=0)
    n=counts.sum(1)
    averages=[np.divide(counts@z,n,out=np.full(len(n),np.nan),where=n>0) for z in (w,b,b-w,error)]
    return np.stack(averages)


def run_e07_turnover(ctx,args,refs):
    ref=refs[WORKER,ctx.model]
    body=load_heads(ctx,ref)
    plan, cohorts, view, changed=changed_features(ctx)
    ids=ctx.common["ids"]["SCREEN"]
    positions={i:j for j,i in enumerate(ids)}
    original={l:ctx.matrix(ctx.gid("image_caption",ctx.depth,"caption_mean",l),"SCREEN") for l in LANGUAGES}
    alternates={}
    for l,d in product(LANGUAGES,(1,2)):
        mat=original[l].copy()
        for j,i in enumerate(ids):
            info=view[i,l,d]
            if info["bucket"]=="changed_text_vs_draw0":
                mat[j]=changed[i,l,info["selected_text_sha256"]]
        alternates[l,d]=mat
    collected,details={},{}
    outcomes=("W","B","B_minus_W","error")
    for held,arm in product(LANGUAGES,ARMS):
        head=read_head(ctx,ref,held,arm,original[held].shape[1])
        base={l:score_head(head,x)[0] for l,x in original.items()}
        exact=screen_metrics(ctx,base,head[2],held,[l for l in LANGUAGES if l!=held])
        frozen=body["descriptive_panels"]["screen"][f"{held}/{arm}"]
        for k,values in zip(("AUROC","accuracy","B","positive_rate"),exact,strict=True):
            obs,expected=interval(values)["estimate"],frozen[k]["estimate"]
            check((obs is None and expected is None) or (obs is not None and expected is not None
                  and abs(obs-expected)<=1e-12),"Frozen A2 consistency SCREEN parity failed")
        ctx.parity[f"canonical_screen/{held}/{arm}"]=True
        scored={key:score_head(head,x)[0] for key,x in alternates.items()}
        tested=[]
        for cohort in cohorts:
            a,b=cohort["targets"]
            if held not in (a,b):
                continue
            draw=cohort["draw"]
            cells=np.array([positions[i] for i in cohort["image_ids"] if i in positions])
            for category in plan["panel"]:
                k=plan["categories"].index(category)
                j=cells[ctx.known[cells,k]]
                check(head[2][k] and min(cohort["support"][category].values())>=20,"Unsupported E07 turnover stratum")
                logits=[z[j,k] for z in (base[a],scored[a,draw],base[b],scored[b,draw])]
                rates=turnover(logits,ctx.y[j,k].astype(bool),ctx.counts[:,j])
                tested.append(rates)
                details[f"{held}/{arm}/{a}-{b}/{draw}/{category}"]={k:interval(v) for k,v in zip(outcomes,rates)}
        # Bengali cannot appear in the fixed E46 changed-caption panel.
        if tested:
            collected[held,arm]=average(tested)
        emit(event="p5_a3_e07_holdout",model=ctx.model,held=held,arm=arm,eligible_strata=len(tested))
    reduced={arm:average([v for (h,a),v in collected.items() if a==arm]) for arm in ARMS}
    contrasts={f"matched_minus_{arm}":{n:interval(v) for n,v in zip(outcomes,reduced["matched"]-reduced[arm])}
               for arm in ("baseline","different_image")}
    return contrasts,{"per_stratum":details,"averages":{a:{n:interval(v) for n,v in zip(outcomes,r)}
                                                       for a,r in reduced.items()},
                      "bn_alternate":"unavailable","selection":body["descriptive_panels"]["dev_s_selection"]},{}
