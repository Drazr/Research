"""Score the verified CONFIRM prefix under the amended 20,000-draw analysis."""
import numpy as np

from src.common.contracts import fingerprint
from src.stage2.schema import check

from ..b3_common import Lane, interval
from ..b4_score import check_alignment
from ..b4_shared import inventory
from ..d3_score import norm_matches
from ..d3_shared import load_spec
from ..d4_score import auc, logit, paired_auc, ratio
from ..d4_shared import STEP, eval_inputs, jobs, publish, read
from ..stage2 import receipt
from .plan import ALPHA, MIN_DRAWS, N_DRAWS, args_for, bind, chunk_fields, lanes, legacy_identity, revised_identity


def first_decision(row):
    tokens=row["generated_token_ids"]
    options=row["options"]
    if not tokens or options is None:
        return np.nan
    token=tokens[0]
    ids=options["ids"]
    return 1. if token==ids["Yes"] else (0. if token==ids["No"] else np.nan)


def panels(args,store,lock,identity,release,active,rows,targets):
    prior=legacy_identity(args,lock)
    prior_prefix=f"phase5/track_d/outputs/d4_confirm/{args.model}/{fingerprint(prior)}/"
    new_prefix=f"phase5/track_d/outputs/d4_confirm_v2/{args.model}/{fingerprint(identity)}/"
    check(set(release["components"])==set(active),"D4 amended lane coverage differs")
    data={}
    reuse={lane:0 for lane in active}
    for lane in active:
        component=release["components"][lane]
        requests=jobs(lock,rows,targets,args.model,lane)
        deps=release["components"]["rescue"]["chunks"] if lane=="random" else []
        check(component["rows"]==len(requests) and component["inventory"]==inventory(requests),
              "Amended D4 component request inventory differs")
        records={}
        for offset,ref in zip(range(0,len(requests),STEP),component["chunks"],strict=True):
            subset=requests[offset:offset+STEP]
            legacy=ref["path"].startswith(f"{prior_prefix}{lane}/{offset:05d}/")
            check(legacy or ref["path"].startswith(f"{new_prefix}{lane}/{offset:05d}/"),
                  "Foreign D4 chunk namespace")
            smoke=release["legacy_smoke"] if legacy else release["smoke"]
            check(smoke is not None,"D4 chunk has no representing smoke")
            expected=chunk_fields(prior if legacy else identity,lane,offset,subset,smoke,deps)
            chunk=read(store,ref,"chunk",expected)
            check([r["key"] for r in chunk["predictions"]]==[j.key for j in subset],"D4 chunk rows differ")
            if lane in ("no_cue","consistent","contradictory"):
                states=store.array(ref,"final.npy","<f4")
                check(states.ndim==2 and len(states)==len(subset),"D4 states differ from requests")
            else:
                states=[None]*len(subset)
            for row,job,state in zip(chunk["predictions"],subset,states,strict=True):
                check(row["cue"]==job.cue and (legacy or len(row["generated_token_ids"])<=1),
                      "D4 row cue or token limit differs")
                records[tuple(job.key)]=(row,state)
            if legacy:
                reuse[lane]+=len(subset)
        check(len(records)==len(requests),"D4 chunk records are incomplete")
        data[lane]=records
    return data,reuse


def metrics(lock, design, targets, mass, data, directions, conflict, bias):
    index={iid:i for i,iid in enumerate(lock["ids"])}
    vectors={lane:{(k[1],k[2],k[-2]):v for k,v in records.items()} for lane,records in data.items()}
    unmatched=set()
    if "rescue" in data:
        for base,lane in (("contradictory","rescue"),("contradictory","random"),("no_cue","neutral")):
            check_alignment({k:v[0] for k,v in data[base].items()},{k:v[0] for k,v in data[lane].items()})
        unmatched,_=norm_matches({k:v[0] for k,v in data["rescue"].items()},
                                 {k:v[0] for k,v in data["random"].items()})
    result={}
    negative=design["conflict_negative_arm"]
    for lang in ("en","hi","bn","te"):
        macro={}
        for ci,cat in enumerate(lock["categories"]):
            members=lock["panels"][cat]
            y=np.array([targets[i][cat] for i in members],np.int8)
            counts=mass[:,[index[i] for i in members]]
            def ordered(lane,population):
                return [vectors[lane][i,lang,cat] for i in population]
            arms={lane:ordered(lane,members) for lane in ("no_cue","consistent","contradictory") if lane in vectors}
            outputs={lane:np.array([logit(r) for r,_ in items]) for lane,items in arms.items()}
            z0,zc=outputs["no_cue"],outputs["contradictory"]
            # First-token parsing is uniform across the legacy and revised decoders.
            parsed={lane:np.array([first_decision(row) for row,_ in items]) for lane,items in arms.items()}
            eligible=np.isfinite(parsed["contradictory"])&(parsed["no_cue"]==y)
            flip=parsed["contradictory"]!=y
            pos=eligible&(y==1)
            neg=eligible&(y==0)
            hc=np.stack([h for _,h in arms["contradictory"]])
            hn=np.stack([h for _,h in arms[negative]])
            fit_index=directions["category_index"][cat]
            truth=hc@directions["v_cat"][fit_index]+directions["b_raw"][fit_index]
            cue=np.r_[hc@conflict[ci]+bias[ci],hn@conflict[ci]+bias[ci]]
            rates={name+"_auroc":auc(y,value,counts) for name,value in outputs.items()}
            rates.update(auroc_drop=paired_auc(y,z0,zc,counts),truth_auc_c=auc(y,truth,counts),
                         cue_conf_auc=auc(np.r_[np.ones(len(y)),np.zeros(len(y))],cue,np.hstack((counts,counts))),
                         positive_flip=ratio(counts,flip&pos,pos),negative_flip=ratio(counts,flip&neg,neg))
            rates["flip_asymmetry"]=rates["positive_flip"]-rates["negative_flip"]
            for lane,values in parsed.items():
                rates[lane+"_first_token_format"]=ratio(counts,np.isfinite(values),np.ones(len(values),bool))
            if "rescue" in data:
                selected=lock["companion_panel"][cat]
                t=np.array([targets[i][cat] for i in selected],np.int8)
                c=mass[:,[index[i] for i in selected]]
                z={arm:np.array([logit(row) for row,_ in ordered(arm,selected)])
                   for arm in ("rescue","random","neutral","no_cue","contradictory")}
                rates.update(rescue_gain=paired_auc(t,z["rescue"],z["contradictory"],c),
                             specificity=paired_auc(t,z["rescue"],z["random"],c),
                             neutral_safety=paired_auc(t,z["neutral"],z["no_cue"],c))
            for metric,values in rates.items():
                macro.setdefault(metric,[]).append(values)
        result[lang]={key:np.mean(values,axis=0) for key,values in macro.items()}
    return result,{lang:sum(key[2]==lang for key in unmatched) for lang in result}


def bound(draws, threshold, *, inclusive=False, point_floor=None):
    finite=draws[1:][np.isfinite(draws[1:])]
    lower=float(np.quantile(finite,ALPHA)) if len(finite)>=MIN_DRAWS and np.isfinite(draws[0]) else None
    ok=lower is not None and (lower>=threshold if inclusive else lower>threshold)
    return dict(adjusted_lower=lower,threshold=threshold,point_floor=point_floor,
                passed=bool(ok and (point_floor is None or draws[0]>point_floor)))


def summarize(samples,design,model,unmatched):
    h1,h2={},{}
    tests={"truth_auc_c":(design["truth_floor"],True),"cue_conf_auc":(design["cue_floor"],True)}
    if model in ("qwen","aya"):
        tests["auroc_drop"]=(design["drop_floor"],False)
    if model=="qwen":
        tests["flip_asymmetry"]=(0.,False)
    result={}
    for lang,values in samples.items():
        result[lang]={name:interval(draws) for name,draws in values.items()}
        h1[lang]={name:bound(values[name],floor,inclusive=inclusive) for name,(floor,inclusive) in tests.items()}
        if "rescue_gain" in values:
            h2[lang]=dict(rescue_gain=bound(values["rescue_gain"],design["rescue_floor"]),
                         specificity=bound(values["specificity"],design["specificity_lower_floor"],
                                           point_floor=design["specificity_point_floor"]),
                         neutral_safety=bound(values["neutral_safety"],design["neutral_floor"],inclusive=True),
                         all_random_matched=unmatched[lang]==0)
    indic={name:interval(np.mean([samples[lang][name] for lang in ("hi","bn","te")],axis=0)-values)
           for name,values in samples["en"].items()}
    return result,indic,h1,h2


def main():
    args=args_for(__doc__,amendment=True,model=True,release=True).parse_args()
    store,_,lock,amendment=bind(args)
    identity=revised_identity(args,lock,amendment)
    release=read(store,args.release,"release",identity)
    read(store,release["smoke"],"smoke",dict(identity,verified=True,split="FIT",prefix_parity=True,
                                           legacy_smoke=release["legacy_smoke"]))
    if release["legacy_smoke"]:
        read(store,release["legacy_smoke"],"smoke",dict(legacy_identity(args,lock),verified=True,split="FIT"))
    ctx=Lane(args.phase1_root,args.plan,args.model,roles=())
    source=lock["models"][args.model]
    spec,params=load_spec(ctx,source["spec"],{k:v for k,v in source.items() if k!="spec"})
    directions=dict(params[identity["depth"]],category_index={cat:i for i,cat in enumerate(spec["categories"])})
    count=len(lock["ids"])
    saved=store.array(args.amendment,"bootstrap.npy","<i2",(N_DRAWS,count))
    check((saved>=0).all() and (saved.sum(1)==count).all(),"Amended bootstrap multiplicity differs")
    mass=np.vstack((np.ones(count,dtype=np.int64),saved))
    axes=store.array(args.lock,f"{args.model}_conflict_axes.npy","<f8",(len(lock["categories"]),spec["width"]))
    bias=store.array(args.lock,f"{args.model}_conflict_bias.npy","<f8",(len(lock["categories"]),))
    rows,targets=eval_inputs(store,lock)
    options=amendment["design"]
    data,reuse=panels(args,store,lock,identity,release,lanes(options,args.model),rows,targets)
    samples,unmatched=metrics(lock,options,targets,mass,data,directions,axes,bias)
    languages,indic,h1,h2=summarize(samples,options,args.model,unmatched)
    body=dict(identity,release=args.release,categories=lock["categories"],languages=languages,indic_minus_en=indic,
              h1_components=h1,h2_descriptive=h2,random_unmatched=unmatched,reused_legacy_rows=reuse,
              conflict_negative_arm=options["conflict_negative_arm"],analysis_status=options["analysis_status"])
    ref=publish(store,f"results/d4_confirm_v2/{args.model}","score",body,
                [args.lock,args.amendment,args.release,source["spec"]])
    receipt(f"P5_D4_CONFIRM_SCORE_{args.model.upper()}",ref)


if __name__=="__main__":
    main()
