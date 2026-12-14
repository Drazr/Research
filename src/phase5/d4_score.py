"""Replay frozen D4 chunks with paired image resampling and declared bounds."""
import numpy as np
from scipy.stats import rankdata

from src.stage2.schema import check
from src.stage4.metrics import bootstrap_binary_metrics

from . import prompts
from .b3_common import Lane, interval, worker_cli
from .b4_score import check_alignment
from .b4_shared import inventory
from .d3_score import norm_matches
from .d3_shared import load_spec
from .d4_shared import DEPTHS, DRAWS, STEP, eval_inputs, jobs, lanes, load_eval, publish, read
from .stage2 import receipt


def read_eval(store, body, release, identity, rows, targets):
    output={}
    check(set(release["components"])==set(lanes(body,identity["model"])),"D4 release lane inventory differs")
    for lane, component in release["components"].items():
        requests=jobs(body,rows,targets,identity["model"],lane)
        check(len(requests)==component["rows"] and inventory(requests)==component["inventory"],
              "D4 component differs from lock")
        output[lane]={}
        for offset,ref in zip(range(0,len(requests),STEP),component["chunks"],strict=True):
            subset=requests[offset:offset+STEP]
            deps=release["components"]["rescue"]["chunks"] if lane=="random" else []
            chunk=read(store,ref,"chunk",dict(identity,lane=lane,offset=offset,rows=len(subset),
                request_sha256=inventory(subset),smoke=release["smoke"],rescue_refs=deps))
            check([r["key"] for r in chunk["predictions"]]==[j.key for j in subset],"D4 chunk rows differ")
            if lane in ("no_cue","consistent","contradictory"):
                vectors=store.array(ref,"final.npy","<f4")
                check(vectors.ndim==2 and len(vectors)==len(subset),"D4 state rows differ")
            else:
                vectors=[None]*len(subset)
            for row,job,state in zip(chunk["predictions"],subset,vectors,strict=True):
                check(row["cue"]==job.cue and (row["parsed"]==prompts.parse_binary(row["raw_text"])
                      if row["format_status"]!="unavailable" else (row["parsed"] is None and row["logits"] is None)),
                      "D4 binary behavior is invalid")
                output[lane][tuple(job.key)]=(row,state)
    return output


def logit(row):
    return float(row["logits"]["yes_minus_no"]) if row["logits"] is not None else np.nan


def auc(y,z,mass):
    valid=np.isfinite(z)
    if min(np.count_nonzero(y[valid]==0),np.count_nonzero(y[valid]==1))<20:
        return np.full(len(mass),np.nan)
    p=np.full(len(y),.5)
    p[valid]=rankdata(z[valid],method="dense")/(valid.sum()+1)
    return bootstrap_binary_metrics(y,p,valid,mass)["auroc"]


def paired_auc(y,a,b,mass):
    valid=np.isfinite(a)&np.isfinite(b)
    return auc(y,np.where(valid,a,np.nan),mass)-auc(y,np.where(valid,b,np.nan),mass)


def ratio(mass, effect, eligible):
    den=(mass*eligible).sum(1,dtype=float)
    num=(mass*effect).sum(1,dtype=float)
    return np.divide(num,den,out=np.full(len(den),np.nan),where=den>0)


def metrics(body, model, targets, mass, data, directions, conflict, bias):
    cats=body["categories"]
    index={iid:i for i,iid in enumerate(body["ids"])}
    vectors={}
    for lane,records in data.items():
        vectors[lane]={(k[1],k[2],k[-2]):v for k,v in records.items()}
    if "rescue" in data:
        for baseline, lane in (("contradictory","rescue"),("contradictory","random"),("no_cue","neutral")):
            check_alignment({k:v[0] for k,v in data[baseline].items()}, {k:v[0] for k,v in data[lane].items()})
        unmatched,_=norm_matches({k:v[0] for k,v in data["rescue"].items()},
                                 {k:v[0] for k,v in data["random"].items()})
    else:
        unmatched=set()
    result={}
    for lang in ("en","hi","bn","te"):
        macro={}
        for ci,cat in enumerate(cats):
            ids=body["panels"][cat]
            y=np.array([targets[i][cat] for i in ids],np.int8)
            counts=mass[:,[index[i] for i in ids]]
            def ordered(lane, population, context=lang):
                return [vectors[lane][i,context,cat] for i in population]
            arms={lane:ordered(lane,ids) for lane in ("no_cue","consistent","contradictory")}
            outputs={lane:np.array([logit(r) for r,_ in items]) for lane,items in arms.items()}
            neutral,contra=outputs["no_cue"],outputs["contradictory"]
            parsed={lane:np.array([float(r["parsed"]) if r["parsed"] is not None else np.nan
                                  for r,_ in items]) for lane,items in arms.items()}
            eligible=np.isfinite(parsed["contradictory"])&(parsed["no_cue"]==y)
            flip=parsed["contradictory"]!=y
            pos=eligible&(y==1)
            neg=eligible&(y==0)
            cstates=np.stack([h for _,h in arms["contradictory"]])
            sstates=np.stack([h for _,h in arms["consistent"]])
            # FIT directions are stored in the complete primary-category order.
            fit_index=directions["category_index"][cat]
            truth=cstates@directions["v_cat"][fit_index]+directions["b_raw"][fit_index]
            cue=np.r_[cstates@conflict[ci]+bias[ci],sstates@conflict[ci]+bias[ci]]
            rates={lane+"_auroc":auc(y,z,counts) for lane,z in outputs.items()}
            rates.update(auroc_drop=paired_auc(y,neutral,contra,counts),truth_auc_c=auc(y,truth,counts),
                         cue_conf_auc=auc(np.r_[np.ones(len(y)),np.zeros(len(y))],cue,np.hstack((counts,counts))),
                         positive_flip=ratio(counts,flip&pos,pos),negative_flip=ratio(counts,flip&neg,neg))
            rates["flip_asymmetry"]=rates["positive_flip"]-rates["negative_flip"]
            for lane,values in parsed.items():
                rates[lane+"_format"]=ratio(counts,np.isfinite(values),np.ones(len(values),bool))
            if "image_only" in data:
                rates["image_only_auroc"]=auc(y,np.array([logit(r) for r,_ in ordered("image_only",ids,None)]),counts)
            if "rescue" in data:
                selected=body["companion_panel"][cat]
                t=np.array([targets[i][cat] for i in selected],np.int8)
                c=mass[:,[index[i] for i in selected]]
                z={arm:np.array([logit(row) for row,_ in ordered(arm,selected)])
                   for arm in ("rescue","random","neutral","no_cue","contradictory")}
                rates.update(rescue_gain=paired_auc(t,z["rescue"],z["contradictory"],c),
                             specificity=paired_auc(t,z["rescue"],z["random"],c),
                             neutral_safety=paired_auc(t,z["neutral"],z["no_cue"],c))
            for name,draws in rates.items():
                macro.setdefault(name,[]).append(draws)
        result[lang] = {name:np.mean(values,axis=0) for name,values in macro.items()}
    return result,{lang:sum(key[2]==lang for key in unmatched) for lang in result}


def summarize(body,model,samples):
    design=body["design"]["inference"]
    reports={}
    for lang,metrics in samples.items():
        report={name:interval(draws) for name,draws in metrics.items()}
        if body["mode"]=="confirm":
            tests={"truth_auc_c":(design["truth_floor"],True),"cue_conf_auc":(design["conflict_floor"],True)}
            if model in ("qwen","aya"):
                tests["auroc_drop"]=(design["drop_margin"],False)
            if model=="qwen":
                tests["flip_asymmetry"]=(0.,False)
            for name,(floor,inclusive) in tests.items():
                draws=metrics[name][1:]
                finite=draws[np.isfinite(draws)]
                bound=float(np.quantile(finite,design["family1_alpha"])) if len(finite)>=1900 else None
                report[name].update(adjusted_lower=bound,threshold=floor,
                                    passed=bound is not None and (bound>=floor if inclusive else bound>floor))
        reports[lang]=report
    indic={name:interval(np.mean([samples[lang][name] for lang in ("hi","bn","te")],axis=0)-draws)
           for name,draws in samples["en"].items()}
    return reports,indic


def main():
    parser=worker_cli(__doc__,[(n,True) for n in ("audit","d2","d3","lock","release")])
    parser.add_argument("--mode",choices=("external","confirm"),required=True)
    args=parser.parse_args()
    store,plan,body=load_eval(args)
    model=args.model
    identity=dict(lock=args.lock,model=model,mode=args.mode,depth=DEPTHS[model],prompt_order="image_first",
                  implementation=body["implementation"])
    release=read(store,args.release,"release",identity)
    read(store,release["smoke"],"smoke",dict(identity,verified=True,split="FIT"))
    ctx=Lane(args.phase1_root,args.plan,model,roles=())
    source=body["models"][model]
    spec,all_arrays=load_spec(ctx,source["spec"],{k:v for k,v in source.items() if k!="spec"})
    directions=dict(all_arrays[DEPTHS[model]],category_index={cat:i for i,cat in enumerate(spec["categories"])})
    lock_kind="confirm_lock" if args.mode=="confirm" else "ext_plan"
    count=len(body["ids"])
    saved=store.array(args.lock,"bootstrap.npy","<i2",(DRAWS,count),kind="p5_d4_"+lock_kind)
    check((saved>=0).all() and (saved.sum(1)==count).all(),"D4 bootstrap mass differs")
    mass=np.vstack((np.ones(count,dtype=np.int64),saved))
    axes=store.array(args.lock,f"{model}_conflict_axes.npy","<f8",(len(body["categories"]),spec["width"]))
    bias=store.array(args.lock,f"{model}_conflict_bias.npy","<f8",(len(body["categories"]),))
    rows,targets=eval_inputs(store,body)
    data=read_eval(store,body,release,identity,rows,targets)
    values,unmatched=metrics(body,model,targets,mass,data,directions,axes,bias)
    languages,indic=summarize(body,model,values)
    companion={}
    for lang, result in languages.items():
        if "rescue_gain" not in result:
            continue
        floors={"rescue_gain":0.,"specificity":0.,"neutral_safety":body["design"]["inference"]["neutral_floor"]}
        outcomes={}
        for metric,floor in floors.items():
            lower=result[metric]["lower"]
            outcomes[metric]=result[metric]["valid_draws"]>=body["design"]["minimum_valid_draws"] and (
                lower is not None and (lower>=floor if metric=="neutral_safety" else lower>floor))
        companion[lang]=dict(outcomes,all_random_norms_matched=unmatched[lang]==0)
    report=dict(identity,release=args.release,categories=body["categories"],languages=languages,
                indic_minus_en=indic,random_unmatched=unmatched,companion_role="descriptive",companion_checks=companion)
    ref=publish(store,f"results/d4_{args.mode}/{model}","score",report,[args.lock,args.release,source["spec"]])
    receipt(f"P5_D4_{'CONFIRM' if args.mode=='confirm' else 'EXT'}_SCORE_{model.upper()}",ref)


if __name__=="__main__":
    main()
