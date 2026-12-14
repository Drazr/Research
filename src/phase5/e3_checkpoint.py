"""Authenticate Track E SCREEN receipts, report frozen gates, and publish the E3 handoff."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

from src.common.data import json_bytes, run_metadata
from src.common.storage import file_sha256, publish, within
from src.stage2.schema import check

from .contracts import GATES, LANGUAGES, MODELS
from .d1_common import unique_refs
from .d3_shared import SWEEP_SCOPE, context, read
from .prepare import BASE_COMMIT
from .stage2 import cli, explicit_ref, load_plan, receipt, verify_output

KIND="p5_e3_checkpoint"
SCHEMA="phase5.e3.checkpoint.v1"
INPUT_KINDS={
    "geometry":("p5_e1_geometry","phase5.e1.geometry.v1"),
    "offset":("p5_e1_offset","phase5.e1.offset.v1"),
    "abstain":("p5_e2_abstain","phase5.e2.abstain.v1"),
}
GEOMETRY=("absolute_cue_polarity","mean_absolute_truth","cue_to_truth_ratio","rank4_projection")


def yes(metric, floor=0., *, inclusive=False):
    lower=metric["lower"]
    return (metric["valid_draws"]>=GATES["draws_min"] and lower is not None and
            (lower>=floor if inclusive else lower>floor))


def positive(metrics,name):
    return yes(metrics[name])


def geometry_table(body):
    pairs=body["geometry"]
    check(bool(pairs) and set(body["behavior"])==set(LANGUAGES),"Incomplete E1-A geometry report")
    check(len({(p["yes"],p["no"]) for p in pairs})==len(pairs) and
          all(p["yes"]!=p["no"] and p["screen_frequency"]>0 for p in pairs),"Invalid E1-A continuation inventory")
    dominant=min(pairs,key=lambda pair:(-pair["screen_frequency"],pair["yes"],pair["no"]))
    views={name:{field:dominant[name][field] for field in GEOMETRY} for name in ("raw","norm_weighted")}
    flip={}
    for lang in LANGUAGES:
        item=body["behavior"][lang]
        classes={}
        for side in ("positive","negative"):
            count=item["support"][side]
            interval=item["conditional_flip"][side]
            n,k=count["eligible"],count["flipped"]
            check(0<=k<=n and (interval["estimate"] is None if n==0 else
                  interval["estimate"] is not None and abs(k/n-interval["estimate"])<=1e-12),
                  "Geometry flip counts differ from reported intervals")
            classes[side]=dict(count,interval=interval)
        flip[lang]=dict(classes,positive_minus_negative_flip=item["positive_minus_negative_flip"])
    return dict(dominant_tokens={key:dominant[key] for key in ("yes","no","screen_frequency")},
                token_pair_count=len(pairs),**views,conditional_flip=flip)


def geometry_order(geometry):
    comparisons={}
    for field in ("cue_to_truth_ratio","absolute_cue_polarity"):
        values={model:geometry[model]["norm_weighted"][field] for model in MODELS}
        comparisons[field]=dict(values=values,qwen_and_aya_above_gemma=(
            min(values["qwen"],values["aya"])>values["gemma"] if None not in values.values() else None))
    return comparisons


def offset_decision(model,body):
    check(body["diagnostic_only"]==(model=="gemma"),"E1-B diagnostic model role differs")
    if body["status"]=="unavailable_no_d3_rescue":
        check(model=="gemma","Primary E1-B model lacks the required SCREEN result")
        return dict(verdict="park_offset",role="diagnostic_resistant_control",
                    reason="unavailable_no_d3_rescue",languages={})
    check(body["status"]=="evaluated","Unexpected E1-B status")
    panel=body["screen"]["balanced"]
    full=body["screen"]["full"]
    check(set(panel)==set(full)==set(body["random_unmatched"])==set(body["no_cue_invariance"])==set(LANGUAGES),
          "Incomplete E1-B language coverage")
    result={}
    for lang in LANGUAGES:
        rows=panel[lang]["differences"]
        baseline=rows["conflict_gated_offset_minus_baseline"]
        raw=rows["conflict_gated_offset_minus_d3_raw"]
        random=rows["conflict_gated_offset_minus_random_ctrl_offset"]
        invariance=body["no_cue_invariance"][lang]
        unmatched=body["random_unmatched"][lang]
        check(type(unmatched) is int and unmatched>=0,"Invalid matched-random count")
        wide=full[lang]["differences"]
        wide_base=wide["unconditional_offset_minus_baseline"]
        wide_raw=wide["unconditional_offset_minus_d3_raw"]
        gates=dict(recall_gain=positive(raw,"positive_recall") and positive(baseline,"positive_recall"),
                   balanced_acc_gain=positive(baseline,"balanced_accuracy"),
                   specificity_over_random=positive(random,"balanced_accuracy") and unmatched==0,
                   no_cue_invariance=invariance["identical_logits"] is True)
        full_pass=(positive(wide_base,"positive_recall") and positive(wide_raw,"positive_recall")
                   and positive(wide_base,"balanced_accuracy"))
        result[lang]=dict(gates=gates,random_unmatched=unmatched,unconditional_full_pass=full_pass,
                          recall_vs_raw=raw["positive_recall"],recall_vs_baseline=baseline["positive_recall"],
                          balanced_accuracy_vs_baseline=baseline["balanced_accuracy"],
                          balanced_accuracy_vs_random=random["balanced_accuracy"],
                          full_recall_vs_raw=wide_raw["positive_recall"],
                          full_recall_vs_baseline=wide_base["positive_recall"],
                          full_balanced_accuracy_vs_baseline=wide_base["balanced_accuracy"])
    verdict="park_offset"
    if model!="gemma":
        if all(all(row["gates"].values()) for row in result.values()):
            verdict="advance_to_d4_confirm"
        else:
            specific=[row["gates"]["specificity_over_random"] for row in result.values()]
            full_partial=any(specific) and not all(specific) and all(
                row["unconditional_full_pass"] for row in result.values())
            if full_partial or any(row["gates"]["recall_gain"] and row["gates"]["no_cue_invariance"]
                                   for row in result.values()):
                verdict="screen_partial"
    return dict(verdict=verdict,role="diagnostic_resistant_control" if model=="gemma" else "primary",
                languages=result)


def abstain_decision(body):
    check(body["status"]=="evaluated" and set(body["screen"])==set(LANGUAGES),"Incomplete E2 language coverage")
    result={}
    for lang,row in body["screen"].items():
        detect=row["detection"]["contradictory"]["conflict"]
        error=row["detection"]["error"]["conflict_minus_margin"]
        base=row["neutral"]["0.95"]["contrast"]["base_minus_conflict_risk"]
        # The E2 producer calls the total three-arm mixture "mixture".
        wide=row["mixture"]["0.75"]
        margin=wide["contrast"]["margin_minus_conflict_risk"]
        gates=dict(contradictory_detection=yes(detect,.80,inclusive=True),error_beats_margin=yes(error),
                   risk_beats_base_95=yes(base),risk_beats_margin_75=yes(margin))
        result[lang]=dict(gates=gates,contradictory_auc=detect,error_auc_vs_margin=error,neutral95_risk_vs_base=base,
                          mixture75_risk_vs_margin=margin,mixture75_conflict_coverage=wide["conflict"]["coverage"],
                          mixture75_margin_coverage=wide["margin"]["coverage"])
    gates=[row["gates"] for row in result.values()]
    base_clears=[g["contradictory_detection"] and g["risk_beats_base_95"] for g in gates]
    if all(clear and (g["error_beats_margin"] or g["risk_beats_margin_75"])
           for clear,g in zip(base_clears,gates,strict=True)):
        verdict="advance_to_d4_confirm"
    elif any(base_clears):
        verdict="screen_partial"
    else:
        verdict="park_abstain"
    return dict(verdict=verdict,languages=result)


def refs_checked(groups):
    check(set(groups)==set(INPUT_KINDS),"Wrong E3 receipt groups")
    check(all(isinstance(group,dict) and set(group)==set(MODELS) for group in groups.values()),
          "E3 requires all three models in each receipt group")
    refs=[explicit_ref(groups[kind][model]) for kind in INPUT_KINDS for model in MODELS]
    check(len({ref["path"] for ref in refs})==len(refs),"Duplicate E3 receipt path")
    return refs


def verify_reports(store,base,d3,groups,model):
    return {label:verify_output(store,groups[label][model],kind,dict(base,d3=d3,schema=schema))
            for label,(kind,schema) in INPUT_KINDS.items()}


def probability(value):
    return type(value) in (float,int) and math.isfinite(value) and 0<=value<=1


def finite_scalar(value):
    return type(value) in (float,int) and math.isfinite(value)


def verify_parameters(store,groups,model,reports,categories):
    offset,abstain=reports["offset"],reports["abstain"]
    check(abstain["categories"]==categories and reports["geometry"]["categories"]==categories,
          "Track E category inventory differs from the frozen plan")
    axis=store.array(groups["offset"][model],"conflict_axis.npy","<f8")
    check(axis.ndim==1 and axis.size>0,"E1 conflict axis has the wrong shape")
    gate=offset["fit_gate"]
    bounds=gate["thresholds"]
    check(set(bounds)=={"five_percent","one_percent"} and all(probability(v) for v in bounds.values())
          and bounds["one_percent"]>=bounds["five_percent"] and finite_scalar(gate["bias"]) and gate["folds"]==5,
          "E1 FIT gate parameters differ")
    check(set(offset["offsets"])=={"present","absent"} and all(finite_scalar(v) for v in offset["offsets"].values()),
          "E1 DEV-S scalar offsets are missing")
    for field,shape in (("coef",(len(categories),axis.size)),("bias",(len(categories),)),
                        ("mean",(len(categories),axis.size)),("scale",(len(categories),axis.size))):
        arr=store.array(groups["abstain"][model],field+".npy","<f8",shape)
        if field=="scale":
            check((arr>0).all(),"E2 frozen standardization scale is invalid")
    calibration=abstain["calibration"]
    cutoffs=calibration["cutoffs"]
    expected={"neutral":{"0.9","0.95"},"mixture":{"0.5","0.75","0.9"}}
    check(set(cutoffs)==set(expected) and calibration["folds"]==5,"Wrong E2 FIT cutoff schedule")
    for group,nominals in expected.items():
        check(set(cutoffs[group])==nominals,"Incomplete E2 FIT cutoffs")
        for pair in cutoffs[group].values():
            check(set(pair)=={"conflict","margin"} and probability(pair["conflict"])
                  and finite_scalar(pair["margin"]) and pair["margin"]>=0,"Invalid E2 cutoff parameter")
    return dict(e1=dict(reference=groups["offset"][model],axis="conflict_axis.npy",
                        bias=gate["bias"],threshold=bounds["five_percent"],
                        offsets=offset["offsets"],recipe=offset["locked_recipe"]),
                e2=dict(reference=groups["abstain"][model],parameters=["coef.npy","bias.npy","mean.npy","scale.npy"],
                        categories=categories,cutoffs=cutoffs))


def make_body(common,groups,geometry,offset,abstain,params,existing_lock):
    e1=[m for m in MODELS if offset[m]["verdict"]=="advance_to_d4_confirm"]
    e2=[m for m in MODELS if abstain[m]["verdict"]=="advance_to_d4_confirm"]
    return dict(common,schema=SCHEMA,inputs=groups,geometry_table=geometry,
                geometry_order=geometry_order(geometry),offset_decisions=offset,abstain_decisions=abstain,
                confirm_excluded=True,confirm_authorized=False,
                d4_confirm_bindings=dict(e1_offset_models=e1,e2_abstain_models=e2,
                     e2_all_models_pass=set(e2)==set(MODELS),recommend_include_consistent=bool(e2),
                     frozen_parameters={m:{kind:params[m][kind] for kind,active in (("e1",e1),("e2",e2)) if m in active}
                                        for m in MODELS if m in set(e1)|set(e2)},
                     existing_confirm_lock=existing_lock,applies_to_existing_confirm_lock=False,
                     disposition="screen_only_for_published_confirm_lock"))


def review(body):
    lines=["# Phase 5 E3 checkpoint","",
           "Track E used SCREEN evidence. The published D4 CONFIRM lock remains separate.","",
           "| Model | Cue-to-truth alignment ratio | Offset recovery | Selective abstention |",
           "|---|---:|---|---|"]
    for model in MODELS:
        axis=body["geometry_table"][model]["norm_weighted"]["cue_to_truth_ratio"]
        ratio_text="unavailable" if axis is None else f"{axis:.4f}"
        lines.append(f'| {model} | {ratio_text} | {body["offset_decisions"][model]["verdict"]}'
                     f' | {body["abstain_decisions"][model]["verdict"]} |')
    binds=body["d4_confirm_bindings"]
    lines.extend(["",f'E1 candidates on SCREEN — {", ".join(binds["e1_offset_models"]) or "none"}.',
                  f'E2 candidates on SCREEN — {", ".join(binds["e2_abstain_models"]) or "none"}.',
                  "The existing CONFIRM lock excludes these companions."])
    return "\n".join(lines)+"\n"


def save(store,body,refs):
    namespace="phase5/track_e/plans/e3_checkpoint"
    artifacts=within(store.root,namespace)
    report=review(body)
    for marker in sorted(artifacts.glob("*/_COMPLETE.json")):
        ref=store.ref(marker)
        previous=store.json(ref,"body.json",KIND)
        if previous==body:
            check(store.payload(ref,"e3_review.md",KIND)==report.encode(),"Existing E3 review differs")
            return ref,report
    metadata=run_metadata(KIND,store.protocol,BASE_COMMIT,store.dataset,"persistent-drive")
    metadata["upstream_artifacts"]=unique_refs(refs)
    folder=publish(store.root,f"{namespace}/{metadata['run_id']}",metadata,
                   {"body.json":json_bytes(body),"e3_review.md":report.encode()})
    ref=store.ref(folder/"_COMPLETE.json")
    check(verify_output(store,ref,KIND,body)==body and store.payload(ref,"e3_review.md",KIND)==report.encode(),
          "E3 publication readback differs")
    return ref,report


def main():
    parser=cli(__doc__)
    for name in ("audit","d2","d3","geometry","offset","abstain","confirm-lock"):
        parser.add_argument("--"+name,type=json.loads,required=True)
    args=parser.parse_args()
    groups={key:getattr(args,key) for key in INPUT_KINDS}
    refs=refs_checked(groups)
    store,plan_ref,plan,_=load_plan(args.phase1_root,"b",args.plan)
    shared=dict(plan_ref=plan_ref,d1_audit=args.audit,d2_checkpoint=args.d2,d3=args.d3,
                source_sha256=file_sha256(Path(__file__)))
    read(store,args.d3,"checkpoint",dict(plan_ref=plan_ref,d1_audit=args.audit,d2_checkpoint=args.d2,
                  confirm_excluded=True,confirm_authorized=False,sweep_scope=SWEEP_SCOPE,prompt_order="image_first"))
    lock=verify_output(store,args.confirm_lock,"p5_d4_confirm_lock",dict(plan_ref=plan_ref,audit=args.audit,
                       d2=args.d2,d3=args.d3,mode="confirm",schema="phase5.d4.confirm_lock.v1"))
    check(lock["design"]["track_e"] is None,"E3 expects the published CONFIRM lock without Track E")
    geometry,offset,abstain,params={},{},{},{}
    for model in MODELS:
        ctx=SimpleNamespace(store=store,ref=plan_ref,model=model,inputs=[])
        base,_=context(ctx,args.audit,args.d2)
        reports=verify_reports(store,base,args.d3,groups,model)
        params[model]=verify_parameters(store,groups,model,reports,plan["common"]["categories"])
        geometry[model]=geometry_table(reports["geometry"])
        offset[model]=offset_decision(model,reports["offset"])
        abstain[model]=abstain_decision(reports["abstain"])
    body=make_body(shared,groups,geometry,offset,abstain,params,args.confirm_lock)
    ref,report=save(store,body,[plan_ref,args.audit,args.d2,args.d3,args.confirm_lock,*refs])
    print(report,flush=True)
    receipt("P5_E_CHECKPOINT",ref)


if __name__=="__main__":
    main()
