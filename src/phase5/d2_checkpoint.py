"""Lock D3 candidate depths and ordering policy from the paired D2 scores."""
import json

from src.common.data import json_bytes, run_metadata
from src.common.storage import publish as publish_files
from src.stage2.schema import check

from .contracts import GATES, LANGUAGES, MODELS
from .d1_common import AUDIT_KIND
from .d2_shared import DEPTHS, kind, schema
from .prepare import BASE_COMMIT
from .stage2 import cli, load_plan, receipt, verify_output


def supported(row):
    return row["estimate"] is not None and row["valid_draws"]>=GATES["draws_min"]


def depth_policy(model,report):
    depths=DEPTHS[model]
    curves=report["depth_curve"]
    check(set(curves)=={str(d) for d in depths},"D2 localization curve depths differ")
    scores={d:curves[str(d)]["truth_auroc_c"] for d in depths}
    midpoint=scores[depths[1]]
    threshold=max(.80,.95*midpoint["estimate"]) if supported(midpoint) else None
    candidate=[d for d in reversed(depths) if threshold is not None and supported(scores[d])
               and scores[d]["estimate"]>=threshold]
    return dict(target_depth=candidate[0] if candidate else None,candidate_depths=candidate,
                midpoint=depths[1],threshold=threshold,screen_curve={str(d):s for d,s in scores.items()},
                status="depth_selected" if candidate else "insufficient_truth_accessibility")


def order_policy(report):
    if report["status"]=="unsupported_by_template":
        return dict(status=report["status"],reason=report["reason"],joint_ordering_rescue=False)
    check(report["status"]=="evaluated" and set(report["languages"])==set(LANGUAGES),
          "Wrong D2 order score coverage")
    verdict={}
    for lang,row in report["languages"].items():
        contra=row["delta"]["contradictory"]["auroc"]
        neutral=row["delta"]["no_cue"]["auroc"]
        safe=supported(neutral) and neutral["estimate"]>=-.01
        improves=supported(contra) and contra["lower"] is not None and contra["lower"]>0
        verdict[lang]=dict(neutral_safe=safe,contradictory_gain=improves,
                           reaches_threshold=improves and contra["estimate"]>=.05,
                           contradictory=contra,neutral=neutral)
    all_safe=all(row["neutral_safe"] for row in verdict.values())
    if all_safe and all(row["reaches_threshold"] for row in verdict.values()):
        result="full_rescue"
    elif all_safe and any(row["contradictory_gain"] for row in verdict.values()):
        result="partial_mitigation"
    else:
        result="no_gain"
    return dict(status=result,languages=verdict,joint_ordering_rescue=result in ("full_rescue","partial_mitigation"))


def main():
    parser=cli(__doc__)
    for name in ("audit","localize"):
        parser.add_argument("--"+name,type=json.loads,required=True)
    parser.add_argument("--order",type=json.loads,default={})
    parser.add_argument("--skip-order",action="store_true",
                        help="Use canonical image-first D3; optionally retain an existing Qwen score for description")
    args=parser.parse_args()
    check(set(args.localize)==set(MODELS),"D2 checkpoint requires all localization lanes")
    expected_order={"qwen"} if args.skip_order else set(MODELS)
    check(set(args.order)<=expected_order if args.skip_order else set(args.order)==expected_order,
          "D2 checkpoint requires all ordering lanes unless --skip-order is set (Qwen is optional)")
    store,plan_ref,_,_=load_plan(args.phase1_root,"b",args.plan)
    base=dict(plan_ref=plan_ref,plan_sha256=plan_ref["sha256"],confirm_excluded=True)
    verify_output(store,args.audit,AUDIT_KIND,dict(plan_ref=plan_ref,confirm_excluded=True,schema="phase5.d1.audit.v1"))
    models={}
    for model in MODELS:
        common=dict(base,model=model,d1_audit=args.audit,depths=list(DEPTHS[model]))
        localized=verify_output(store,args.localize[model],kind("localize","score"),
                                dict(common,lane="localize",schema=schema("localize","score")))
        check(localized["midpoint_fit_cv_verified"] and localized["status"]=="evaluated",
              "D2 localization scores must be evaluated and verify midpoint FIT cross-validation")
        if model in args.order:
            ordered=verify_output(store,args.order[model],kind("order","score"),
                                  dict(common,lane="order",schema=schema("order","score")))
            check(all(localized[k]==ordered[k] for k in ("d1_spec","e35","e38","config_identity")),
                  "Mismatched D2 result lineage")
            order=order_policy(ordered)
            if args.skip_order:
                order.update(descriptive_only=True,joint_ordering_rescue=False)
        else:
            order=dict(status="skipped" if model=="qwen" else "unsupported_by_template",
                       reason="D2-B dropped" if model=="qwen" else "Operator-reported FIT smoke status",
                       joint_ordering_rescue=False)
        depth=depth_policy(model,localized)
        models[model]=dict(**depth,ordering=order,canonical_image_first=True,
                          test_ordering_plus_activation=order["joint_ordering_rescue"] and bool(depth["candidate_depths"]),
                          d1_spec=localized["d1_spec"],fit_features_release=localized["release"])
    body=dict(base,schema="phase5.d2.checkpoint.v1",d1_audit=args.audit,localize=args.localize,order=args.order,
              skip_order=args.skip_order,
              models=models,dev_s_selection_required=True,confirm_authorized=False)
    summary=("D2-B was dropped. D3 uses the canonical image-first prompt. Any saved Qwen ordering result is descriptive."
             if args.skip_order else "SCREEN supplied localization and ordering evidence.")
    lines=["# D2 localization and ordering checkpoint","",summary,
           "D3 intervention selection still uses DEV-S. CONFIRM remained closed.","",
           "| Model | Primary hook | DEV-S candidate depths | Ordering |",
           "|---|---:|---|---|"]
    for model,v in models.items():
        lines.append(f"| {model} | {v['target_depth']} | {v['candidate_depths']} | {v['ordering']['status']} |")
    review="\n".join(lines)+"\n"
    meta=run_metadata("p5_d2_checkpoint",store.protocol,BASE_COMMIT,store.dataset,"persistent-drive")
    meta["upstream_artifacts"]=[plan_ref,args.audit,*args.localize.values(),*args.order.values()]
    folder=publish_files(store.root,f"phase5/track_d/plans/d2_checkpoint/{meta['run_id']}",meta,
                         {"body.json":json_bytes(body),"d2_review.md":review.encode()})
    ref=store.ref(folder/"_COMPLETE.json")
    check(verify_output(store,ref,"p5_d2_checkpoint",base)==body,"D2 checkpoint readback differs")
    print(review,flush=True)
    receipt("P5_D2_CHECKPOINT",ref)


if __name__ == "__main__":
    main()
