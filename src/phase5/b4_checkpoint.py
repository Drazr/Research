"""Freeze the C1 evidence and replication decisions from audited SCREEN results."""
import json

from src.common.data import json_bytes, run_metadata
from src.common.storage import publish
from src.stage2.schema import check

from .b3_checkpoint import interval_positive
from .b4_audit import KIND as AUDIT_KIND
from .b4_shared import SCHEMA, SCORE_KIND
from .contracts import GATES, LANGUAGES, MODELS
from .prepare import BASE_COMMIT
from .stage2 import cli, load_plan, receipt, verify_output


def supported_lower(panel, floor):
    return panel["valid_draws"]>=GATES["draws_min"] and panel["lower"] is not None and panel["lower"]>=floor


def decision(report):
    if report["status"]=="no_go_dev_s":
        return dict(status="no_go_dev_s",recipe=report["locked_recipe"],advance=False)
    check(report["status"]=="evaluated" and set(report["languages"])==set(LANGUAGES),
          "Wrong SCREEN score report coverage")
    checks={}
    for lang,result in report["languages"].items():
        checks[lang]={
            "contradictory_auroc_gain":interval_positive(result["rescue"]["auroc"]),
            "positive_class_recall_gain":interval_positive(result["rescue"]["positive_recall"]),
            "better_than_random":interval_positive(result["specificity"]["auroc"]),
            "complete_random_norm_match":result.get("cells",{}).get("random_unmatched",0)==0,
            "neutral_auroc_noninferior":supported_lower(result["neutral_safety"]["auroc"],-.01),
        }
    passed=all(all(panel.values()) for panel in checks.values())
    return dict(status="advance" if passed else "screen_diagnostic_only",recipe=report["locked_recipe"],
                advance=passed,checks=checks)


def main():
    parser=cli(__doc__)
    for name in ("audit","scores","checkpoint"):
        parser.add_argument("--"+name,type=json.loads,required=True)
    args=parser.parse_args()
    store,plan_ref,_,_=load_plan(args.phase1_root,"b",args.plan)
    common=dict(plan_ref=plan_ref,confirm_excluded=True)
    audit=verify_output(store,args.audit,AUDIT_KIND,dict(common,schema=SCHEMA+"audit.v1",
                        checkpoint=args.checkpoint,e36_authorized=False))
    check(set(args.scores)==set(MODELS),"C1 checkpoint requires all three model dispositions")
    reports={m:verify_output(store,args.scores[m],SCORE_KIND,dict(common,schema=SCHEMA+"score.v1",
                             model=m,checkpoint=args.checkpoint)) for m in MODELS}
    decisions={m:decision(report) for m,report in reports.items()}
    for m in MODELS:
        decisions[m]["e36_gate"]=audit["models"][m]["e36_gate"]
    targets=[m for m,v in decisions.items() if v["advance"]]
    body=dict(common,schema=SCHEMA+"checkpoint.v1",b3_checkpoint=args.checkpoint,audit=args.audit,
              score_refs=args.scores,models=decisions,replication_candidates=targets,
              reporting_scope="Open SCREEN diagnostic. External dataset, CONFIRM and a separate replication lock are pending.",
              confirm_authorized=False)
    lines=["# C1 cue-override checkpoint","","The SCREEN conclusions apply to each locked midpoint intervention.","",
           "| Model | Cue-rescue decision | E36 audit |","|---|---|---|"]
    for m,v in decisions.items():
        lines.append(f"| {m} | {v['status']} | {v['e36_gate']} |")
    lines.extend(["","Replication candidates: "+(", ".join(targets) or "none"),
                  "", "External evaluation and CONFIRM require a separate frozen evaluation lock.",""])
    review="\n".join(lines)
    kind="p5_b4_checkpoint"
    meta=run_metadata(kind,store.protocol,BASE_COMMIT,store.dataset,"persistent-drive")
    meta["upstream_artifacts"]=[plan_ref,args.checkpoint,args.audit,*args.scores.values()]
    folder=publish(store.root,f"phase5/track_b/plans/b4_checkpoint/{meta['run_id']}",meta,
                   {"body.json":json_bytes(body),"b4_review.md":review.encode()})
    ref=store.ref(folder/"_COMPLETE.json")
    check(verify_output(store,ref,kind,common)==body,"C1 checkpoint readback differs")
    print(review,flush=True)
    receipt("P5_B4_CHECKPOINT",ref)


if __name__=="__main__":
    main()
