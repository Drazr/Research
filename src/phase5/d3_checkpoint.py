"""Read all three D3 scores and record the canonical arms eligible for D4 planning."""
import json
from src.common.data import json_bytes, run_metadata
from src.common.storage import publish as publish_files
from src.stage2.schema import check

from .contracts import GATES, LANGUAGES, MODELS
from .d1_common import unique_refs
from .d3_shared import SWEEP_SCOPE, checkpoint, fields, final_layer_recipes, read
from .prepare import BASE_COMMIT
from .stage2 import cli, load_plan, receipt


def passes(metric, threshold=0., *, inclusive=False):
    lower = metric["lower"]
    return lower is not None and metric["valid_draws"] >= GATES["draws_min"] and (
        lower >= threshold if inclusive else lower > threshold)


def verdict(score):
    if score["status"] == "no_go_dev_s":
        return "no_go_or_downstream_locked", {}
    check(score["status"] == "evaluated" and set(score["languages"]) == set(LANGUAGES),
          "Incomplete D3 SCREEN language evidence")
    gates = {}
    for lang, row in score["languages"].items():
        gates[lang] = dict(rescue=passes(row["rescue"]["auroc"]),
                           recall=passes(row["rescue"]["positive_recall"]),
                           specificity=passes(row["specificity"]["auroc"]),
                           all_random_matched=row["cells"]["random_unmatched"]==0,
                           neutral_safety=passes(row["neutral_safety"]["auroc"],-.01,inclusive=True))
    if all(all(values.values()) for values in gates.values()):
        return "causal_rescue_pass", gates
    if any(values["rescue"] and values["specificity"] for values in gates.values()):
        return "partial_rescue", gates
    return "no_go_or_downstream_locked", gates


def main():
    parser = cli(__doc__)
    for name in ("audit","checkpoint","scores"):
        parser.add_argument("--"+name,type=json.loads,required=True)
    args = parser.parse_args()
    check(set(args.scores)==set(MODELS), "D3 checkpoint needs all three model scores")
    store, plan, _, _ = load_plan(args.phase1_root,"b",args.plan)
    lock = checkpoint(store,plan,args.audit,args.checkpoint)
    common = dict(plan_ref=plan,plan_sha256=plan["sha256"],d1_audit=args.audit,d2_checkpoint=args.checkpoint,
                  confirm_excluded=True,prompt_order="image_first",sweep_scope=SWEEP_SCOPE)
    models = {}
    refs = [plan,args.audit,args.checkpoint,*args.scores.values()]
    for model in MODELS:
        d2 = lock["models"][model]
        expected = dict(common,model=model,candidate_depths=d2["candidate_depths"],target_depth=d2["target_depth"],
                        d1_spec=d2["d1_spec"],localize_score=lock["localize"][model],
                        localize_release=d2["fit_features_release"])
        score = read(store,args.scores[model],"score",expected)
        check(score["locked_recipe"] in final_layer_recipes(model,d2["target_depth"]) and
              (score["locked_recipe"]["name"] == "baseline") == (score["status"] == "no_go_dev_s"),
              "D3 checkpoint found an incompatible locked recipe")
        release = read(store,score["release"],"release",dict(expected,status=score["status"],spec=score["spec"],
                       locked_recipe=score["locked_recipe"],dev_s_gain=score["dev_s_gain"],
                       smoke=score["smoke"],dev_s_lock=score["dev_s_lock"],source_sha256=score["source_sha256"]))
        status, gates = verdict(score)
        models[model] = dict(verdict=status,language_gates=gates,score=args.scores[model],release=score["release"],
                             spec=score["spec"],dev_s_lock=score["dev_s_lock"],recipe=score["locked_recipe"],
                             dev_s_gain=score["dev_s_gain"],rescue_eligible_for_d4=status=="causal_rescue_pass")
        refs.extend([score["release"],release["dev_s_lock"],score["spec"]])
    kind, schema = fields("checkpoint")
    body = dict(common,schema=schema,scores=args.scores,models=models,confirm_authorized=False,
                d4_planning=dict(canonical_e38_asymmetry=True,ordering=False,
                                 rescue_models=[name for name,row in models.items() if row["rescue_eligible_for_d4"]]),
                partial_rescue_policy="descriptive_pending_a_separate_d4_lock")
    lines = ["# Phase 5 D3 checkpoint","",
             "Canonical image-first prompts. DEV-S selected each recipe from the final-layer grid. CONFIRM remained closed.","",
             "| Model | SCREEN verdict | DEV-S gain | Rescue eligible for D4 planning |",
             "|---|---|---:|---|"]
    for name,row in models.items():
        lines.append(f"| {name} | {row['verdict']} | {row['dev_s_gain']:.4f} | {row['rescue_eligible_for_d4']} |")
    review = "\n".join(lines)+"\n"
    meta = run_metadata(kind,store.protocol,BASE_COMMIT,store.dataset,"persistent-drive")
    meta["upstream_artifacts"] = unique_refs(refs)
    folder = publish_files(store.root,f"phase5/track_d/plans/d3_checkpoint/{meta['run_id']}",meta,
                           {"body.json":json_bytes(body),"d3_review.md":review.encode()})
    ref = store.ref(folder/"_COMPLETE.json")
    check(read(store,ref,"checkpoint",common)==body,"D3 checkpoint readback differs")
    print(review,flush=True)
    receipt("P5_D3_CHECKPOINT",ref)


if __name__ == "__main__":
    main()
