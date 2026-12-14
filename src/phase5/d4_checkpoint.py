"""Aggregate both frozen D4 lanes for the independent Phase 5 replay."""
from types import SimpleNamespace
import json

from src.stage2.schema import check

from .contracts import MODELS, LANGUAGES
from .d4_shared import load_eval, publish, read
from .stage2 import cli, receipt


def main():
    parser=cli(__doc__)
    for flag in ("audit","d2","d3","ext-lock","confirm-lock","ext-scores","confirm-scores"):
        parser.add_argument("--"+flag,type=json.loads,required=True)
    args=parser.parse_args()
    inputs=vars(args)
    summary={}
    for mode, lock, scores in (("external",args.ext_lock,args.ext_scores),("confirm",args.confirm_lock,args.confirm_scores)):
        check(set(scores)==set(MODELS),"D4 checkpoint needs all three scores per lane")
        store, _, body=load_eval(SimpleNamespace(**inputs,mode=mode,lock=lock))
        summary[mode]={}
        for model in MODELS:
            score=read(store,scores[model],"score",dict(lock=lock,mode=mode,model=model,
                       implementation=body["implementation"],prompt_order="image_first",categories=body["categories"]))
            read(store,score["release"],"release",{k:score[k] for k in ("lock","mode","model","implementation","depth")})
            check(set(score["languages"])==set(LANGUAGES),"D4 score language coverage differs")
            report={}
            for lang,result in score["languages"].items():
                report[lang]=dict(auroc_drop=result["auroc_drop"],flip_asymmetry=result["flip_asymmetry"],
                                  truth_auc_c=result["truth_auc_c"],cue_conf_auc=result["cue_conf_auc"])
                for field in ("rescue_gain","specificity","neutral_safety"):
                    if field in result:
                        report[lang][field]=result[field]
            summary[mode][model]=dict(languages=report,random_unmatched=score["random_unmatched"])
    comparisons=[item for row in summary["confirm"].values() for results in row["languages"].values()
                 for item in results.values() if "passed" in item]
    check(len(comparisons)==36,"D4 multiplicity family count differs")
    body=dict(plan_ref=args.plan,audit=args.audit,d2=args.d2,d3=args.d3,
              locks=dict(external=args.ext_lock,confirm=args.confirm_lock),
              scores=dict(external=args.ext_scores,confirm=args.confirm_scores),
              comparisons_passed=sum(r["passed"] for r in comparisons),comparisons_total=len(comparisons),
              companion_role="descriptive",ordering=False,track_e=None,models=summary)
    refs=[args.plan,args.audit,args.d2,args.d3,args.ext_lock,args.confirm_lock,
          *args.ext_scores.values(),*args.confirm_scores.values()]
    ref=publish(store,"plans/d4_checkpoint","checkpoint",body,refs)
    print(f'CONFIRM primary comparisons passed: {body["comparisons_passed"]}/{body["comparisons_total"]}.',flush=True)
    receipt("P5_D4_CHECKPOINT",ref)


if __name__=="__main__":
    main()
