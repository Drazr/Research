"""Join original external releases and the amended CONFIRM reports for D5."""
import json
from types import SimpleNamespace

from src.stage2.schema import check

from ..contracts import LANGUAGES, MODELS
from ..d4_shared import load_eval, publish, read
from ..stage2 import receipt
from .plan import args_for, bind, revised_identity


def main():
    parser=args_for(__doc__,amendment=True)
    for name in ("ext-lock","ext-scores","confirm-scores"):
        parser.add_argument("--"+name,type=json.loads,required=True)
    args=parser.parse_args()
    check(set(args.ext_scores)==set(args.confirm_scores)==set(MODELS),"D4 checkpoint needs both lanes for all models")
    store,_,lock,amendment=bind(args)
    _,_,external=load_eval(SimpleNamespace(**{**vars(args),"mode":"external","lock":args.ext_lock}))
    result={}
    for model in MODELS:
        ext=read(store,args.ext_scores[model],"score",dict(lock=args.ext_lock,model=model,mode="external",
                 implementation=external["implementation"],categories=external["categories"]))
        read(store,ext["release"],"release",{key:ext[key] for key in ("mode","lock","model","depth","implementation")})
        identity=revised_identity(SimpleNamespace(**vars(args),model=model),lock,amendment)
        conf=read(store,args.confirm_scores[model],"score",dict(identity,categories=lock["categories"]))
        read(store,conf["release"],"release",identity)
        check(set(ext["languages"])==set(conf["languages"])==set(conf["h1_components"])==set(LANGUAGES),
              "D4 report language inventory differs")
        result[model]=dict(external=ext["languages"],confirm=conf["languages"],h1=conf["h1_components"],
                           h1_model_pass=all(v["passed"] for row in conf["h1_components"].values() for v in row.values()),
                           h2_descriptive=conf["h2_descriptive"],reused_legacy_rows=conf["reused_legacy_rows"])
    total=sum(len(row) for item in result.values() for row in item["h1"].values())
    check(total==36,"Amended D4 H1 comparison inventory differs")
    body=dict(plan_ref=args.plan,audit=args.audit,d2=args.d2,d3=args.d3,confirm_lock=args.lock,
              amendment=args.amendment,external_lock=args.ext_lock,confirm_scores=args.confirm_scores,
              external_scores=args.ext_scores,models=result,analysis_status="post_lock_amendment",ordering=False,
              track_e=None,conflict_negative_arm=amendment["design"]["conflict_negative_arm"])
    refs=[args.plan,args.audit,args.d2,args.d3,args.lock,args.amendment,args.ext_lock,
          *args.confirm_scores.values(),*args.ext_scores.values()]
    ref=publish(store,"plans/d4_checkpoint","checkpoint",body,refs)
    receipt("P5_D4_CHECKPOINT",ref)


if __name__=="__main__":
    main()
