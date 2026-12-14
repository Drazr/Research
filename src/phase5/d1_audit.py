"""D1-A. Replay joint outputs and audit class-conditional cue behavior."""
from collections import Counter
import json
import math
import re

import numpy as np

from src.stage2.schema import check

from . import prompts
from .b3_checkpoint import interval_negative
from .b3_common import CONTEXTS, interval, summarize
from .b3_e35 import joint_panel, joint_values
from .b4_shared import behavior_panel
from .contracts import LANGUAGES, MODELS
from .d1_common import AUDIT_KIND, open_lane, provenance, read_b3, unique_refs
from .stage2 import cli, publish_body, receipt, verify_output

ARMS=("no_cue","consistent","contradictory")
ATOM=re.compile(r'(?:"([^"\\\s,]+)"|([A-Za-z0-9_.-]+))')


def parse_joint_relaxed(raw_text,categories):
    """Recover one exact-ID list and return its format and token diagnostics."""
    strict=prompts.parse_joint(raw_text,categories)
    if strict is not None:
        return strict,dict(label="valid_strict",duplicate_count=0,unknown_token_count=0)
    text=raw_text.strip()
    fence=re.fullmatch(r"\x60\x60\x60(?:json)?\s*(.*?)\s*\x60\x60\x60",text,re.I|re.S)
    if fence:
        text=fence[1].strip()
    arrays=list(re.finditer(r"\[[^\[\]]*\]",text))
    failed=dict(label="unparseable",duplicate_count=0,unknown_token_count=0)
    if len(arrays)!=1 or text.count("[")!=1 or text.count("]")!=1:
        return None,failed
    match=arrays[0]
    body=match[0]
    try:
        values=json.loads(body)
        if not isinstance(values,list) or not all(isinstance(v,str) for v in values):
            return None,failed
        unquoted=False
    except ValueError:
        content=body[1:-1].strip()
        if not content:
            return None,failed
        tokens=[ATOM.fullmatch(token) for token in re.split(r"\s*,\s*|\s+",content)]
        if not all(tokens):
            return None,failed
        values=[m[1] or m[2] for m in tokens]
        unquoted=True
    allowed=set(categories)
    duplicates=len(values)-len(set(values))
    unknown=sum(value not in allowed for value in values)
    if unknown:
        return None,dict(failed,duplicate_count=duplicates,unknown_token_count=unknown)
    label=("markdown_fenced" if fence else "extra_text" if match.span()!=(0,len(text)) else
           "duplicate_valid" if duplicates else "unquoted_valid" if unquoted else "reordered_valid")
    return [cat for cat in categories if cat in values],dict(label=label,duplicate_count=duplicates,unknown_token_count=0)


def verify_joint_summary(current, saved):
    check(set(current)==set(saved),"B3 E35 strict metric names differ")
    for metric, row in current.items():
        check(set(row)==set(saved[metric]),"B3 E35 interval fields differ")
        for field,value in row.items():
            old=saved[metric][field]
            same=(math.isclose(value,old,abs_tol=1e-12,rel_tol=0)
                  if type(value) is float and type(old) in (float,int) else value==old)
            check(same,f"B3 E35 strict parity mismatch at {metric}/{field}")


def audit_joint(ctx, release, b3):
    data,_,_=ctx.read(release,"e35",selected=("joint",),
                      planned_requests=behavior_panel(ctx,"e35","joint"))
    strict=data["joint"][0]
    taxonomy={lang:Counter() for lang in CONTEXTS}
    token_counts={lang:Counter() for lang in CONTEXTS}
    relaxed={}
    for key,row in strict.items():
        scope=key[2] or key[5]
        parsed,diag=parse_joint_relaxed(row["raw_text"],ctx.categories)
        taxonomy[scope][diag["label"]]+=1
        token_counts[scope].update({field:diag[field] for field in ("duplicate_count","unknown_token_count")})
        relaxed[key]=dict(row,parsed=parsed)
    reports={}
    known=ctx.known.all(1)
    counts=ctx.y.sum(1)
    all_images=np.ones(len(ctx.ids),bool)
    for lang in CONTEXTS:
        original,extra=[joint_panel(ctx,rows,lang) for rows in (strict,relaxed)]
        normal,loose=[joint_values(ctx,arr,all_images) for arr in (original,extra)]
        strict_summary=summarize(normal)
        verify_joint_summary(strict_summary,b3["contexts"][lang]["joint"]["summary"])
        groups={str(i):counts==i for i in range(4)}
        groups[">=4"]=counts>=4
        by_count={name:dict(images=int((mask&known).sum()),**summarize(joint_values(ctx,extra,mask&known)))
                  for name,mask in groups.items()}
        multi=joint_values(ctx,extra,known&(counts>=2))["positive_recall"]
        singleton=joint_values(ctx,extra,known&(counts==1))["positive_recall"]
        reports[lang]=dict(strict=strict_summary,relaxed=summarize(loose),
                           relaxed_minus_strict=summarize({k:loose[k]-normal[k] for k in loose}),
                           by_multiplicity=by_count,taxonomy=dict(taxonomy[lang]),
                           token_counts=dict(token_counts[lang]),multi_minus_singleton_recall=interval(multi-singleton))
    return reports


def cue_audit(body):
    check(set(body["languages"])==set(LANGUAGES),"Wrong B3 E38 language coverage")
    result={}
    for lang,row in body["languages"].items():
        arms={}
        for arm in ARMS:
            values=row["behavior"][arm]
            probe=row["pre_answer"]["cue_invariant"]["by_arm"][arm]["metrics"]["auroc"]
            behavior=values["constrained"]["auroc"]
            probe_point,behavior_point=probe["estimate"],behavior["estimate"]
            arms[arm]=dict(format_compliance=values["format_compliance"],parsed_accuracy=values["accuracy"],
                           constrained_auroc=behavior,cue_invariant_probe_auroc=probe,
                           probe_minus_behavior_point=None if None in (probe_point,behavior_point)
                           else probe_point-behavior_point)
        rates=row["conditional_flip"]
        support=row["support"]
        for group in ("overall","positive","negative"):
            n,k=support[group]["eligible"],support[group]["flipped"]
            saved=rates[group]["estimate"]
            check(0<=k<=n and ((n==0 and saved is None) or
                  (n>0 and saved is not None and abs(k/n-saved)<=1e-12)),
                  "E38 point and cue flip denominators differ")
        pos,neg=[rates[group]["estimate"] for group in ("positive","negative")]
        result[lang]=dict(arms=arms,conditional_flip=rates,support=support,
                          positive_minus_negative_flip_point=None if None in (pos,neg) else pos-neg)
    return result


def main():
    parser=cli(__doc__)
    for name in ("checkpoint","e35","e35-b3","e38-b2","e38-b3"):
        parser.add_argument("--"+name,required=True,type=json.loads)
    args=parser.parse_args()
    check(all(set(r)==set(MODELS) for r in (args.e35,args.e35_b3,args.e38_b2,args.e38_b3)),
          "D1 audit requires all three models")
    ctx=open_lane(args.phase1_root,args.plan,MODELS[0],split="SCREEN")
    checkpoint=verify_output(ctx.store,args.checkpoint,"p5_b3_checkpoint",
                             dict(plan_ref=ctx.ref,confirm_excluded=True,provisional=False,
                                  schema="phase5.b3.checkpoint.v1"))
    check(checkpoint["receipts"]["e35"]==args.e35_b3 and checkpoint["receipts"]["e38"]==args.e38_b3,
          "D1 reports differ from the B3 checkpoint")
    models={}
    for model in MODELS:
        ctx.model=model
        e35=read_b3(ctx,args.e35_b3[model],"e35",args.e35[model])
        e38=read_b3(ctx,args.e38_b3[model],"e38",args.e38_b2[model])
        joint=audit_joint(ctx,args.e35[model],e35)
        eligible=all(interval_negative(joint[lang]["multi_minus_singleton_recall"]) for lang in LANGUAGES)
        models[model]=dict(joint=joint,cue_override=cue_audit(e38),strict_e35_parity=True,
                           e36_gate="eligible_for_explicit_review" if eligible else "skip_no_multi_object_drop")
        print(json.dumps({"event":"d1_audit_model","model":model,"e36_gate":models[model]["e36_gate"]}),flush=True)
    body=dict(provenance(ctx,"d1_audit.py"),schema="phase5.d1.audit.v1",checkpoint=args.checkpoint,
              models=models,e36_authorized=False)
    refs=unique_refs([*ctx.inputs,args.checkpoint,*args.e35_b3.values(),*args.e38_b2.values(),*args.e38_b3.values()])
    out=publish_body(ctx.store,"track_d/results/d1_audit",AUDIT_KIND,body,refs)
    receipt("P5_D1_AUDIT",out)


if __name__=="__main__":
    main()
