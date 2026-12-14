"""D2 input authentication, target cohorts and readback-verified chunk IO."""
import json
from pathlib import Path

import numpy as np

from src.common.contracts import fingerprint
from src.common.storage import file_sha256, within
from src.stage2.schema import check

from . import prompts
from .b2_run import panel
from .b3_common import Lane
from .b4_shared import behavior_panel, cue_jobs, identity, inventory
from .d1_common import AUDIT_KIND, unique_refs
from .d1_rescue_spec import load_spec
from .stage2 import publish_body, verify_output

STEP=256
ARMS=("no_cue","consistent","contradictory")
DEPTHS={"qwen":(9,18,27,36),"gemma":(9,17,26,34),"aya":(8,16,24,32)}


def kind(lane, artifact):
    return f"p5_d2_{lane}_{artifact}"


def schema(lane, artifact):
    return f"phase5.d2.{lane}_{artifact}.v1"


def bind(args,lane,*,roles):
    ctx=Lane(args.phase1_root,args.plan,args.model,roles=roles)
    audit=verify_output(ctx.store,args.audit,AUDIT_KIND,
                        dict(schema="phase5.d1.audit.v1",plan_ref=ctx.ref,confirm_excluded=True))
    spec,_=load_spec(ctx,args.spec)
    check(spec["e38"]==args.e38 and spec["depth"]==DEPTHS[ctx.model][1]
          and ctx.common["midpoints"][ctx.model]==spec["depth"],"D2 requires the corresponding D1 FIT spec")
    checkpoint=verify_output(ctx.store,audit["checkpoint"],"p5_b3_checkpoint",
                             dict(plan_ref=ctx.ref,confirm_excluded=True,provisional=False))
    check(checkpoint["receipts"]["e38"][ctx.model]==spec["e38_b3"],"D1 audit and spec use different B3 inputs")
    base=dict(identity(ctx),d1_audit=args.audit,d1_spec=args.spec,e35=args.e35,e38=args.e38,
              lane=lane,config_identity=spec["config_identity"],depths=list(DEPTHS[ctx.model]))
    e35,e38=[verify_output(ctx.store,ref,"p5_b2_release",dict(identity(ctx),schema="phase5.b2.release.v1",
                                                            worker=name,config_identity=spec["config_identity"]))
             for name,ref in (("e35",args.e35),("e38",args.e38))]
    check(e35["source_sha256"]["b2_adapter.py"]==e38["source_sha256"]["b2_adapter.py"],
          "D2 baseline adapter versions differ")
    ctx.inputs.extend([args.audit,args.spec,args.e35,args.e38])
    return ctx,base,e38


def screen_requests(ctx,lane):
    arms=ARMS if lane=="localize" else ("no_cue","contradictory")
    jobs=cue_jobs(ctx,"SCREEN",panel(ctx.plan["e38"]["screen_visual_fallback"]),arms)
    check(0<len(jobs)<=2688*len(arms),"Unexpected D2 SCREEN forward count")
    return jobs


def fit_requests(ctx):
    return behavior_panel(ctx,"e38","fit")["fit"]


def sides(ctx,e35,e38):
    neutral,_,_=ctx.read(e35,"e35",selected=("neutral",))
    cued,_,_=ctx.read(e38,"e38",selected=("screen_cued",))
    return neutral["neutral"][0]|cued["screen_cued"][0]


def prompt_parts(ctx,job):
    text=prompts.prompt(ctx.categories,job.row.caption_text,job.category,job.cue)
    question=prompts.BINARY.format(category=job.category)
    check(text.endswith(question),"Wrong D2 question boundary")
    return text[:-len(question)],question


def parity(current, saved, *, atol, rtol):
    check(all(current[k]==saved[k] for k in ("key","cue","options","processed_ids_sha256",
                                               "rendered_sha256","pre_answer_index","tokens","visual_tokens",
                                               "generated_token_ids","parsed","format_status")),
          "D2 changed the canonical B2 prompt or answer")
    left,right=current["logits"],saved["logits"]
    if left is None or right is None:
        check(left is None and right is None,"D2 constrained logits availability differs")
        return 0.
    check(set(left)==set(right) and all(np.isclose(left[k],right[k],atol=atol,rtol=rtol) for k in left),
          "D2 canonical logits differ outside the frozen tolerance")
    return max(abs(left[k]-right[k]) for k in left)


def execution_identity(base):
    folder=Path(__file__).parent
    return dict(base,source_sha256={name:file_sha256(folder/name) for name in ("d2_shared.py","d2_gpu.py","b2_adapter.py")})


def read_data(ctx,release,lane,component,jobs,*,arrays):
    expected={k:release[k] for k in ("plan_ref","plan_sha256","model","confirm_excluded","lane","d1_audit",
                                    "d1_spec","e35","e38","config_identity","depths","source_sha256")}
    body=release["components"][component]
    check(body["rows"]==len(jobs) and body["inventory"]==inventory(jobs),"D2 component inventory differs")
    rows,vectors=[],{}
    sites={f"d{d}_pre_answer" for d in release["depths"]} if lane=="localize" else set()
    for offset,ref in zip(range(0,len(jobs),STEP),body["chunks"],strict=True):
        subset=jobs[offset:offset+STEP]
        fields=dict(expected,component=component,offset=offset,inventory=inventory(subset),smoke=release["smoke"])
        record=verify_output(ctx.store,ref,kind(lane,"chunk"),dict(fields,schema=schema(lane,"chunk")))
        check([r["key"] for r in record["rows"]]==[r.key for r in subset],"D2 saved rows differ from schedule")
        entries=record["rows"]
        for entry,job in zip(entries,subset,strict=True):
            values=entry["logits"]
            check(entry["cue"]==job.cue and entry["parsed"]==prompts.parse_binary(entry["raw_text"])
                  and entry["format_status"]==("valid" if entry["parsed"] is not None else "invalid")
                  and (values is None)==(entry["options"] is None), "D2 row behavior differs from contract")
            if values is not None:
                check(np.isfinite(list(values.values())).all() and values["yes_minus_no"]==values["Yes"]-values["No"],
                      "D2 constrained logits differ")
        rows.extend(entries)
        feature=record["feature"]
        if sites:
            descriptor=verify_output(ctx.store,feature,kind(lane,"features"),dict(fields,schema=schema(lane,"features")))
            check(set(descriptor["sites"])==sites and descriptor["rows"]==len(subset),"D2 feature depth inventory differs")
            if arrays:
                for site in sorted(sites):
                    data=ctx.store.array(feature,site+".npy","<f4",(len(subset),descriptor["width"]))
                    vectors.setdefault(site,{}).update((tuple(job.key),value) for job,value in zip(subset,data,strict=True))
        else:
            check(feature is None,"Order-only D2 saved a vector shard")
    check(len(rows)==body["rows"] and len({tuple(r["key"]) for r in rows})==len(rows),"Incomplete D2 rows")
    return {tuple(r["key"]):r for r in rows},vectors


def publish(ctx, namespace, lane, artifact, body, upstream, arrays=None):
    return publish_body(ctx.store,"track_d/"+namespace,kind(lane,artifact),
                        dict(body,schema=schema(lane,artifact)),unique_refs(upstream),arrays)


def existing(ctx,namespace,lane,artifact,expected):
    directory=within(ctx.store.root,"phase5/track_d/"+namespace)
    paths=sorted(directory.glob("*/_COMPLETE.json"))
    check(len(paths)<=1,f"Multiple completed runs for {namespace}")
    if not paths:
        return None,None
    ref=ctx.store.ref(paths[0])
    return ref,verify_output(ctx.store,ref,kind(lane,artifact),dict(expected,schema=schema(lane,artifact)))


def report_progress(ctx,lane,component,completed,total,ref,reused):
    print(json.dumps(dict(event="d2_chunk",model=ctx.model,lane=lane,component=component,
                          completed=completed,total=total,reference=ref,resumed=reused)),flush=True)
