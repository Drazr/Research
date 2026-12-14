"""Freeze either the held-out cohort or an audited external parallel-caption manifest."""
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from src.common.contracts import ModelInput, TargetRecord, fingerprint
from src.common.storage import file_sha256, within
from src.stage2.schema import check

from .b3_common import Lane
from .b3_e38 import train
from .contracts import LANGUAGES, MODELS
from .d2_shared import fit_requests, kind as d2_kind, read_data, schema as d2_schema
from .d4_shared import DEPTHS, ROOT, bind, bootstrap, eval_inputs, execution, implementation, panel, publish
from .stage2 import cli, receipt
from .stage2 import verify_output


def conflict_heads(args, store, base, categories):
    output={}
    for model in MODELS:
        ctx=Lane(args.phase1_root,args.plan,model,roles=("FIT",))
        source=base["models"][model]
        release=verify_output(store,source["localize_release"],d2_kind("localize","release"),
            dict(plan_ref=base["plan_ref"],model=model,status="evaluated",confirm_excluded=True,
                 lane="localize",schema=d2_schema("localize","release"),d1_spec=source["d1_spec"]))
        _, sites=read_data(ctx,release,"localize","fit",fit_requests(ctx),arrays=True)
        vectors=sites.pop(f"d{DEPTHS[model]}_pre_answer")
        del sites
        axes=[]
        bias=[]
        for category in categories:
            keys=[k for k in vectors if k[-2]==category and k[-1] in ("consistent","contradictory")]
            check(bool(keys) and all(k[0]=="FIT" for k in keys),"D4 conflict fit requires FIT rows")
            x=np.stack([vectors[k] for k in keys])
            y=np.asarray([k[-1]=="contradictory" for k in keys],np.int8)
            stats,coef,b,valid=train(x,y,np.full(len(keys),1/8),1.)
            check(valid,"D4 conflict direction is unestimable")
            axis=coef/stats["scale"]
            axes.append(axis)
            bias.append(float(b-stats["mean"]@axis))
        output[f"{model}_conflict_axes"]=np.asarray(axes,dtype="<f8")
        output[f"{model}_conflict_bias"]=np.asarray(bias,dtype="<f8")
    return output


def confirm(store, plan, base, scope):
    splits=store.json(base["dataset"],"splits.json","stage1_dataset")
    audit=json.loads((ROOT/"data/manifests/g9q6_split_planning_audit.json").read_text(encoding="utf-8"))
    check(splits==audit["partitions"],"Dataset split differs from planning audit")
    ids=splits["CONFIRM"]
    check(len(ids)==len(set(ids))==720 and all(not set(ids)&set(values)
          for name,values in splits.items() if name!="CONFIRM"),"Invalid held-out inventory")
    body=dict(base,mode="confirm",confirm_authorized=True,ids=ids,scope=scope)
    _,targets=eval_inputs(store,body)
    cats=plan["common"]["categories"]
    selection=panel(ids,targets,cats,"P5-D4-CONFIRM-v1")
    check(list(selection)==cats,"CONFIRM does not support all primary categories")
    all_known=panel(ids,targets,cats,"P5-D4-CONFIRM-v1",full=True) if scope=="full" else selection
    return dict(body,panels=all_known,companion_panel=selection)


def external(store, plan, base, manifest):
    check(manifest["schema"]=="external_parallel_v1" and bool(manifest["benchmark"].strip())
          and bool(manifest["label_mapping"].strip()),"External benchmark and mapping provenance required")
    originals=store.rows(base["dataset"],"records.jsonl")
    source_hashes={r["image_sha256"] for r in originals}
    source_ids={r["image_id"] for r in originals}
    cats=plan["common"]["categories"]
    order=store.protocol["category_order"]
    records, targets, images, seen_hashes=[],[],{},set()
    for row in manifest["images"]:
        check(set(row["captions"])==set(LANGUAGES) and row["parallel_verified"] is True
              and bool(row["caption_source"].strip()),"Reviewed aligned captions and their provenance are required")
        iid=row["image_id"]
        digest=row["image_sha256"]
        check(iid not in images and iid not in source_ids and digest not in source_hashes and digest not in seen_hashes,
              "Duplicate image or exact XM3600 overlap")
        check(file_sha256(within(store.root,row["image_path"]))==digest,"External image checksum differs")
        raw=row["labels"]
        check(set(raw)<=set(cats),"External labels must map to fixed primary categories")
        target=TargetRecord(iid,"SCREEN",tuple(raw.get(cat) for cat in order))
        images[iid]=dict(zip(order,target.values,strict=True))
        seen_hashes.add(digest)
        targets.append(asdict(target))
        for lang in LANGUAGES:
            records.append(asdict(ModelInput(iid,row["image_path"],digest,lang,
                f'{manifest["benchmark"]}:{iid}:{lang}',row["captions"][lang],"SCREEN")))
    ids=sorted(images)
    ready=panel(ids,images,cats,"P5-D4-EXTERNAL-v1")
    # Per category/image, Qwen and Aya cost 12 baseline + 12 companion + one image-only query.
    chosen,budget={},0
    for cat, members in ready.items():
        if budget+25*len(members)<=8064:
            chosen[cat]=members
            budget+=25*len(members)
    check(bool(chosen),"External corpus lacks an adequately supported mapped category")
    used={iid for members in chosen.values() for iid in members}
    return dict(base,mode="external",confirm_authorized=False,ids=sorted(used),panels=chosen,
                companion_panel=chosen,benchmark=manifest["benchmark"],label_mapping=manifest["label_mapping"],
                external_manifest_sha256=fingerprint(manifest),exact_overlap_count=0,
                caption_sources={r["image_id"]:r["caption_source"] for r in manifest["images"] if r["image_id"] in used},
                records=[r for r in records if r["image_id"] in used],
                targets=[dict(r,values=list(r["values"])) for r in targets if r["image_id"] in used])


def main():
    parser=cli(__doc__)
    for name in ("audit","d2","d3"):
        parser.add_argument("--"+name,type=json.loads,required=True)
    parser.add_argument("--mode",choices=("external","confirm"),required=True)
    parser.add_argument("--manifest",type=Path)
    parser.add_argument("--confirm-scope",choices=("balanced","full"),default="balanced")
    args=parser.parse_args()
    check((args.mode=="external")==bool(args.manifest),"Supply an external manifest only for external preparation")
    store,plan,base=bind(args)
    body=(external(store,plan,base,json.loads(args.manifest.read_text(encoding="utf-8")))
          if args.mode=="external" else confirm(store,plan,base,args.confirm_scope))
    body.update(implementation=implementation(),design=execution(body),categories=list(body["panels"]))
    kind="ext_plan" if args.mode=="external" else "confirm_lock"
    namespace=f"plans/d4_{'ext' if args.mode=='external' else 'confirm_lock'}"
    folder=within(store.root,"phase5/track_d/"+namespace)
    if args.mode=="confirm":
        # The unchanged frozen receipt is reusable after a disconnect.
        from .d4_shared import read
        markers=list(folder.glob("*/_COMPLETE.json"))
        check(len(markers)<=1,"Multiple CONFIRM locks")
        if markers:
            ref=store.ref(markers[0])
            read(store,ref,kind,body)
            receipt("P5_D4_CONFIRM_LOCK",ref)
            return
    refs=[args.plan,args.audit,args.d2,args.d3,base["dataset"],*[r["spec"] for r in base["models"].values()]]
    refs.extend(r["localize_release"] for r in base["models"].values())
    arrays=conflict_heads(args,store,base,body["categories"])
    arrays["bootstrap"]=bootstrap(len(body["ids"]))
    ref=publish(store,namespace,kind,body,refs,arrays)
    receipt("P5_D4_EXT_PLAN" if args.mode=="external" else "P5_D4_CONFIRM_LOCK",ref)


if __name__=="__main__":
    main()
