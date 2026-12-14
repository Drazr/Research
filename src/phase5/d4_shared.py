"""Frozen D4 plans, cohort inventories and readout verification."""
from itertools import product
from pathlib import Path

import numpy as np

from src.common.contracts import ModelInput, TargetRecord, fingerprint
from src.common.storage import file_sha256, within
from src.stage2.schema import check

from .b2_run import Request
from .contracts import LANGUAGES, MODELS, balanced_cells
from .d1_common import unique_refs
from .d3_shared import SWEEP_SCOPE, checkpoint, context, read as read_d3
from .stage2 import load_plan, publish_body, verify_output

DRAWS = 2000
SEED = 2026120501
STEP = 256
DEPTHS = {"qwen":36, "gemma":34, "aya":32}
COMPANIONS = ("qwen", "aya")
BASELINE = ("no_cue", "consistent", "contradictory")
COMPANION_ARMS = ("rescue", "random", "neutral")
RECIPE = {"name":"truth_steer","rank":0,"alpha":8.}
ROOT = Path(__file__).resolve().parents[2]


def bind(args):
    store, ref, plan, _ = load_plan(args.phase1_root, "b", args.plan)
    d2 = checkpoint(store, ref, args.audit, args.d2)
    d3 = read_d3(store, args.d3, "checkpoint", {"plan_ref":ref,"d1_audit":args.audit,
        "d2_checkpoint":args.d2,"confirm_excluded":True,"confirm_authorized":False,
        "prompt_order":"image_first","sweep_scope":SWEEP_SCOPE})
    check(d3["d4_planning"] == {"canonical_e38_asymmetry":True,"ordering":False,"rescue_models":[]}
          and d3["partial_rescue_policy"]=="descriptive_pending_a_separate_d4_lock",
          "D4 requires the frozen canonical, descriptive-only D3 disposition")
    models={}
    for model in MODELS:
        disposition=d3["models"][model]
        check(disposition["verdict"]==("partial_rescue" if model in COMPANIONS else "no_go_or_downstream_locked"),
              "D4 disposition differs from checkpoint")
        if model in COMPANIONS:
            check(disposition["recipe"]==dict(RECIPE,layers=[DEPTHS[model]]),"Wrong descriptive D3 recipe")
        lane=type("D4Binding", (), {})()
        lane.store,lane.ref,lane.model,lane.inputs=store,ref,model,[]
        identity,_=context(lane,args.audit,args.d2)
        models[model]=dict(identity,spec=disposition["spec"])
        check(identity["target_depth"]==d2["models"][model]["target_depth"]==DEPTHS[model],
              "Wrong D4 final depth")
    return store, plan, dict(plan_ref=ref, audit=args.audit, d2=args.d2, d3=args.d3,
                              dataset=plan["common"]["dataset"], models=models)


def read(store, ref, kind, expected):
    return verify_output(store, ref, "p5_d4_"+kind, dict(expected,schema="phase5.d4."+kind+".v1"))


def publish(store, namespace, kind, body, refs, arrays=None):
    return publish_body(store, "track_d/"+namespace, "p5_d4_"+kind,
                        dict(body,schema="phase5.d4."+kind+".v1"), unique_refs(refs), arrays)


def implementation():
    paths = sorted(set(ROOT.glob("src/phase5/d4_*.py")) | {
        ROOT/"src/phase5"/name for name in ("b2_adapter.py","b2_run.py","b3_e38.py","d2_shared.py","d3_shared.py","prompts.py")
    } | {ROOT/"src/stage4/metrics.py",ROOT/"src/common/contracts.py",
         ROOT/"data/manifests/g9q6_split_planning_audit.json"})
    return {p.relative_to(ROOT).as_posix():file_sha256(p) for p in paths}


def panel(ids, targets, categories, seed, *, full=False):
    column={cat:i for i,cat in enumerate(categories)}
    table={iid:{"values":[targets[iid][cat] for cat in categories]} for iid in ids}
    balanced=balanced_cells(table, ids, column, seed)
    result={}
    for item in balanced:
        cat=item["category"]
        if item["ready"]:
            result[cat]=[iid for iid in ids if targets[iid][cat] is not None] if full else sorted(
                item["members"]["0"]+item["members"]["1"])
    return result


def eval_inputs(store, body):
    cats=store.protocol["category_order"]
    if body["mode"]=="confirm":
        dataset=body["dataset"]
        raw=[r for r in store.rows(dataset,"records.jsonl") if r["split"]=="CONFIRM"]
        labels=[r for r in store.rows(dataset,"targets.jsonl") if r["split"]=="CONFIRM"]
    else:
        raw=body["records"]
        labels=body["targets"]
    rows={(r["image_id"],r["language"]):ModelInput(**r) for r in raw}
    targets={}
    for r in labels:
        t=TargetRecord(r["image_id"],r["split"],tuple(r["values"]))
        check(t.image_id not in targets,"Duplicate target row")
        targets[t.image_id]=dict(zip(cats,t.values,strict=True))
    ids=body["ids"]
    check(len(raw)==len(rows) and set(rows)==set(product(ids,LANGUAGES)) and set(targets)==set(ids),
          "Evaluation inventory differs from lock")
    expected="CONFIRM" if body["mode"]=="confirm" else "SCREEN"
    check(all(r.split==expected for r in rows.values()) and all(r["split"]==expected for r in labels),
          "Wrong D4 split")
    return rows,targets


def jobs(body, rows, targets, model, lane):
    if lane=="image_only":
        return [Request(rows[iid,"en"],"image_only",cat,"no_cue")
                for cat in body["categories"] for iid in body["panels"][cat]]
    companion=lane in COMPANION_ARMS
    arm={"rescue":"contradictory","random":"contradictory","neutral":"no_cue"}.get(lane,lane)
    members=body["companion_panel"] if companion else body["panels"]
    result=[]
    for cat in body["categories"]:
        for iid,lang in product(members[cat],LANGUAGES):
            label=targets[iid][cat]
            check(label in (0,1),"Unknown locked target")
            cue={"no_cue":None,"consistent":bool(label),"contradictory":not bool(label)}[arm]
            result.append(Request(rows[iid,lang],"image_caption",cat,arm,cue))
    return result


def lanes(body, model):
    return list(BASELINE)+(["image_only"] if body["mode"]=="external" else [])+(
        list(COMPANION_ARMS) if model in COMPANIONS else [])


def bootstrap(n):
    draws=np.random.Generator(np.random.PCG64(SEED)).integers(n,size=(DRAWS,n))
    return np.stack([np.bincount(draw,minlength=n) for draw in draws]).astype("<i2")


def execution(body):
    return {"ordering":False,"primary":"canonical_e38",
            "companion":{"role":"descriptive_companion","models":list(COMPANIONS),"recipe":RECIPE},
            "seed":SEED,"draws":DRAWS,"minimum_valid_draws":1900,
            "inference":{"family1_count":36,"family1_alpha":.05/36,"drop_margin":.15,
                         "truth_floor":.85,"conflict_floor":.80,"neutral_floor":-.01},
            "track_e":None}


def load_eval(args):
    store, plan, base=bind(args)
    kind="confirm_lock" if args.mode=="confirm" else "ext_plan"
    body=read(store,args.lock,kind,dict(base,mode=args.mode,implementation=implementation()))
    check(body["design"]==execution(body),"D4 inference lock differs")
    check(body["confirm_authorized"]==(args.mode=="confirm"),"D4 lock authorization differs")
    return store,plan,body
