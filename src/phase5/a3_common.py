
"""Frozen A3 routing, common paired scoring, and authenticated Aya feature joins."""
import io
from itertools import product

import numpy as np
from scipy.special import expit

from src.common.contracts import fingerprint
from src.stage2.schema import check
from src.stage3.engine import choose, metrics, transform, statistics, fit_heads
from src.stage4.metrics import bootstrap_binary_metrics

from . import a2_run
from .a2_common import average, interval
from .contracts import GATES, LANGUAGES
from .stage2 import load_plan, verify_output

C_GRID = (.01, .1, 1., 10.)
SCREEN_METRICS = ("auroc", "ap", "brier", "nll")
B_PLAN = {"path":"phase5/track_b/plans/20261126T182951Z-58e2349785724701b5fc2216170b9f97/_COMPLETE.json",
          "sha256":"02d1884620f7374d634dddad30167983fc772ab1641fe114e96c8bd624ddeab8"}
TRIGGERS = {
    "dir2_e32": (("dir2_source_stratify", None), ("dir2_e33_langid", None)),
    "dir2_e37": (("dir2_source_stratify", None), ("dir2_e33_langid", None)),
    "dir2_aya_e33": (("dir2_source_stratify", None), ("dir2_e33_langid", None)),
    "dir4_e22": (("dir4_nuisance_subspace", None), ("dir4_e13_imitation", None)),
    "dir4_pool_reg": (("dir4_nuisance_subspace", None), ("dir4_e13_imitation", None)),
    "dir5_e07_turnover": (("dir5_consistency_probe", "consistency"),),
    "dir5_aya_consistency": (("dir5_consistency_probe", None), ("dir5_e46_concordance", None)),
}
A2_CONTEXT = {
    "dir2_e32":"dir2_source_stratify", "dir2_e37":"dir2_source_stratify", "dir2_aya_e33":"dir5_consistency_probe",
    "dir4_e22":"dir4_e13_imitation", "dir4_pool_reg":"dir4_e13_imitation",
    "dir5_e07_turnover":"dir5_consistency_probe", "dir5_aya_consistency":"dir5_consistency_probe",
}


def advancing(routing, worker):
    return [(lane, name) for lane, branch in TRIGGERS[worker] for name, decision in routing[lane].items()
            if branch in (None, name) and decision["decision"] == "advance"
            and decision["model_decisions"] == ["advance", "advance"]]


def load_a3_gate(root, a1, routing_ref, worker, model):
    check(worker in TRIGGERS and model in (("aya",) if "aya" in worker else ("qwen", "gemma")),
          "A3 worker/model mismatch")
    store, plan_ref, plan, _ = load_plan(root, "a", a1)
    routing = verify_output(store, routing_ref, "p5_a2_routing", {
        "schema": "phase5.a2.routing.v1", "plan_ref": plan_ref, "plan_sha256": plan_ref["sha256"],
        "models": ["qwen","gemma"], "confirm_excluded": True,
    })
    panels, references = {}, {}
    for item in routing["results"]:
        result = store.json(item, "body.json", a2_run.KIND)
        key = result["worker"], result["model"]
        check(key not in panels and key[0] in a2_run.WORKERS and key[1] in ("qwen","gemma","aya"),
              "Duplicate or unauthorized routed A2 receipt")
        expected = a2_run.identity(plan_ref, *key)
        check(all(result[k] == v for k,v in expected.items()), "A2 producer or plan identity differs")
        panels[key] = {name: row["decision"] for name,row in result["primary_gate_contrasts"].items()}
        references[key] = item
    for lane in a2_run.WORKERS:
        keys = set(panels[lane,"qwen"]) | set(panels[lane,"gemma"])
        check(keys == set(routing["routing"][lane]), "A2 routing branch coverage differs")
        for branch in keys:
            states = [panels[lane,m].get(branch,"blocked") for m in ("qwen","gemma")]
            decision = "advance" if states == ["advance"]*2 else "park" if states == ["park"]*2 else (
                "blocked" if "blocked" in states else "inconclusive")
            check(routing["routing"][lane][branch] == {"model_decisions":states,"decision":decision},
                  "A2 routing verdict differs from its lane receipts")
    return store,plan_ref,plan,references,advancing(routing["routing"],worker)


def fit_selected(x, labels, mask, dev_views, *, primary, weights=None):
    """Use FIT to scale/train and only the passed DEV-S contexts for C selection."""
    weights = np.ones(len(x)) if weights is None else weights
    stats = statistics(x,weights)
    xx = transform(x,stats)
    active = np.zeros_like(mask)
    active[:,primary] = mask[:,primary]
    candidates, dev_scores = {}, {}
    for c in C_GRID:
        w,b,valid,_ = fit_heads(xx, labels, active, weights, c)
        scores = [metrics(transform(v,stats)@w.T+b, y, known, valid, [l]*len(v), primary)["selection_score"]
                  for l,v,y,known in dev_views]
        dev_scores[str(c)] = None if any(s is None for s in scores) else float(np.mean(scores))
        candidates[c] = w,b,valid,stats
    chosen=choose(dev_scores)
    return candidates[chosen], {"C":chosen,"dev_s_scores":dev_scores}


def score_head(head,x):
    coef, bias, valid, stats = head
    return transform(x,stats)@coef.T+bias, valid


def screen_metrics(ctx,prediction,*,labels=None,known=None,indices=None):
    logits,valid=prediction
    labels=ctx.y if labels is None else labels
    known=ctx.known if known is None else known
    indices=ctx.primary if indices is None else indices
    collected={name:[] for name in SCREEN_METRICS}
    for k in indices:
        mask=known[:,k]&valid[k]
        target=labels[:,k]
        eligible=min(int(target[mask].sum()), int((1-target[mask]).sum())) >= GATES["class_min"]
        draws=bootstrap_binary_metrics(target,expit(logits[:,k]),mask,ctx.counts) if eligible else {}
        for name in SCREEN_METRICS:
            collected[name].append(draws.get(name,np.full(len(ctx.counts),np.nan)))
    check(indices,"Empty scoring category cohort")
    return {name:average(values) for name,values in collected.items()}


def summaries(metrics):
    return {k:interval(v) for k,v in metrics.items()}


def delta(left,right):
    return {k:left[k]-right[k] for k in left}


def macro_summaries(routes):
    return {stat:average([row[stat] for row in routes]) for stat in SCREEN_METRICS}


class AyaLane:
    def __init__(self,ctx,screen_ref):
        self.ctx,self.store=ctx,ctx.store
        self.lineage=ctx.plan["lanes"]["aya"]["dir5_consistency_probe"]["value"]
        self.features=self.lineage["features"]
        self.release=self.store.json(self.features,"release.json","postlim_aya_features")
        self.width=self.release["configuration"]["width"]
        self.pools=self.release["pools"]
        check(self.release["dataset"]==ctx.common["dataset"]
              and self.pools==["last_caption","caption_mean"]
              and self.release["configuration"]["depth"]==ctx.depth, "Wrong Aya FIT feature identity")
        bstore,bref,bplan,_=load_plan(self.store.root,"b",B_PLAN)
        check(bplan["common"]==ctx.common and bstore.dataset==self.store.dataset,"Unmatched B2 dataset or cohort")
        expected = dict(plan_ref=bref,plan_sha256=bref["sha256"],worker="aya_midpoint",model="aya",
                        component="screen_image_caption",confirm_excluded=True)
        body=verify_output(self.store,screen_ref,"p5_b2_release",dict(expected,schema="phase5.b2.release.v1"))
        cfg=dict(self.release["configuration"],repeat_atol=0.,repeat_rtol=0.)
        check(body["config_identity"]==fingerprint(cfg) and body["attention_status"]=="unavailable",
              "B2 feature configuration differs from Aya FIT lineage")
        smoke=verify_output(self.store,body["smoke_ref"],"p5_b2_smoke",dict(
            plan_ref=bref,plan_sha256=bref["sha256"],worker="aya_midpoint",model="aya",
            config_identity=body["config_identity"],source_sha256=body["source_sha256"],scope="FIT",confirm_excluded=True,
            schema="phase5.b2.smoke.v1"))
        check(smoke["aya_fit_parity"]["ref"]==self.features and bool(smoke["aya_fit_parity"]["exact_rows"]),
              "B2 smoke did not establish Aya FIT parity")
        self.records={(r["image_id"],r["language"]):r["caption_id"]
            for r in self.store.rows(ctx.common["dataset"],"records.jsonl")
            if r["split"] in {"FIT","DEV-S","SCREEN"}}
        check(len(self.records)==len(LANGUAGES)*sum(len(ctx.common["ids"][s]) for s in ("FIT","DEV-S","SCREEN")),
              "Incomplete authentic caption catalog")
        keys=[["SCREEN",i,l,self.records[i,l],None,"image_caption",None,None]
              for i,l in product(ctx.common["ids"]["SCREEN"],LANGUAGES)]
        check(body["row_count"]==len(keys) and body["row_inventory"]==fingerprint(keys),"Wrong B2 SCREEN inventory")
        ctx.inputs.extend([screen_ref,bref,body["smoke_ref"],self.features])
        self.blocks={}
        self.screen={}
        sites=[f"d{ctx.depth}_{p}" for p in self.pools]
        index=0
        for part in body["chunks"]:
            chunk=verify_output(self.store,part,"p5_b2_chunk",dict(expected,schema="phase5.b2.chunk.v1",
                config_identity=body["config_identity"],source_sha256=body["source_sha256"],
                attention_status=body["attention_status"],chunk=index))
            actual=[row["key"] for row in chunk["rows"]]
            n=len(actual)
            check(n>0 and actual==keys[index:index+n] and chunk["row_inventory"]==fingerprint(actual),
                  "B2 chunk rows differ from the canonical order")
            check(chunk["feature_rows"]=={site:list(range(n)) for site in sites},"Missing B2 caption pools")
            mats=[self.store.array(part,site+".npy","<f4",(n,self.width)) for site in sites]
            for j, key in enumerate(actual):
                self.screen[key[1],key[2]]={p:mats[k][j] for k,p in enumerate(self.pools)}
            index+=n
            ctx.inputs.append(part)
        check(index==len(keys),"Partial B2 midpoint release")
        ctx.y,ctx.known=ctx.labels("SCREEN")

    def matrices(self,split,pool):
        check(split in ("FIT","DEV-S","SCREEN") and pool in self.pools,"Closed Aya split or pool")
        if split=="SCREEN":
            return {lang:np.stack([self.screen[i,lang][pool] for i in self.ctx.common["ids"][split]]) for lang in LANGUAGES}
        if split not in self.blocks:
            records={}
            for ref in self.release["chunks"][split]:
                chunk=self.store.json(ref,"rows.json","postlim_aya_feature_chunk")
                matrix=self.store.array(ref,"features.npy","<f4",(len(chunk),len(self.pools),self.width))
                for row,vector in zip(chunk,matrix,strict=True):
                    scope,i,l,c=row["key"]
                    check(scope==split and c==self.records[i,l] and (i,l) not in records, "Wrong Aya FIT caption row")
                    records[i,l]=vector
                self.ctx.inputs.append(ref)
            check(set(records)==set(product(self.ctx.common["ids"][split],LANGUAGES)), "Wrong Aya FIT/DEV-S rows")
            self.blocks[split]=records
        k=self.pools.index(pool)
        return {l:np.stack([self.blocks[split][i,l][k] for i in self.ctx.common["ids"][split]]) for l in LANGUAGES}

    def heads(self,pool):
        ref=self.lineage["heads"]
        release=self.store.json(ref,"release.json","postlim_aya_heads")
        check(release["features"]==self.features and release["confirm_excluded"] is True,"Wrong Aya head lineage")
        self.ctx.inputs.append(ref)
        heads={}
        dev=self.matrices("DEV-S",pool)
        y,known=self.ctx.labels("DEV-S")
        for l in LANGUAGES:
            item=release["heads"][pool][l]
            record=self.store.json(item,"head.json","postlim_aya_selected_head")
            check(record["language"]==l and record["pool"]==pool and record["feature_release"]==self.features
                  and record["category_order"]==list(self.ctx.stage4["categories"])
                  and record["selected_C"]==choose(record["DEV-S_scores"]), "Incompatible Aya frozen head")
            scaler=record["scaler"]
            stats={k:self.store.array(scaler,k+".npy","<f8",(self.width,)) for k in ("mean","scale")}
            stats["center"]=True
            with np.load(io.BytesIO(self.store.payload(item,"head.npz")),allow_pickle=False) as arr:
                head=(arr["coefficients"],arr["intercepts"],arr["estimable"],stats)
            z,valid=score_head(head,dev[l])
            observed=metrics(z,y,known,valid,[l]*len(z),self.ctx.primary)["selection_score"]
            error=abs(observed-record["DEV-S_scores"][str(record["selected_C"])])
            check(error<=1e-12,"Aya selected head failed DEV-S replay")
            self.ctx.parity[f"Aya/{pool}/{l}/dev_s_auc"]=error
            self.ctx.inputs.extend([item,scaler])
            heads[l]=head
        return heads
