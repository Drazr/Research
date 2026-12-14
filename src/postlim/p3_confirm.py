"""Locked held-out evaluation. Only the extraction command opens model inputs."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from src.common.contracts import LANGUAGES, LockedConfirmInput, ModelInput, TargetRecord, fingerprint
from src.common.data import json_bytes, run_metadata
from src.common.storage import file_sha256, phase1_root, publish
from src.postlim.aya_setup import SOURCE_COMMIT, read
from src.postlim.p1b_stage1 import MODELS, READY_KIND, check
from src.postlim.p1b_stage2 import (
    CELLS, CHUNK_KIND, HEAD_ORDER, RELEASE_KIND, Heads, ScreenAdapter, existing, score_view, tokenize_draws,
)
from src.postlim.p1b_stage3 import summarize_scope
from src.postlim.p1b_stage4 import RankScorer, ROUTES, estimate
from src.stage3.artifacts import Store, array_bytes
from src.stage3.data import runtime

ROOT = Path(__file__).resolve().parents[2]
AREA = "postlim/p3"
SYNTH = {"path":"results/postlim/p1c/stage5/4345fe1ac16bdfb9ed409165b7662e3a4de27d795b3eb364fba352ba67a7042f/20261122T084937Z-6984f9c211b54a2e973f0bb71a60831d/_COMPLETE.json",
         "sha256":"1f0eede4d9c83d957c1686583c3f13da9626d0508c0db7492f8036e5e6cfdcf8"}
DATA_SHA = "8c6747f41033bbcd40d19c030c489c1c5c10403cf32eec9b64bcd0f61bce1f8a"
DRAWS = 20000
MIN_VALID = 19000
ALPHA = .05 / 3
SEED = 20261123
MARGIN = .015


def save(store, kind, body, parents, payload=None):
    namespace = f"{AREA}/{kind}/{fingerprint(body)}"
    ref = existing(store, namespace)
    if ref is None:
        metadata = run_metadata(kind, store.protocol, SOURCE_COMMIT, store.dataset, "persistent-drive")
        metadata.update(upstream_artifacts=parents, software_versions=runtime())
        folder = publish(store.root, f"{namespace}/{metadata['run_id']}", metadata,
                         {"body.json": json_bytes(body), **(payload or {})})
        ref = store.ref(folder / "_COMPLETE.json")
    reader = Store(store.root, store.protocol)
    reader.dataset = store.dataset
    check(reader.json(ref, "body.json", kind) == body
          and reader.marker(ref, kind)[2]["upstream_artifacts"] == parents, "Publication readback differs")
    for name, data in (payload or {}).items():
        check(reader.payload(ref, name, kind) == data, "Payload readback differs")
    return ref


def implementation():
    files = ("src/models/hf.py", "src/models/spans.py", "src/common/contracts.py",
             "src/postlim/aya_setup.py", "src/postlim/p1b_stage1.py", "src/postlim/p1b_stage2.py",
             "src/postlim/p1b_stage3.py", "src/postlim/p1b_stage4.py", "src/postlim/p3_confirm.py",
             "src/stage4/metrics.py", "configs/protocol.json", "P3.md")
    return {name: file_sha256(ROOT / name) for name in files}


def lock(store):
    source = store.json(SYNTH, "body.json", "p1c_screen_synthesis")
    check(source["confirm_excluded"] is True, "Expected SCREEN synthesis")
    cplan = store.json(source["plan"], "body.json", "p1c_screen_protocol")
    bplan = store.json(cplan["part_b_plan"], "body.json", "p1b_screen_protocol")
    check(cplan["schema"] == "p1c.screen_protocol.v1" and cplan["confirm_excluded"] is True
          and cplan["dataset"] == bplan["dataset"]
          and set(cplan["part_b_readiness"]) == set(cplan["part_b_scores"]) == set(MODELS)
          and bplan["categories"] == store.protocol["category_order"]
          and bplan["primary"] == store.protocol["primary_categories"], "Wrong P1 protocol lineage")
    dataset = bplan["dataset"]
    check(dataset["sha256"] == DATA_SHA, "Wrong dataset")
    store.dataset = store.marker(dataset, "stage1_dataset")[2]["dataset_fingerprint"]
    splits = store.json(dataset, "splits.json", "stage1_dataset")
    audit = read(ROOT / "data/manifests/g9q6_split_planning_audit.json")
    check(splits == audit["partitions"], "Wrong frozen split")
    ids = splits["CONFIRM"]
    check(len(ids) == len(set(ids)) == 720, "Wrong CONFIRM inventory")
    for model in MODELS:
        ready = bplan_ref(store, bplan, cplan, model)
        check(ready["dataset"] == dataset and ready["model"] == model, "Wrong readout lineage")
        Heads(store, bplan, ready)
        score_ref = cplan["part_b_scores"][model]
        screen = store.json(score_ref, "body.json", RELEASE_KIND)
        check(screen["model"] == model and screen["plan"] == cplan["part_b_plan"]
              and screen["readiness"] == cplan["part_b_readiness"][model]
              and screen["confirm_excluded"] is True, "Wrong archived SCREEN release")
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(0, len(ids), (DRAWS, len(ids)))
    counts = np.array([np.bincount(r, minlength=len(ids)) for r in draws], dtype="<i2")
    body = dict(dataset=dataset, ids=ids, p1b_plan=cplan["part_b_plan"], ready=cplan["part_b_readiness"],
                categories=bplan["categories"], primary=bplan["primary"], source=SYNTH,
                screen_scores=cplan["part_b_scores"],
                design=dict(bplan["design"], bootstrap_draws=DRAWS, minimum_valid_draws=MIN_VALID),
                implementation=implementation(), bootstrap_hash=sha256(counts.tobytes()).hexdigest(),
                inference={"seed": SEED, "alpha": ALPHA, "margin": MARGIN})
    return save(store, "p3_lock", body, lock_parents(body), {"bootstrap.npy": array_bytes(counts)})


def lock_parents(plan):
    return [SYNTH, plan["dataset"], plan["p1b_plan"],
            *(plan["ready"][m] for m in MODELS), *(plan["screen_scores"][m] for m in MODELS)]


def bootstrap(store, ref, plan):
    n = len(plan["ids"])
    mass = store.array(ref, "bootstrap.npy", "<i2", (DRAWS, n))
    check(sha256(mass.tobytes()).hexdigest() == plan["bootstrap_hash"]
          and np.all(mass >= 0) and np.all(mass.sum(1) == n), "Wrong bootstrap multiplicities")
    return mass


def bplan_ref(store, bplan, cplan, model):
    ref = cplan["part_b_readiness"][model]
    ready = store.json(ref, "body.json", READY_KIND)
    check(ready["protocol"] == cplan["part_b_plan"] and ready["protocol_identity"] == bplan["identity"]
          and ready["confirm_excluded"] is True, "Readout readiness differs")
    return ready


def bind(store, ref):
    marker = store.marker(ref, "p3_lock")[2]
    store.dataset = marker["dataset_fingerprint"]
    plan = store.json(ref, "body.json", "p3_lock")
    check(marker["upstream_artifacts"] == lock_parents(plan)
          and plan["implementation"] == implementation() and plan["source"] == SYNTH
          and plan["dataset"]["sha256"] == DATA_SHA
          and plan["inference"] == {"seed":SEED,"alpha":ALPHA,"margin":MARGIN},
          "Lock or implementation differs")
    return plan


def verify_lock(store, ref, plan):
    bootstrap(store, ref, plan)
    splits = store.json(plan["dataset"], "splits.json", "stage1_dataset")
    check(plan["ids"] == splits["CONFIRM"], "Lock image order differs from frozen dataset")
    print(json.dumps({"event": "p3_lock_verified", "images": len(plan["ids"]), "draws": DRAWS,
                      "heads": plan["ready"], "lock": ref}), flush=True)


class ConfirmAdapter(ScreenAdapter):
    def __init__(self, verified_screen_adapter, rows):
        self.__dict__.update(vars(verified_screen_adapter))
        self.rows = rows

    def capture(self, row):
        check(row.split == "CONFIRM" and self.rows.get((row.image_id, row.language)) == row,
              "Unauthorized confirmation row")
        return self._capture_authorized(row)

    def _prepare_legacy(self, row):
        return self.adapter._prepare(row, condition="image_caption", purpose=LockedConfirmInput(row))


def screen_parity(store, adapter, heads, plan, release):
    inventory = {(r["image_id"],r["language"]): ModelInput(**r)
                 for r in store.rows(plan["dataset"], "records.jsonl") if r["split"] == "SCREEN"}
    pending = set(LANGUAGES)
    fresh_anchors = 0
    for sample in release["chunks"]:
        body = store.json(sample, "body.json", CHUNK_KIND)
        old = store.array(sample, "singletons.npy", "<f8")
        saved_anchors = store.array(sample, "fresh_anchors.npy", "<f8")
        axes = {i: j for j, i in enumerate(body["image_ids"])}
        offset = 0
        for meta in body["rows"]:
            n = len(meta["unique_positions"])
            key = meta["image_id"], meta["language"]
            if n and key[1] in pending:
                info, singles, anchors, _ = score_view(adapter, heads, inventory[key], repeat=True, check_pair=True)
                check(info == meta and np.allclose(singles, old[offset:offset+n], atol=1e-9, rtol=0),
                      "SCREEN singleton parity failed before CONFIRM")
                for axis, (head, pool, source, language) in enumerate(body["fresh_cells"]):
                    if language == key[1]:
                        observed = anchors[("last_caption","caption_mean").index(pool), HEAD_ORDER.index((head,source))]
                        check(np.allclose(observed, saved_anchors[axis, axes[key[0]]], atol=1e-9, rtol=0),
                              "SCREEN anchor parity failed before CONFIRM")
                        fresh_anchors += 1
                pending.remove(key[1])
            offset += n
        check(offset == len(old), "Wrong SCREEN singleton payload coverage")
        if not pending:
            break
    check(not pending and fresh_anchors, "Incomplete SCREEN parity")
    print(json.dumps({"event":"p3_screen_parity_passed","fresh_anchors":fresh_anchors}),flush=True)


def extract(store, ref, plan, model, acknowledged):
    check(acknowledged == ref["sha256"], "Enter the independently reviewed lock hash before extraction")
    check(model in MODELS, "Unknown model")
    base = store.json(plan["p1b_plan"], "body.json", "p1b_screen_protocol")
    ready = bplan_ref(store, base, {"part_b_plan":plan["p1b_plan"], "part_b_readiness":plan["ready"]}, model)
    keys = [(i, l) for i in plan["ids"] for l in LANGUAGES]
    heads = Heads(store, base, ready)
    verify_lock(store, ref, plan)
    release = store.json(plan["screen_scores"][model], "body.json", RELEASE_KIND)
    screen_adapter = ScreenAdapter(store.root, ready)
    screen_parity(store, screen_adapter, heads, plan, release)
    rows = {(r["image_id"],r["language"]): ModelInput(**r)
            for r in store.rows(plan["dataset"],"records.jsonl") if r["split"]=="CONFIRM"}
    check(set(rows)==set(keys), "Wrong CONFIRM records")
    adapter = ConfirmAdapter(screen_adapter, rows)
    chunks, eligible = [], []
    for start in range(0, len(keys), 128):
        current = keys[start:start+128]
        namespace = f"{AREA}/gpu/{ref['sha256']}/{model}/{start}"
        chunk_ref = existing(store, namespace)
        if chunk_ref is None:
            scored = [score_view(adapter, heads, rows[key], repeat=start==0 and j==0,
                                 check_pair=start==0 and j==0) for j,key in enumerate(current)]
            info, singles, anchors, _ = zip(*scored)
            metadata = run_metadata("p3_chunk",store.protocol,SOURCE_COMMIT,store.dataset,"persistent-drive")
            metadata["upstream_artifacts"] = [ref,plan["ready"][model]]
            folder = publish(store.root, f"{namespace}/{metadata['run_id']}", metadata,
                             {"body.json":json_bytes({"rows":list(info),"model":model}),
                              "anchors.npy":array_bytes(np.stack(anchors)),
                              "singletons.npy":array_bytes(np.concatenate(singles))})
            chunk_ref = store.ref(folder/"_COMPLETE.json")
        info = store.json(chunk_ref,"body.json","p3_chunk")
        check(info["model"]==model and [(r["image_id"],r["language"]) for r in info["rows"]]==current
              and all(r["caption_id"]==rows[key].caption_id for key,r in zip(current,info["rows"]))
              and store.marker(chunk_ref,"p3_chunk")[2]["upstream_artifacts"]==[ref,plan["ready"][model]],
              "Wrong score chunk")
        check(all(type(r["eligible"]) is bool and r["eligible"] == bool(r["pair_slots"])
                  and (r["unique_positions"], r["pair_slots"]) == tokenize_draws(r["image_id"], r["caption_tokens"])
                  for r in info["rows"]), "Invalid completed score slots")
        n = sum(len(r["unique_positions"]) for r in info["rows"])
        for filename, shape in (("anchors.npy",(len(current),2,8,25)), ("singletons.npy",(n,8,25))):
            matrix = store.array(chunk_ref,filename,"<f8",shape)
            check(not matrix[..., ~heads.valid].any(), "Unestimable score entries differ from zero")
        eligible.extend(r["eligible"] for r in info["rows"])
        chunks.append(chunk_ref)
        print(f"{model}: {min(start+128,len(keys))}/{len(keys)}",flush=True)
    return save(store,"p3_scores",dict(lock=ref,model=model,chunks=chunks,eligible=eligible,
                                      valid=heads.valid.tolist()),[ref,*chunks])


def confirm_targets(store, plan):
    targets = {}
    for r in store.rows(plan["dataset"], "targets.jsonl"):
        if r["split"] == "CONFIRM":
            row = TargetRecord(r["image_id"], r["split"], tuple(r["values"]))
            check(row.image_id not in targets, "Duplicate confirmation target")
            targets[row.image_id] = row.values
    check(set(targets) == set(plan["ids"]), "Confirmation target coverage differs")
    return targets


def score_release(store, ref, score_ref, model, n):
    report = store.json(score_ref, "body.json", "p3_scores")
    chunks = report["chunks"]
    check(model in MODELS and report["lock"] == ref and report["model"] == model
          and len(chunks) == (n + 31)//32 and len(chunks) == len({r["path"] for r in chunks})
          and len(report["eligible"]) == n*len(LANGUAGES)
          and all(type(flag) is bool for flag in report["eligible"])
          and store.marker(score_ref, "p3_scores")[2]["upstream_artifacts"] == [ref,*chunks],
          "Invalid score release or eligibility inventory")
    return report


def cohort(store, ref, plan, scores):
    check(set(scores)==set(MODELS),"Need the three verified eligibility inventories")
    eligible = np.ones(len(plan["ids"]), dtype=bool)
    for model in MODELS:
        report=score_release(store,ref,scores[model],model,len(eligible))
        eligible &= np.asarray(report["eligible"],dtype=bool).reshape(len(eligible),4).all(axis=1)
    indices = np.flatnonzero(eligible).tolist()
    targets = confirm_targets(store, plan)
    support = summarize_scope(dict(plan,screen_ids=plan["ids"]),targets,indices)
    return save(store,"p3_cohort",dict(lock=ref,scores=scores,indices=indices,support=support),
                [ref,*(scores[m] for m in MODELS)])


def bound(row):
    finite=row[1:][np.isfinite(row[1:])]
    low=float(np.quantile(finite,ALPHA,method="linear")) if len(finite)>=MIN_VALID and np.isfinite(row[0]) else None
    return dict(estimate(row),lower_adjusted=low,passed=low is not None and low>MARGIN)


def analyze(store, ref, plan, score_ref, cohort_ref):
    report=store.json(score_ref,"body.json","p3_scores")
    match=store.json(cohort_ref,"body.json","p3_cohort") if cohort_ref else None
    model=report["model"]
    score_release(store,ref,score_ref,model,len(plan["ids"]))
    check(report["lock"]==ref and (match is None or
          (match["lock"]==ref and match["scores"][model]==score_ref)), "Analysis lineage differs")
    ids=plan["ids"]
    expected=[(i,l) for i in ids for l in LANGUAGES]
    valid = np.asarray(report["valid"])
    check(valid.dtype == bool and valid.shape == (8,25), "Wrong estimability mask")
    records = {(r["image_id"],r["language"]):r["caption_id"]
               for r in store.rows(plan["dataset"],"records.jsonl") if r["split"]=="CONFIRM"}
    check(set(records) == set(expected), "Wrong caption inventory")
    anchors=np.full((len(CELLS),len(ids),25),np.nan)
    tokens={}
    offset=0
    for chunk in report["chunks"]:
        body=store.json(chunk,"body.json","p3_chunk")
        rows=body["rows"]
        check(body["model"]==model and store.marker(chunk,"p3_chunk")[2]["upstream_artifacts"]
              ==[ref,plan["ready"][model]],"Wrong numeric parents")
        main=store.array(chunk,"anchors.npy","<f8",(len(rows),2,8,25))
        single=store.array(chunk,"singletons.npy","<f8",(sum(len(r["unique_positions"]) for r in rows),8,25))
        check(not main[...,~valid].any() and not single[...,~valid].any(), "Wrong numeric masks")
        for j,r in enumerate(rows):
            key=(r["image_id"],r["language"])
            check(offset<len(expected) and key==expected[offset] and r["caption_id"]==records[key]
                  and r["eligible"]==report["eligible"][offset]
                  and (r["unique_positions"],r["pair_slots"])==tokenize_draws(key[0],r["caption_tokens"]),
                  "Wrong numeric row or slots")
            n=len(r["unique_positions"])
            tokens[key]=(single[:n],np.asarray(r["pair_slots"],dtype=np.intp))
            single=single[n:]
            for index,(head,pool,source,target) in enumerate(CELLS):
                if target==key[1]:
                    anchors[index,offset//4]=main[j,("last_caption","caption_mean").index(pool),
                                                   HEAD_ORDER.index((head,source))]
            offset+=1
    check(offset==len(expected) and np.isfinite(anchors).all(),"Incomplete numeric coverage")
    targets = confirm_targets(store, plan)
    p=dict(plan,screen_ids=ids)
    scopes={"full_anchor":summarize_scope(p,targets,list(range(len(ids))))}
    if match:
        matched=summarize_scope(p,targets,match["indices"])
        check(matched == match["support"], "Cohort support changed")
        scopes.update(shared_matched=matched)
    mass=bootstrap(store,ref,plan)
    scorer=RankScorer(p,targets,scopes,mass)
    size=scorer.size
    cube={}
    for axis,(head,pool,s,t) in enumerate(CELLS):
        h=HEAD_ORDER.index((head,s))
        cube[head,pool,s,t]=sum((scorer.auc(anchors[axis,:,k],k,["full_anchor"],valid[h,k])["full_anchor"]
                                 for k in scorer.primary),np.zeros(size))/len(scorer.primary)
    def anchor_view(routes):
        panels={}
        for head in ("last_caption","caption_mean"):
            for pool in ("last_caption","caption_mean"):
                panels[head,pool]=np.stack((np.mean([cube[head,pool,s,t] for s,t in routes],axis=0),
                                          np.mean([cube[head,pool,t,t] for _,t in routes],axis=0)))
        l,m="last_caption","caption_mean"
        last=panels[l,m]-panels[l,l]
        inter=last-(panels[m,m]-panels[m,l])
        return panels,last,inter
    _,last,inter=anchor_view(ROUTES)
    common=np.isfinite(inter).all(axis=0)
    comp={"H1":bound(last[0]),"H2_transfer":bound(np.where(common,-inter[0],np.nan)),
          "H2_gap":bound(np.where(common,inter[0]-inter[1],np.nan))}
    if scopes["full_anchor"]["primary_status"]!="supported":
        for row in comp.values():
            row.update(passed=False, lower_adjusted=None)
    h3=None
    if match and matched["primary_status"]=="supported":
        # Capture the paired vectors through the existing token computation.
        h3=heldout_tokens(scorer,tokens,valid)
        comp["H3"]=h3["primary"]
    companions={}
    for name in ("all",*LANGUAGES):
        panels,forward,interaction=anchor_view([r for r in ROUTES if name=="all" or r[1]==name])
        m,l="caption_mean","last_caption"
        reverse=panels[m,l]-panels[m,m]
        companions[name]=dict(
            cells={"|".join(k):dict(transfer=estimate(a[0]),diagonal=estimate(a[1]),
                                    gap=estimate(a[1]-a[0])) for k,a in panels.items()},
            last_head_mean_minus_last=paired_summary(forward),
            mean_head_last_minus_mean=paired_summary(reverse),
            last_minus_mean_head_interaction=paired_summary(interaction),
        )
    return save(store,"p3_analysis",dict(lock=ref,model=model,scores=score_ref,cohort=cohort_ref,
                primary=comp,companions=companions,h3=h3,support=scopes),
                [ref,score_ref]+([cohort_ref] if cohort_ref else []))


def paired_summary(a):
    return dict(transfer=estimate(a[0]), diagonal=estimate(a[1]), gap_reduction=estimate(a[0]-a[1]))


def heldout_tokens(scorer,tokens,valid):
    from src.postlim.p1b_stage4 import token_views
    p=scorer.plan
    scope="shared_matched"
    result={}
    primary=None
    for pool in ("last_caption","caption_mean"):
        routes={}
        for t in LANGUAGES:
            for s in LANGUAGES:
                h=HEAD_ORDER.index((pool,s))
                views=token_views(tokens,p["screen_ids"],scorer.scopes[scope]["screen_indices"],
                                  h,t,p["design"]["token_draws"])
                total=np.zeros((2,scorer.size))
                for k in scorer.primary:
                    memo={}
                    for draw in views:
                        for j,(later,mean) in enumerate(((1,2),(4,5))):
                            estimates=[]
                            for pos in (later,mean):
                                v=draw[pos,:,k]
                                key=v.tobytes()
                                if key not in memo:
                                    memo[key]=scorer.auc(v,k,[scope],valid[h,k])[scope]
                                estimates.append(memo[key])
                            total[j]+=estimates[1]-estimates[0]
                routes[s,t]=total/(len(scorer.primary)*len(views))
                print(f"Calculated H3 route {pool} {s} to {t}", flush=True)
        result[pool]={}
        for lang in ("all",*LANGUAGES):
            selected=[(s,t) for s,t in ROUTES if lang in ("all",t)]
            tr=np.mean([routes[r] for r in selected],axis=0)
            dg=np.mean([routes[t,t] for _,t in selected],axis=0)
            result[pool][lang]={e:{label:estimate(val) for label,val in
                                   zip(("early","late","average"),(*a,a.mean(axis=0)))}
                                for e,a in (("transfer",tr),("diagonal",dg),("gap_reduction",tr-dg))}
            if pool=="last_caption" and lang=="all":
                primary=bound(tr.mean(axis=0))
    return dict(primary=primary,companions=result)


def synthesize(store,ref,analyses,blocked):
    check(set(analyses)|set(blocked)==set(MODELS) and not set(analyses)&set(blocked)
          and all(isinstance(v,str) and v.strip() for v in blocked.values()),"Incomplete synthesis inventory")
    reports={}
    cohort_ref=None
    for model,analysis in analyses.items():
        r=store.json(analysis,"body.json","p3_analysis")
        check(r["lock"]==ref and r["model"]==model,"Wrong model analysis")
        cohort = r["cohort"]
        upstream = [ref,r["scores"]]+([cohort] if cohort else [])
        check(store.marker(analysis,"p3_analysis")[2]["upstream_artifacts"] == upstream,
              "Wrong analysis parents")
        if cohort is not None:
            check(cohort_ref is None or cohort_ref==cohort,"Different H3 cohort references")
            cohort_ref = cohort
            c = store.json(cohort,"body.json","p3_cohort")
            check(c["lock"]==ref and c["scores"][model]==r["scores"],"Wrong H3 lineage")
        reports[model]=r["primary"]
    check(bool(blocked) or all(store.json(a,"body.json","p3_analysis")["cohort"] is not None
                               for a in analyses.values()),"Use the shared cohort in all complete model reports")
    families={"H1":["H1"],"H2":["H2_transfer","H2_gap"],"H3":["H3"]}
    result={}
    for family,keys in families.items():
        rows=[reports.get(model,{}).get(key) for model in MODELS for key in keys]
        result[family]=("confirmed" if all(r and r["passed"] for r in rows) else
                        "unresolved" if any(not r or r["lower_adjusted"] is None for r in rows) else
                        "did_not_meet_threshold")
    print(json.dumps(result),flush=True)
    lines = ["# Phase 3 held-out decisions", "", "Original SCREEN positive absolute interaction gate failed in all three models.", ""]
    lines.extend(f"- {family} — {status}" for family,status in result.items())
    lines.extend(f"- {model} — blocked. {reason}" for model,reason in blocked.items())
    lines.extend(["", "| Model | Component | Estimate | Adjusted lower | Valid draws | Pass |",
                  "|---|---|---:|---:|---:|---|"])
    for model, rows in reports.items():
        for name,row in rows.items():
            lines.append(f"| {model} | {name} | {row['estimate']} | {row['lower_adjusted']} | {row['valid_draws']} | {row['passed']} |")
    markdown="\n".join(lines)+"\n"
    print(markdown, flush=True)
    return save(store,"p3_synthesis",dict(lock=ref,analyses=analyses,blocked=blocked,cohort=cohort_ref,
                original_screen_gate="failed_all_three",decisions=result,primary=reports),
                [ref,*(analyses[m] for m in MODELS if m in analyses)],
                {"decision_register.md": markdown.encode("utf-8")})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-root",required=True)
    parser.add_argument("task",choices=("lock","verify","extract","cohort","analyze","synthesize"))
    parser.add_argument("--settings",type=json.loads,default={})
    args=parser.parse_args()
    s=args.settings
    store=Store(phase1_root(args.phase1_root),read(ROOT/"configs/protocol.json"))
    if args.task=="lock":
        output=lock(store)
    else:
        ref=s["lock"]
        plan=bind(store,ref)
        if args.task=="verify":
            verify_lock(store,ref,plan)
            return
        if args.task=="extract":
            output=extract(store,ref,plan,s["model"],s["approved_hash"])
        elif args.task=="cohort":
            output=cohort(store,ref,plan,s["scores"])
        elif args.task=="analyze":
            output=analyze(store,ref,plan,s["score"],s.get("cohort"))
        else:
            output=synthesize(store,ref,s["analyses"],s.get("blocked",{}))
    print("P3_"+args.task.upper()+" =",json.dumps(output),flush=True)


if __name__=="__main__":
    main()
