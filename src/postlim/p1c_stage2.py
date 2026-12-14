"""Part C CPU endpoint reconciliation and matched-pair analysis."""
import argparse
import json
from pathlib import Path
import numpy as np

from src.common.contracts import ContractError, LANGUAGES, fingerprint
from src.common.storage import file_sha256, phase1_root
from src.postlim.aya_setup import read
from src.postlim.p1b_stage1 import MODELS, POOLS, check
from src.postlim.p1b_stage2 import CELLS, HEAD_ORDER, emit
from src.postlim.p1b_stage4 import MATCHED, ROUTES, RankScorer, bind, estimate, read_scores, token_views, verdict
from src.postlim.p1c_stage1 import PLAN_KIND, READY, publish_once
from src.stage3.artifacts import Store
from src.stage4.metrics import bootstrap_counts

ROOT = Path(__file__).resolve().parents[2]
KIND = "p1c_screen_stage2"
ALL_ROUTES = tuple((s,t) for t in LANGUAGES for s in LANGUAGES)


def anchor_metrics(scorer, anchors, valid):
    scopes = tuple(scorer.scopes)
    values = {s: {} for s in scopes}
    for cell, logits in zip(CELLS, anchors):
        h = HEAD_ORDER.index((cell[0], cell[2]))
        for scope in scopes:
            values[scope][cell] = np.zeros(scorer.size)
        for k in scorer.primary:
            for scope, auc in scorer.auc(logits[:, k], k, scopes, valid[h,k]).items():
                values[scope][cell] += auc / len(scorer.primary)
    reports = {}
    for scope, cells in values.items():
        views = {}
        for target in ("all", *LANGUAGES):
            routes = [(s,t) for s,t in ROUTES if target in ("all",t)]
            panels, gains = {}, {}
            for head in POOLS:
                arms = []
                for pool in POOLS:
                    transfer = np.mean([cells[head,pool,s,t] for s,t in routes], axis=0)
                    diagonal = np.mean([cells[head,pool,t,t] for _,t in routes], axis=0)
                    arms.append(np.stack((transfer, diagonal)))
                    panels[f"{head}|{pool}"] = dict(transfer=estimate(transfer), diagonal=estimate(diagonal),
                                                   gap=estimate(diagonal-transfer))
                gains[head] = arms[1]-arms[0]
            interaction = gains[POOLS[0]]-gains[POOLS[1]]
            support = scorer.scopes[scope]["primary_status"]
            design = scorer.plan["design"]
            changes = {k: estimate(v) for k,v in zip(("transfer","diagonal","gap_reduction"),
                       (*interaction, interaction[0]-interaction[1]))}
            last_gain = estimate(gains[POOLS[0]][0])
            views[target] = {"panels":panels,"interaction":changes,"last_head_gain":last_gain,
                             "original_gate": verdict(last_gain,design,support)==
                             verdict(changes["transfer"],design,support)=="consequential_positive",
                             "interaction_status":{k:verdict(v,design,support,signed=True) for k,v in changes.items()}}
        reports[scope] = {"views":views, "routes":{"|".join(k):estimate(v) for k,v in cells.items()}}
    return reports


def token_metrics(scorer, tokens, valid):
    design = scorer.plan["design"]
    names = ("early","late","average")
    eligible = scorer.scopes["model_matched"]["screen_indices"]
    reports = {}
    for pool in POOLS:
        routes = {scope:{} for scope in MATCHED}
        for source,target in ALL_ROUTES:
            h = HEAD_ORDER.index((pool,source))
            views = token_views(tokens,scorer.plan["screen_ids"],eligible,h,target,design["token_draws"])
            totals = {scope:np.zeros((2,scorer.size)) for scope in MATCHED}
            for k in scorer.primary:
                cache = {}
                for draw in views:
                    for half,(later,mean) in enumerate(((1,2),(4,5))):
                        results = []
                        for pos in (later,mean):
                            vector = draw[pos,:,k]
                            key = vector.tobytes()
                            if key not in cache:
                                cache[key] = scorer.auc(vector,k,MATCHED,valid[h,k])
                            results.append(cache[key])
                        for scope in MATCHED:
                            totals[scope][half] += results[1][scope]-results[0][scope]
            for scope,total in totals.items():
                total /= len(scorer.primary)*design["token_draws"]
                routes[scope][source,target] = np.vstack((total,total.mean(0)))
            emit("p1c_token_route_done", pool=pool, source=source, target=target)
        reports[pool] = {}
        for scope,values in routes.items():
            views = {}
            for lang in ("all", *LANGUAGES):
                chosen = [(s,t) for s,t in ROUTES if lang in ("all",t)]
                transfer = np.mean([values[s,t] for s,t in chosen],axis=0)
                diagonal = np.mean([values[t,t] for _,t in chosen],axis=0)
                stats = {metric:{k:estimate(v) for k,v in zip(names,array)} for metric,array in
                         (("transfer",transfer),("diagonal",diagonal),("gap_reduction",transfer-diagonal))}
                views[lang] = {**stats,"status":{metric:{k:verdict(v,design,scorer.scopes[scope]["primary_status"],
                                       signed=True) for k,v in rows.items()} for metric,rows in stats.items()}}
            reports[pool][scope] = {"views":views,"routes":{f"{s}|{t}":{k:estimate(v) for k,v in zip(names,x)}
                                                             for (s,t),x in values.items()}}
    return reports


def precursor(store, audit, model, ids, categories, anchors, valid, ready, release, report):
    if audit["status"] != "ready":
        return audit
    if model == "aya":
        return {"status":"passed","comparison":"Part B anchor reproduction"}
    e30 = store.json(audit["precursors"]["E30"],"body.json","phase2_analysis_block")
    reused = {tuple(r["cell"]):r["reference"] for r in release["route_map"] if r["kind"]=="stage4"}
    for arm, refs in e30["matched_block_refs"].items():
        pool = POOLS[0] if arm=="last_on_last" else POOLS[1]
        for target, ref in refs.items():
            check(all(reused.get((pool,pool,s,target))==ref for s in LANGUAGES),
                  f"E30 matched score reference differs for {arm}/{target}")
    largest = 0.
    for arm,refs in e30["crossed_block_refs"].items():
        for target,ref in refs.items():
            kind = "phase2_prediction_block"
            b = store.json(ref,"body.json",kind)
            check(b["model"]==model and b["arm"]==arm and b["target_language"]==target
                  and b["split"]=="SCREEN" and b["confirm_excluded"] is True
                  and b["condition"]=="image_caption" and b["midpoint_depth"]==ready["depth"]
                  and b["category_order"]==categories and b["source_languages"]==list(LANGUAGES)
                  and b["image_ids_sha256"]==fingerprint(ids),f"E30 provenance differs for {arm}/{target}")
            hp,ep = (POOLS if arm=="head_last_on_mean" else tuple(reversed(POOLS)))
            check((b["head_pooling"],b["feature_pooling"])==(hp,ep),"Wrong E30 crossed pools")
            a = store.array(ref,"logits.npy","<f8",(4,len(ids),25))
            mask = store.array(ref,"estimable.npy","|b1",(4,25))
            for j,s in enumerate(LANGUAGES):
                route = b["routes"][j]
                head = ready["heads"][hp][s]
                check(route["source_language"]==s and route["source_candidate_ref"]==head["candidate"]
                      and route["source_statistics_ref"]==head["scaler"],"E30 head/scaler lineage differs")
                check(np.array_equal(mask[j],valid[HEAD_ORDER.index((hp,s))]),"E30 mask differs")
                error = float(np.max(np.abs(a[j]-anchors[CELLS.index((hp,ep,s,target))])))
                largest = max(largest,error)
                check(error <= 1e-9,f"E30 score parity failed for {arm}/{s}/{target}: {error}")
    old = e30["contrasts"]["interaction"]["metrics"]["auroc"]["gap_reduction"]["primary_macro"]["value"]
    current = report["full_anchor"]["views"]["all"]["interaction"]["gap_reduction"]["estimate"]
    check(old is not None and current is not None and abs(old-current)<=1e-9,"E30 full-scope gap interaction differs")
    return {"status":"passed","crossed_max_abs_delta":largest,"e30_full_gap_interaction":old,
            "precursors":audit["precursors"]}


def run(root, protocol, model, ready_ref):
    store = Store(root,protocol)
    receipt = store.json(ready_ref,"body.json",READY)
    plan_ref = receipt["plan"]
    p = store.json(plan_ref,"body.json",PLAN_KIND)
    check(receipt["schema"]=="p1c.model_readiness.v1" and receipt["model"]==model
          and receipt["token_analysis"]["status"]=="ready" and receipt["confirm_excluded"] is True
          and p["schema"]=="p1c.screen_protocol.v1" and p["score_split"]=="SCREEN"
          and p["confirm_excluded"] is True and p["part_b_scores"][model]==receipt["screen_scores"]
          and p["part_b_readiness"][model]==receipt["part_b_model_readiness"],"Wrong Part C lineage")
    lock,plan,targets,scopes,ready,release = bind(store,p["part_b_cohorts"],model)
    check(lock["plan"]==p["part_b_plan"] and lock["identity"]==p["scope_lock"]
          and plan["bootstrap"]==p["bootstrap"] and plan["screen_ids"]==p["screen_ids"]
          and plan["design"]==p["frozen_part_b_rules"] and ready["heads"]==receipt["heads"],"Protocol or heads changed")
    context = {"plan":plan_ref,"readiness":ready_ref,"model":model,"scores":receipt["screen_scores"],
               "implementation_sha256":file_sha256(Path(__file__)),"confirm_excluded":True}
    namespace = f"results/postlim/p1c/stage2/{model}/{fingerprint(context)}"
    found = list((root/namespace/"report").glob("*/*/_COMPLETE.json"))
    check(len(found)<=1,"Conflicting completed Stage 2 reports")
    if found:
        prior=store.ref(found[0])
        saved=store.json(prior,"body.json",KIND)
        check(all(saved[k]==v for k,v in context.items()),"Resume identity changed")
        return prior,saved
    anchors,tokens,valid = read_scores(store,plan,ready,release,scopes)
    draws = store.array(plan["bootstrap"]["artifact"],"bootstrap.npy","<i8",
                       (plan["design"]["bootstrap_draws"],len(targets)))
    scorer = RankScorer(plan,targets,scopes,bootstrap_counts(draws,len(targets)))
    anchor = anchor_metrics(scorer,anchors,valid)
    try:
        old = store.json(p["part_b_analyses"][model],"body.json","p1b_screen_analysis")
        for scope in scopes:
            for lang,current in anchor[scope]["views"].items():
                reference=old["anchor"][scope]["by_pool"][lang]
                for cell,panel in current["panels"].items():
                    for k,legacy in (("transfer","absolute_transfer"),("diagonal","receiving_diagonal"),("gap","gap")):
                        a,b=panel[k],reference[cell][legacy]
                        check(a["valid_draws"]==b["valid_draws"] and all(
                              (a[m] is None and b[m] is None) or (a[m] is not None and b[m] is not None
                              and abs(a[m]-b[m])<=1e-12) for m in ("estimate","lower","upper")),
                              f"Part B anchor differs for {scope}/{lang}/{cell}/{k}")
        audit = precursor(store,receipt["endpoint_audit"],model,plan["screen_ids"],plan["categories"],
                          anchors,valid,ready,release,anchor)
    except (ContractError,OSError,ValueError,KeyError,TypeError) as exc:
        audit={"status":"blocked","reason":str(exc)}
    emit("p1c_endpoint_audit",model=model,**audit)
    body = dict(context,schema="p1c.screen_stage2.v1",endpoint_audit=audit,anchor=anchor,
                support=scopes,token_analysis=token_metrics(scorer,tokens,valid),
                four_token_status="awaiting_decision")
    parents=[plan_ref,ready_ref,receipt["screen_scores"],p["part_b_analyses"][model],
             *receipt["endpoint_audit"].get("precursors",{}).values()]
    ref=publish_once(store,namespace+"/report",KIND,body,parents)
    return ref,body


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-root",required=True)
    parser.add_argument("--model",choices=MODELS,required=True)
    parser.add_argument("--readiness",type=json.loads,required=True)
    args=parser.parse_args()
    ref,body=run(phase1_root(args.phase1_root),read(ROOT/"configs/protocol.json"),args.model,args.readiness)
    match=body["anchor"]["shared_matched"]["views"]["all"]
    tokens=body["token_analysis"][POOLS[0]]["shared_matched"]["views"]["all"]
    emit("p1c_stage2_summary",model=args.model,endpoint_audit=body["endpoint_audit"],
         interaction=match["interaction"],later_token= tokens)
    print("P1C_STAGE2 =",json.dumps(ref),flush=True)


if __name__=="__main__":
    main()
