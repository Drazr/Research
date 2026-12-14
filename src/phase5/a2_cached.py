
"""Score-only A2 panels using accepted E02, E03, E23 and E46 artifacts."""
from itertools import product
import hashlib

import numpy as np
from scipy.special import expit

from src.phase3 import run_e46
from src.phase3.gpu_plan import load_phase3_gpu_plan
from src.phase3.run_e23 import compute_e23_pair_shifts
from src.stage2.schema import check, plain
from src.stage4.analysis import analysis_units, load_analysis_block

from .a2_common import average, contrast, interval
from .contracts import GATES, LANGUAGES


def analysis_rows(ctx, uid, comparison):
    units = analysis_units(ctx.stage4)
    ref = plain(ctx.binding.stage4_release["analyses"][uid])
    ctx.inputs.append(ref)
    block = load_analysis_block(ctx.stage4, ref, units=units)
    for record in block["rows"]:
        comp = units[uid]["comparisons"][record["comparison_id"]]
        if record["category"] == "primary_macro" and record["statistic"] == "auroc" and comp["kind"] == comparison:
            yield record, comp


def directional_panel(values):
    detail = {t: average([values[s, t] for s in LANGUAGES[1:] if s != t]) - values["en", t]
              for t in LANGUAGES[1:]}
    return average(list(detail.values())), {t: interval(v) for t, v in detail.items()}


def modality(ctx):
    gate = GATES["dir2"]
    gids = {cond: {l: ctx.gid(cond, ctx.depth, "last_caption", l) for l in LANGUAGES}
            for cond in ("image_caption", "caption_only")}
    joined, all_auth = {}, {}
    for src, tgt in product(LANGUAGES, repeat=2):
        scores = [ctx.accepted(g[src], g[tgt]) for g in gids.values()]
        all_auth[src, tgt] = scores[0]
        joined[src, tgt] = ctx.macro(*scores[0])-ctx.macro(*scores[1])

    parity = []
    for row, comp in analysis_rows(ctx, f"E02/{ctx.model}/{ctx.depth}", "input_delta"):
        item = comp["inputs"][0]
        block = ctx.stage4["blocks"][item["block_id"]]
        route, = [r for r in block["routes"] if r["route_id"] == item["route_id"]]
        key = tuple(ctx.fit["groups"][gid]["language"] for gid in (route["source_group"], block["target_group"]))
        value = joined[key][0]
        if np.isfinite(value):
            parity.append(abs(row["value"] - value))
    check(len(parity) == len(joined) and max(parity) <= 1e-12, "E02 input delta replay differs")
    ctx.parity["E02_input_delta"] = max(parity)
    lexical = {}
    for row, comp in analysis_rows(ctx, "E03/e03/shared", "absolute"):
        block = ctx.stage4["blocks"][comp["inputs"][0]["block_id"]]
        recipe = ctx.fit["groups"][block["target_group"]]["recipe"]["family"]
        lexical[f"{comp['view']}/{recipe}"] = row["value"]

    lane = ctx.lane["value"]["e23"]
    e23ref = lane["analysis"]
    e23 = ctx.store.json(e23ref, "body.json")
    raw = lane["raw_lineage"]["predictions_ref"]
    meta = ctx.store.json(raw, "body.json")
    check(meta["source_languages"] == list(LANGUAGES) and meta["split"] == "SCREEN"
          and meta["model"] == ctx.model and meta["plan"] == e23["plan"]
          and meta["confirm_excluded"] is True and meta["midpoint_depth"] == ctx.depth, "Wrong E23 prediction axes")
    ctx.inputs.extend([e23ref, raw, meta["plan"]])
    pairs = load_phase3_gpu_plan(ctx.store.root, ctx.store.protocol, meta["plan"], bind=False)["e23_plan"]
    ids = {iid: i for i, iid in enumerate(ctx.common["ids"]["SCREEN"])}
    raw_rows = ctx.store.payload(raw, "rows.jsonl")
    check(hashlib.sha256(raw_rows).hexdigest() == meta["rows_sha256"], "Wrong E23 row fingerprint")
    swaprows = ctx.store.rows(raw)
    order = {}
    for i, r in enumerate(swaprows):
        key = (r["shown_image_id"], r["caption_owner_image_id"], r["language"])
        check(r["split"] == "SCREEN" and r["global_row_index"] == i and key not in order
              and key[0] in ids and key[1] in ids, "Wrong E23 row identity")
        order[key] = i
    cats = list(ctx.stage4["categories"])
    check(meta["category_order"] == cats, "Wrong E23 category axis")
    swaps = ctx.store.array(raw, "last_caption_logits.npy", "<f8", (4, len(order), len(cats)))
    swap_ok = ctx.store.array(raw, "last_caption_estimable.npy", "|b1", (4, len(cats)))
    e23_values, comparisons = {}, []
    for source, target in product(LANGUAGES, repeat=2):
        source_idx = LANGUAGES.index(source)
        z, valid = all_auth[source, target]
        check(np.array_equal(valid, swap_ok[source_idx]), "E23 estimability differs")
        panels = []
        for k in ctx.primary:
            cohort = pairs["per_category"][cats[k]]
            pos = [p["positive_image_id"] for p in cohort["pairs"]]
            neg = [p["negative_image_id"] for p in cohort["pairs"]]
            pp, nn = [ids[p] for p in pos], [ids[n] for n in neg]
            check(ctx.known[pp,k].all() and ctx.known[nn,k].all() and (ctx.y[pp,k] == 1).all()
                  and (ctx.y[nn,k] == 0).all(), "E23 label/mask mismatch")
            if len(pos) < GATES["class_min"] or not valid[k]:
                panels.append(np.full(len(ctx.counts), np.nan))
                continue
            swpos = [order[p, n, target] for p,n in zip(pos,neg)]
            swneg = [order[n, p, target] for p,n in zip(pos,neg)]
            shifts = compute_e23_pair_shifts(expit(z[pp,k]), expit(z[nn,k]),
                expit(swaps[source_idx,swpos,k]), expit(swaps[source_idx,swneg,k]))["signed_shift_toward_shown_image"]
            weights = .5*(ctx.counts[:,pp]+ctx.counts[:,nn])
            counts = weights.sum(1)
            panels.append(np.divide(weights@shifts, counts, out=np.full(len(counts),np.nan), where=counts>0))
        e23_values[source,target] = average(panels)
        published = e23["poolings_summary"]["last_caption"]["per_route"][f"{source}->{target}"]
        known = published["metrics"]["signed_shift_toward_shown_image"]["fixed_primary_macro"]["value"]
        if np.isfinite(e23_values[source,target][0]):
            comparisons.append(abs(e23_values[source,target][0]-known))
    check(not comparisons or max(comparisons) <= 1e-12, "E23 swap replay differs")
    ctx.parity["E23_fixed_primary"] = {"routes_checked":len(comparisons), "max":max(comparisons,default=None)}
    e02, e02_detail = directional_panel(joined)
    signed, signed_detail = directional_panel(e23_values)
    return {"e02_image_gain": contrast(e02,gate["e02_auroc"]),
            "e23_signed_shift":contrast(signed,gate["e23_score_shift"])}, {
                "e02_by_context":e02_detail,"e23_by_context":signed_detail,"e03_context_auc":lexical,
                "e23_pairs_per_category":{cat:len(pairs["per_category"][cat]["pairs"]) for cat in ctx.common["categories"]}}, {}


def flip_excess(before, after, counts):
    d = after.astype(np.int8)-before.astype(np.int8)
    flips = ((d != 0).sum(0)).tolist()
    support = [{"flips":int(f), "nonflips":len(d)-int(f)} for f in flips]
    if min(min(r.values()) for r in support) < GATES["dir5"]["minimum_flips_and_nonflips"]:
        return np.full(len(counts),np.nan),support
    n = counts.sum(1)
    joint = np.zeros(len(n))
    for sign in (-1,1):
        selected = d == sign
        marginals = counts @ selected
        joint += np.divide(counts@selected.all(1), n, out=np.full(len(n),np.nan), where=n>0)
        product_rates = np.divide(marginals[:,0]*marginals[:,1], n*n, out=np.full(len(n), np.nan), where=n>0)
        joint -= product_rates
    return joint,support


def concordance(ctx):
    binding = ctx.lane["value"]
    refs = binding["e46"]

    def get(ref, kind):
        _, directory, marker = ctx.store.marker(ref,kind)
        ctx.inputs.append(ref)
        return directory,marker

    plan = ctx.store.json(refs["plan"], "body.json", "phase3_e46_plan")
    audit = ctx.store.rows(binding["audit"], "draw_resolutions.jsonl")
    ctx.inputs += [binding["audit"],refs["plan"],refs[ctx.model]]
    check(plan["screen_ids"] == ctx.common["ids"]["SCREEN"] and plan["confirm_excluded"] is True,
          "E46 SCREEN identity differs")
    targets = {i: ctx.fit["targets"][i]["values"] for i in plan["screen_ids"]}
    stage4 = plain(ctx.stage4)
    cohorts, mapping = run_e46.bind_cohorts(plan["screen_ids"], plan["categories"],
                                          stage4["primary"], targets, audit)
    check(cohorts == plan["cohorts"], "E46 cohort replay differs")
    saved = ctx.store.json(refs[ctx.model],"body.json","phase3_e46_analysis")
    strata = {(r["pooling"],tuple(r["target_pair"]),r["draw"],r["source"],r["category"]):r["metrics"]
              for r in saved["strata"]}
    positions = {iid:j for j,iid in enumerate(plan["screen_ids"])}
    summaries, collected, differences = {}, {}, []
    for pool in run_e46.POOLINGS:
        views, validity = {}, {}
        for l in run_e46.TARGETS:
            views[l],validity[l],_ = run_e46.load_views(get,plan,stage4,mapping,ctx.model,pool,l)
        table, gains = {}, []
        for cohort in cohorts:
            pair = tuple(cohort["targets"])
            a,b = pair
            draw = cohort["draw"]
            for cat in plan["panel"]:
                k = plan["categories"].index(cat)
                rows = [positions[i] for i in cohort["image_ids"] if targets[i][k] is not None]
                srcs = [LANGUAGES.index(s) for s in cohort["sources"]]
                samples = np.stack([np.column_stack([views[t][j][s,rows,k] for t,j in
                          ((a,0),(a,draw),(b,0),(b,draw))]) for s in srcs],axis=2)
                check(validity[a][srcs,k].all() and validity[b][srcs,k].all(), "Missing E46 head")
                for i,src in enumerate(cohort["sources"]):
                    y = ctx.y[rows,k].astype(bool)
                    metrics,_ = run_e46.measure(samples[:,:,i], y, ctx.counts[:,rows])
                    ref = strata[pool,pair,draw,src,cat]
                    differences.extend(abs(metrics[key][0]-ref[key]) for key in
                                       ("disagreement_within","disagreement_between","gap","error"))
                edges = {key: flip_excess(samples[:,x]>=0,samples[:,y]>=0,ctx.counts[:,rows])
                         for key,(x,y) in run_e46.EDGES.items()}
                within = average([edges[k][0] for k in ("within_a","within_b")])
                between = average([edges[k][0] for k in ("between_0","between_k")])
                gains.append(between-within)
                table[f"{a}-{b}/{draw}/{cat}"] = {
                    "within":interval(within),"between":interval(between),
                    "edges":{k:{"excess":interval(v),"head_support":s} for k,(v,s) in edges.items()}}
        summaries[pool] = table
        collected[pool] = average(gains)
    check(max(differences) <= 1e-12,"E46 frozen turnover replay differs")
    ctx.parity["E46"] = max(differences)
    return {"between_minus_within_excess":contrast(collected[plan["primary_pooling"]], GATES["dir5"]["concordance_excess"])}, {
        "poolings":summaries,"primary_pooling":plan["primary_pooling"]}, {}
