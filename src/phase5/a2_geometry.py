
"""E33 language directions and midpoint pooling residual interventions."""
from itertools import product
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from src.common.contracts import fingerprint
from src.phase3.cpu_plan import CERTIFIED_PHASE2_FOR_PHASE3_CPU
from src.stage2.schema import plain
from src.stage2.schema import check
from src.stage3.engine import statistics, transform
from src.stage4.plan import DEPTHS

from .a2_common import average, combined, contrast, interval, project, random_orthogonal_bases, residual_basis
from .contracts import GATES, LANGUAGES
from .prepare import emit


def e33(ctx):
    gate = GATES["dir2"]
    rank = gate["e33_rank"]
    panels, primary = {}, None
    for condition, depth, pool in product(("image_caption", "caption_only"), DEPTHS[ctx.model],
                                          ("last_caption", "caption_mean")):
        gids = {l: ctx.gid(condition, depth, pool, l) for l in LANGUAGES}
        x = np.concatenate([ctx.matrix(g, "FIT") for g in gids.values()])
        v = np.concatenate([ctx.matrix(g, "DEV-S") for g in gids.values()])
        y = np.repeat(LANGUAGES, len(x)//len(LANGUAGES))
        vy = np.repeat(LANGUAGES, len(v)//len(LANGUAGES))
        stats = statistics(x, np.ones(len(x)))
        scaled, dev = transform(x, stats), transform(v, stats)
        candidates = []
        for c in gate["e33_c_grid"]:
            probe = LogisticRegression(C=c, max_iter=5000, tol=1e-8, solver="lbfgs")
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                probe.fit(scaled, y)
            candidates.append((float(balanced_accuracy_score(vy, probe.predict(dev))), c, probe.coef_))
        score, c, coef = max(candidates, key=lambda row: (row[0], -row[1]))
        raw = (coef - coef.mean(0)) / stats["scale"]
        _, s, bands = np.linalg.svd(raw, full_matrices=False)
        check(s[rank-1] > s[0]*1e-12, "E33 raw language basis is rank deficient")
        basis = bands[:rank].T
        order = f"{condition}/{depth}/{pool}"
        overlaps = {}
        for lang, gid in gids.items():
            w, _, estimable, scale = ctx.head(gid)
            raw_head = w / scale["scale"]
            norm = np.linalg.norm(raw_head, axis=1)
            overlaps[lang] = {ctx.stage4["categories"][i]: float(np.linalg.norm(raw_head[i] @ basis)/norm[i])
                              for i in ctx.primary if estimable[i] and norm[i] > 0}
        panels[order] = dict(selected_C=c, dev_s_balanced_accuracy=score,
                             c_scores={str(t[1]): t[0] for t in candidates}, raw_head_overlap=overlaps)
        if (condition, depth, pool) == ("image_caption", ctx.depth, "last_caption"):
            controls = random_orthogonal_bases(x.shape[1], rank, seed_key=f"{ctx.model}|{order}")
            arms = {}
            for target, tgt in gids.items():
                screen = ctx.matrix(tgt, "SCREEN")
                projected = screen - project(screen-stats["mean"], basis)
                random_x = [screen - project(screen-stats["mean"], control) for control in controls]
                for source, src in gids.items():
                    if (source == "en") == (target == "en"):
                        continue
                    ctx.match(src, tgt, screen)
                    z, ok = ctx.score(src, projected)
                    observed = ctx.macro(z, ok)
                    random_auc = [ctx.macro(*ctx.score(src, a)) for a in random_x]
                    delta = observed-average(random_auc)
                    arms[source, target] = delta
                    panels[order][f"{source}->{target}"] = dict(control_gain=interval(delta),
                        each_control=[interval(observed-baseline) for baseline in random_auc])
            en_to = average([arms["en", l] for l in LANGUAGES[1:]])
            to_en = average([arms[l, "en"] for l in LANGUAGES[1:]])
            primary = contrast(en_to-to_en, gate["e33_rescue_asymmetry"])
        emit(event="p5_a2_e33_setting", setting=order, model=ctx.model)
    return {"language_projection": primary}, panels, {}


def dev_auc(ctx, gid, x, y, known):
    z, estimable = ctx.score(gid, x)
    return float(np.mean([roc_auc_score(y[known[:, i], i], z[known[:, i], i])
                          if estimable[i] and len(np.unique(y[known[:, i], i])) == 2 else np.nan
                          for i in ctx.primary]))


def crossed_e30(ctx, target, gid, arm, analysis):
    ref = plain(analysis["crossed_block_refs"][arm][target])
    ctx.inputs.append(ref)
    saved = ctx.store.json(ref, "body.json", "phase2_prediction_block")
    pred = next(iter(ctx.block(gid).values()))
    ids = [r["image_id"] for r in pred.rows]
    check(saved["experiment"] == "E30" and saved["model"] == ctx.model and saved["arm"] == arm
          and saved["target_language"] == target and saved["confirm_excluded"] is True
          and saved["image_ids_sha256"] == fingerprint(ids), "Wrong E30 pooling anchor")
    index = {value:i for i,value in enumerate(ids)}
    order = [index[i] for i in ctx.common["ids"]["SCREEN"]]
    cats = list(ctx.stage4["categories"])
    check(saved["category_order"] == cats and saved["source_languages"] == list(LANGUAGES),
          "Wrong E30 score axes")
    scores = ctx.store.array(ref, "logits.npy", "<f8", (len(LANGUAGES), len(ids), len(cats)))
    valid = ctx.store.array(ref, "estimable.npy", "|b1", (len(LANGUAGES), len(cats)))
    return {r["source_language"]:(scores[r["row_index"],order],valid[r["row_index"]])
            for r in saved["routes"]}


def pooling_subspace(ctx):
    gs = {p: {l: ctx.gid("image_caption", ctx.depth, p, l) for l in LANGUAGES}
          for p in ("last_caption", "caption_mean")}
    last, mean = gs.values()

    def pool_matrices(split):
        return {l: (ctx.matrix(last[l], split), ctx.matrix(mean[l], split)) for l in LANGUAGES}

    fit = pool_matrices("FIT")
    delta = np.concatenate([x.astype("f8")-y for x, y in fit.values()])
    gates = GATES["dir4"]
    bases = residual_basis(delta, max(gates["ranks"]))
    controls = {rank: random_orthogonal_bases(delta.shape[1], rank,
                seed_key=f"{ctx.model}|image_caption/midpoint/last_minus_mean") for rank in gates["ranks"]}
    dev = pool_matrices("DEV-S")
    y, known = ctx.labels("DEV-S")
    rank_scores = {}
    for rank in gates["ranks"]:
        gains = []
        for target, (x, ymean) in dev.items():
            residual = x.astype("f8")-ymean
            xr = x-project(residual, bases[:, :rank])
            xc = [x-project(residual, q) for q in controls[rank]]
            for source in LANGUAGES:
                if source != target:
                    h = mean[source]
                    gains.append(dev_auc(ctx,h,xr,y,known) - np.mean([dev_auc(ctx,h,z,y,known) for z in xc]))
        rank_scores[rank] = float(np.mean(gains))
    check(np.isfinite(list(rank_scores.values())).all(), "Unsupported DEV-S rank selection")
    rank = max(rank_scores, key=lambda r: (rank_scores[r], -r))
    e30_ref = plain(CERTIFIED_PHASE2_FOR_PHASE3_CPU["models"][ctx.model]["e30_analysis"])
    e30 = ctx.store.json(e30_ref,"body.json")
    check(e30["experiment"] == "E30" and e30["model"] == ctx.model,"Wrong E30 analysis")
    ctx.inputs.append(e30_ref)
    results, spread = {}, {}
    for target, (x, m) in pool_matrices("SCREEN").items():
        d = x.astype("f8")-m
        edit = project(d, bases[:, :rank])
        random_edits = [project(d, q) for q in controls[rank]]
        swap_m = crossed_e30(ctx,target,last[target],"head_mean_on_last",e30)
        swap_l = crossed_e30(ctx,target,mean[target],"head_last_on_mean",e30)
        for source in LANGUAGES:
            if source == target:
                continue
            gh, gl = mean[source], last[source]
            ctx.match(gh, mean[target], m)
            ctx.match(gl, last[target], x)
            for label,g,tab,accepted in (("mean_on_last",gh,x,swap_m[source]),("last_on_mean",gl,m,swap_l[source])):
                observed,ok = ctx.score(g,tab)
                difference = float(np.max(np.abs(accepted[0]-observed)))
                check(difference <= 1e-12 and np.array_equal(ok,accepted[1]),"E30 crossed pooling parity differs")
                ctx.parity[f"{label}/{source}->{target}"] = difference
            mm, ml, ll, lm = [ctx.macro(*ctx.score(g, tab)) for g, tab in ((gh,m),(gh,x),(gl,x),(gl,m))]
            rm = ctx.macro(*ctx.score(gh, x-edit))
            rl = ctx.macro(*ctx.score(gl, x-edit))
            am = ctx.macro(*ctx.score(gh, m+edit))
            al = ctx.macro(*ctx.score(gl, m+edit))
            random_rm = [ctx.macro(*ctx.score(gh, x-e)) for e in random_edits]
            random_am = [ctx.macro(*ctx.score(gh, m+e)) for e in random_edits]
            results[source, target] = dict(mm=mm, ml=ml, ll=ll, lm=lm, removal=rm, removal_last=rl,
                add_mean=am, add_last=al, removal_ctrl=average(random_rm), add_ctrl=average(random_am))
            row = {}
            for name, gid in (("mean", gh), ("last", gl)):
                coef, _, ok, stats = ctx.head(gid)
                w = coef / stats["scale"]
                per_category = {}
                for k in ctx.primary:
                    denom = np.linalg.norm(w[k])
                    mask = ctx.known[:, k]
                    if ok[k] and denom > 0:
                        v = edit@w[k]/denom
                        per_category[ctx.stage4["categories"][k]] = {str(label): float(np.std(v[mask & (ctx.y[:, k] == label)]))
                                                                     for label in (0,1)}
                row[name] = per_category
            wm, _, v_m, s_m = ctx.head(gh)
            wl, _, v_l, s_l = ctx.head(gl)
            row["raw_head_cosines"] = {}
            for k in ctx.primary:
                u, v = wm[k]/s_m["scale"], wl[k]/s_l["scale"]
                denom = np.linalg.norm(u)*np.linalg.norm(v)
                if v_m[k] and v_l[k] and denom > 0:
                    row["raw_head_cosines"][ctx.stage4["categories"][k]] = float(u @ v / denom)
            spread[f"{source}->{target}"] = row
        emit(event="p5_a2_subspace_target", model=ctx.model, target=target, rank=rank)
    group = {key: average([v[key] for v in results.values()]) for key in next(iter(results.values()))}
    loss = group["mm"]-group["ml"]
    recovery = np.divide(group["removal"]-group["ml"], loss, out=np.full_like(loss,np.nan), where=loss > 0)
    rm_recovery = contrast(recovery, gates["recovery_fraction"])
    rm_control = contrast(group["removal"]-group["removal_ctrl"], 0.)
    add_m, add_l = group["mm"]-group["add_mean"], group["lm"]-group["add_last"]
    add_large = contrast(add_m, gates["addback_loss"])
    add_excess = contrast(add_m-add_l, gates["addback_excess"])
    add_control = contrast(group["add_ctrl"]-group["add_mean"], 0.)
    removal = combined([rm_recovery, rm_control])
    mechanism = combined([rm_recovery, rm_control, add_large, add_excess, add_control])
    stab = interval(add_l)
    stab["equivalent"] = stab["valid_draws"] >= GATES["draws_min"] and max(abs(stab["lower"]), abs(stab["upper"])) <= gates["last_head_equivalence"]
    cka = {}
    for l, (x, ymean) in fit.items():
        x, ymean = x.astype("f8")-x.mean(0,dtype="f8"), ymean.astype("f8")-ymean.mean(0,dtype="f8")
        k, h = x@x.T, ymean@ymean.T
        cka[l] = float(np.vdot(k,h)/(np.linalg.norm(k)*np.linalg.norm(h)))
    return {"subspace_removal": {"decision": removal, "recovery": rm_recovery, "vs_controls": rm_control},
            "subspace_interpretation": {"decision": mechanism, "mean_loss": add_large,
                                      "mean_minus_last_loss": add_excess, "vs_controls": add_control}}, {
            "selected_rank": rank, "dev_s_rank_scores": {str(k): v for k,v in rank_scores.items()},
            "screen_auc": {k: interval(v) for k,v in group.items()}, "last_head_loss": stab,
            "projected_score_spread": spread, "fit_linear_cka": cka}, {"fit_residual_basis": bases[:, :rank]}
