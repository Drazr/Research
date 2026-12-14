"""Score Aya visual-state accessibility and reciprocal image swaps independently."""
from itertools import product

import numpy as np
from scipy.special import expit

from src.common.contracts import ContractError
from src.phase3.gpu_plan import load_phase3_gpu_plan
from src.phase3.run_e23 import compute_e23_category_point_and_draws
from src.phase3.run_e39_e31 import pearson_and_spearman
from src.postlim.p1b_stage2 import Heads, HEAD_ORDER, RELEASE_KIND, prepare_inputs
from src.stage2.schema import check

from .b3_common import AYA_SCREEN, Lane, interval, paired_ratio, score_arrays, summarize, visual_oof, worker_cli
from .contracts import LANGUAGES
from .stage2 import receipt

POOLS = ("last_caption", "caption_mean")


def score_e31(ctx, release, e35=None):
    data, top, smoke = ctx.read(release, "aya_e31", sites=None)
    check(smoke["aya_fit_parity"]["ref"] == ctx.plan["aya"]["value"]["features"]
          and bool(smoke["aya_fit_parity"]["exact_rows"]), "Aya E31 FIT parity receipt is incomplete")
    rows, vectors = data["screen"]
    keys = {(key[1], key[2]): key for key in rows}
    visuals = {int(site.split("_", 1)[0][1:]): values for site, values in vectors.items()
               if site.endswith("_visual_mean")}
    check(set(visuals) == {8, 16, 24, 32}, "Missing scheduled Aya visual depth")
    attention_ready = smoke["attention_status"] == "ready"
    reporter = {}
    if e35 is not None:
        binary, _, _ = ctx.read(e35, "e35", selected=("neutral",))
        for lang in LANGUAGES:
            _, z = ctx.binary_panel(binary["neutral"][0], lang)
            reporter[lang] = z
    result = {}
    gap = ctx.aya_route_gaps() if attention_ready else None
    correlations = {}
    for depth, values in sorted(visuals.items()):
        per_language, averages, attention, drops = {}, [], {}, {}
        for lang in LANGUAGES:
            rows_order = [keys[iid, lang] for iid in ctx.ids]
            check(len(values) == len(keys), "Partial visual state coverage")
            matrix = np.stack([values[key] for key in rows_order])
            z, valid = visual_oof(ctx, matrix)
            paired, by_cat, support = score_arrays(ctx.y, z, ctx.known & valid, ctx.counts)
            per_language[lang] = dict(metrics=summarize(paired), support=support,
                                      categories={cat:summarize(row) for cat,row in zip(ctx.categories,by_cat,strict=True)})
            averages.append(paired)
            if lang in reporter:
                e35_z = reporter[lang]
                known = ctx.known & valid & np.isfinite(e35_z)
                matched_visual = score_arrays(ctx.y, z, known, ctx.counts)[0]["auroc"]
                matched_reporter = score_arrays(ctx.y, np.nan_to_num(e35_z), known, ctx.counts)[0]["auroc"]
                drops[lang] = interval(matched_visual - matched_reporter)
            if attention_ready:
                attention[lang] = {}
                for arm in ("last_caption", "caption_mean"):
                    site_values = vectors[f"d{depth}_attention_from_{arm}"]
                    check(len(site_values) == len(keys), "Partial attention coverage")
                    matrix = np.stack([site_values[key] for key in rows_order])
                    check(matrix.shape == (len(ctx.ids), 3) and np.all(matrix >= 0)
                          and np.max(np.abs(matrix.sum(1)-1)) <= 1e-4, "Bad attention normalization")
                    attention[lang][arm] = {name: interval(paired_ratio(ctx.counts, v, np.ones(len(v))))
                                            for name, v in zip(("image", "caption", "other"), matrix.T, strict=True)}
        means = summarize({k: np.mean([m[k] for m in averages], axis=0) for k in averages[0]})
        result[str(depth)] = dict(per_language=per_language, four_language_mean=means, attention=attention,
                                  visual_probe_minus_e35= drops)
        if attention_ready:
            correlations[str(depth)] = {arm: pearson_and_spearman(
                [attention[target][arm]["image"]["estimate"] for source,target in gap[arm]],
                list(gap[arm].values())) for arm in POOLS}
    midpoint = result["16"]["four_language_mean"]["auroc"]["estimate"]
    return dict(status="evaluated", depths=result, midpoint_auroc=midpoint,
                midpoint_accessibility=midpoint is not None and midpoint >= .90,
                attention_status=smoke["attention_status"], attention_correlations=correlations,
                attention_reason=smoke.get("attention_reason"), visual_backend=smoke.get("visual_backend"),
                release=release, smoke=top["smoke_ref"])


def score_e23(ctx, release):
    data, _, smoke = ctx.read(release, "aya_e23", sites=None)
    check(smoke["aya_fit_parity"]["ref"] == ctx.plan["aya"]["value"]["features"]
          and bool(smoke["aya_fit_parity"]["exact_rows"]), "Aya E23 FIT parity receipt is incomplete")
    anchor = ctx.store.json(AYA_SCREEN, "body.json", RELEASE_KIND)
    inputs, plan, ready, _ = prepare_inputs(ctx.store.root, ctx.store.protocol, anchor["plan"], anchor["readiness"], "aya")
    check(plan["dataset"] == ctx.common["dataset"] and plan["aya"]["features"] == ctx.plan["aya"]["value"]["features"],
          "Aya P1B head lineage differs")
    heads = Heads(inputs, plan, ready)
    check(np.array_equal(heads.valid, anchor["estimable"]), "Aya P1B head mask differs")
    head_release = plan["aya"]["heads"]
    ctx.store.marker(head_release, "postlim_aya_heads")
    ctx.inputs.extend([AYA_SCREEN, anchor["plan"], anchor["readiness"], head_release])
    anchor_scores = ctx.aya_all_scores()
    pair_specs = ctx.plan["parity_references"]["e23"]
    previous = {model: ctx.store.json(item["value"], "body.json") for model,item in pair_specs.items()}
    shared_plan = previous["qwen"]["plan"]
    check(previous["gemma"]["plan"] == shared_plan, "Reference E23 pair plans differ")
    pair_plan = load_phase3_gpu_plan(ctx.store.root, ctx.store.protocol, shared_plan, bind=False)["e23_plan"]
    authentic, a = data["authentic"]
    swapped, b = data["swapped"]
    swap_index = {(k[1], k[4], k[2]): n for n,k in enumerate(swapped)}
    check(len(swap_index) == len(swapped), "Duplicate E23 swapped view")
    depth = ctx.common["midpoints"]["aya"]
    cases, grouped, max_error = {}, {}, 0.
    for pool in POOLS:
        site = f"d{depth}_{pool}"
        sample = heads.score(np.stack([a[site][key] for key in authentic]))[..., ctx.primary]
        swaps = heads.score(np.stack([b[site][key] for key in swapped]))[..., ctx.primary]
        for source, target in product(LANGUAGES, repeat=2):
            h = HEAD_ORDER.index((pool, source))
            z, valid = anchor_scores[pool, pool, source, target]
            for n, key in enumerate(authentic):
                if key[2] == target:
                    error = np.max(np.abs(sample[n, h, valid] - z[ctx.index[key[1]], valid]), initial=0.)
                    max_error = max(max_error, float(error))
            check(max_error <= 1e-12, f"Aya E23 authentic P1B logits differ by {max_error:.9g}")
            probs, swap_probs = expit(z), expit(swaps[:, h])
            per_cat = {}
            for cat, j in ctx.columns.items():
                pairs = pair_plan["per_category"][cat]["pairs"]
                pos = [p["positive_image_id"] for p in pairs]
                neg = [p["negative_image_id"] for p in pairs]
                check(len(set(pos + neg)) == 2*len(pairs)
                      and all(ctx.targets[i][cat] == 1 for i in pos)
                      and all(ctx.targets[i][cat] == 0 for i in neg), "Invalid E23 opposite-label pair")
                pi, ni = ([ctx.index[i] for i in ids] for ids in (pos, neg))
                masses = .5 * (ctx.counts[:, pi] + ctx.counts[:, ni])
                point, draws = compute_e23_category_point_and_draws(
                    p_auth_pos=probs[pi, j], p_auth_neg=probs[ni, j],
                    p_swap_pos_shown_neg_cap=swap_probs[[swap_index[i,k,target] for i,k in zip(pos,neg)], j],
                    p_swap_neg_shown_pos_cap=swap_probs[[swap_index[k,i,target] for i,k in zip(pos,neg)], j],
                    pair_weights_b=masses[1:], pair_weight_sums_b=masses[1:].sum(1),
                    total_draws=len(ctx.counts)-1, estimable=bool(valid[j]),
                )
                per_cat[cat] = {m: np.r_[point[m] if point[m] is not None else np.nan, arr]
                                for m,arr in draws.items()}
            macro = {m: np.mean([p[m] for p in per_cat.values()], axis=0) for m in next(iter(per_cat.values()))}
            grouped[pool, source, target] = macro
            cases[f"{pool}/{source}->{target}"] = dict(macro=summarize(macro),
                                                       categories={cat:summarize(p) for cat,p in per_cat.items()},
                                                       pair_counts={c:len(pair_plan["per_category"][c]["pairs"])
                                                                    for c in ctx.categories})
    pooling = {f"{s}->{t}": summarize({m: grouped["caption_mean",s,t][m] - grouped["last_caption",s,t][m]
                                      for m in grouped["caption_mean",s,t]})
               for s,t in product(LANGUAGES, repeat=2)}
    direction = {f"{s}->{t}": grouped["caption_mean",s,t]["signed_shift_toward_shown_image"]
                 - grouped["last_caption",s,t]["signed_shift_toward_shown_image"]
                 for s,t in product(LANGUAGES, repeat=2)}
    transfer = np.mean([v for k,v in direction.items() if k.split("->")[0] != k.split("->")[1]], axis=0)
    return dict(status="evaluated", authentic_max_logit_difference=max_error, routes=cases,
                caption_mean_minus_last_caption=pooling, off_diagonal_signed_shift_difference=interval(transfer),
                prior_model_refs={model:item["value"] for model,item in pair_specs.items()})


def main():
    parser = worker_cli(__doc__, [("e31", False), ("e23", False), ("e35", False)])
    parser.add_argument("--sublane", choices=("e31","e23","both"), default="both")
    args = parser.parse_args()
    check(args.model == "aya", "Aya representation worker only accepts Aya")
    ctx = Lane(args.phase1_root, args.plan, args.model)
    result = {}
    if args.sublane in ("e31", "both"):
        if args.e31:
            try:
                result["e31"] = score_e31(ctx, args.e31, args.e35)
            except (ContractError, OSError) as exc:
                result["e31"] = dict(status="blocked", reason=str(exc), supplied_release=args.e31)
        else:
            result["e31"] = dict(status="unavailable", reason="No E31 receipt supplied")
    if args.sublane in ("e23", "both"):
        check(args.e23 is not None, "Supply the Aya E23 release")
        result["e23"] = score_e23(ctx, args.e23)
    ref = ctx.publish("aya_e31_e23", result, kind="p5_b3_aya_repr_result", schema="phase5.b3.aya_repr.v1")
    receipt("P5_B3_AYA_E31_E23", ref)


if __name__ == "__main__":
    main()
