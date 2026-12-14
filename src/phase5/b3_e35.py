"""Score E35 binary and joint reporting on matched SCREEN cells."""
import numpy as np

from .b3_common import CONTEXTS, Lane, finish, interval, paired_ratio, score_arrays, summarize, visual_oof, worker_cli
from .contracts import LANGUAGES


def confusion(y, prediction, known, counts, *, strict=False):
    valid = np.isfinite(prediction)
    pos, neg = known & (y == 1), known & (y == 0)
    correct_pos, correct_neg = pos & (prediction == 1), neg & (prediction == 0)
    included = known if strict else known & valid
    tp = counts @ correct_pos.astype(float)
    fp = counts @ (neg & (prediction == 1)).astype(float)
    # Invalid responses count against unconditional F1 on either truth class.
    fp += counts @ (neg & ~valid & strict).astype(float)
    fn = counts @ (pos & included & (prediction != 1)).astype(float)
    from .b3_common import ratio

    return {
        "accuracy": paired_ratio(counts, correct_pos | correct_neg, included),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "sensitivity": paired_ratio(counts, correct_pos, pos & included),
        "specificity": paired_ratio(counts, correct_neg, neg & included),
    }


def category_values(ctx, parsed, conditional):
    panels = [confusion(y, p, mask, ctx.counts, strict=not conditional)
              for y, p, mask in zip(ctx.y.T, parsed.T, ctx.known.T, strict=True)]
    return panels, {k: np.mean([v[k] for v in panels], axis=0) for k in panels[0]}


def joint_panel(ctx, rows, context):
    values = np.full(ctx.y.shape, np.nan)
    for key, row in rows.items():
        _, iid, lang, _, _, condition, _, _ = key
        if (lang or condition) == context and row["parsed"] is not None:
            values[ctx.index[iid]] = [cat in row["parsed"] for cat in ctx.categories]
    return values


def joint_values(ctx, predicted, subgroup):
    known = ctx.known & subgroup[:, None]
    valid = np.isfinite(predicted).all(axis=1)
    wrong = known & (predicted != ctx.y)
    pos, neg = known & (ctx.y == 1), known & (ctx.y == 0)
    tp = pos & (predicted == 1)
    fp = neg & (predicted == 1)
    complete = ctx.known.all(axis=1) & subgroup
    counts = ctx.counts
    return {
        "format_compliance": paired_ratio(counts, valid & subgroup, subgroup),
        "exact_set_accuracy": paired_ratio(counts, complete & valid & ~wrong.any(axis=1), complete),
        "micro_f1": paired_ratio(counts, 2 * tp.sum(1), (2 * tp + fp + (pos & (predicted != 1))).sum(1)),
        "macro_f1": np.mean([confusion(y, z, k, counts, strict=True)["f1"]
                             for y, z, k in zip(ctx.y.T, predicted.T, known.T, strict=True)], axis=0),
        "hamming_loss": paired_ratio(counts, wrong.sum(1), known.sum(1)),
        "positive_recall": paired_ratio(counts, tp.sum(1), pos.sum(1)),
        "false_positive_rate": paired_ratio(counts, fp.sum(1), neg.sum(1)),
        "precision": paired_ratio(counts, tp.sum(1), (tp + fp).sum(1)),
    }


def score(ctx, release):
    data, _, _ = ctx.read(release, "e35")
    counts = ctx.counts
    output, rankings, joint_recall = {}, {}, {}
    for context in CONTEXTS:
        rows = data["image_only" if context == "image_only" else "neutral"][0]
        parsed, z = ctx.binary_panel(rows, context)
        valid_logits = ctx.known & np.isfinite(z)
        ranks, metrics, supports = score_arrays(ctx.y, np.nan_to_num(z), valid_logits, counts)
        rankings[context] = ranks
        joint = joint_panel(ctx, data["joint"][0], context)
        all_images = np.ones(len(ctx.ids), dtype=bool)
        binary, macro = category_values(ctx, parsed, False)
        valid_only, valid_macro = category_values(ctx, parsed, True)
        joint_categories, _ = category_values(ctx, joint, False)
        multiplicity = ctx.y.sum(1)
        by_count = {}
        for count in range(5):
            mask = ctx.known.all(1) & ((multiplicity == count) if count < 4 else (multiplicity >= 4))
            by_count[str(count) if count < 4 else ">=4"] = dict(
                images=int(mask.sum()), **summarize(joint_values(ctx, joint, mask)))
        routing = {}
        comparisons = [("image_caption", "caption_mean"), ("image_caption", "last_caption")]
        if ctx.model != "aya":
            comparisons += [("image_only", "encoder"), ("image_only", "projector")]
        for condition, pool in comparisons:
            if condition == "image_caption" and context == "image_only":
                continue
            ref_context = context if condition == "image_caption" else "image_only"
            ref_z, estimable = ctx.accepted(condition, ref_context, pool)
            mask = valid_logits & estimable
            base, _, _ = score_arrays(ctx.y, ref_z, mask, counts)
            reporter, _, _ = score_arrays(ctx.y, np.nan_to_num(z), mask, counts)
            routing[f"{condition}/{pool}"] = dict(reference=summarize(base), reporter=summarize(reporter),
                                                  auroc_drop=interval(base["auroc"]-reporter["auroc"]))
        if ctx.model != "aya" and context != "image_only":
            ref_z, estimable = visual_oof(ctx, ctx.legacy_e31[context])
            mask = valid_logits & estimable
            visual, _, _ = score_arrays(ctx.y, ref_z, mask, counts)
            reporter, _, _ = score_arrays(ctx.y, np.nan_to_num(z), mask, counts)
            routing["e31/midpoint_visual_mean"] = dict(reference=summarize(visual), reporter=summarize(reporter),
                                                      auroc_drop=interval(visual["auroc"]-reporter["auroc"]))
        elif ctx.model == "aya" and context != "image_only":
            routing["e31/midpoint_visual_mean"] = {"status": "paired_comparison_in_aya_representation_report"}
        singleton = joint_values(ctx, joint, ctx.known.all(1) & (multiplicity == 1))["positive_recall"]
        multi = joint_values(ctx, joint, ctx.known.all(1) & (multiplicity >= 2))["positive_recall"]
        joint_recall[context] = multi-singleton
        output[context] = {
            "binary": {
                "format_compliance": interval(paired_ratio(counts, ctx.known.sum(1) -
                                                           (ctx.known & ~np.isfinite(parsed)).sum(1),
                                                           ctx.known.sum(1))),
                "macro": summarize(macro), "valid_format_macro": summarize(valid_macro),
                "constrained_logits": summarize(ranks),
                "categories": {cat: dict(unconditional=summarize(binary[j]),
                                          valid_format=summarize(valid_only[j]),
                                          constrained=summarize(metrics[j]), support=supports[j])
                               for j, cat in enumerate(ctx.categories)},
            },
            "joint": dict(summary=summarize(joint_values(ctx, joint, all_images)), by_multiplicity=by_count,
                          multi_minus_singleton_recall=interval(joint_recall[context]),
                          minus_individual={cat: summarize({m: jv[m]-bv[m] for m in ("f1","sensitivity","specificity")})
                                            for cat, jv, bv in zip(ctx.categories, joint_categories, binary, strict=True)}),
            "routing": routing,
        }
    paired = {}
    for name in ("auroc", "ap", "brier", "nll"):
        indic = np.mean([rankings[l][name] for l in LANGUAGES[1:]], axis=0)
        combined = np.mean([rankings[l][name] for l in LANGUAGES], axis=0)
        paired[name] = dict(indic_minus_en=interval(indic-rankings["en"][name]),
                            image_caption_minus_image_only=interval(combined-rankings["image_only"][name]))
    return dict(contexts=output, paired_contrasts=paired)


def main():
    args = worker_cli(__doc__, [("release", True)]).parse_args()
    ctx = Lane(args.phase1_root, args.plan, args.model)
    finish(ctx, "e35", score(ctx, args.release))


if __name__ == "__main__":
    main()
