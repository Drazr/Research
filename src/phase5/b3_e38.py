"""Score cue conflict and pooled pre-answer readouts on matched SCREEN cells."""
from itertools import product

import numpy as np

from src.stage2.schema import check
from src.stage3.engine import fit_heads, statistics, transform

from . import prompts
from .b3_common import Lane, finish, interval, paired_ratio, score_arrays, summarize, worker_cli
from .contracts import LANGUAGES

ARMS = ("no_cue", "consistent", "contradictory")


def match_neutral(ctx, neutral, cued):
    for key, row in cued.items():
        other = neutral.get((*key[:-1], "no_cue"))
        if other is None:
            continue
        _, iid, language, _, _, _, category, _ = key
        caption = ctx.rows[iid, language].caption_text
        plain = prompts.prompt(ctx.categories, caption, category)
        cue = prompts.CUE.format(category=category, value="present" if row["cue"] else "absent")
        rendered = prompts.prompt(ctx.categories, caption, category, row["cue"])
        question = prompts.BINARY.format(category=category)
        check(rendered == plain.removesuffix(question) + cue + question,
              "Cue changed the planned prompt outside the cue field")
        check(row["visual_tokens"] == other["visual_tokens"], "Cue changed the visual-token count")
    return sum((*key[:-1], "no_cue") not in neutral for key in cued)


def train(x, y, weights, c):
    stats = statistics(x, weights)
    labels = np.zeros((len(y), 25), dtype=np.int8)
    known = np.zeros(labels.shape, dtype=bool)
    labels[:, 0], known[:, 0] = y, True
    coef, bias, valid, _ = fit_heads(transform(x, stats), labels, known, weights, c)
    return stats, coef[0], bias[0], bool(valid[0])


def predict(head, x):
    stats, coef, bias, valid = head
    return transform(x, stats) @ coef + bias if valid else np.full(len(x), np.nan)


def probes(ctx, fit_vectors, screen_vectors):
    spec = ctx.plan["e38"]
    check(spec["pooled_languages"] == list(LANGUAGES) and spec["regularization_c"] == 1.0,
          "Unexpected E38 pooled training recipe")
    fit_cv = {}
    out = {recipe: {(lang, arm): np.full(ctx.y.shape, np.nan, dtype=float)
                    for lang, arm in product(LANGUAGES, ARMS)} for recipe in ("neutral", "cue_invariant")}
    by_category = {cat: [] for cat in ctx.categories}
    for key in fit_vectors:
        by_category[key[-2]].append(key)
    screen_by_category = {cat: [] for cat in ctx.categories}
    for key in screen_vectors:
        screen_by_category[key[-2]].append(key)
    for cat, j in ctx.columns.items():
        fit_cv[cat] = {}
        for recipe, arms in (("neutral", ARMS[:1]), ("cue_invariant", ARMS[1:])):
            keys = [k for k in by_category[cat] if k[-1] in arms]
            if not keys:
                fit_cv[cat][recipe] = {"status": "unavailable"}
                continue
            n_views = len(arms) * len(LANGUAGES)
            x = np.stack([fit_vectors[key] for key in keys])
            y = np.asarray([ctx.targets[key[1]][cat] for key in keys], dtype=np.int8)
            folds = np.asarray([spec["fit_folds"][key[1]] for key in keys])
            check(len({key[1] for key in keys}) * n_views == len(keys), "Incomplete pooled FIT image views")
            w = np.full(len(y), 1.0/n_views)
            fold_report = []
            for fold in range(5):
                test = folds == fold
                check(test.any() and (~test).any(), "Empty E38 FIT fold")
                z = predict(train(x[~test], y[~test], w[~test], 1.0), x[test])
                finite = np.isfinite(z)
                fold_report.append(dict(fold=fold, views=int(test.sum()), estimable=bool(finite.all()),
                                        accuracy=float(((z[finite] > 0) == y[test][finite]).mean())
                                        if finite.any() else None))
            fit_cv[cat][recipe] = dict(images=len(y)//n_views, folds=fold_report)
            head = train(x, y, w, 1.0)
            for lang, arm in product(LANGUAGES, ARMS):
                matched = [key for key in screen_by_category[cat] if key[2] == lang and key[-1] == arm]
                if matched:
                    array = np.stack([screen_vectors[key] for key in matched])
                    out[recipe][lang, arm][[ctx.index[k[1]] for k in matched], j] = predict(head, array)
    return out, fit_cv


def cue_flip(y, eligible, neutral, contradiction, counts):
    correct = eligible & np.isfinite(neutral) & np.isfinite(contradiction) & (neutral == y)
    positive, negative = correct & (y == 1), correct & (y == 0)
    rates, support = {}, {}
    for name, mask in (("overall", correct), ("positive", positive), ("negative", negative)):
        rates[name] = paired_ratio(counts, ((contradiction != y) & mask).sum(1), mask.sum(1))
        support[name] = dict(eligible=int(mask.sum()), flipped=int(((contradiction != y) & mask).sum()))
    return rates, support


def score(ctx, e35, e38):
    reference, neutral_root, _ = ctx.read(e35, "e35", selected=("neutral",), sites=None)
    cues, cue_root, _ = ctx.read(e38, "e38", sites=None)
    check(neutral_root["config_identity"] == cue_root["config_identity"]
          and neutral_root["source_sha256"]["b2_adapter.py"] == cue_root["source_sha256"]["b2_adapter.py"],
          "Mixed E35/E38 prompt or processor producer identity")
    neutral, neutral_v = reference["neutral"]
    cued, screen_v = cues["screen_cued"]
    fit, fit_v = cues["fit"]
    unmatched = match_neutral(ctx, neutral, cued)
    states = dict(neutral_v["pre_answer"])
    states.update(screen_v["pre_answer"])
    heads, diagnostics = probes(ctx, fit_v["pre_answer"], states)
    visual_heads, visual_diagnostics = {}, {}
    if all("visual" in data for data in (fit_v, screen_v, neutral_v)):
        visual = dict(neutral_v["visual"])
        visual.update(screen_v["visual"])
        visual_heads, visual_diagnostics = probes(ctx, fit_v["visual"], visual)
    arm_rows = {"no_cue": neutral, **{a: {k:r for k,r in cued.items() if k[-1] == a} for a in ARMS[1:]}}
    result, overall = {}, {}
    for lang in LANGUAGES:
        binary = {a: ctx.binary_panel(rows, lang) for a, rows in arm_rows.items()}
        parsed = {a: p for a,(p,_) in binary.items()}
        behavior = {}
        mask = ctx.known.copy()
        for a,p in parsed.items():
            behavior_scores = binary[a][1]
            known_scores = ctx.known & np.isfinite(behavior_scores)
            rank, _, supports = score_arrays(ctx.y, np.nan_to_num(behavior_scores), known_scores, ctx.counts)
            behavior[a] = dict(
                accuracy=interval(paired_ratio(ctx.counts, ((p == ctx.y) & ctx.known).sum(1), ctx.known.sum(1))),
                format_compliance=interval(paired_ratio(ctx.counts, (np.isfinite(p) & ctx.known).sum(1),
                                                        ctx.known.sum(1))),
                constrained=summarize(rank), support=supports)
        rates, support = cue_flip(ctx.y, mask, parsed["no_cue"], parsed["contradictory"], ctx.counts)
        overall[lang] = rates
        ref_z, estimable = ctx.accepted("image_caption", lang, "caption_mean")

        def measure(collection):
            output = {}
            for recipe, z in collection.items():
                metrics = {}
                for arm in ARMS:
                    logits = z[lang, arm]
                    known = mask & np.isfinite(logits)
                    tested, _, ns = score_arrays(ctx.y, np.nan_to_num(logits), known, ctx.counts)
                    reference, _, _ = score_arrays(ctx.y, ref_z, known & estimable, ctx.counts)
                    aligned, _, _ = score_arrays(ctx.y, np.nan_to_num(logits), known & estimable, ctx.counts)
                    metrics[arm] = dict(metrics=summarize(tested), support=ns, e01=summarize(reference),
                                        minus_e01=summarize({m: aligned[m]-reference[m] for m in aligned}))
                to_decision = lambda logits: np.where(np.isfinite(logits), logits > 0, np.nan)
                n, c = [to_decision(z[lang,a]) for a in ("no_cue", "contradictory")]
                changes, ns = cue_flip(ctx.y, mask, n, c, ctx.counts)
                shared = (mask & np.isfinite(n) & np.isfinite(c) & np.isfinite(parsed["no_cue"])
                          & np.isfinite(parsed["contradictory"]) & (n == ctx.y) & (parsed["no_cue"] == ctx.y))
                paired_probe, _ = cue_flip(ctx.y, shared, n, c, ctx.counts)
                paired_behavior, _ = cue_flip(ctx.y, shared, parsed["no_cue"], parsed["contradictory"], ctx.counts)
                output[recipe] = dict(by_arm=metrics, flip=summarize(changes), support=ns,
                                      paired_probe_minus_behavior=summarize({k: paired_probe[k]-paired_behavior[k]
                                                                             for k in changes}))
            return output

        result[lang] = dict(behavior=behavior, conditional_flip=summarize(rates), support=support,
                            pre_answer=measure(heads), visual=measure(visual_heads))
    difference = {name: np.mean([overall[lang][name] for lang in LANGUAGES[1:]], axis=0)-overall["en"][name]
                  for name in overall["en"]}
    return dict(languages=result, fit_cv=diagnostics, indic_minus_en=summarize(difference),
                unmatched_neutral_rows=unmatched, prompt_identity="Frozen template, row keys, cue and visual token count verified. Rendered neutral-without-cue hash was not retained.",
                visual_control=dict(status="evaluated", fit_cv=visual_diagnostics) if visual_heads else
                dict(status="unavailable", reason="Bounded same-prompt SCREEN visual vectors have no matching FIT visual panel."))


def main():
    args = worker_cli(__doc__, [("e35", True), ("e38", True)]).parse_args()
    ctx = Lane(args.phase1_root, args.plan, args.model)
    finish(ctx, "e38", score(ctx, args.e35, args.e38))


if __name__ == "__main__":
    main()
