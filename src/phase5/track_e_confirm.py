"""Bind and score Track E on the amended D4 CONFIRM artifacts."""

import json
from argparse import Namespace
from pathlib import Path

import numpy as np
from scipy.special import expit

from src.common.contracts import fingerprint
from src.common.storage import file_sha256, within
from src.stage2.schema import check

from .b3_common import interval
from .b4_score import check_alignment
from .confirm_v2.plan import (MIN_DRAWS, N_DRAWS, args_for, bind, lanes,
                              legacy_identity, revised_identity)
from .confirm_v2.score import panels
from .contracts import LANGUAGES, MODELS
from .d3_score import norm_matches
from .d4_score import logit
from .d4_shared import RECIPE, eval_inputs, publish, read
from .stage2 import publish_body, receipt, verify_output

SCHEMA = "phase5.d4.track_e.v1"
PREBIND = "p5_d4_track_e_prebind"
SCORE = "p5_d4_track_e_score"
SCOPES = {
    "qwen": {"offset": "diagnostic", "abstain": "prebound_confirm"},
    "gemma": {"abstain": "diagnostic"},
    "aya": {"offset": "post_collection_descriptive"},
}
E2_ALPHA = .05 / len(LANGUAGES)
DESIGN = {
    "arms": ["no_cue", "contradictory"],
    "e2_primary": "margin_minus_conflict_retained_error",
    "e2_cutoff": "mixture/0.75",
    "e2_neutral_reference": "neutral/0.95",
    "e2_matching": "equal realized count per language, frozen detector cutoff, stable margin order on ties",
    "e2_alpha": E2_ALPHA,
    "minimum_valid_draws": MIN_DRAWS,
    "e1_cutoff": "five_percent",
    "e1_panel": "companion_panel",
}


def provenance(args):
    return dict(schema=SCHEMA, lock=args.lock, amendment=args.amendment, e_checkpoint=args.e_checkpoint,
                implementation=file_sha256(Path(__file__)))


def model_args(args, model):
    return Namespace(**{**vars(args), "model": model})


def e_checkpoint(args, store, lock):
    body = verify_output(store, args.e_checkpoint, "p5_e3_checkpoint", dict(
        schema="phase5.e3.checkpoint.v1", plan_ref=args.plan, d1_audit=args.audit,
        d2_checkpoint=args.d2, d3=args.d3, confirm_excluded=True, confirm_authorized=False))
    gates = body["d4_confirm_bindings"]
    check(gates["existing_confirm_lock"] == args.lock and gates["applies_to_existing_confirm_lock"] is False
          and gates["e1_offset_models"] == ["aya"] and gates["e2_abstain_models"] == ["qwen"],
          "Track E routing does not match the D4 integration plan")
    check(lock["design"]["track_e"] is None, "Original D4 lock must exclude Track E")
    return body


def frozen(args, store, lock, checkpoint, model):
    refs, parameters, arrays = {}, {}, {}
    base = {key: value for key, value in lock["models"][model].items() if key != "spec"}
    for arm in SCOPES[model]:
        ref = refs[arm] = checkpoint["inputs"][arm][model]
        family, schema = (("e1", "phase5.e1.offset.v1") if arm == "offset"
                          else ("e2", "phase5.e2.abstain.v1"))
        body = verify_output(store, ref, f"p5_{family}_{arm}", dict(base, schema=schema, d3=args.d3))
        if arm == "offset":
            gate = body["fit_gate"]
            parameters[arm] = dict(reference=ref, axis="conflict_axis.npy", bias=gate["bias"],
                                   threshold=gate["thresholds"]["five_percent"], offsets=body["offsets"],
                                   recipe=body["locked_recipe"])
            check(body["locked_recipe"] == dict(RECIPE, layers=[base["target_depth"]]) and gate["folds"] == 5,
                  "E1 offsets were fitted for a different rescue recipe")
            arrays[arm] = store.array(ref, "conflict_axis.npy", "<f8")
            check(arrays[arm].ndim == 1 and arrays[arm].size > 0, "E1 axis has the wrong shape")
        else:
            calibration = body["calibration"]
            names = ("coef", "bias", "mean", "scale")
            parameters[arm] = dict(reference=ref, parameters=[name + ".npy" for name in names],
                                   categories=body["categories"], cutoffs=calibration["cutoffs"])
            check(body["categories"] == lock["categories"] and calibration["folds"] == 5,
                  "E2 categories or FIT fold count differ")
            matrix = store.array(ref, "coef.npy", "<f8")
            check(matrix.ndim == 2 and matrix.shape[0] == len(lock["categories"]) and matrix.shape[1] > 0,
                  "E2 coefficient matrix has the wrong shape")
            arrays[arm] = {"coef": matrix, "bias": store.array(ref, "bias.npy", "<f8", (len(matrix),)),
                           **{name: store.array(ref, name + ".npy", "<f8", matrix.shape)
                              for name in ("mean", "scale")}}
            check((arrays[arm]["scale"] > 0).all(), "E2 scaling must be positive")
    promoted = checkpoint["d4_confirm_bindings"]["frozen_parameters"].get(model, {})
    for arm, binding in (("offset", "e1"), ("abstain", "e2")):
        if binding in promoted:
            check(parameters[arm] == promoted[binding], "Frozen parameters differ from the promoted E3 binding")
    return refs, parameters, arrays


def prebind_folder(args):
    return "track_d/plans/d4_track_e_prebind/" + fingerprint(provenance(args))


def assert_unstarted(args, store, lock, amendment):
    for model in ("qwen", "gemma"):
        lane_args = model_args(args, model)
        for suffix, identity in (("", legacy_identity(lane_args, lock)),
                                 ("_v2", revised_identity(lane_args, lock, amendment))):
            folder = within(store.root, f"phase5/track_d/outputs/d4_confirm{suffix}/{model}/{fingerprint(identity)}")
            found = any(path.parent.parent.name.isdigit() and path.parent.parent.parent.name != "smoke"
                        for path in folder.glob("*/*/*/_COMPLETE.json"))
            check(not found, f"{model} already has CONFIRM chunks. Cannot publish a pre-collection binding.")


def binding_body(args, store, lock, checkpoint, amendment):
    models, refs = {}, []
    for model in ("qwen", "gemma"):
        references, params, _ = frozen(args, store, lock, checkpoint, model)
        models[model] = dict(scopes=SCOPES[model], parameters=params,
                             gpu_identity=revised_identity(model_args(args, model), lock, amendment))
        refs.extend(references.values())
    return dict(provenance(args), design=DESIGN, models=models), refs


def prebind(args, store, lock, checkpoint, amendment, *, publish_if_missing=False):
    expected, refs = binding_body(args, store, lock, checkpoint, amendment)
    namespace = prebind_folder(args)
    markers = list(within(store.root, "phase5/" + namespace).glob("*/_COMPLETE.json"))
    check(len(markers) <= 1, "Multiple Track E prebindings found. Use one coordinator.")
    if not markers:
        check(publish_if_missing, "Run the Track E CPU prebinding notebook before Qwen or Gemma.")
        assert_unstarted(args, store, lock, amendment)
        ref = publish_body(store, namespace, PREBIND, expected,
                           [args.lock, args.amendment, args.e_checkpoint, *refs])
    else:
        ref = store.ref(markers[0])
        verify_output(store, ref, PREBIND, expected)
    return ref


def weighted_totals(mass, indices, masks):
    vectors = np.stack([np.bincount(indices, weights=mask, minlength=mass.shape[1])
                        for mask in masks], axis=1)
    return mass @ vectors


def ratio(num, den):
    return np.divide(num, den, out=np.full(len(den), np.nan), where=den > 0)


def matched_margin(valid, margin, detector_keep):
    """Match the frozen detector's realized count, with canonical row order breaking ties."""
    idx = np.flatnonzero(valid)
    order = idx[np.argsort(-margin[idx], kind="stable")]
    keep = np.zeros_like(valid)
    keep[order[:np.count_nonzero(detector_keep)]] = True
    return keep


def abstain_metrics(mass, idx, valid, kept, y, contradictory, errors):
    pos = contradictory & y
    n, k, err, kp, ep, nn, kn, nc, kc = weighted_totals(mass, idx, [
        valid, kept, kept & errors, kept & pos, kept & pos & errors,
        valid & ~contradictory, kept & ~contradictory, valid & contradictory, kept & contradictory]).T
    return dict(coverage=ratio(k, n), retained_error=ratio(err, k), retained_positive_erasure=ratio(ep, kp),
                neutral_coverage=ratio(kn, nn), contradictory_coverage=ratio(kc, nc))


def summarize(values):
    return {key: interval(draws) for key, draws in values.items()}


def selective_panel(lock, lang, cells, targets, index, arrays):
    logits, scores, ids, truth, arms = [], [], [], [], []
    for ci, category in enumerate(lock["categories"]):
        members = lock["panels"][category]
        for arm in DESIGN["arms"]:
            rows = [cells[arm][iid, lang, category] for iid in members]
            states = np.stack([state for _, state in rows]).astype(float)
            score = expit(((states - arrays["mean"][ci]) / arrays["scale"][ci]) @ arrays["coef"][ci]
                          + arrays["bias"][ci])
            scores.extend(score)
            logits.extend(logit(row) for row, _ in rows)
            truth.extend(targets[iid][category] for iid in members)
            ids.extend(index[iid] for iid in members)
            arms.extend([arm == "contradictory"] * len(rows))
    return tuple(np.asarray(v) for v in (logits, scores, ids, truth, arms))


def score_abstain(args, lock, cells, targets, index, mass, parameters, arrays):
    language_report = {}
    for lang in LANGUAGES:
        z, score, idx, y, contra = selective_panel(lock, lang, cells, targets, index, arrays)
        y = y.astype(bool)
        valid = np.isfinite(z) & np.isfinite(score)
        margin, errors = abs(z), (z > 0) != y
        rule = parameters["cutoffs"]["mixture"]["0.75"]
        conflict_keep = valid & (score <= rule["conflict"])
        margin_keep = matched_margin(valid, margin, conflict_keep)
        def policy(mask, population=valid, contradictions=contra):
            return abstain_metrics(mass, idx, population, mask, y, contradictions, errors)
        all_valid = policy(valid)
        detector = policy(conflict_keep)
        matched = policy(margin_keep)
        frozen_margin = policy(valid & (margin >= rule["margin"]))
        neutral_valid = valid & ~contra
        neutral_rule = parameters["cutoffs"]["neutral"]["0.95"]
        neutral = policy(neutral_valid & (score <= neutral_rule["conflict"]), neutral_valid)
        neutral_base = policy(neutral_valid, neutral_valid)
        contrasts = dict(
            margin_minus_conflict_retained_error=matched["retained_error"]-detector["retained_error"],
            margin_minus_conflict_positive_erasure=matched["retained_positive_erasure"]-detector["retained_positive_erasure"],
            base_minus_conflict_neutral_error=neutral_base["retained_error"]-neutral["retained_error"])
        primary = contrasts[DESIGN["e2_primary"]]
        finite = primary[1:][np.isfinite(primary[1:])]
        lower = float(np.quantile(finite, E2_ALPHA)) if len(finite) >= MIN_DRAWS and np.isfinite(primary[0]) else None
        language_report[lang] = dict(support=dict(rows=len(valid), finite=int(valid.sum()),
            contradictory_positive=int((contra & y & valid).sum()), retained_per_matched_policy=int(conflict_keep.sum())),
            policies={name:summarize(values) for name, values in (
                ("unfiltered", all_valid), ("frozen_conflict_75", detector), ("matched_count_margin", matched),
                ("frozen_margin_75", frozen_margin))},
            neutral_95={"conflict": summarize(neutral), "unfiltered": summarize(neutral_base)},
            contrasts=summarize(contrasts), adjusted_lower=lower,
            passed=bool(lower is not None and lower > 0 and args.model == "qwen"))
    if args.model == "qwen":
        verdict = "confirmed" if all(row["passed"] for row in language_report.values()) else "not_confirmed"
    else:
        verdict = "diagnostic"
    return dict(verdict=verdict, languages=language_report)


def category_stats(mass, idx, valid, y, z):
    pos, neg = valid & y, valid & ~y
    pred = z > 0
    tp, p, tn, n = weighted_totals(mass, idx, [pos & pred, pos, neg & ~pred, neg]).T
    recall, specificity = ratio(tp, p), ratio(tn, n)
    return np.stack((recall, specificity, (recall + specificity) / 2), axis=0)


def score_offset(lock, data, cells, targets, index, mass, parameters, axis):
    row_only = {arm: {key: row for key, (row, _) in values.items()} for arm, values in data.items()}
    for baseline, treated in (("contradictory", "rescue"), ("contradictory", "random"), ("no_cue", "neutral")):
        check_alignment(row_only[baseline], row_only[treated])
    unmatched, _ = norm_matches(row_only["rescue"], row_only["random"])
    report = {}
    for lang in LANGUAGES:
        aggregate = {}
        support = {}
        neutral_indices, neutral_triggers, neutral_valid = [], [], []
        for cat, members in lock["companion_panel"].items():
            records = {arm: [cells[arm][iid, lang, cat] for iid in members]
                       for arm in ("no_cue", "contradictory", "rescue", "random", "neutral")}
            idx = np.array([index[iid] for iid in members])
            y = np.array([targets[iid][cat] for iid in members], bool)
            cue = np.array([row["cue"] for row, _ in records["contradictory"]], bool)
            check(np.array_equal(cue, ~y), "E1 contradictory cue polarity differs")
            h = np.stack([state for _, state in records["contradictory"]])
            score = expit(h @ axis + parameters["bias"])
            hn = np.stack([state for _, state in records["no_cue"]])
            neutral_score = expit(hn @ axis + parameters["bias"])
            neutral_indices.extend(idx)
            neutral_triggers.extend(neutral_score > parameters["threshold"])
            neutral_valid.extend(np.isfinite(neutral_score))
            shifted = np.where(cue, parameters["offsets"]["present"], parameters["offsets"]["absent"])
            raw = {arm: np.array([logit(row) for row, _ in rows]) for arm, rows in records.items()}
            trigger = score > parameters["threshold"]
            treatment = np.where(trigger, raw["rescue"] + shifted, raw["contradictory"])
            controls = {"baseline": raw["contradictory"], "raw_rescue": raw["rescue"],
                        "offset_rescue": treatment, "random_plus_offset": raw["random"] + shifted,
                        "gated_random_plus_offset": np.where(trigger, raw["random"] + shifted, raw["contradictory"])}
            valid = np.isfinite(score) & np.logical_and.reduce([np.isfinite(raw[k])
                                                                for k in ("contradictory", "rescue", "random")])
            support[cat] = dict(scheduled=len(y), matched_finite=int(valid.sum()), positives=int((valid & y).sum()),
                                negatives=int((valid & ~y).sum()), gated=int((trigger & valid).sum()))
            for arm, z in controls.items():
                aggregate.setdefault(arm, []).append(category_stats(mass, idx, valid, y, z))
        samples = {arm:np.mean(values, axis=0) for arm, values in aggregate.items()}
        names = ("positive_recall", "negative_specificity", "balanced_accuracy")
        def rows(values):
            return summarize(dict(zip(names, values, strict=True)))
        triggered, supported = weighted_totals(mass, neutral_indices, [neutral_triggers, neutral_valid]).T
        report[lang] = dict(support=support, arms={arm:rows(values) for arm, values in samples.items()},
            contrasts={f"offset_rescue_minus_{arm}":rows(samples["offset_rescue"]-values)
                       for arm, values in samples.items() if arm != "offset_rescue"},
            random_unmatched=sum(key[2] == lang for key in unmatched),
            no_cue_invariance=dict(identical_logits_by_policy=True,
                detector_trigger_rate=interval(ratio(triggered, supported)),
                explanation="Without a cue the E1 rule returns the saved no-cue baseline logit."))
    return dict(languages=report)


def score(args, store, lock, checkpoint, amendment):
    check(args.release is not None, "Set the model's amended D4 CONFIRM release.")
    binding = None if args.model == "aya" else prebind(args, store, lock, checkpoint, amendment)
    refs, parameters, arrays = frozen(args, store, lock, checkpoint, args.model)
    inputs = dict(provenance(args), model=args.model, release=args.release, prebinding=binding,
                  design=DESIGN, scopes=SCOPES[args.model], parameters=parameters)
    namespace = f"track_d/results/d4_track_e/{args.model}/{fingerprint(inputs)}"
    markers = list(within(store.root, "phase5/" + namespace).glob("*/_COMPLETE.json"))
    check(len(markers) <= 1, "Multiple completed Track E score receipts for this release")
    name = "P5_D4_TRACK_E_SCORE_" + args.model.upper()
    if markers:
        ref = store.ref(markers[0])
        verify_output(store, ref, SCORE, inputs)
        receipt(name, ref)
        return
    identity = revised_identity(args, lock, amendment)
    release = read(store, args.release, "release", identity)
    read(store, release["smoke"], "smoke",
         dict(identity, verified=True, split="FIT", prefix_parity=True, legacy_smoke=release["legacy_smoke"]))
    if release["legacy_smoke"]:
        read(store, release["legacy_smoke"], "smoke",
             dict(legacy_identity(args, lock), verified=True, split="FIT"))
    rows, targets = eval_inputs(store, lock)
    active = lanes(amendment["design"], args.model)
    data, reused = panels(args, store, lock, identity, release, active, rows, targets)
    cells = {lane: {(key[1], key[2], key[-2]):item for key, item in records.items()}
             for lane, records in data.items()}
    count = len(lock["ids"])
    saved = store.array(args.amendment, "bootstrap.npy", "<i2", (N_DRAWS, count))
    check((saved >= 0).all() and (saved.sum(1) == count).all(), "Invalid D4 bootstrap weights")
    mass = np.vstack((np.ones(count, dtype=np.float64), saved))
    index = {iid: i for i, iid in enumerate(lock["ids"])}
    report = {}
    if "abstain" in arrays:
        report["abstain"] = score_abstain(args, lock, cells, targets, index, mass,
                                         parameters["abstain"], arrays["abstain"])
    if "offset" in arrays:
        report["offset"] = score_offset(lock, data, cells, targets, index, mass,
                                       parameters["offset"], arrays["offset"])
    body = dict(inputs, report=report, reused_legacy_rows=reused)
    upstream = [args.lock, args.amendment, args.e_checkpoint, args.release, *refs.values()]
    if binding:
        upstream.append(binding)
    ref = publish_body(store, namespace, SCORE, body, upstream)
    if "abstain" in report:
        print(f"{args.model} E2 held-out verdict: {report['abstain']['verdict']}", flush=True)
    if "offset" in report:
        print(f"{args.model} E1-B scope: {SCOPES[args.model]['offset']}", flush=True)
    receipt(name, ref)


def join(args, store, lock, checkpoint, amendment):
    check(args.core and isinstance(args.track_e_scores, dict) and set(args.track_e_scores) == set(MODELS),
          "Provide the D4 core checkpoint and Track E scores for all three models.")
    core = read(store, args.core, "checkpoint", dict(plan_ref=args.plan, audit=args.audit,
        d2=args.d2, d3=args.d3, confirm_lock=args.lock, amendment=args.amendment, track_e=None))
    binding = prebind(args, store, lock, checkpoint, amendment)
    companion = {}
    for model in MODELS:
        identity = revised_identity(model_args(args, model), lock, amendment)
        primary = read(store, core["confirm_scores"][model], "score", identity)
        evidence = verify_output(store, args.track_e_scores[model], SCORE, dict(provenance(args),
            model=model, release=primary["release"], prebinding=None if model == "aya" else binding,
            scopes=SCOPES[model], design=DESIGN))
        companion[model] = dict(reference=args.track_e_scores[model], scopes=evidence["scopes"],
                                report=evidence["report"])
    body = dict(core, core_checkpoint=args.core,
                track_e=dict(checkpoint=args.e_checkpoint, prebinding=binding, models=companion, design=DESIGN))
    ref = publish(store, "plans/d4_checkpoint_track_e", "checkpoint", body,
                  [args.core, args.e_checkpoint, binding, *args.track_e_scores.values()])
    receipt("P5_D4_CHECKPOINT", ref)


def main():
    parser = args_for(__doc__, amendment=True)
    parser.add_argument("task", choices=("bind", "gpu", "score", "join"))
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--e-checkpoint", type=json.loads, required=True)
    for flag in ("release", "core", "track-e-scores"):
        parser.add_argument("--" + flag, type=json.loads)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--cache", type=Path, default=Path("/content/p5-d3-hf"))
    args = parser.parse_args()
    store, _, lock, amendment = bind(args)
    check(not amendment["design"]["include_consistent"], "Track E integration uses the two-arm D4 amendment.")
    checkpoint = e_checkpoint(args, store, lock)
    if args.task == "bind":
        receipt("P5_D4_TRACK_E_BINDING", prebind(args, store, lock, checkpoint, amendment, publish_if_missing=True))
    elif args.task == "gpu":
        check(args.model in ("qwen", "gemma"), "Keep Aya on its existing GPU notebook.")
        prebind(args, store, lock, checkpoint, amendment)
        from .confirm_v2.gpu import Runner
        Runner(args).run()
    elif args.task == "score":
        check(args.model in MODELS, "Select a model to score.")
        score(args, store, lock, checkpoint, amendment)
    else:
        join(args, store, lock, checkpoint, amendment)


if __name__ == "__main__":
    main()
