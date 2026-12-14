"""Reconcile frozen Track D score reports and publish verified paper tables."""

import json
import math
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

from src.common.data import json_bytes, run_metadata
from src.common.storage import file_sha256, publish
from src.stage2.schema import check

from .b4_checkpoint import decision as c1_decision
from .confirm_v2.plan import MIN_DRAWS, amendment_body, design, revised_identity
from .contracts import GATES, LANGUAGES, MODELS
from .d1_audit import cue_audit, verify_joint_summary
from .d1_common import unique_refs
from .d2_checkpoint import depth_policy
from .d3_checkpoint import verdict as d3_verdict
from .d4_shared import execution, implementation
from .prepare import BASE_COMMIT
from .stage2 import cli, explicit_ref, load_plan, receipt
from .track_e_confirm import DESIGN as E_DESIGN, PREBIND, SCORE, SCOPES, provenance

SCHEMA = "phase5.d5.synthesis.v1"
KIND = "p5_track_d_synthesis"
CANDIDATE = "p5_track_d_synthesis_pending"
CASES = ("cue_conf_auc", "truth_auc_c", "auroc_drop", "flip_asymmetry")
REPLAY = "frozen score body reconciliation and fresh-process release readback"


def require_fields(body, expected, label):
    for key, value in expected.items():
        check(key in body and body[key] == value, f"{label}: inconsistent {key}")


class Reader:
    """Authenticate JSON payloads and completion markers without opening arrays."""

    def __init__(self, store):
        self.store = store
        self.refs = []

    def body(self, ref, kind, **expected):
        ref = explicit_ref(ref)
        body = self.store.json(ref, "body.json", kind)
        require_fields(body, expected, kind)
        self.refs.append(ref)
        return body

    def marker(self, ref, kind):
        ref = explicit_ref(ref)
        _, _, marker = self.store.marker(ref, kind)
        self.refs.append(ref)
        return marker

    def models(self, refs, kind, **expected):
        check(set(refs) == set(MODELS), f"{kind}: model inventory differs")
        return {model: self.body(refs[model], kind, model=model, **expected) for model in MODELS}


def bound_decision(metric, saved, threshold, *, inclusive=False, point_floor=None):
    lower = saved["adjusted_lower"]
    point = metric["estimate"]
    valid = metric["valid_draws"]
    check(type(valid) is int and 0 <= valid <= 20_000, "D4 CONFIRM valid draw count differs")
    check((lower is not None) == (point is not None and valid >= MIN_DRAWS),
          "D4 adjusted bound and support disagree")
    if lower is not None:
        check(math.isfinite(lower) and math.isfinite(point), "Nonfinite D4 bound")
    passed = lower is not None and (lower >= threshold if inclusive else lower > threshold)
    passed = passed and (point_floor is None or point > point_floor)
    expected = dict(adjusted_lower=lower, threshold=threshold, point_floor=point_floor, passed=passed)
    check(saved == expected, "D4 saved threshold or pass flag disagrees with its signed estimate and bound")
    return expected


def reconcile_confirm(model, body, options):
    check(set(body["languages"]) == set(body["h1_components"]) == set(LANGUAGES),
          "Incomplete D4 CONFIRM language inventory")
    companion = model in ("aya", "qwen")
    h1, h2 = {}, {}
    tests = {"truth_auc_c": (options["truth_floor"], True), "cue_conf_auc": (options["cue_floor"], True)}
    if companion:
        tests["auroc_drop"] = (options["drop_floor"], False)
    if model == "qwen":
        tests["flip_asymmetry"] = (0., False)
    check(set(body["h2_descriptive"]) == (set(LANGUAGES) if companion else set()),
          "D4 H2 changed its model scope")
    check(set(body["random_unmatched"]) == set(LANGUAGES), "D4 random inventory differs")
    for lang in LANGUAGES:
        row, gates = body["languages"][lang], body["h1_components"][lang]
        check(set(gates) == set(tests), "Unexpected D4 H1 component")
        h1[lang] = {metric: bound_decision(row[metric], gates[metric], floor, inclusive=inclusive)
                    for metric, (floor, inclusive) in tests.items()}
        if companion:
            saved = body["h2_descriptive"][lang]
            check(type(body["random_unmatched"][lang]) is int and body["random_unmatched"][lang] >= 0,
                  "Invalid random unmatched count")
            h2[lang] = dict(
                rescue_gain=bound_decision(row["rescue_gain"], saved["rescue_gain"], options["rescue_floor"]),
                specificity=bound_decision(row["specificity"], saved["specificity"],
                    options["specificity_lower_floor"], point_floor=options["specificity_point_floor"]),
                neutral_safety=bound_decision(row["neutral_safety"], saved["neutral_safety"],
                    options["neutral_floor"], inclusive=True),
                all_random_matched=body["random_unmatched"][lang] == 0)
            check(saved == h2[lang], "D4 H2 norm support or gate differs")
    return h1, h2


def panel_support(plan, category_order, mode):
    check(plan["categories"] == list(plan["panels"]) or set(plan["categories"]) == set(plan["panels"]),
          "D4 categories and panels differ")
    ids = set(plan["ids"])
    check(len(ids) == len(plan["ids"]) and bool(ids), "Invalid D4 image inventory")
    output = {}
    if mode == "external":
        check(plan["exact_overlap_count"] == 0, "External lock includes exact XM3600 overlap")
        target = {row["image_id"]: dict(zip(category_order, row["values"], strict=True))
                  for row in plan["targets"]}
        caption_rows = {(row["image_id"], row["language"]) for row in plan["records"]}
        check(caption_rows == {(iid, lang) for iid in ids for lang in LANGUAGES}
              and len(caption_rows) == len(plan["records"]) and set(plan["caption_sources"]) == ids
              and set(target) == ids and len(target) == len(plan["targets"]), "External aligned inventory differs")
    for category in plan["categories"]:
        members = plan["panels"][category]
        check(set(members) <= ids and len(set(members)) == len(members) and len(members) > 0,
              "D4 panel contains missing or duplicate images")
        report = {"images": len(members)}
        if mode == "external":
            vals = [target[i][category] for i in members]
            check(all(v in (0, 1) for v in vals), "External panel includes an unknown target")
            pos, neg = sum(vals), len(vals) - sum(vals)
            check(pos == neg and min(pos, neg) >= 20, "External panel is unbalanced or has insufficient support")
            report.update(positive=pos, negative=neg)
        output[category] = report
    return output


def geometry_report(raw, saved):
    pairs = raw["geometry"]
    check(bool(pairs) and len({(p["yes"], p["no"]) for p in pairs}) == len(pairs),
          "Invalid E1-A continuation inventory")
    chosen = min(pairs, key=lambda p: (-p["screen_frequency"], p["yes"], p["no"]))
    norm = chosen["norm_weighted"]
    mean = sum(abs(value) for value in norm["truth_cosines"]) / len(norm["truth_cosines"])
    check(math.isclose(mean, norm["mean_absolute_truth"], rel_tol=0., abs_tol=1e-12), "E1-A mean mismatch")
    ratio = abs(norm["cue_polarity_cosine"]) / mean if mean else None
    expected = norm["cue_to_truth_ratio"]
    check(ratio is expected is None or ratio is not None and expected is not None
          and math.isclose(ratio, expected, rel_tol=0., abs_tol=1e-12), "E1-A ratio mismatch")
    require_fields(saved, dict(dominant_tokens={k: chosen[k] for k in ("yes", "no", "screen_frequency")},
                               token_pair_count=len(pairs), norm_weighted={k: norm[k] for k in saved["norm_weighted"]}),
                   "E3 geometry")
    return dict(saved, screen_behavior=raw["behavior"])


def format_report(item, e35, e38):
    check(item["cue_override"] == cue_audit(e38), "D1-A cue audit differs from B3 E38")
    gates = []
    for lang in LANGUAGES:
        joint = item["joint"][lang]
        verify_joint_summary(joint["strict"], e35["contexts"][lang]["joint"]["summary"])
        for metric, delta in joint["relaxed_minus_strict"].items():
            a, b = joint["relaxed"][metric]["estimate"], joint["strict"][metric]["estimate"]
            check(delta["estimate"] is None if None in (a, b) else
                  delta["estimate"] is not None and math.isclose(delta["estimate"], a-b, abs_tol=1e-12),
                  "D1-A relaxed-minus-strict points disagree")
        stat = joint["multi_minus_singleton_recall"]
        gates.append(stat["valid_draws"] >= GATES["draws_min"] and stat["upper"] is not None and stat["upper"] < 0)
    expected = "eligible_for_explicit_review" if all(gates) else "skip_no_multi_object_drop"
    check(item["strict_e35_parity"] and item["e36_gate"] == expected, "D1-A parser or E36 gate differs")
    return item


def examine_d4(reader, checkpoint, upstream, plan):
    shared = dict(plan_ref=checkpoint["plan_ref"], audit=checkpoint["audit"], d2=checkpoint["d2"],
                  d3=checkpoint["d3"], implementation=implementation())
    lock_ref, amendment_ref, ext_ref = (checkpoint[k] for k in ("confirm_lock", "amendment", "external_lock"))
    lock = reader.body(lock_ref, "p5_d4_confirm_lock", **shared, mode="confirm",
                       confirm_authorized=True, scope="balanced")
    external = reader.body(ext_ref, "p5_d4_ext_plan", **shared, mode="external", confirm_authorized=False)
    check(len(lock["ids"]) == 720 and not (set(lock["ids"]) & {i for ids in plan["common"]["ids"].values() for i in ids}),
          "CONFIRM inventory overlaps a previous role or differs from locked size")
    check(lock["design"] == execution(lock) and external["design"] == execution(external), "Original D4 design differs")
    args = Namespace(**{**shared, "plan": checkpoint["plan_ref"], "lock": lock_ref, "amendment": amendment_ref})
    options = design(False)
    amendment = reader.body(amendment_ref, "p5_d4_confirm_amendment", **amendment_body(args, lock, options))
    core = reader.body(checkpoint["core_checkpoint"], "p5_d4_checkpoint", track_e=None)
    expected_core = {k: val for k, val in checkpoint.items() if k not in ("core_checkpoint", "track_e")}
    check({k: v for k, v in core.items() if k != "track_e"} == expected_core, "Integrated and core D4 bodies differ")
    track = checkpoint["track_e"]
    check(track["checkpoint"] == upstream["e3"] and track["design"] == E_DESIGN, "Wrong Track E integration")
    args.e_checkpoint = upstream["e3"]
    bind = reader.body(track["prebinding"], PREBIND, **provenance(args), design=E_DESIGN)
    external_scores = reader.models(checkpoint["external_scores"], "p5_d4_score", lock=ext_ref, mode="external",
                                    implementation=shared["implementation"], categories=external["categories"])
    confirm_scores = reader.models(checkpoint["confirm_scores"], "p5_d4_score", lock=lock_ref, mode="confirm",
                                   amendment=amendment_ref, categories=lock["categories"],
                                   analysis_status=options["analysis_status"], conflict_negative_arm="no_cue")
    check(set(track["models"]) == set(MODELS), "Track E report model inventory differs")
    output = {}
    comparisons = 0
    for model in MODELS:
        args.model = model
        conf, ext = confirm_scores[model], external_scores[model]
        identity = revised_identity(args, lock, amendment)
        require_fields(conf, identity, "CONFIRM score")
        for report in (conf, ext):
            keys = ("lock", "mode", "model", "depth", "implementation", "prompt_order")
            reader.body(report["release"], "p5_d4_release", **{item: report[item] for item in keys})
            check(set(report["languages"]) == set(LANGUAGES), "Missing D4 report language")
        h1, h2 = reconcile_confirm(model, conf, options)
        comparisons += sum(len(v) for v in h1.values())
        stored = dict(external=ext["languages"], confirm=conf["languages"], h1=h1, h2_descriptive=h2,
                      h1_model_pass=all(g["passed"] for tests in h1.values() for g in tests.values()),
                      reused_legacy_rows=conf["reused_legacy_rows"])
        check(stored == core["models"][model], "D4 checkpoint aggregate disagrees with its child scores")
        for lang, row in ext["companion_checks"].items():
            metrics = ext["languages"][lang]
            expected = {}
            for metric, floor in (("rescue_gain", 0.), ("specificity", 0.), ("neutral_safety", -.01)):
                score = metrics[metric]
                lo = score["lower"]
                expected[metric] = score["valid_draws"] >= external["design"]["minimum_valid_draws"] and (
                    lo is not None and (lo >= floor if metric == "neutral_safety" else lo > floor))
            check(row == dict(expected, all_random_norms_matched=ext["random_unmatched"][lang] == 0),
                  "External companion gate differs")
        record = track["models"][model]
        e = reader.body(record["reference"], SCORE, **provenance(args), design=E_DESIGN, scopes=SCOPES[model],
                        model=model, release=conf["release"], prebinding=None if model == "aya" else track["prebinding"])
        check(record["report"] == e["report"] and record["scopes"] == e["scopes"]
              and set(e["report"]) == set(e["scopes"]), "Track E report differs from the joined checkpoint")
        if model != "aya":
            require_fields(bind["models"][model], dict(scopes=e["scopes"], parameters=e["parameters"],
                                                       gpu_identity=identity), "Track E prebinding")
        if "abstain" in e["report"]:
            e2 = e["report"]["abstain"]
            check(set(e2["languages"]) == set(LANGUAGES), "Missing E2 language")
            for row in e2["languages"].values():
                lower = row["adjusted_lower"]
                stat = row["contrasts"][E_DESIGN["e2_primary"]]
                check(row["passed"] == (model == "qwen" and lower is not None and lower > 0
                                       and stat["estimate"] is not None and stat["valid_draws"] >= MIN_DRAWS),
                      "E2 held-out gate differs")
            verdict = ("confirmed" if all(r["passed"] for r in e2["languages"].values()) else "not_confirmed"
                       ) if model == "qwen" else "diagnostic"
            check(e2["verdict"] == verdict, "E2 held-out verdict differs")
        output[model] = dict(stored, track_e=e["report"], external_indic_minus_en=ext["indic_minus_en"],
            confirm_indic_minus_en=conf["indic_minus_en"], external_companion_checks=ext["companion_checks"],
            external_random_unmatched=ext["random_unmatched"], confirm_random_unmatched=conf["random_unmatched"])
    check(comparisons == 36, "D4 requires exactly 36 H1 components")
    order = reader.store.protocol["category_order"]
    return output, dict(external=panel_support(external, order, "external"), confirm=panel_support(lock, order, "confirm"),
        external_benchmark=external["benchmark"], external_caption_sources=sorted(set(external["caption_sources"].values())),
        external_unique_images=len(external["ids"]), confirm_unique_images=len(lock["ids"]), h1_components=comparisons)



def assemble(args, store, plan_ref, plan):
    reader = Reader(store)
    check(set(args.inputs) == {"b4", "aya_order_smoke", "aya_order_release", "qwen_order_smoke"},
          "D5 explicit context input inventory differs")
    d4 = reader.body(args.checkpoint, "p5_d4_checkpoint", schema="phase5.d4.checkpoint.v1", plan_ref=plan_ref,
                     ordering=False, analysis_status="post_lock_amendment", conflict_negative_arm="no_cue")
    common = dict(plan_ref=plan_ref, confirm_excluded=True)
    audit_ref, d2_ref, d3_ref = (d4[key] for key in ("audit", "d2", "d3"))
    d1 = reader.body(audit_ref, "p5_d1_audit", **common, schema="phase5.d1.audit.v1", e36_authorized=False)
    b3 = reader.body(d1["checkpoint"], "p5_b3_checkpoint", **common, schema="phase5.b3.checkpoint.v1",
                     provisional=False)
    b4_ref = args.inputs["b4"]
    b4 = reader.body(b4_ref, "p5_b4_checkpoint", **common, schema="phase5.b4.checkpoint.v1",
                     b3_checkpoint=d1["checkpoint"], confirm_authorized=False)
    b4_audit = reader.body(b4["audit"], "p5_b4_audit", **common, checkpoint=d1["checkpoint"],
                           e36_authorized=False)
    d2 = reader.body(d2_ref, "p5_d2_checkpoint", **common, d1_audit=audit_ref, skip_order=True,
                     confirm_authorized=False, schema="phase5.d2.checkpoint.v1")
    d3 = reader.body(d3_ref, "p5_d3_checkpoint", **common, d1_audit=audit_ref, d2_checkpoint=d2_ref,
                     confirm_authorized=False, prompt_order="image_first", sweep_scope="final_layer_v1",
                     schema="phase5.d3.checkpoint.v1")
    e3_ref = d4["track_e"]["checkpoint"]
    e3 = reader.body(e3_ref, "p5_e3_checkpoint", **common, d1_audit=audit_ref, d2_checkpoint=d2_ref, d3=d3_ref,
                     confirm_authorized=False, schema="phase5.e3.checkpoint.v1")
    e3_gate = e3["d4_confirm_bindings"]
    require_fields(e3_gate, dict(existing_confirm_lock=d4["confirm_lock"], applies_to_existing_confirm_lock=False),
                   "E3 lineage")
    ordering = {model: d2["models"][model]["ordering"] for model in MODELS}
    order_evidence = {}
    for key in ("aya_order_smoke", "aya_order_release", "qwen_order_smoke"):
        model, artifact = key.split("_")[0], key.split("_")[-1]
        item = reader.body(args.inputs[key], f"p5_d2_order_{artifact}", **common, model=model, d1_audit=audit_ref,
                           lane="order", schema=f"phase5.d2.order_{artifact}.v1")
        order_evidence[key] = {field: item[field] for field in ("status", "reason")}
        if key == "aya_order_release":
            check(item["smoke"] == args.inputs["aya_order_smoke"] and item["status"] == "unsupported_by_template",
                  "Aya ordering release does not match its unsupported smoke")
    b3_refs = b3["receipts"]
    b35 = reader.models(b3_refs["e35"], "p5_b3_e35_result", **common, schema="phase5.b3.e35.v1")
    b38 = reader.models(b3_refs["e38"], "p5_b3_e38_result", **common, schema="phase5.b3.e38.v1")
    aya_repr = reader.body(b3_refs["aya_repr"], "p5_b3_aya_repr_result", **common, model="aya",
                           schema="phase5.b3.aya_repr.v1")
    reader.marker(b3_refs["track_a"], "p5_track_a_synthesis")
    midpoint = reader.models(b4["score_refs"], "p5_b4_score_result", **common, checkpoint=d1["checkpoint"],
                             schema="phase5.b4.score.v1")
    localize = reader.models(d2["localize"], "p5_d2_localize_score", **common, d1_audit=audit_ref,
                             schema="phase5.d2.localize_score.v1", status="evaluated", midpoint_fit_cv_verified=True)
    final = reader.models(d3["scores"], "p5_d3_score", **common, d1_audit=audit_ref, d2_checkpoint=d2_ref,
                          schema="phase5.d3.score.v1", sweep_scope="final_layer_v1", prompt_order="image_first")
    geometry, format_rows, depth, rescue, mitigation = {}, {}, {}, {}, {}
    upstream = dict(d4=args.checkpoint, d1=audit_ref, d2=d2_ref, d3=d3_ref, e3=e3_ref,
                    b3=d1["checkpoint"], b4=b4_ref)
    d4_rows, support = examine_d4(reader, d4, upstream, plan)
    categories = plan["common"]["categories"]
    for model in MODELS:
        loc = localize[model]
        c1 = midpoint[model]
        screen = final[model]
        # Admit B2 releases only from the matching D2 lineage and B3 completion manifests.
        for key in ("e35", "e38"):
            record = reader.marker(b3_refs[key][model], f"p5_b3_{key}_result")
            check(loc[key] in record["upstream_artifacts"], "B3 differs from D2's B2 release")
            reader.marker(loc[key], "p5_b2_release")
        require_fields(d2["models"][model], depth_policy(model, loc), "D2 depth policy")
        depth[model] = dict(target_depth=d2["models"][model]["target_depth"], ordering=ordering[model],
                            depth_curve=loc["depth_curve"], screen_behavior=loc["behavior"])
        c1_status = c1_decision(c1)
        c1_status["e36_gate"] = b4_audit["models"][model]["e36_gate"]
        check(b4["models"][model] == c1_status and c1["b3"] == b3_refs["e38"][model], "C1 gate or E38 lineage differs")
        verdict, gates = d3_verdict(screen)
        require_fields(d3["models"][model], dict(verdict=verdict, language_gates=gates,
                       score=d3["scores"][model], release=screen["release"], recipe=screen["locked_recipe"],
                       dev_s_gain=screen["dev_s_gain"]), "D3 disposition")
        require_fields(screen, dict(localize_score=d2["localize"][model], e38_b3=b3_refs["e38"][model],
                                    target_depth=depth[model]["target_depth"]), "D3 localization lineage")
        reader.marker(c1["release"], "p5_b4_release")
        reader.marker(loc["release"], "p5_d2_localize_release")
        reader.marker(screen["release"], "p5_d3_release")
        reader.marker(screen["spec"], "p5_d3_rescue_spec")
        rescue[model] = dict(c1=dict(status=c1_status, languages=c1.get("languages", {})),
                            d3=dict(verdict=verdict, gates=gates, languages=screen.get("languages", {}),
                                    recipe=screen["locked_recipe"], dev_s_gain=screen["dev_s_gain"]),
                            confirm=dict(languages=d4_rows[model]["confirm"], gates=d4_rows[model]["h2_descriptive"],
                                         scope="descriptive_companion"))
        format_rows[model] = format_report(d1["models"][model], b35[model], b38[model])
        e1g, e1b, e2 = [reader.body(e3["inputs"][arm][model], kind, **common, model=model,
                                    d1_audit=audit_ref, d2_checkpoint=d2_ref, d3=d3_ref, schema=schema)
                         for arm, kind, schema in (("geometry", "p5_e1_geometry", "phase5.e1.geometry.v1"),
                             ("offset", "p5_e1_offset", "phase5.e1.offset.v1"),
                             ("abstain", "p5_e2_abstain", "phase5.e2.abstain.v1"))]
        check(e1g["categories"] == e2["categories"] == categories, "Track E category inventory differs")
        geometry[model] = geometry_report(e1g, e3["geometry_table"][model])
        held = d4_rows[model]["track_e"]
        mitigation[model] = dict(screen=e2["screen"], screen_support=e2["support"],
                                 screen_disposition=e3["abstain_decisions"][model]["verdict"],
                                 confirm=held.get("abstain"), confirm_scope=SCOPES[model].get("abstain"),
                                 e1b_excluded=dict(excluded=True, screen_status=e1b["status"],
                                     screen=e1b.get("screen", {}), confirm_scope=SCOPES[model].get("offset"),
                                     confirm=held.get("offset")))
    tables = dict(table1_e38_confirm_and_external=dict(support=support, models=d4_rows),
                  table2_d2_depth_curve=depth, table3_e1a_unembedding_geometry=geometry,
                  table4_d3_confirm_causal_rescue=rescue, table5_d1_format_decoupling=format_rows,
                  table6_e2_abstain_screen_vs_confirm=mitigation)
    lineage = dict(upstream, plan=plan_ref, b3_children=b3_refs, d2_scores=d2["localize"],
                   d3_scores=d3["scores"], c1_scores=b4["score_refs"],
                   ordering_smokes={k: v for k, v in args.inputs.items() if k != "b4"},
                   d4_external=d4["external_scores"], d4_confirm=d4["confirm_scores"],
                   d4_track_e={m: node["reference"] for m, node in d4["track_e"]["models"].items()},
                   e3_children=e3["inputs"])
    result = dict(schema=SCHEMA, lineage=lineage, upstream_refs=unique_refs([plan_ref, *reader.refs]),
                  implementation=file_sha256(Path(__file__)), reconciliation=REPLAY,
                  reconciled_tables=tables, claim_register=claim_register(tables, lineage),
                  drawbacks_register=limits(),
                  supplementary_diagnostics=dict(aya_e31=aya_repr["e31"].get("attention_status"),
                                                  d2_ordering=ordering, d2_order_receipts=order_evidence))
    return result


def limits():
    return {
        "external_scope": "External COCO 2017 evidence uses selected mapped categories and machine-translated caption counterparts. Script checks and exact-image hashing leave translation errors, related images and pretraining exposure possible.",
        "aya_lock_timing": "Aya E1-B was scored after collection as a descriptive companion. Qwen and Gemma used the Track E prebinding.",
        "formal_cues": "The fixed English field is a structured cue in all four contexts. Effects may differ with natural-language misleading context.",
        "partial_rescue": "Changes in constrained-logit AUROC, parsed recall, random matching and neutral safety are distinct. Depth, cohort and recipe vary across C1 and D3.",
        "binary_scope": "Binary visual-presence verification measures a constrained behavior. Joint parser results concern the evaluated output format.",
        "checkpoint_scope": "The three checkpoints do not isolate effects of parameter count, training mixture, post-training or architecture.",
        "conflict_arm_shift": "CONFIRM conflict AUROC and the Track E held-out check use no_cue and contradictory. SCREEN Track E used a three-arm mixture.",
    }


def claim_register(tables, refs):
    d4 = tables["table1_e38_confirm_and_external"]["models"]
    rescue = tables["table4_d3_confirm_causal_rescue"]
    geometry = tables["table3_e1a_unembedding_geometry"]
    fmt = tables["table5_d1_format_decoupling"]
    e2 = tables["table6_e2_abstain_screen_vs_confirm"]
    def claim(id, status, scope, data, caveats, receipts):
        return dict(claim_id=id, status=status, evidence_scope=scope, quantitative_summary=data,
                    caveats_and_limits=caveats, authoritative_receipts=unique_refs(receipts))
    drop_models = ("qwen", "aya")
    confirm_drop = all(d4[m]["h1"][lang]["auroc_drop"]["passed"] for m in drop_models for lang in LANGUAGES)
    external_drop = all((r["estimate"] is not None and r["estimate"] > .15 and r["lower"] is not None
                         and r["lower"] > 0 and r["valid_draws"] >= GATES["draws_min"])
                        for m in drop_models for lang in LANGUAGES for r in [d4[m]["external"][lang]["auroc_drop"]])
    truth = all(d4[m]["h1"][lang]["truth_auc_c"]["passed"] for m in MODELS for lang in LANGUAGES)
    behavior = {m: {scope: {lang: {metric: d4[m][scope][lang][metric] for metric in
                    ("no_cue_auroc", "contradictory_auroc", "auroc_drop", "positive_flip", "negative_flip")}
                    for lang in LANGUAGES} for scope in ("confirm", "external")} for m in MODELS}
    all_rescue = {m: bool(rescue[m]["confirm"]["gates"]) and all(
                 all(item if name == "all_random_matched" else item["passed"] for name, item in row.items())
                 for row in rescue[m]["confirm"]["gates"].values()) for m in MODELS}
    ratio = {m: geometry[m]["norm_weighted"]["cue_to_truth_ratio"] for m in MODELS}
    return [
        claim("C1_neutral_vs_contradictory_collapse",
              "external_replicated" if confirm_drop and external_drop else ("confirmed" if confirm_drop else "screen_mechanistic"),
              "SCREEN, 720-image XM3600 CONFIRM and external COCO replication",
              dict(confirm_drop_all_languages=confirm_drop, external_drop_all_languages=external_drop, behavior=behavior),
              "External designation requires a point drop above .15 and paired lower bound above zero in Qwen and Aya in each language. Neutral performance and Indic-minus-English estimates are reported without an equivalence claim.",
              [refs["d1"], *refs["d4_external"].values(), *refs["d4_confirm"].values()]),
        claim("C2_final_layer_truth_persistence", "confirmed" if truth else "screen_mechanistic",
              "D2 SCREEN depth curve and final-layer XM3600 CONFIRM",
              dict(all_models_and_languages_pass=truth, gates={m: {l: d4[m]["h1"][l]["truth_auc_c"] for l in LANGUAGES}
                                                            for m in MODELS}),
              "The probe measures accessible truth at the final block. The comparison leaves the unique source of output degradation unresolved.",
              [*refs["d2_scores"].values(), *refs["d4_confirm"].values()]),
        claim("C3_unembedding_geometry_regimes", "screen_mechanistic", "FIT directions and observed SCREEN answer tokens",
              dict(norm_weighted_cue_to_truth_ratio=ratio),
              "Alignment is a checkpoint-specific geometric association. It leaves the training cause and sufficiency unresolved.",
              list(refs["e3_children"]["geometry"].values())),
        claim("C4_depth_localized_causal_rescue", "screen_mechanistic", "Midpoint C1 and final-layer D3 on SCREEN, descriptive CONFIRM",
              dict(confirm_all_companion_checks_pass=all_rescue, screen={m: rescue[m]["d3"]["verdict"] for m in MODELS}),
              "Use the matched interventions and random controls within each stage. Differences across stages confound hook depth with cohort and intervention recipe.",
              [*refs["c1_scores"].values(), *refs["d3_scores"].values(), *refs["d4_confirm"].values()]),
        claim("C5_methodological_and_abstain_boundaries", "screen_mechanistic",
              "SCREEN format and output diagnostics, FIT prompt ordering and held-out E2",
              dict(e36_gate={m: fmt[m]["e36_gate"] for m in MODELS},
                   qwen_e2_confirm=e2["qwen"]["confirm"]["verdict"]),
              "Scope parser differences to the tested formats. Preserve the differing template support and the change from three to two cue arms.",
              [refs["d1"], refs["d2"], refs["e3"], *refs["d4_track_e"].values()]),
        claim("C6_excluded_e1b_offset", "excluded", "Archive offsets and their SCREEN/CONFIRM diagnostics",
              dict(excluded=True, confirm_scope={m: e2[m]["e1b_excluded"]["confirm_scope"] for m in MODELS}),
              "The synthetic contradictory arm sets cue to the inverse label. A cue-conditioned offset can exploit this shortcut.",
              [*refs["e3_children"]["offset"].values(), *refs["d4_track_e"].values()]),
    ]


def review(body):
    tables = body["reconciled_tables"]
    primary = tables["table1_e38_confirm_and_external"]
    lines = ["# Phase 5 Track D synthesis", "", "Reconciled from frozen per-model score reports.",
             "The held-out H1 gates and descriptive H2 and Track E results retain their original scopes.", "",
             "| Model | Language | CONFIRM neutral AUROC | CONFIRM contradictory AUROC | External drop | CONFIRM truth lower bound |",
             "|---|---|---:|---:|---:|---:|"]
    def display(x):
        return "undefined" if x is None else f"{x:.4f}"
    for model in MODELS:
        row = primary["models"][model]
        for lang in LANGUAGES:
            neutral = row["confirm"][lang]["no_cue_auroc"]["estimate"]
            contra = row["confirm"][lang]["contradictory_auroc"]["estimate"]
            ext = row["external"][lang]["auroc_drop"]["estimate"]
            truth = row["h1"][lang]["truth_auc_c"]["adjusted_lower"]
            lines.append(f"| {model} | {lang} | {display(neutral)} | {display(contra)} | {display(ext)} | {display(truth)} |")
    support = primary["support"]
    lines.extend(["", f"External benchmark: {support['external_benchmark']}. "
                  f"{support['external_unique_images']} selected images across "
                  f"{len(support['external'])} supported categories.", "",
                  "| Model | E1-A cue-to-truth ratio | C1 SCREEN disposition | D3 SCREEN disposition | "
                  "CONFIRM languages clearing all descriptive H2 checks |",
                  "|---|---:|---|---|---:|"])
    geometry = tables["table3_e1a_unembedding_geometry"]
    rescue = tables["table4_d3_confirm_causal_rescue"]
    for model in MODELS:
        result = rescue[model]
        gates = result["confirm"]["gates"]
        passes = sum(all(v if k == "all_random_matched" else v["passed"] for k, v in row.items())
                     for row in gates.values())
        ratio = display(geometry[model]["norm_weighted"]["cue_to_truth_ratio"])
        count = f"{passes}/{len(gates)}" if gates else "unscheduled"
        lines.append(f"| {model} | {ratio} | {result['c1']['status']['status']} | {result['d3']['verdict']} | {count} |")
    qwen = tables["table6_e2_abstain_screen_vs_confirm"]["qwen"]["confirm"]["verdict"]
    lines.extend(["", f"Qwen E2 held-out verdict — {qwen}.", ""])
    lines += ["", "## Claim register", ""]
    for item in body["claim_register"]:
        lines.extend([f"### {item['claim_id']}", "", f"{item['status']} · {item['evidence_scope']}",
                      "", item["caveats_and_limits"], ""])
    lines += ["## Limitations", "", *["- " + entry for entry in body["drawbacks_register"].values()], ""]
    return "\n".join(lines).encode("utf-8")


def publish_report(store, body, kind, upstream):
    meta = run_metadata(kind, store.protocol, BASE_COMMIT, store.dataset, "persistent-drive")
    meta["upstream_artifacts"] = unique_refs(upstream)
    folder = publish(store.root, f"phase5/track_d/releases/{meta['run_id']}", meta, {
        "body.json": json_bytes(body),
        "paper_tables.json": json_bytes(body["reconciled_tables"]),
        "track_d_review.md": review(body),
    })
    return store.ref(folder / "_COMPLETE.json")


def verify_release(args, store, result):
    check(args.release is not None, "Use the explicit candidate or final release reference")
    _, _, marker = store.marker(explicit_ref(args.release))
    kind = marker["kind"]
    check(kind in (CANDIDATE, KIND), "Unexpected D5 release kind")
    verify = store.json(args.release, "body.json", kind)
    expected = dict(result, independent_readback=dict(verified=False, method=REPLAY))
    if kind == KIND:
        receipt_ref = explicit_ref(verify["independent_readback"]["candidate"])
        candidate = store.json(receipt_ref, "body.json", CANDIDATE)
        check(candidate == expected, "Final D5 release differs from its independently replayed candidate")
        expected["independent_readback"] = dict(verified=True, method=REPLAY, candidate=receipt_ref)
    check(verify == expected and store.payload(args.release, "paper_tables.json", kind)
          == json_bytes(result["reconciled_tables"]) and store.payload(args.release, "track_d_review.md", kind)
          == review(result), "D5 fresh-process replay disagrees with the published release")
    print("D5 readback verified.", flush=True)


def main():
    parser = cli(__doc__)
    parser.add_argument("task", choices=("synthesize", "verify-release"))
    for name in ("checkpoint", "inputs", "release"):
        parser.add_argument("--" + name, type=json.loads, required=name != "release")
    args = parser.parse_args()
    store, plan_ref, plan, _ = load_plan(args.phase1_root, "b", args.plan)
    result = assemble(args, store, plan_ref, plan)
    if args.task == "verify-release":
        verify_release(args, store, result)
        return
    candidate = publish_report(store, dict(result, independent_readback=dict(verified=False, method=REPLAY)),
                               CANDIDATE, result["upstream_refs"])
    command = [sys.executable, *(["-S"] if sys.flags.no_site else []), "-u", "-m", "src.phase5.d5_synthesize",
               "verify-release", "--phase1-root", str(args.phase1_root)]
    for name in ("plan", "checkpoint", "inputs"):
        command.extend(("--" + name, json.dumps(getattr(args, name))))
    subprocess.run([*command, "--release", json.dumps(candidate)], check=True)
    final = dict(result, independent_readback=dict(verified=True, method=REPLAY, candidate=candidate))
    ref = publish_report(store, final, KIND, [candidate, *result["upstream_refs"]])
    _, _, marker = store.marker(ref, KIND)
    check(marker["upstream_artifacts"][0] == candidate and store.json(ref, "body.json", KIND) == final
          and store.payload(ref, "paper_tables.json", KIND) == json_bytes(result["reconciled_tables"])
          and store.payload(ref, "track_d_review.md", KIND) == review(result), "Final D5 publication readback differs")
    print(review(result).decode("utf-8"), flush=True)
    receipt("P5_TRACK_D_SYNTHESIS", ref)


if __name__ == "__main__":
    main()
