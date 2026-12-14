"""Reconcile B3 evidence and emit the B4 authorization and locked comparison recipe."""
import json

from src.common.data import json_bytes, run_metadata
from src.common.storage import publish
from src.stage2.schema import check

from .contracts import GATES, LANGUAGES, MODELS
from .prepare import BASE_COMMIT
from .stage2 import cli, load_plan, receipt, verify_output


def interval_positive(row):
    return row.get("valid_draws", 0) >= GATES["draws_min"] and row.get("lower") is not None and row["lower"] > 0


def interval_negative(row):
    return row.get("valid_draws", 0) >= GATES["draws_min"] and row.get("upper") is not None and row["upper"] < 0


def decide(plan, e35, e38, aya_repr):
    table, design = {}, {}
    for model in MODELS:
        contexts, flags = {}, {}
        behavior = e35[model]
        cues = e38.get(model)
        joint_gates, routing_gates, cue_gates = [], [], []
        for lang, row in behavior["contexts"].items():
            visual = row["routing"].get("e31/midpoint_visual_mean", {}).get("auroc_drop")
            if model == "aya":
                visual = aya_repr.get("e31", {}).get("depths", {}).get("16", {}).get(
                    "visual_probe_minus_e35", {}).get(lang)
            cue = cues["languages"].get(lang, {}) if cues is not None else {}
            mode = {
                "multi_object_recall_drop": interval_negative(row["joint"]["multi_minus_singleton_recall"]),
                "visual_to_answer_drop": interval_positive(visual or {}),
                "cue_override": interval_positive(cue.get("conditional_flip", {}).get("overall", {})),
                "format_bottleneck": (row["binary"]["format_compliance"]["estimate"] is not None
                                      and row["binary"]["format_compliance"]["estimate"] < 1),
            }
            flags[lang] = mode
            if lang in LANGUAGES:
                joint_gates.append(mode["multi_object_recall_drop"])
                routing_gates.append(mode["visual_to_answer_drop"])
                cue_gates.append(mode["cue_override"])
            contexts[lang] = dict(visual_to_answer_auroc=visual, probe_to_reporter=row["routing"],
                                  binary=row["binary"]["constrained_logits"],
                                  binary_format=row["binary"]["format_compliance"],
                                  joint_format=row["joint"]["summary"]["format_compliance"],
                                  joint_recall_by_multiplicity=row["joint"]["by_multiplicity"],
                                  joint_multi_minus_singleton=row["joint"]["multi_minus_singleton_recall"],
                                  cue_flip=cue.get("conditional_flip"), cue_support=cue.get("support"))
        indic = behavior["paired_contrasts"]["auroc"]["indic_minus_en"]
        flags["indic_differential"] = interval_negative(indic)
        cue_indic = cues["indic_minus_en"]["overall"] if cues else None
        e36 = all(joint_gates) or all(routing_gates)
        eligible = all(routing_gates) and cues is not None and all(cue_gates)
        if model == "aya":
            eligible &= aya_repr.get("e31", {}).get("attention_status") == "ready"
        design[model] = dict(
            e36=dict(authorized=e36, k=plan["e36"]["k"], bank_role="FIT", query_role="SCREEN",
                     treatment="T59 image-encoder cosine nearest neighbours",
                     controls=["zero demonstrations", "matched random FIT demonstrations at each k",
                               "T60 FIT-trained category guidance"],
                     requires_aya_encoder=model == "aya" and e36),
            visual_routing=dict(eligible=eligible, authorized=False,
                                reason="Requires an exact model-specific FIT intervention and matched-norm control lock"
                                if eligible else "Full cross-context routing and cue evidence or attention capability did not clear",
                                midpoint_layer=plan["common"]["midpoints"][model]),
        )
        table[model] = dict(contexts=contexts, diagnostics=flags, indic_minus_en_binary_auroc=indic,
                            indic_minus_en_cue_flip=cue_indic)
    return table, design


def review(body):
    lines = ["# Phase 5 B3 routing checkpoint", "",
             "Paired SCREEN diagnostics. CONFIRM remained closed.", "",
             "Routing, recall and cue estimates use different endpoints. Read them separately.", "",
             "| Model | E38 | E36 | Aya encoder | Visual rescue |",
             "|---|---|---|---|---|"]
    for model, decisions in body["b4"].items():
        retrieval, rescue = decisions["e36"], decisions["visual_routing"]
        state = "ready" if model in body["receipts"]["e38"] else "pending"
        lines.append(f"| {model} | {state} | {retrieval['authorized']} | "
                     f"{retrieval['requires_aya_encoder']} | {rescue['reason']} |")
    return ("\n".join(lines) + "\n").encode("utf-8")


def run(args):
    store, plan_ref, plan, _ = load_plan(args.phase1_root, "b", args.plan)

    def read(refs, worker, acceptable):
        check(isinstance(refs, dict) and set(refs) in acceptable, f"Incomplete or foreign {worker} model inventory")
        return {m: verify_output(store, ref, f"p5_b3_{worker}_result",
                                 dict(schema=f"phase5.b3.{worker}.v1", plan_ref=plan_ref, model=m,
                                      confirm_excluded=True)) for m, ref in refs.items()}

    e35 = read(args.e35, "e35", [set(MODELS)])
    e38 = read(args.e38, "e38", [set(MODELS), set(MODELS[:2])] if args.allow_pending_aya else [set(MODELS)])
    representation = verify_output(store, args.aya_repr, "p5_b3_aya_repr_result",
                                   dict(schema="phase5.b3.aya_repr.v1", plan_ref=plan_ref,
                                        model="aya", confirm_excluded=True))
    check("e31" in representation and representation.get("e23", {}).get("status") == "evaluated",
          "Expected Aya representation report with evaluated E23 and an explicit E31 disposition")
    track_a = verify_output(store, args.track_a, "p5_track_a_synthesis",
                            dict(schema="phase5.a4.synthesis.v1", confirm_excluded=True))
    check(track_a["independent_readback"]["verified"] is True, "Track A synthesis not verified")
    direction2, = [card for card in track_a["direction_register"] if card["direction"] == 2]
    table, b4 = decide(plan, e35, e38, representation)
    provisional = "aya" not in e38
    if provisional:
        for decisions in b4.values():
            decisions["e36"]["authorized"] = False
            decisions["e36"]["requires_aya_encoder"] = False
    refs = dict(e35=args.e35, e38=args.e38, aya_repr=args.aya_repr, track_a=args.track_a)
    body = dict(schema="phase5.b3.checkpoint.v1", plan_ref=plan_ref, confirm_excluded=True, provisional=provisional,
                receipts=refs, diagnostic_table=table, track_a_direction_2=direction2, b4=b4,
                visual_rescue_lock_pending=True)
    kind = "p5_b3_checkpoint"
    meta = run_metadata(kind, store.protocol, BASE_COMMIT, store.dataset, "persistent-drive")
    meta["upstream_artifacts"] = [plan_ref, *args.e35.values(), *args.e38.values(), args.aya_repr, args.track_a]
    folder = publish(store.root, f"phase5/track_b/plans/b3_checkpoint/{meta['run_id']}", meta,
                     {"body.json": json_bytes(body), "b3_routing_review.md": review(body)})
    ref = store.ref(folder / "_COMPLETE.json")
    check(verify_output(store, ref, kind, {"plan_ref": plan_ref}) == body, "B3 checkpoint readback changed")
    print(review(body).decode("utf-8"))
    receipt("P5_B3_CHECKPOINT", ref)


def main():
    parser = cli(__doc__)
    for key in ("e35", "e38", "aya-repr", "track-a"):
        parser.add_argument("--" + key, type=json.loads, required=True)
    parser.add_argument("--allow-pending-aya", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
