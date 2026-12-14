"""Verify and synthesize the P1 Part C SCREEN reports without rescoring."""
import argparse
import json
import math
from pathlib import Path

from src.common.contracts import LANGUAGES, fingerprint
from src.common.data import json_bytes, run_metadata
from src.common.storage import file_sha256, phase1_root, publish
from src.postlim.aya_setup import SOURCE_COMMIT, read
from src.postlim.p1b_stage1 import MODELS, POOLS, check
from src.postlim.p1b_stage2 import existing
from src.postlim.p1b_stage4 import KIND as PART_B, MATCHED, verdict
from src.postlim.p1c_stage4 import AREA, ARMS, EFFECTS, GATE, REPORT, load_lane
from src.stage3.artifacts import Store
from src.stage3.data import runtime

ROOT = Path(__file__).resolve().parents[2]
KIND = "p1c_screen_synthesis"
VIEWS = {"all", *LANGUAGES}
ENDPOINTS = ("transfer", "diagonal", "gap_reduction")
POS = "consequential_positive"
EQ = "practically_equivalent"


def interval(row, draws):
    estimate, lo, hi = (row[k] for k in ("estimate", "lower", "upper"))
    valid = row["valid_draws"]
    check(row["total_draws"] == draws and type(valid) is int and 0 <= valid <= draws
          and (estimate is None or math.isfinite(estimate)), "Invalid estimate or draw count")
    check((lo is None and hi is None) if not valid else
          (lo is not None and hi is not None and math.isfinite(lo) and math.isfinite(hi) and lo <= hi),
          "Invalid interval limits")


def effect_sign(rows):
    a, b, c = (rows[k]["estimate"] for k in ENDPOINTS)
    if all(x is not None for x in (a, b, c)):
        check(math.isclose(a-b, c, rel_tol=0, abs_tol=1e-12), "Wrong transfer-minus-diagonal effect")


def verify_stage2(body, design):
    draws = design["bootstrap_draws"]
    check(set(body["token_analysis"]) == set(POOLS) and set(body["anchor"]) == set(body["support"]),
          "Incomplete Stage 2 arms or scopes")
    for anchor in body["anchor"].values():
        check(set(anchor["views"]) == VIEWS, "Incomplete anchor languages")
        for panel in anchor["views"].values():
            check(set(panel["interaction"]) == set(ENDPOINTS), "Incomplete anchor endpoints")
            for row in panel["interaction"].values():
                interval(row, draws)
            effect_sign(panel["interaction"])
    for scopes in body["token_analysis"].values():
        check(set(scopes) == set(MATCHED), "Incomplete token scopes")
        for scope, payload in scopes.items():
            check(set(payload["views"]) == VIEWS, "Incomplete token languages")
            for panel in payload["views"].values():
                for half in ("early", "late", "average"):
                    rows = {k: panel[k][half] for k in ENDPOINTS}
                    effect_sign(rows)
                    for key, row in rows.items():
                        interval(row, draws)
                        check(panel["status"][key][half] ==
                              verdict(row, design, body["support"][scope]["primary_status"], signed=True),
                              "Stage 2 token status differs")


def verify_scaling(store, ref, model, stage2_ref, stage2, plan):
    kind = "p1c_screen_scaling"
    body = store.json(ref, "body.json", kind)
    expected = dict(schema="p1c.screen_scaling.v1", model=model, stage2=stage2_ref,
                    readiness=stage2["readiness"], plan=stage2["plan"], anchor=stage2["scores"],
                    confirm_excluded=True, support=stage2["support"])
    check(all(body[k] == v for k, v in expected.items()) and stage2["endpoint_audit"]["status"] == "passed"
          and 0 <= body["max_anchor_delta"] <= 1e-9, f"Wrong scaling handoff for {model}")
    feature = body["feature_release"]
    check(store.marker(ref, kind)[2]["upstream_artifacts"] ==
          [stage2_ref, stage2["readiness"], stage2["scores"], *([feature] if feature else []),
           *body["score_chunks"]], "Wrong scaling parents")
    design = plan["design"]
    check(set(body["reports"]) == set(stage2["support"]), "Incomplete scaling scopes")
    for scope, arms in body["reports"].items():
        check(set(arms) == {f"{h}|{v}|{arm}" for h, v in (POOLS, POOLS[::-1])
                            for arm in ("mean_only", "alternate_view")}, "Wrong scaling arms")
        for views in arms.values():
            check(set(views) == VIEWS, "Incomplete scaling languages")
            for panel in views.values():
                effects = panel["effects"]
                check(set(effects) == set(ENDPOINTS) == set(panel["status"]), "Incomplete scaling endpoints")
                for key, row in effects.items():
                    interval(row, design["bootstrap_draws"])
                    check(panel["status"][key] == verdict(row, design, body["support"][scope]["primary_status"],
                                                          signed=True), "Scaling status differs")
                for key in ("original_transfer", "original_diagonal", "adjusted_transfer", "adjusted_diagonal"):
                    interval(panel[key], design["bootstrap_draws"])
                effect_sign(effects)
    return body


def verify_quartet(store, explicit, model, gate_ref, gate, stage2_ref, stage2, p, plan):
    context = dict(schema="p1c.quartet_analysis.v1", model=model, gate=gate_ref, stage2=stage2_ref,
                   scores=stage2["scores"], cohorts=p["part_b_cohorts"], confirm_excluded=True,
                   contrasts=gate["lanes"][model], implementation_sha256=gate["implementation_sha256"])
    folder = store.root / f"{AREA}/{model}/{fingerprint(context)}"
    if explicit is None:
        candidates = list(folder.glob("*/*/_COMPLETE.json"))
        check(len(candidates) == 1, f"Expected one completed Stage 4 report for {model} under {folder}")
        explicit = store.ref(candidates[0])
    body = store.json(explicit, "body.json", REPORT)
    scopes = set(context["contrasts"])
    check(all(body[k] == v for k, v in context.items())
          and body["draw_rule"] == "original_16_ordered_four_slots"
          and body["support"] == {s: stage2["support"][s] for s in scopes}
          and store.marker(explicit, REPORT)[2]["upstream_artifacts"] ==
          [gate_ref, stage2_ref, stage2["scores"], p["part_b_cohorts"]], "Wrong quartet lineage")
    check(set(body["results"]) == set(POOLS) and body["stage2_mean_minus_later"] ==
          {pool: {s: stage2["token_analysis"][pool][s]["views"] for s in scopes} for pool in POOLS},
          "Wrong quartet heads or Stage 2 references")
    design = plan["design"]
    for by_scope in body["results"].values():
        check(set(by_scope) == scopes, "Incomplete quartet scopes")
        for scope, views in by_scope.items():
            check(set(views) == VIEWS, "Incomplete quartet languages")
            for panel in views.values():
                for endpoint in ("transfer", "diagonal"):
                    check(set(panel[endpoint]) == set(ARMS), "Incomplete quartet arms")
                    for row in panel[endpoint].values():
                        interval(row, design["bootstrap_draws"])
                effects = panel["effects"]
                check(set(effects) == set(ENDPOINTS), "Incomplete quartet endpoints")
                for rows in effects.values():
                    check(set(rows) == set(EFFECTS), "Incomplete quartet contrasts")
                    for row in rows.values():
                        interval(row, design["bootstrap_draws"])
                        check(row["status"] == verdict(row, design, body["support"][scope]["primary_status"],
                                                       signed=True), "Quartet status differs")
                for contrast in EFFECTS:
                    effect_sign({k: effects[k][contrast] for k in ENDPOINTS})
    return explicit, body


def describe(row, status=None):
    a, b, c = (row[k] for k in ("estimate", "lower", "upper"))
    value = "undefined" if a is None else f"{100*a:+.2f}"
    limits = "interval unavailable" if b is None else f"[{100*b:+.2f}, {100*c:+.2f}]"
    label = f", {status}" if status else ""
    return f"{value} {limits} ({row['valid_draws']}/{row['total_draws']}{label})"


def budget_readout(statuses):
    if statuses["four_minus_adjacent"] == statuses["four_minus_spread"] == POS:
        return "Four tokens improve transfer against both two-token comparators."
    if statuses["four_minus_adjacent"] == POS:
        return "Four tokens improve over adjacent pairs. The dispersed-pair comparison does not establish a consequential improvement."
    if statuses["four_minus_adjacent"] == EQ:
        return "Four tokens and adjacent pairs are practically equivalent at the locked margin."
    return "Carry the signed quartet statuses into interpretation. No consequential positive four-minus-adjacent effect was established."


def report_model(lines, model, stage2, part_b, scaling, quartet, design):
    lines.extend((f"## {model}", "", "### Frozen-head portability", ""))
    anchor = stage2["anchor"]["full_anchor"]["views"]["all"]
    lines.append(f"Endpoint audit **{stage2['endpoint_audit']['status']}**. "
                 f"Original positive absolute interaction gate **{'passed' if anchor['original_gate'] else 'failed'}**.")
    lines.append("")
    for name, row in anchor["interaction"].items():
        lines.append(f"- {name} interaction {describe(row, anchor['interaction_status'][name])}")
    lines.append("")
    lines += ["| Training pool / evaluated pool | Transfer AUROC | Diagonal AUROC |",
              "|---|---|---|"]
    for name, arm in anchor["panels"].items():
        lines.append(f"| {name.replace('|', ' / ')} | {describe(arm['transfer'])} | {describe(arm['diagonal'])} |")
    lines += ["", "### Shared matched cohort", ""]
    scope = "shared_matched"
    support = stage2["support"][scope]
    lines.append(f"Images {len(support['screen_indices'])}. Primary support **{support['primary_status']}**.")
    lines.append("")
    tokens = stage2["token_analysis"][POOLS[0]][scope]["views"]
    early = part_b["explanations"][POOLS[0]][scope]["aggregates"]
    for metric in ("position_singleton", "aggregation_average"):
        row = early["all"]["metrics"][metric]
        lines.append(f"- Part B {metric} {describe(row, verdict(row, design, support['primary_status'], signed=True))}")
    for half in ("early", "late", "average"):
        rows = tokens["all"]
        lines.append(f"- Mean minus later singleton, {half}. " + "; ".join(
            f"{k} {describe(rows[k][half], rows['status'][k][half])}" for k in ENDPOINTS))
    for arm, views in scaling["reports"][scope].items():
        panel = views["all"]
        lines.append(f"- Scaling {arm.replace('|', ' / ')}. " + "; ".join(
            f"{k} {describe(panel['effects'][k], panel['status'][k])}" for k in ENDPOINTS))
    decisions = {}
    if quartet is not None and scope in quartet["support"]:
        effects = quartet["results"][POOLS[0]][scope]["all"]["effects"]
        for contrast in EFFECTS:
            lines.append(f"- Quartet {contrast}. " + "; ".join(
                f"{k} {describe(effects[k][contrast], effects[k][contrast]['status'])}" for k in ENDPOINTS))
        decisions = {k: effects["transfer"][k]["status"] for k in EFFECTS}
        lines.extend(("", budget_readout(decisions)))
    lines += ["", "### Receiving-language and scope checks", "",
              "| Scope | Language | Mean minus later transfer | Reverse swap rescaling transfer | Quartet primary transfer |",
              "|---|---|---|---|---|"]
    for panel_scope in MATCHED:
        for lang in LANGUAGES:
            token = stage2["token_analysis"][POOLS[0]][panel_scope]["views"][lang]
            reverse = scaling["reports"][panel_scope][f"{POOLS[1]}|{POOLS[0]}|alternate_view"][lang]
            quartet_text = "unscheduled"
            if quartet is not None and panel_scope in quartet["support"]:
                row = quartet["results"][POOLS[0]][panel_scope][lang]["effects"]["transfer"][quartet["contrasts"][panel_scope]]
                quartet_text = describe(row, row["status"])
            lines.append(f"| {panel_scope} | {lang} | {describe(token['transfer']['average'], token['status']['transfer']['average'])} "
                         f"| {describe(reverse['effects']['transfer'], reverse['status']['transfer'])} | {quartet_text} |")
    lines.extend(("", "Mean-trained head sensitivity on the shared matched cohort.", ""))
    sensitivity = stage2["token_analysis"][POOLS[1]][scope]["views"]["all"]
    lines.append(f"- Mean minus later singleton transfer {describe(sensitivity['transfer']['average'], sensitivity['status']['transfer']['average'])}")
    if decisions:
        row = quartet["results"][POOLS[1]][scope]["all"]["effects"]["transfer"][quartet["contrasts"][scope]]
        lines.append(f"- Locked quartet transfer {describe(row, row['status'])}")
    lines.append("")
    return dict(original_gate=anchor["original_gate"], quartet_primary=decisions,
                mean_later=tokens["all"]["status"]["transfer"]["average"],
                reverse_scaling=scaling["reports"][scope][f"{POOLS[1]}|{POOLS[0]}|alternate_view"]["all"]["status"])


def synthesize(root, protocol, gate_ref, stage3_refs, stage4_refs):
    store = Store(root, protocol)
    gate = store.json(gate_ref, "body.json", GATE)
    _, _, marker = store.marker(gate_ref, GATE)
    store.dataset = marker["dataset_fingerprint"]
    check(set(stage3_refs) == set(MODELS) and set(stage4_refs) <= set(MODELS)
          and gate["schema"] == "p1c.quartet_gate.v1" and gate["confirm_excluded"] is True
          and set(gate["stage2"]) == set(gate["lanes"]) == set(MODELS)
          and gate["decision"] == ("run" if any(gate["lanes"].values()) else "skip")
          and marker["upstream_artifacts"] == [gate["plan"], *(gate["stage2"][m] for m in MODELS)],
          "Invalid synthesis inputs or gate")
    inputs, decisions = {}, {}
    lines = ["# P1 Part C SCREEN decision register", "",
             "Effects and AUROC values use percentage-point units. Intervals are paired within each model. "
             "All findings are exploratory. CONFIRM stayed closed.", ""]
    for model in MODELS:
        stage2_ref = gate["stage2"][model]
        stage2, p, plan, _, _, _, _ = load_lane(store, stage2_ref, model)
        check(stage2["plan"] == gate["plan"] and set(gate["lanes"][model]) <= set(MATCHED)
              and set(gate["lanes"][model].values()) <= set(EFFECTS), "Wrong lane in gate")
        verify_stage2(stage2, plan["design"])
        b_ref = p["part_b_analyses"][model]
        part_b = store.json(b_ref, "body.json", PART_B)
        check(part_b["model"] == model and part_b["screen_release"] == stage2["scores"]
              and part_b["cohorts"] == p["part_b_cohorts"] and part_b["bootstrap"] == plan["bootstrap"]
              and part_b["confirm_excluded"] is True, "Wrong Part B lineage")
        scaling = verify_scaling(store, stage3_refs[model], model, stage2_ref, stage2, plan)
        q_ref = quartet = None
        if gate["lanes"][model]:
            q_ref, quartet = verify_quartet(store, stage4_refs.get(model), model, gate_ref, gate,
                                            stage2_ref, stage2, p, plan)
        else:
            check(model not in stage4_refs, f"Unexpected quartet input for {model}")
        inputs[model] = dict(part_b=b_ref, stage2=stage2_ref, stage3=stage3_refs[model], stage4=q_ref)
        decisions[model] = report_model(lines, model, stage2, part_b, scaling, quartet, plan["design"])
        print(f"Verified and summarized {model}", flush=True)
    lines += ["## Held-out candidates", "",
              "- Lock the directional swap effects and the absolute versus diagonal-relative estimands before confirmation. "
              "Retain the original interaction outcome.",
              "- Evaluate position at equal count and aggregation against the later singleton on fixed cohorts. "
              "Use the signed results above to choose a small set of predeclared contrasts.",
              "- Advance the quartet budget contrast only where it changes the interpretation. Use the dispersed-pair result "
              "to qualify that claim. Treat rescaling as a diagnostic and keep visual sensitivity on hold.",
              "- Freeze the confirmation inventory, margins and multiplicity rule before opening CONFIRM. "
              "Keep these exact upstream references for independent replay.", ""]
    context = dict(schema="p1c.screen_synthesis.v1", plan=gate["plan"], gate=gate_ref, inputs=inputs,
                   implementation_sha256=file_sha256(Path(__file__)), confirm_excluded=True)
    body = dict(context, decisions=decisions)
    markdown = "\n".join(lines)
    namespace = f"results/postlim/p1c/stage5/{fingerprint(context)}"
    parents = [gate["plan"], gate_ref, *(v for lane in inputs.values() for v in lane.values() if v)]
    ref = existing(store, namespace)
    if ref is None:
        meta = run_metadata(KIND, protocol, SOURCE_COMMIT, store.dataset, "persistent-drive")
        meta.update(model_fingerprint=None, upstream_artifacts=parents, software_versions=runtime(),
                    worker_sha256=context["implementation_sha256"])
        folder = publish(root, f"{namespace}/{meta['run_id']}", meta,
                         {"body.json": json_bytes(body), "decision_register.md": markdown.encode("utf-8")})
        ref = store.ref(folder / "_COMPLETE.json")
    reader = Store(root, protocol)
    reader.dataset = store.dataset
    check(reader.marker(ref, KIND)[2]["upstream_artifacts"] == parents
          and reader.json(ref, "body.json", KIND) == body
          and reader.payload(ref, "decision_register.md", KIND).decode("utf-8") == markdown,
          "Stage 5 readback differs")
    return ref, markdown


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-root", required=True)
    parser.add_argument("--gate", required=True, type=json.loads)
    parser.add_argument("--stage3", required=True, type=json.loads)
    parser.add_argument("--stage4", default={}, type=json.loads)
    args = parser.parse_args()
    ref, markdown = synthesize(phase1_root(args.phase1_root), read(ROOT / "configs/protocol.json"),
                               args.gate, args.stage3, args.stage4)
    print(markdown)
    print("P1C_STAGE5 =", json.dumps(ref), flush=True)


if __name__ == "__main__":
    main()
