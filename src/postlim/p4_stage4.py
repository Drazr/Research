"""Reconcile the independently replayed CONFIRM reports with Phase 3."""

import argparse
import json
import math
import platform
from pathlib import Path

from src.common.data import json_bytes, run_metadata
from src.common.storage import file_sha256, phase1_root, publish
from src.stage2.schema import check
from src.stage3.artifacts import Store


ROOT = Path(__file__).resolve().parents[2]
MODELS = ("qwen", "gemma", "aya")
LANGS = ("all", "en", "hi", "bn", "te")
LAST, MEAN = "last_caption", "caption_mean"
FAMILIES = {"H1": ("H1",), "H2": ("H2_transfer", "H2_gap"), "H3": ("H3",)}
COMPONENTS = tuple(key for keys in FAMILIES.values() for key in keys)
KIND = "p4_reconciliation"


class Comparison:
    def __init__(self, tolerance):
        self.tolerance = tolerance
        self.differences = []
        self.fields = 0
        self.max_absolute_difference = 0.0

    def compare(self, replay, original, path):
        if isinstance(replay, dict) and isinstance(original, dict):
            for key in sorted(replay.keys() | original.keys()):
                field = f"{path}.{key}"
                if key not in replay or key not in original:
                    self.differences.append(dict(field=field, reason="missing field",
                                                 missing_from="replay" if key not in replay else "reference"))
                else:
                    self.compare(replay[key], original[key], field)
            return
        self.fields += 1
        reason = None
        if type(replay) is float and type(original) is float:
            if not (math.isfinite(replay) and math.isfinite(original)):
                raise ValueError(f"Nonfinite numeric JSON field {path}")
            delta = abs(replay - original)
            self.max_absolute_difference = max(self.max_absolute_difference, delta)
            if (replay > 0, replay < 0) != (original > 0, original < 0):
                reason = "sign mismatch"
            elif delta > self.tolerance:
                reason = "outside absolute tolerance"
        elif type(replay) is not type(original) or replay != original:
            reason = "exact mismatch"
        if reason is not None:
            self.differences.append(dict(field=path, reason=reason, replay=replay, reference=original))


def validate_inventory(report, model):
    check(report["model"] == model, f"{model}: report model differs")
    check(set(report["primary"]) == set(COMPONENTS), f"{model}: incomplete primary table")
    check(set(report["companions"]) == set(LANGS), f"{model}: incomplete anchor panels")
    check(all(set(panel["cells"]) == {f"{h}|{p}" for h in (LAST, MEAN) for p in (LAST, MEAN)}
              for panel in report["companions"].values()), f"{model}: incomplete four-cell panel")
    h3 = report["h3"]
    if h3 is not None:
        check(set(h3["companions"]) == {LAST, MEAN}
              and all(set(panels) == set(LANGS) for panels in h3["companions"].values()),
              f"{model}: incomplete H3 panels")
    else:
        check(report["primary"]["H3"]["estimate"] is None, f"{model}: missing H3 companion panels")


def audit_points(report, comparison, model):
    for lang, panel in report["companions"].items():
        cells = panel["cells"]
        prefix = f"{model}.point_audit.{lang}"
        for cell, values in cells.items():
            t, d = (values[metric]["estimate"] for metric in ("transfer", "diagonal"))
            if t is not None and d is not None:
                comparison.compare(values["gap"]["estimate"], d - t, f"{prefix}.{cell}.gap")
        interactions = {}
        for metric in ("transfer", "diagonal"):
            ll, lm, ml, mm = (cells[f"{h}|{p}"][metric]["estimate"]
                              for h, p in ((LAST, LAST), (LAST, MEAN), (MEAN, LAST), (MEAN, MEAN)))
            if any(v is None for v in (ll, lm, ml, mm)):
                continue
            interaction = (lm - ll) - (mm - ml)
            interactions[metric] = interaction
            comparison.compare(panel["last_minus_mean_head_interaction"][metric]["estimate"],
                               interaction, f"{prefix}.interaction.{metric}")
            if lang == "all" and metric == "transfer":
                comparison.compare(report["primary"]["H1"]["estimate"], lm - ll, f"{prefix}.H1")
        if len(interactions) == 2:
            t, d = interactions["transfer"], interactions["diagonal"]
            comparison.compare(panel["last_minus_mean_head_interaction"]["gap_reduction"]["estimate"],
                               t - d, f"{prefix}.interaction.gap_reduction")
            if lang == "all":
                comparison.compare(report["primary"]["H2_transfer"]["estimate"], -t, f"{prefix}.H2_transfer")
                comparison.compare(report["primary"]["H2_gap"]["estimate"], t - d, f"{prefix}.H2_gap")
    if report["h3"] is not None:
        h3 = report["h3"]
        comparison.compare(report["primary"]["H3"], h3["primary"], f"{model}.point_audit.H3")
        comparison.compare(h3["primary"]["estimate"], h3["companions"][LAST]["all"]["transfer"]["average"]["estimate"],
                           f"{model}.point_audit.H3.transfer")


def decide(reports, comparison, minimum, margin):
    recalculated = {}
    for model, report in reports.items():
        recalculated[model] = {}
        for key, row in report["primary"].items():
            lower = row["lower_adjusted"]
            defined = lower is not None and row["estimate"] is not None and row["valid_draws"] >= minimum
            passed = defined and lower > margin
            comparison.compare(row["passed"], passed, f"{model}.decision.{key}")
            comparison.compare(lower is not None, defined, f"{model}.decision.{key}.adjusted_bound_defined")
            recalculated[model][key] = passed if defined else None
    decisions = {}
    for family, keys in FAMILIES.items():
        values = [recalculated[model][key] for model in MODELS for key in keys]
        decisions[family] = ("unresolved" if None in values else
                             "confirmed" if all(values) else "did_not_meet_threshold")
    return decisions


def format_table(reports, decisions, verified):
    def value(x):
        return "undefined" if x is None else f"{x:.10f}"

    lines = ["# Phase 4 held-out replay", "", f"**Replay verified:** {'yes' if verified else 'no'}", "",
             "The original positive absolute-interaction gate failed on SCREEN in all three models.", ""]
    lines.extend(f"- {name} — {status}" for name, status in decisions.items())
    lines.extend(["", "| Model | Component | Signed estimate | Paired 95% interval | Adjusted lower | Valid draws | Pass |",
                  "|---|---|---:|---|---:|---:|---|"])
    for model in MODELS:
        for component in COMPONENTS:
            r = reports[model]["primary"][component]
            lines.append(f"| {model} | {component} | {value(r['estimate'])} | "
                         f"[{value(r['lower'])}, {value(r['upper'])}] | {value(r['lower_adjusted'])} | "
                         f"{r['valid_draws']}/{r['total_draws']} | {r['passed']} |")
    return "\n".join(lines) + "\n"


def reconcile(store, ready_ref, replay_rows):
    _, _, ready_marker = store.marker(ready_ref, "p4_scorer_ready")
    store.dataset = ready_marker["dataset_fingerprint"]
    ready = store.json(ready_ref, "body.json", "p4_scorer_ready")
    inputs_ref = ready["inputs"]
    inputs = store.json(inputs_ref, "body.json", "p4_replay_inputs")
    lock = inputs["lock"]
    cohort = inputs["cohort"]
    check(ready["schema"] == "postlim.p4.scorer_ready.v1" and inputs["schema"] == "postlim.p4.replay_inputs.v1"
          and ready_marker["upstream_artifacts"] == [inputs_ref]
          and all(ready[k] == inputs[k] for k in ("lock", "cohort", "support", "bootstrap"))
          and ready["matched_indices"] == inputs["support"]["shared_matched"]["screen_indices"], "Wrong shared lineage")
    policy = inputs["comparison"]
    check(policy == {"auroc_atol": 1e-10, "auroc_rtol": 0, "require_exact_decisions": True}, "Unexpected comparison policy")
    original = store.json(inputs_ref, "reconciliation.json", "p4_replay_inputs")
    analyses = original["analyses"]
    synthesis = store.json(original["synthesis"], "body.json", "p3_synthesis")
    check(synthesis["lock"] == lock and synthesis["cohort"] == cohort and synthesis["analyses"] == analyses
          and set(analyses) == set(synthesis["primary"]) == set(MODELS) and not synthesis["blocked"]
          and synthesis["original_screen_gate"] == "failed_all_three"
          and store.marker(original["synthesis"], "p3_synthesis")[2]["upstream_artifacts"] == [lock, *(analyses[m] for m in MODELS)],
          "Original synthesis lineage differs")
    reports, refs, worker = {}, {}, None
    for row in replay_rows:
        ref = {key: row[key] for key in ("path", "sha256")}
        report = store.json(ref, "body.json", "p4_model_replay")
        model = report["model"]
        check(model in MODELS and row["model"] == model and model not in reports, "Unexpected or duplicate replay model")
        expected = dict(schema="postlim.p4.model_replay.v1", ready=ready_ref, inputs=inputs_ref,
                        lock=lock, cohort=cohort, support=inputs["support"], bootstrap=inputs["bootstrap"],
                        scores=inputs["scores"][model], versions=ready["versions"], scorer_sha256=ready["scorer_sha256"])
        parents = [ready_ref, inputs_ref, lock, expected["scores"], cohort]
        store.ref({"path": ref["path"], "sha256": report["worker_sha256"]})
        check(all(report[k] == value for k, value in expected.items()) and report["diagnostics"]["rows"] == 2880
              and store.marker(ref, "p4_model_replay")[2]["upstream_artifacts"] == parents
              and (worker is None or report["worker_sha256"] == worker), f"{model}: replay lineage differs")
        worker = report["worker_sha256"]
        reports[model], refs[model] = report, ref
    check(set(reports) == set(MODELS), "Require all three replay reports")
    comparison = Comparison(policy["auroc_atol"])
    for model in MODELS:
        report = reports[model]
        reference = store.json(analyses[model], "body.json", "p3_analysis")
        check(reference["lock"] == lock and reference["cohort"] == cohort and reference["scores"] == report["scores"]
              and store.marker(analyses[model], "p3_analysis")[2]["upstream_artifacts"] == [lock, report["scores"], cohort]
              and reference["primary"] == synthesis["primary"][model], f"{model}: original analysis lineage differs")
        validate_inventory(report, model)
        validate_inventory(reference, model)
        for field in ("primary", "companions", "h3", "support"):
            comparison.compare(report[field], reference[field], f"{model}.{field}")
        audit_points(report, comparison, model)
    decisions = decide(reports, comparison, inputs["design"]["minimum_valid_draws"], inputs["inference"]["margin"])
    comparison.compare(decisions, synthesis["decisions"], "families")
    verified = not comparison.differences
    body = dict(schema="postlim.p4.reconciliation.v1", verified=verified, ready=ready_ref, inputs=inputs_ref,
                lock=lock, cohort=cohort, original=original, replay=refs, comparison=policy,
                scorer_sha256=ready["scorer_sha256"], replay_worker_sha256=worker,
                reconciliation_worker_sha256=file_sha256(Path(__file__)),
                fields_compared=comparison.fields, max_absolute_difference=comparison.max_absolute_difference,
                differences=comparison.differences, decisions=decisions, original_screen_gate="failed_all_three",
                tables={model: {field: reports[model][field] for field in ("primary", "companions", "h3", "support")}
                        for model in MODELS})
    markdown = format_table(reports, decisions, verified)
    meta = run_metadata(KIND, store.protocol, ready_marker["code_commit"], store.dataset, "persistent-drive")
    meta.update(upstream_artifacts=[ready_ref, inputs_ref, original["synthesis"], *(refs[m] for m in MODELS)],
                software_versions={"python": platform.python_version()})
    folder = publish(store.root, f"postlim/p4/stage4/{meta['run_id']}", meta,
                     {"body.json": json_bytes(body), "heldout_table.md": markdown.encode("utf-8")})
    reader = Store(store.root, store.protocol)
    ref = reader.ref(folder / "_COMPLETE.json")
    check(reader.json(ref, "body.json", KIND) == body and reader.payload(ref, "heldout_table.md", KIND).decode("utf-8") == markdown,
          "Reconciliation report readback differs")
    print(markdown, flush=True)
    print("P4_RECONCILIATION =", json.dumps(dict(**ref, verified=verified,
          fields_compared=comparison.fields, max_absolute_difference=comparison.max_absolute_difference,
          discrepancies=len(comparison.differences))), flush=True)
    for diff in comparison.differences[:10]:
        print(json.dumps(diff), flush=True)
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-root", required=True)
    parser.add_argument("--ready", type=json.loads, required=True)
    parser.add_argument("--replays", type=json.loads, required=True)
    args = parser.parse_args()
    protocol = json.loads((ROOT / "configs/protocol.json").read_text(encoding="utf-8"))
    store = Store(phase1_root(args.phase1_root), protocol)
    if not reconcile(store, args.ready, args.replays):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
