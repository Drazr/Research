"""C1 CPU audit of saved E35 text and E38 cue outcomes."""
from collections import Counter
import json
import re

import numpy as np

from src.stage2.schema import check

from . import prompts
from .b3_checkpoint import interval_negative
from .b3_common import CONTEXTS, Lane, interval, summarize
from .b3_e35 import joint_panel, joint_values
from .b4_shared import behavior_panel
from .contracts import LANGUAGES, MODELS
from .stage2 import cli, publish_body, receipt, verify_output

KIND = "p5_b4_audit"
SCHEMA = "phase5.b4.audit.v1"
TOKEN = re.compile(r'"([^"\\]+)"|([A-Za-z0-9_.-]+)')


def parse_joint_relaxed(raw, categories):
    strict = prompts.parse_joint(raw, categories)
    if strict is not None:
        return strict, "valid_strict", []
    text = raw.strip()
    fenced = re.fullmatch(r"\x60\x60\x60(?:json)?\s*(.*?)\s*\x60\x60\x60", text, re.I | re.S)
    if fenced:
        text = fenced[1].strip()
    arrays = list(re.finditer(r"\[[^\[\]]*\]", text))
    if len(arrays) != 1 or text.count("[") != 1 or text.count("]") != 1:
        return None, "unparseable", []
    match = arrays[0]
    extra = match.span() != (0, len(text))
    content = match[0]
    try:
        tokens = json.loads(content)
        if not isinstance(tokens, list) or any(not isinstance(t, str) for t in tokens):
            return None, "unparseable", []
        unquoted = False
    except ValueError:
        items = [TOKEN.fullmatch(item.strip()) for item in content[1:-1].split(",")]
        if not all(items):
            return None, "unparseable", []
        tokens = [m[1] or m[2] for m in items]
        unquoted = True
    recognized = [c for c in categories if c in tokens]
    if any(t not in categories for t in tokens):
        return None, "unparseable", recognized
    label = ("markdown_fenced" if fenced else "extra_text" if extra else
             "duplicate_valid" if len(set(tokens)) < len(tokens) else
             "unquoted_valid" if unquoted else "reordered_valid")
    return recognized, label, recognized


def audit_joint(ctx, release):
    data, _, _ = ctx.read(release, "e35", selected=("joint",),
                          planned_requests=behavior_panel(ctx, "e35", "joint"))
    strict, relaxed, taxonomy, diagnostics = data["joint"][0], {}, {}, {}
    for key, row in strict.items():
        guess, label, any_token = parse_joint_relaxed(row["raw_text"], ctx.categories)
        context = key[2] or key[5]
        diagnostics[context] = diagnostics.get(context, 0) + int(guess is None and bool(any_token))
        taxonomy.setdefault(context, Counter())[label] += 1
        relaxed[key] = dict(row, parsed=guess)
    result = {}
    for context in CONTEXTS:
        original, improved = [joint_panel(ctx, rows, context) for rows in (strict, relaxed)]
        mask = np.ones(len(ctx.ids), bool)
        strict_values, loose = [joint_values(ctx, arr, mask) for arr in (original, improved)]
        groups = ctx.y.sum(1)
        known = ctx.known.all(1)
        multiplicities = [(str(n), groups == n) for n in range(4)] + [(">=4", groups >= 4)]
        by_count = {label: dict(images=int((known & selected).sum()),
                                **summarize(joint_values(ctx, improved, known & selected)))
                    for label, selected in multiplicities}
        singleton, multi = [joint_values(ctx, improved, known & selected)["positive_recall"]
                            for selected in (groups == 1, groups >= 2)]
        result[context] = dict(strict=summarize(strict_values), relaxed=summarize(loose),
                               relaxed_minus_strict=summarize({k: loose[k]-strict_values[k] for k in loose}),
                               taxonomy=dict(taxonomy[context]), unknown_token_diagnostic=diagnostics[context],
                               by_multiplicity=by_count, multi_minus_singleton_recall=interval(multi-singleton))
    return result


def cue_audit(body):
    result = {}
    for lang, row in body["languages"].items():
        probe = row["pre_answer"]["cue_invariant"]["by_arm"]["contradictory"]["metrics"]["auroc"]["estimate"]
        behavior = row["behavior"]["contradictory"]["constrained"]["auroc"]["estimate"]
        result[lang] = dict(behavior=row["behavior"], flip=row["conditional_flip"], support=row["support"],
                            cue_invariant_auroc=probe,
                            cue_invariant_minus_behavior_point=None if None in (probe, behavior) else probe-behavior)
    return result


def main():
    parser = cli(__doc__)
    for key in ("checkpoint", "e35", "e38"):
        parser.add_argument("--" + key, required=True, type=json.loads)
    args = parser.parse_args()
    check(set(args.e35) == set(args.e38) == set(MODELS), "C1 audit requires all three models")
    ctx = Lane(args.phase1_root, args.plan, MODELS[0], roles=("SCREEN",))
    check_body = dict(plan_ref=ctx.ref, confirm_excluded=True)
    checkpoint = verify_output(ctx.store, args.checkpoint, "p5_b3_checkpoint",
                               dict(check_body, schema="phase5.b3.checkpoint.v1", provisional=False))
    check(checkpoint["receipts"]["e38"] == args.e38, "E38 reports differ from the B3 checkpoint")
    models = {}
    refs = [ctx.ref, args.checkpoint, *args.e35.values(), *args.e38.values()]
    for model in MODELS:
        ctx.model = model
        joint = audit_joint(ctx, args.e35[model])
        report = verify_output(ctx.store, args.e38[model], "p5_b3_e38_result",
                               dict(check_body, schema="phase5.b3.e38.v1", model=model))
        eligible = all(interval_negative(joint[lang]["multi_minus_singleton_recall"]) for lang in LANGUAGES)
        models[model] = dict(joint=joint, cue_override=cue_audit(report),
                             e36_gate="eligible_for_explicit_review" if eligible else "skip_no_multi_object_drop")
        print(json.dumps({"event": "c1_audit_model", "model": model, "e36_gate": models[model]["e36_gate"]}), flush=True)
    ref = publish_body(ctx.store, "track_b/results/b4/audit", KIND,
                       dict(check_body, schema=SCHEMA, checkpoint=args.checkpoint, models=models,
                            e36_authorized=False), list({r["path"]: r for r in refs+ctx.inputs}.values()))
    receipt("P5_B4_AUDIT", ref)


if __name__ == "__main__":
    main()
