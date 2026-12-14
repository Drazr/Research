"""P1 Part C SCREEN gate and fixed-quartet analysis."""
import argparse
import json
from pathlib import Path

import numpy as np

from src.common.contracts import LANGUAGES, fingerprint
from src.common.storage import file_sha256, phase1_root
from src.postlim.aya_setup import read
from src.postlim.p1b_stage1 import MODELS, POOLS, check
from src.postlim.p1b_stage2 import CELLS, CHUNK_KIND, HEAD_ORDER, emit, tokenize_draws
from src.postlim.p1b_stage4 import MATCHED, ROUTES, RankScorer, bind, estimate, read_scores, verdict
from src.postlim.p1c_stage1 import PLAN_KIND, READY, publish_once
from src.postlim.p1c_stage2 import KIND as STAGE2_KIND
from src.stage3.artifacts import Store
from src.stage4.metrics import bootstrap_counts

ROOT = Path(__file__).resolve().parents[2]
AREA = "results/postlim/p1c/stage4"
GATE = "p1c_quartet_gate"
REPORT = "p1c_quartet_analysis"
ARMS = ("adjacent", "spread", "four", "late_pair", "natural_last")
EFFECTS = ("four_minus_adjacent", "four_minus_spread", "spread_minus_adjacent")


def load_lane(store, stage2_ref, model):
    report = store.json(stage2_ref, "body.json", STAGE2_KIND)
    p = store.json(report["plan"], "body.json", PLAN_KIND)
    receipt = store.json(report["readiness"], "body.json", READY)
    lock, plan, targets, scopes, ready, release = bind(store, p["part_b_cohorts"], model)
    check(report["schema"] == "p1c.screen_stage2.v1" and report["model"] == receipt["model"] == model
          and report["confirm_excluded"] is receipt["confirm_excluded"] is p["confirm_excluded"] is True
          and p["score_split"] == "SCREEN" and report["plan"] == receipt["plan"]
          and report["scores"] == receipt["screen_scores"] == lock["screen_releases"][model]
          == p["part_b_scores"][model] and lock["readiness"][model] == receipt["part_b_model_readiness"]
          and lock["plan"] == p["part_b_plan"] and lock["identity"] == p["scope_lock"]
          and plan["bootstrap"] == p["bootstrap"] and plan["screen_ids"] == p["screen_ids"]
          and plan["design"] == p["frozen_part_b_rules"] and ready["heads"] == receipt["heads"]
          and receipt["token_analysis"]["status"] == "ready" and report["support"] == scopes,
          "Stage 2 token lineage or scope changed")
    store.marker(stage2_ref, STAGE2_KIND)
    return report, p, plan, targets, scopes, ready, release


def valid_slots(slots, draws):
    a = np.asarray(slots)
    return (a.shape == (draws, 2, 2) and a.dtype.kind in "iu"
            and bool(np.all(a >= 0)) and bool(np.all(np.diff(a.reshape(draws, 4), axis=1) > 0)))


def check_coverage(store, plan, release, scopes):
    needed = {(plan["screen_ids"][j], lang)
              for j in scopes["model_matched"]["screen_indices"] for lang in LANGUAGES}
    seen = set()
    for ref in release["chunks"]:
        for row in store.json(ref, "body.json", CHUNK_KIND)["rows"]:
            key = row["image_id"], row["language"]
            if key in needed:
                positions = row["unique_positions"]
                slots = row["pair_slots"]
                expected = tokenize_draws(row["image_id"], row["caption_tokens"])
                check((positions, slots) == expected and key not in seen and positions == sorted(set(positions))
                      and valid_slots(slots, plan["design"]["token_draws"])
                      and int(np.max(slots)) < len(positions), "Invalid or duplicate quartet metadata")
                seen.add(key)
    check(seen == needed, "Incomplete quartet metadata")


def question(mean_status, position_status):
    if mean_status == "consequential_positive":
        return "Does four-token pooling improve on adjacent and dispersed two-token pooling?"
    if mean_status == "practically_equivalent" and position_status in (
            "consequential_positive", "consequential_negative"):
        return "Does changing span at fixed count and marginal positions change transfer?"
    return None


def stage2_reference(store, model, readiness):
    receipt = store.json(readiness, "body.json", READY)
    context = dict(plan=receipt["plan"], readiness=readiness, model=model,
                   scores=receipt["screen_scores"], confirm_excluded=True,
                   implementation_sha256=file_sha256(Path(__file__).with_name("p1c_stage2.py")))
    directory = store.root / f"results/postlim/p1c/stage2/{model}/{fingerprint(context)}/report"
    paths = list(directory.glob("*/*/_COMPLETE.json"))
    check(len(paths) == 1, f"Expected one completed Stage 2 report for {model} in {directory}")
    ref = store.ref(paths[0])
    report = store.json(ref, "body.json", STAGE2_KIND)
    check(all(report[k] == v for k, v in context.items()), "Wrong Stage 2 identity")
    return ref


def decide(store, readiness):
    stage2_refs, summaries = {}, {}
    common_plan = None
    for model in MODELS:
        ref = stage2_reference(store, model, readiness[model])
        report, p, plan, _, scopes, _, release = load_lane(store, ref, model)
        common_plan = common_plan or report["plan"]
        check(common_plan == report["plan"], "Mixed Part C plans")
        stage2_refs[model] = ref
        check_coverage(store, plan, release, scopes)
        b = store.json(p["part_b_analyses"][model], "body.json", "p1b_screen_analysis")
        check(b["model"] == model and b["cohorts"] == p["part_b_cohorts"]
              and b["confirm_excluded"] is True, "Wrong Part B position report")
        summaries[model] = {}
        for scope in MATCHED:
            support = scopes[scope]["primary_status"]
            token = report["token_analysis"][POOLS[0]][scope]["views"]["all"]
            position = b["explanations"][POOLS[0]][scope]["aggregates"]["all"]["metrics"]["position_singleton"]
            mean_status = verdict(token["transfer"]["average"], plan["design"], support, signed=True)
            position_status = verdict(position, plan["design"], support, signed=True)
            q = question(mean_status, position_status)
            summaries[model][scope] = dict(support=support, stage2=token, position=position,
                                            position_status=position_status, mean_status=mean_status, question=q)
    shared_budget = any(x["shared_matched"]["mean_status"] == "consequential_positive"
                        for x in summaries.values())
    shared_open = any(x["shared_matched"]["question"] for x in summaries.values())
    lanes = {}
    for model, views in summaries.items():
        lanes[model] = {}
        for scope, view in views.items():
            if view["support"] != "supported" or not (
                    view["question"] or (scope == "shared_matched" and shared_open)):
                continue
            budget = shared_budget if scope == "shared_matched" else view["mean_status"] == "consequential_positive"
            lanes[model][scope] = "four_minus_adjacent" if budget else "spread_minus_adjacent"
    body = dict(schema="p1c.quartet_gate.v1", plan=common_plan, stage2=stage2_refs,
                summaries=summaries, lanes=lanes, exploratory=True,
                unscheduled={m: {s: ("Insufficient fixed-category support." if x["support"] != "supported"
                                     else "No claim-changing question under the Stage 2 gate.")
                                  for s, x in views.items() if s not in lanes[m]}
                             for m, views in summaries.items()},
                decision="run" if any(lanes.values()) else "skip",
                skip_reason=None if any(lanes.values()) else
                "No supported consequential mean gain or actionable position contrast with equivalent mean gain.",
                interpretation={
                    "consequential_positive":"Supports an incremental budget or wider-span advantage for that contrast.",
                    "consequential_negative":"Supports a reversal and qualifies the pooling explanation.",
                    "practically_equivalent":"Rules out a practically important difference within the frozen margin.",
                    "unresolved":"Leaves the contrast open without supporting equivalence."},
                implementation_sha256=file_sha256(Path(__file__)), confirm_excluded=True)
    return publish_once(store, f"{AREA}/gate", GATE, body, [common_plan, *stage2_refs.values()]), body


def quartet_vectors(tokens, ids, eligible, head, target, draws):
    values = np.zeros((draws, 4, len(ids), 25), dtype="<f8")
    for j in eligible:
        scores, slots = tokens[ids[j], target]
        check(valid_slots(slots, draws) and int(np.max(slots)) < len(scores), "Invalid quartet slots")
        values[:, :, j] = scores[slots.reshape(draws, 4), head]
    return values


def quartet_arms(vectors):
    a, b, c, d = vectors
    return (a+b)/2, (c+d)/2, (a+c)/2, (b+d)/2, vectors.mean(axis=0)


def route_metrics(scorer, tokens, anchors, masks, pool, source, target, scopes):
    plan = scorer.plan
    draws = plan["design"]["token_draws"]
    head = HEAD_ORDER.index((pool, source))
    values = quartet_vectors(tokens, plan["screen_ids"], scorer.scopes["model_matched"]["screen_indices"],
                             head, target, draws)
    last = anchors[CELLS.index((pool, POOLS[0], source, target))]
    totals = {scope: np.zeros((len(ARMS), scorer.size)) for scope in scopes}
    for k in scorer.primary:
        memo = {}
        for draw in values:
            estimates = []
            for vector in quartet_arms(draw[:, :, k]):
                key = vector.tobytes()
                if key not in memo:
                    memo[key] = scorer.auc(vector, k, scopes, masks[head, k])
                estimates.append(memo[key])
            for scope in scopes:
                a, b, c, d, four = (item[scope] for item in estimates)
                totals[scope][:4] += np.stack(((a+b)/2, (c+d)/2, four, b)) / draws
        for scope, auc in scorer.auc(last[:, k], k, scopes, masks[head, k]).items():
            totals[scope][4] += auc
    return {s: a / len(scorer.primary) for s, a in totals.items()}


def differences(a):
    return np.stack((a[2]-a[0], a[2]-a[1], a[1]-a[0]))


def panels(routes, plan, support):
    out = {}
    for target in ("all", *LANGUAGES):
        chosen = [(s, t) for s, t in ROUTES if target in ("all", t)]
        transfer = np.mean([routes[s, t] for s, t in chosen], axis=0)
        diagonal = np.mean([routes[t, t] for _, t in chosen], axis=0)
        effects = {}
        for name, arr in (("transfer", differences(transfer)), ("diagonal", differences(diagonal)),
                          ("gap_reduction", differences(transfer)-differences(diagonal))):
            effects[name] = {}
            for contrast, row in zip(EFFECTS, arr):
                result = estimate(row)
                effects[name][contrast] = dict(result, status=verdict(result, plan["design"], support, signed=True))
        out[target] = dict(transfer={k: estimate(v) for k, v in zip(ARMS, transfer)},
                           diagonal={k: estimate(v) for k, v in zip(ARMS, diagonal)}, effects=effects)
    return out


def score(store, gate_ref, model):
    gate = store.json(gate_ref, "body.json", GATE)
    check(gate["schema"] == "p1c.quartet_gate.v1" and gate["confirm_excluded"] is True
          and gate["implementation_sha256"] == file_sha256(Path(__file__)), "Wrong quartet gate")
    scopes = tuple(gate["lanes"][model])
    if not scopes:
        emit("p1c_quartet_skipped", model=model, reason="No comparison scheduled by the locked gate.")
        return None
    check(gate["decision"] == "run" and set(scopes) <= set(MATCHED)
          and store.marker(gate_ref, GATE)[2]["upstream_artifacts"]
          == [gate["plan"], *(gate["stage2"][m] for m in MODELS)], "Wrong gate lineage")
    ref = gate["stage2"][model]
    report, p, plan, targets, locked, ready, release = load_lane(store, ref, model)
    check(report["plan"] == gate["plan"], "Lane differs from gate")
    context = dict(schema="p1c.quartet_analysis.v1", model=model, gate=gate_ref, stage2=ref,
                   scores=report["scores"], cohorts=p["part_b_cohorts"], confirm_excluded=True,
                   contrasts=gate["lanes"][model], implementation_sha256=gate["implementation_sha256"])
    parents = [gate_ref, ref, report["scores"], p["part_b_cohorts"]]
    area = f"{AREA}/{model}/{fingerprint(context)}"
    paths = list((store.root / area).glob("*/*/_COMPLETE.json"))
    check(len(paths) <= 1, "Conflicting Stage 4 reports")
    prior = store.ref(paths[0]) if paths else None
    if prior:
        saved = store.json(prior, "body.json", REPORT)
        check(all(saved[k] == v for k, v in context.items())
              and store.marker(prior, REPORT)[2]["upstream_artifacts"] == parents, "Wrong resumed report")
        return prior
    anchors, tokens, masks = read_scores(store, plan, ready, release, locked)
    boot = store.array(plan["bootstrap"]["artifact"], "bootstrap.npy", "<i8",
                       (plan["design"]["bootstrap_draws"], len(targets)))
    scorer = RankScorer(plan, targets, locked, bootstrap_counts(boot, len(targets)))
    results = {}
    for pool in POOLS:
        routes = {scope: {} for scope in scopes}
        for target in LANGUAGES:
            for source in LANGUAGES:
                for scope, arr in route_metrics(scorer, tokens, anchors, masks, pool, source, target, scopes).items():
                    routes[scope][source, target] = arr
                emit("p1c_quartet_route_done", model=model, pool=pool, source=source, target=target)
        results[pool] = {s: panels(r, plan, locked[s]["primary_status"]) for s, r in routes.items()}
    references = {pool: {s: report["token_analysis"][pool][s]["views"] for s in scopes} for pool in POOLS}
    body = dict(context, results=results, stage2_mean_minus_later=references,
                support={s: locked[s] for s in scopes}, draw_rule="original_16_ordered_four_slots")
    # Publish under a stable input namespace with an immutable body-identity suffix.
    completed = publish_once(store, area, REPORT, body, parents)
    return completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-root", required=True)
    sub = parser.add_subparsers(dest="task", required=True)
    g = sub.add_parser("gate")
    g.add_argument("--readiness", required=True, type=json.loads)
    s = sub.add_parser("score")
    s.add_argument("--gate", required=True, type=json.loads)
    s.add_argument("--model", required=True, choices=MODELS)
    args = parser.parse_args()
    store = Store(phase1_root(args.phase1_root), read(ROOT / "configs/protocol.json"))
    if args.task == "gate":
        check(set(args.readiness) == set(MODELS), "Supply all three Stage 1 readiness references")
        ref, body = decide(store, args.readiness)
        emit("p1c_quartet_decision", decision=body["decision"], lanes=body["lanes"],
             skip_reason=body["skip_reason"])
        print("P1C_STAGE4_GATE =", json.dumps(ref), flush=True)
    else:
        ref = score(store, args.gate, args.model)
        if ref:
            print("P1C_STAGE4 =", json.dumps(ref), flush=True)


if __name__ == "__main__":
    main()
