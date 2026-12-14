"""Score the locked D3 paired intervention and matched per-layer random control."""
import numpy as np

from src.stage2.schema import check

from .b3_common import Lane, worker_cli
from .b4_score import run_score
from .b4_shared import inventory, screen_jobs
from .d1_common import read_b3
from .d3_shared import NORM_RTOL, STEP, SWEEP_SCOPE, choose_candidate, context, final_layer_recipes, publish, read
from .stage2 import receipt


def read_screen(ctx, source, release, winner):
    components = {}
    planned = screen_jobs(ctx)
    check(set(release["components"]) == set(planned), "Incomplete D3 SCREEN lanes")
    for lane, jobs in planned.items():
        component = release["components"][lane]
        deps = [release["smoke"],release["dev_s_lock"]]
        if lane == "random":
            deps.extend(release["components"]["rescue"]["chunks"])
        check(component["rows"] == len(jobs) and component["inventory"] == inventory(jobs),
              f"D3 inventory differs for {lane}")
        rows = {}
        for offset, ref in zip(range(0,len(jobs),STEP),component["chunks"],strict=True):
            subset = jobs[offset:offset+STEP]
            body = read(ctx.store, ref, "chunk", dict(source, lane=lane, split="SCREEN", recipe=winner,
                        offset=offset,row_inventory=inventory(subset),dependencies=deps))
            check([row["key"] for row in body["rows"]] == [job.key for job in subset],
                  "D3 chunk row order differs")
            for row in body["rows"]:
                diag = row["diagnostics"]
                check([item["layer"] for item in diag] == winner["layers"], "D3 layer schedule differs")
                if lane != "random":
                    check(all(np.isfinite(item["delta_l2_norm"]) and item["delta_l2_norm"] >= 0
                              for item in diag), "D3 rescue norm unavailable or invalid")
                rows[tuple(row["key"])] = row
        check(len(rows) == len(jobs), "D3 SCREEN rows are incomplete")
        components[lane] = rows
    return components


def norm_matches(rescue, random):
    unmatched, extended = set(), set()
    for key, row in random.items():
        actual = row["diagnostics"]
        expected = rescue[key]["diagnostics"]
        check([d["layer"] for d in actual] == [d["layer"] for d in expected], "D3 norm layers differ")
        for control, treated in zip(actual,expected,strict=True):
            target, value = treated["delta_l2_norm"], control["delta_l2_norm"]
            status = control["random_match_status"]
            check(control["matched_rescue_l2"] == target,"Random target differs from treated D3 norm")
            if status == "unavailable_bf16_norm":
                check(target > 0 and value is None, "Invalid unavailable norm")
                unmatched.add(key)
                continue
            check(status in ("matched","matched_extended_bracket") and value is not None
                  and np.isfinite(value) and value >= 0 and abs(value-target)<=NORM_RTOL*target+1e-12,
                  "D3 random cast norm differs")
            if status == "matched_extended_bracket":
                extended.add(key)
        if key in unmatched:
            check(row["logits"] is None and row["parsed"] is None and row["raw_text"] is None
                  and row["generated_token_ids"] == [] and row["format_status"] == "unavailable",
                  "Unmatched D3 random row contains scored output")
    return unmatched, extended-unmatched


def main():
    args = worker_cli(__doc__, [("audit",True),("checkpoint",True),("release",True)]).parse_args()
    ctx = Lane(args.phase1_root,args.plan,args.model,roles=())
    base, _ = context(ctx,args.audit,args.checkpoint)
    grid = final_layer_recipes(ctx.model, base["target_depth"])
    scope = dict(base,sweep_scope=SWEEP_SCOPE)
    release = read(ctx.store,args.release,"release",scope)
    source = dict(scope,spec=release["spec"],e38_b3=release["e38_b3"],source_sha256=release["source_sha256"])
    spec = read(ctx.store,source["spec"],"rescue_spec",dict(base,split="FIT",e38_b3=source["e38_b3"],
                categories=ctx.categories))
    read_b3(ctx,spec["e38_b3"],"e38",base["e38"])
    smoke = release["smoke"]
    lock_ref = release["dev_s_lock"]
    read(ctx.store,smoke,"smoke",dict(source,verified=True,split="FIT",norm_rtol_after_cast=NORM_RTOL))
    lock = read(ctx.store,lock_ref,"dev_s_lock",dict(source,split="DEV-S",smoke=smoke,
                winner=release["locked_recipe"],dev_s_gain=release["dev_s_gain"]))
    check([row["recipe"] for row in lock["candidates"]] == grid,
          "Wrong D3 DEV-S recipe coverage")
    winner, gain = choose_candidate(lock["candidates"])
    proceed = winner["name"]!="baseline" and gain>0
    status = "evaluated" if proceed else "no_go_dev_s"
    check(winner == lock["winner"] and gain == lock["dev_s_gain"] and proceed == lock["screen_authorized"]
          and release["status"] == status, "Invalid D3 lock or release")
    if proceed:
        # Open SCREEN only after verifying the upstream FIT smoke and DEV-S selection.
        ctx = Lane(args.phase1_root,args.plan,args.model)
        components = read_screen(ctx,source,release,winner)
        e35,_,_ = ctx.read(base["e35"],"e35",selected=("neutral",))
        e38,_,_ = ctx.read(base["e38"],"e38",selected=("screen_cued",))
        report = run_score(ctx,components,e35["neutral"][0],e38["screen_cued"][0],
                           norm_matches=norm_matches,common_flip_support=True)
    else:
        check(not release["components"],"D3 no-go release contains SCREEN chunks")
        report = dict(reason="No eligible DEV-S candidate beat the baseline.")
    body = dict(source,status=status,release=args.release,locked_recipe=winner,dev_s_gain=gain,
                smoke=smoke,dev_s_lock=lock_ref,**report)
    ref = publish(ctx,f"results/d3_rescue/{ctx.model}","score",body,
                  [*ctx.inputs,base["d2_checkpoint"],base["d1_audit"],base["e35"],base["e38"],args.release,
                   spec["e38_b3"],source["spec"],smoke,lock_ref])
    receipt(f"P5_D3_SCORE_{ctx.model.upper()}",ref)


if __name__ == "__main__":
    main()
