"""Frozen C1 request inventories and artifact identities."""
from itertools import product

from src.common.contracts import fingerprint
from src.stage2.schema import check

from .b2_run import Request, panel
from .contracts import LANGUAGES, balanced_cells

SPEC_KIND = "p5_b4_rescue_spec"
SMOKE_KIND = "p5_b4_smoke"
LOCK_KIND = "p5_b4_dev_s_lock"
CHUNK_KIND = "p5_b4_rescue_chunk"
RELEASE_KIND = "p5_b4_release"
SCORE_KIND = "p5_b4_score_result"
SCHEMA = "phase5.b4."


def cue_jobs(ctx, split, cells, arms):
    jobs = []
    for iid, lang, cat in product(ctx.common["ids"][split], LANGUAGES, ctx.categories):
        if cells is not None and (iid, cat) not in cells:
            continue
        target = ctx.targets[iid][cat]
        if target is None:
            continue
        cue = {"no_cue": None, "consistent": bool(target), "contradictory": not bool(target)}
        jobs.extend(Request(ctx.rows[iid, lang], "image_caption", cat, arm, cue[arm]) for arm in arms)
    return jobs


def behavior_panel(ctx, worker, component):
    if (worker, component) == ("e35", "joint"):
        ids = ctx.common["ids"]["SCREEN"]
        jobs = [Request(ctx.rows[iid, lang], "image_caption", arm="joint")
                for iid, lang in product(ids, LANGUAGES)]
        jobs.extend(Request(ctx.rows[iid, "en"], "image_only", arm="joint") for iid in ids)
        check(len(jobs) == ctx.plan["expected_coverage"]["e35_joint"], "Wrong E35 joint inventory")
    elif (worker, component) == ("e38", "fit"):
        jobs = cue_jobs(ctx, "FIT", panel(ctx.plan["e38"]["fit_panels"]), ("no_cue", "consistent", "contradictory"))
        check(0 < len(jobs) <= 8064, "Unexpected E38 FIT inventory")
    else:
        raise ValueError("Unknown scoped behavior inventory")
    return {component: jobs}


def dev_jobs(ctx):
    ids = ctx.common["ids"]["DEV-S"]
    targets = {i: {"values": [ctx.targets[i][c] for c in ctx.categories]} for i in ids}
    spec = balanced_cells(targets, ids, ctx.columns, "P5-B4-DEVS-v1")
    return cue_jobs(ctx, "DEV-S", panel(spec), ("no_cue", "contradictory"))


def screen_jobs(ctx):
    cells = panel(ctx.plan["e38"]["screen_visual_fallback"])
    jobs = {
        "rescue": cue_jobs(ctx, "SCREEN", None, ("contradictory",)),
        "random": cue_jobs(ctx, "SCREEN", cells, ("contradictory",)),
        "neutral": cue_jobs(ctx, "SCREEN", cells, ("no_cue",)),
    }
    check(0 < sum(map(len, jobs.values())) <= 25536, "Exceeded locked SCREEN forward budget")
    return jobs


def identity(ctx):
    return dict(plan_ref=ctx.ref, plan_sha256=ctx.ref["sha256"], model=ctx.model, confirm_excluded=True)


def inventory(rows):
    return fingerprint([r.key for r in rows])
