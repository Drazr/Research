"""Authenticated D3 inputs, fixed interventions and deterministic inventories."""
from pathlib import Path

import numpy as np

from src.common.contracts import fingerprint
from src.common.storage import file_sha256
from src.stage2.schema import check

from .b2_run import panel
from .b4_shared import cue_jobs, identity
from .contracts import MODELS, balanced_cells
from .d1_common import AUDIT_KIND, unique_refs
from .d2_shared import DEPTHS, kind as d2_kind, schema as d2_schema
from .stage2 import publish_body, verify_output

STEP = 256
NORM_RTOL = .05
SWEEP_SCOPE = "final_layer_v1"
ARRAYS = ("v_cat", "v_cat_orth", "b_raw", "sigma_dir", "mu_no_cue", "u_cue", "r_ctrl")


def fields(artifact):
    return f"p5_d3_{artifact}", f"phase5.d3.{artifact}.v1"


def read(store, ref, artifact, expected):
    kind, schema = fields(artifact)
    return verify_output(store, ref, kind, dict(expected, schema=schema))


def publish(ctx, namespace, artifact, body, upstream, arrays=None):
    kind, schema = fields(artifact)
    return publish_body(ctx.store, "track_d/" + namespace, kind, dict(body, schema=schema),
                        unique_refs(upstream), arrays)


def checkpoint(store, plan_ref, audit, ref):
    common = dict(plan_ref=plan_ref, confirm_excluded=True, plan_sha256=plan_ref["sha256"])
    verify_output(store, audit, AUDIT_KIND, dict(plan_ref=plan_ref, confirm_excluded=True,
                                                schema="phase5.d1.audit.v1"))
    lock = verify_output(store, ref, "p5_d2_checkpoint", dict(common, schema="phase5.d2.checkpoint.v1",
                          d1_audit=audit, skip_order=True, confirm_authorized=False,
                          dev_s_selection_required=True))
    check(set(lock["models"]) == set(lock["localize"]) == set(MODELS), "Incomplete D2 checkpoint")
    for model, row in lock["models"].items():
        candidates = row["candidate_depths"]
        check(row["canonical_image_first"] is True and row["test_ordering_plus_activation"] is False
              and candidates == [depth for depth in reversed(DEPTHS[model]) if depth in candidates]
              and row["target_depth"] == (candidates[0] if candidates else None),
              "Invalid D3 candidate depths or prompt policy")
    return lock


def context(ctx, audit, checkpoint_ref):
    lock = checkpoint(ctx.store, ctx.ref, audit, checkpoint_ref)
    model = lock["models"][ctx.model]
    check(bool(model["candidate_depths"]), "D2 did not identify an eligible depth")
    base = dict(identity(ctx), d1_audit=audit, d2_checkpoint=checkpoint_ref,
                localize_score=lock["localize"][ctx.model], localize_release=model["fit_features_release"],
                d1_spec=model["d1_spec"], candidate_depths=model["candidate_depths"],
                target_depth=model["target_depth"], prompt_order="image_first")
    score = verify_output(ctx.store, base["localize_score"], d2_kind("localize", "score"),
                          dict(identity(ctx), schema=d2_schema("localize", "score"), lane="localize",
                               d1_audit=audit, d1_spec=base["d1_spec"],
                               release=base["localize_release"], midpoint_fit_cv_verified=True,
                               status="evaluated", depths=list(DEPTHS[ctx.model])))
    source = {key: score[key] for key in ("e35", "e38", "config_identity")}
    ctx.inputs.extend([audit, checkpoint_ref, base["localize_score"], base["localize_release"],
                       base["d1_spec"], source["e35"], source["e38"]])
    return dict(base, **source), score


def load_spec(ctx, ref, base):
    body = read(ctx.store, ref, "rescue_spec", dict(base, split="FIT", categories=ctx.categories))
    width, categories = body["width"], len(ctx.categories)
    shapes = ((categories,width), (categories,width), (categories,), (categories,),
              (width,), (width,4), (categories,width,4))
    arrays = {depth: {name: ctx.store.array(ref, f"d{depth}_{name}.npy", "<f8", shape)
                      for name, shape in zip(ARRAYS, shapes, strict=True)}
              for depth in base["candidate_depths"]}
    return body, arrays


def producer(*names):
    return {name: file_sha256(Path(__file__).with_name(name)) for name in names}


def dev_jobs(ctx):
    ids = ctx.common["ids"]["DEV-S"]
    targets = {iid: {"values": [ctx.targets[iid][cat] for cat in ctx.categories]} for iid in ids}
    cells = panel(balanced_cells(targets, ids, ctx.columns, "P5-D3-DEVS-v1"))
    jobs = cue_jobs(ctx, "DEV-S", cells, ("no_cue", "contradictory"))
    check(0 < len(jobs) <= 5376, "Invalid D3 DEV-S inventory")
    return jobs


def recipes(depths):
    result = [dict(name="baseline", layers=[], alpha=0., rank=0)]
    for depth in depths:
        result.extend(dict(name=f"cue_ablate_r{rank}", layers=[depth], alpha=0., rank=rank)
                      for rank in (1,4))
        result.extend(dict(name=name, layers=[depth], alpha=alpha, rank=rank)
                      for name, rank in (("truth_steer",0),("combined",4)) for alpha in (1.,2.,4.,8.))
    if len(depths) > 1:
        result.extend(dict(name=name, layers=sorted(depths), alpha=alpha, rank=rank)
                      for name, rank in (("multi_truth_steer",0),("multi_combined",4))
                      for alpha in (2.,4.,8.))
    return sorted(result, key=lambda r: (len(r["layers"]),r["rank"],r["alpha"]))


def final_layer_recipes(model, target_depth):
    check(type(target_depth) is int and target_depth == DEPTHS[model][-1],
          "D3 final-layer replan requires the D2 checkpoint to select the final decoder block")
    return recipes([target_depth])


def perturbation(h, arrays, cat, recipe):
    axis = arrays["v_cat"][cat]
    delta = np.zeros_like(h)
    rank = recipe["rank"]
    if rank:
        basis = arrays["u_cue"][:, :rank]
        delta -= basis @ (basis.T @ (h - arrays["mu_no_cue"]))
        axis = axis - basis @ (basis.T @ axis)
        length = np.linalg.norm(axis)
        check(length > 1e-12 or not recipe["alpha"], "Truth axis lost during D3 cue removal")
        if length:
            axis /= length
    if recipe["alpha"]:
        delta += (recipe["alpha"] / len(recipe["layers"])) * ((h + delta) @ axis + arrays["b_raw"][cat]) * axis
    check(np.isfinite(delta).all(), "Nonfinite D3 perturbation")
    return delta


def choose_candidate(reports):
    baseline = reports[0]
    check(baseline["recipe"]["name"] == "baseline", "D3 baseline must precede candidates")
    base = baseline["metrics"]
    check(all(base[arm]["auroc"] is not None for arm in ("no_cue","contradictory")),
          "Unestimable D3 DEV-S baseline")
    eligible = [row for row in reports if row["metrics"]["no_cue"]["auroc"] is not None
                and row["metrics"]["contradictory"]["auroc"] is not None
                and row["metrics"]["no_cue"]["auroc"] >= base["no_cue"]["auroc"] - .01
                and row["metrics"]["no_cue"]["format"] >= .90 * base["no_cue"]["format"]]
    winner = max(eligible, key=lambda row: row["metrics"]["contradictory"]["auroc"])
    return winner["recipe"], winner["metrics"]["contradictory"]["auroc"] - base["contradictory"]["auroc"]


def random_column(job, depth):
    return int(fingerprint(["P5-D3-random-row-v1", job.key, depth]), 16) % 8
