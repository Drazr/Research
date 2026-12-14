"""Learn intervention directions from the capped B2 E38 FIT states."""
import json

import numpy as np
from sklearn.utils.extmath import randomized_svd

from src.stage2.schema import check

from .b3_common import Lane, worker_cli
from .b3_e38 import train
from .b4_shared import SCHEMA, SPEC_KIND, behavior_panel, identity
from .contracts import LANGUAGES, seed_order
from .stage2 import publish_body, receipt, verify_output


def learn(ctx, records, vectors):
    deltas_pol, deltas_conf, neutral, truth, threshold, sigma, label_stats = [], [], [], [], [], [], {}
    for cat in ctx.categories:
        keys = [key for key in records if key[-2] == cat and key[-1] == "no_cue"]
        check(len(keys) >= 40*len(LANGUAGES) and len(keys) == len({key[1] for key in keys})*len(LANGUAGES),
              f"Insufficient or unbalanced FIT views for {cat}")
        absent, present, consistent, contradictory, unprompted = [], [], [], [], []
        labels = []
        for key in keys:
            sides = {name: (*key[:-1], name) for name in ("consistent", "contradictory")}
            a, b = (sides[n] for n in sides)
            y = ctx.targets[key[1]][cat]
            check(y in (0,1) and records[a]["cue"] is bool(y) and records[b]["cue"] is not bool(y),
                  "FIT cue labels disagree")
            x0, xc, xd = (vectors[k] for k in (key, a, b))
            hp, ha = (xc, xd) if y else (xd, xc)
            present.append(hp)
            absent.append(ha)
            consistent.append(xc)
            contradictory.append(xd)
            unprompted.append(x0)
            labels.append(y)
        x0, xc, xd = (np.stack(items) for items in (unprompted, consistent, contradictory))
        x = np.concatenate((xc, xd))
        y = np.tile(np.asarray(labels, dtype=np.int8), 2)
        stats, weights, bias, valid = train(x, y, np.full(len(y), 1/8), 1.)
        raw = weights / stats["scale"]
        norm = np.linalg.norm(raw)
        check(valid and norm > 0, f"Unestimable truth direction for {cat}")
        axis = raw / norm
        spread = float(np.std(x @ axis))
        check(np.isfinite(spread) and spread > 0, "Invalid FIT projection scale")
        truth.append(axis)
        threshold.append((bias - stats["mean"] @ raw)/norm)
        sigma.append(spread)
        neutral.append(x0.astype(float).mean(0))
        deltas_conf.append(xd-x0)
        deltas_pol.append(np.stack(present)-np.stack(absent))
        label_stats[cat] = {"images": len(keys)//4, "present_images": int(sum(labels))//4}
    conflict = np.concatenate(deltas_conf).astype(float)
    polarity = np.concatenate(deltas_pol).astype(float)
    center = conflict.mean(0)
    # The rank-one axis comes from conflict shifts. The rank-four basis uses both shift families.
    u1 = randomized_svd(conflict-center, n_components=1, random_state=0)[2].T
    u4 = randomized_svd(np.concatenate((conflict-center, polarity-polarity.mean(0))),
                        n_components=4, random_state=0)[2].T
    control = []
    for cat, axis in zip(ctx.categories, truth, strict=True):
        u, _, _ = np.linalg.svd(np.column_stack((axis, u1, u4)), full_matrices=False)
        rng = np.random.Generator(np.random.PCG64(int(seed_order("P5-B4-ctrl-v1", f"{ctx.model}|{cat}")[0],16)))
        z = rng.standard_normal((len(axis),4))
        z -= u @ (u.T @ z)
        r = np.linalg.qr(z)[0]
        check(np.max(np.abs(u.T @ r)) <= 1e-10, "Random controls overlap intervention axes")
        control.append(r)
    arrays = dict(truth=np.stack(truth), threshold=np.asarray(threshold), sigma=np.asarray(sigma),
                  neutral=np.stack(neutral), rank1=u1, rank4=u4, conflict_mean=center,
                  control=np.stack(control))
    return {k: np.ascontiguousarray(v, dtype="<f8") for k,v in arrays.items()}, label_stats


def load_spec(ctx, ref):
    body = verify_output(ctx.store, ref, SPEC_KIND, dict(identity(ctx), schema=SCHEMA+"rescue_spec.v1",
                         split="FIT", categories=ctx.categories, depth=ctx.common["midpoints"][ctx.model]))
    k, d = len(ctx.categories), body["width"]
    shapes = dict(truth=(k,d), threshold=(k,), sigma=(k,), neutral=(k,d),
                  rank1=(d,1), rank4=(d,4), conflict_mean=(d,), control=(k,d,4))
    arrays = {name:ctx.store.array(ref,name+".npy","<f8",shape) for name,shape in shapes.items()}
    check((arrays["sigma"] > 0).all() and np.allclose(np.linalg.norm(arrays["truth"],axis=1),1),
          "Invalid rescue direction")
    return body, arrays


def main():
    args = worker_cli(__doc__, [("e38", True), ("resume", False)]).parse_args()
    ctx = Lane(args.phase1_root, args.plan, args.model, roles=("FIT",))
    if args.resume:
        body, _ = load_spec(ctx, args.resume)
        check(body["e38"] == args.e38, "Resume uses a different E38 release")
        receipt(f"P5_B4_RESCUE_SPEC_{args.model.upper()}",args.resume)
        return
    data, top, _ = ctx.read(args.e38, "e38", selected=("fit",), sites=("pre_answer",),
                            planned_requests=behavior_panel(ctx,"e38","fit"))
    records, sites = data["fit"]
    check(set(records) == set(sites["pre_answer"]), "Incomplete FIT vectors")
    arrays, support = learn(ctx,records,sites["pre_answer"])
    body = dict(identity(ctx), schema=SCHEMA+"rescue_spec.v1", split="FIT",
                categories=ctx.categories, depth=ctx.common["midpoints"][ctx.model], e38=args.e38,
                config_identity=top["config_identity"], b2_source=top["source_sha256"], width=arrays["truth"].shape[1],
                fit_rows=len(records), support=support, rank4_basis="centered_conflict_and_polarity")
    ref = publish_body(ctx.store,f"track_b/plans/b4_rescue/{args.model}",SPEC_KIND,body,ctx.inputs,arrays)
    receipt(f"P5_B4_RESCUE_SPEC_{args.model.upper()}",ref)


if __name__ == "__main__":
    main()
