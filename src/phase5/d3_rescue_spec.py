"""Fit D3 activation directions at D2-eligible depths using authenticated FIT features."""
from hashlib import sha256

import numpy as np

from src.stage2.schema import check

from .b3_common import worker_cli
from .b4_shared import identity
from .d1_common import open_lane, read_b3
from .d1_rescue_spec import fit_spec, load_spec as load_d1
from .d2_shared import DEPTHS, fit_requests, kind, read_data, schema
from .d3_shared import context, load_spec, producer, publish
from .stage2 import receipt, verify_output


def controls(arrays, model, depth, categories):
    result = []
    for cat, axis in zip(categories, arrays["v_cat"], strict=True):
        q = np.linalg.qr(np.column_stack((arrays["u_cue"], axis)))[0]
        seed = int(sha256(f"P5-D3-ctrl-v1|{model}|{depth}|{cat}".encode()).hexdigest(), 16)
        raw = np.random.Generator(np.random.PCG64(seed)).standard_normal((len(axis), 4))
        control = np.linalg.qr(raw - q @ (q.T @ raw))[0]
        check(np.max(np.abs(q.T @ control)) <= 1e-6
              and np.allclose(control.T @ control, np.eye(4), atol=1e-6, rtol=0), "Invalid D3 random basis")
        result.append(control)
    return np.asarray(result, dtype="<f8")


def main():
    args = worker_cli(__doc__, [("audit",True),("checkpoint",True),("resume",False)]).parse_args()
    ctx = open_lane(args.phase1_root, args.plan, args.model, split="FIT")
    base, score = context(ctx, args.audit, args.checkpoint)
    sources = producer("d3_rescue_spec.py", "d3_shared.py", "d1_rescue_spec.py", "d2_shared.py")
    label = f"P5_D3_RESCUE_SPEC_{ctx.model.upper()}"
    if args.resume:
        body, _ = load_spec(ctx, args.resume, base)
        check(body["source_sha256"] == sources, "D3 spec producer differs")
        receipt(label, args.resume)
        return
    d1, prior = load_d1(ctx, base["d1_spec"])
    b3 = d1["e38_b3"]
    report = read_b3(ctx, b3, "e38", base["e38"])
    fields = ("d1_audit","d1_spec","e35","e38","config_identity")
    release = verify_output(ctx.store, base["localize_release"], kind("localize","release"),
                            dict(identity(ctx), **{key:base[key] for key in fields}, lane="localize",
                                 schema=schema("localize","release"), status="evaluated",
                                 depths=list(DEPTHS[ctx.model])))
    verify_output(ctx.store, release["smoke"], kind("localize","smoke"),
                  dict(identity(ctx),schema=schema("localize","smoke"),status="passed",
                       split="FIT",source_sha256=release["source_sha256"],**{key:base[key] for key in fields}))
    rows, vectors = read_data(ctx, release, "localize", "fit", fit_requests(ctx), arrays=True)
    output, summaries = {}, {}
    midpoint = DEPTHS[ctx.model][1]
    width = d1["width"]
    cv_by_depth = score["depth_curve"]
    for depth in base["candidate_depths"]:
        cv = cv_by_depth[str(depth)]["fit_cv"]
        arrays, summary = fit_spec(ctx, rows, vectors.pop(f"d{depth}_pre_answer"), cv)
        check(arrays["u_cue"].shape[0] == width, "D3 direction width differs from D1")
        if depth == midpoint:
            check(cv == report["fit_cv"] and all(np.allclose(array, prior[name], atol=1e-12, rtol=0)
                  for name, array in arrays.items()), "D3 midpoint FIT replay differs from D1")
        arrays["r_ctrl"] = controls(arrays, ctx.model, depth, ctx.categories)
        output.update({f"d{depth}_{name}": array for name, array in arrays.items()})
        summaries[str(depth)] = dict(summary, d1_midpoint_parity=depth == midpoint)
        print(f"D3 FIT depth {depth} verified", flush=True)
    body = dict(base, split="FIT", categories=ctx.categories, width=width, summaries=summaries,
                e38_b3=b3, source_sha256=sources)
    ref = publish(ctx, f"plans/d3_rescue/{ctx.model}", "rescue_spec", body,
                  [*ctx.inputs, b3, release["smoke"]], output)
    load_spec(ctx, ref, base)
    receipt(label, ref)


if __name__ == "__main__":
    main()
