"""Shared checks for D1 over the authenticated, archived B1 execution tree."""
from src.common.storage import file_sha256
from src.stage2.schema import check

from .b3_common import Lane
from .contracts import ROOT
from .stage2 import verify_output

AUDIT_KIND = "p5_d1_audit"
SPEC_KIND = "p5_d1_rescue_spec"


def open_lane(root, plan, model, *, split):
    check(split in ("FIT", "SCREEN"), "D1 does not authorize this split")
    # The notebook extracts the exact B2 bundle and its frozen P5.md before
    # overlaying worker code. Lane uses the existing B1 document hash check.
    return Lane(root, plan, model, roles=(split,))


def read_b3(ctx, ref, lane, source_release):
    body = verify_output(ctx.store, ref, f"p5_b3_{lane}_result", {
        "schema": f"phase5.b3.{lane}.v1", "plan_ref": ctx.ref,
        "model": ctx.model, "confirm_excluded": True,
    })
    _, _, marker = ctx.store.marker(ref, f"p5_b3_{lane}_result")
    check(source_release in marker["upstream_artifacts"], f"B3 {lane} does not cite this B2 release")
    return body


def provenance(ctx, module):
    return dict(plan_ref=ctx.ref, plan_sha256=ctx.ref["sha256"], confirm_excluded=True,
                frozen_p5_sha256=ctx.plan["p5_document_sha256"],
                source_sha256={name: file_sha256(ROOT/"src/phase5"/name)
                               for name in (module, "d1_common.py")})


def unique_refs(refs):
    return list({(r["path"], r["sha256"]):r for r in refs}.values())
