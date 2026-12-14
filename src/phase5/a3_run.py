
"""Run one authorized Phase 5 A3 CPU follow-up."""
import json
from pathlib import Path

from src.common.contracts import ContractError
from src.common.storage import file_sha256
from src.stage2.schema import check

from .a2_common import CpuLane
from .a3_common import A2_CONTEXT,load_a3_gate
from .a3_dir2 import run_e32,run_e37,run_aya_e33
from .a3_dir4 import run_e22,run_pool_reg
from .a3_dir5 import run_e07_turnover,run_aya_consistency
from .contracts import ROOT
from .prepare import emit
from .stage2 import cli,publish_body,receipt,verify_output

WORKERS={
    "dir2_e32":run_e32,
    "dir2_e37":run_e37,
    "dir2_aya_e33":run_aya_e33,
    "dir4_e22":run_e22,
    "dir4_pool_reg":run_pool_reg,
    "dir5_e07_turnover":run_e07_turnover,
    "dir5_aya_consistency":run_aya_consistency,
}
KIND="p5_a3_lane_result"
CHECKPOINT="p5_a3_checkpoint"
SOURCES=("a3_common.py","a3_run.py","a3_dir2.py","a3_dir4.py","a3_dir5.py")


def run(args):
    model,worker,root=args.model,args.worker,args.phase1_root
    store,plan_ref,plan,a2_refs,surviving=load_a3_gate(root,args.plan,args.routing,worker,model)
    if not surviving:
        emit(event="skipped_by_a2_gate",worker=worker,model=model)
        return
    namespace=f"{worker}/{model}"
    identity=dict(plan_ref=plan_ref,plan_sha256=plan_ref["sha256"],routing_ref=args.routing,worker=worker,model=model,
                  confirm_excluded=True,gate_branches=[list(t) for t in surviving],
                  input_refs={"aya_screen":args.aya_screen,"aya_a2_fit_only":args.aya_heads},
                  source_sha256={n:file_sha256(Path(__file__).with_name(n)) for n in SOURCES},
                  a3_plan_sha256=file_sha256(ROOT/"docs/phase5_stage3_a3_plan.md"))
    if args.resume is not None:
        body=verify_output(store,args.resume,KIND,{**identity,"schema":"phase5.a3.result.v1"})
        if body["checkpoint"] is not None:
            verify_output(store,body["checkpoint"],CHECKPOINT,{**identity,"schema":"phase5.a3.checkpoint.v1"})
        check(body["lane_status"]=="evaluated","Resume requires an evaluated A3 result")
        receipt(f"P5_A3_RESULT_{worker.upper()}_{model.upper()}",args.resume)
        return
    status="evaluated"
    blocker=None
    inputs=[plan_ref,args.routing,*a2_refs.values()]
    support,parity,panels,contrasts,arrays={},{},{},{},{}
    ctx=None
    try:
        if model=="aya":
            check(args.aya_screen is not None,"Supply the completed Aya B2 SCREEN image_caption release")
        if worker=="dir5_aya_consistency":
            check(args.aya_heads is not None,"Supply the Aya A2 FIT-only consistency receipt")
        ctx=CpuLane(root,plan_ref,A2_CONTEXT[worker],model)
        contrasts,panels,arrays=WORKERS[worker](ctx,args,a2_refs)
        support=ctx.support()
    except (ContractError,OSError) as exc:
        status="blocked"
        blocker=str(exc)
        emit(event="p5_a3_lane_blocked",worker=worker,model=model,reason=blocker)
    if ctx is not None:
        inputs.extend(ctx.inputs)
        parity=ctx.parity
    used=list({(r["path"],r["sha256"]):r for r in inputs}.values())
    checkpoint=None
    if arrays and status=="evaluated":
        checkpoint=publish_body(store,f"track_a/checkpoints/a3/{namespace}",CHECKPOINT,
            {**identity,"schema":"phase5.a3.checkpoint.v1","arrays":sorted(arrays)},used,arrays)
    result=publish_body(store,f"track_a/results/a3/{namespace}",KIND,{
        **identity,"schema":"phase5.a3.result.v1","lane_status":status,"blocker":blocker,"checkpoint":checkpoint,
        "upstream_refs":used,"parity_checks":parity,"primary_contrasts":contrasts,"descriptive_panels":panels,
        "support":support,
    },used+([checkpoint] if checkpoint is not None else []))
    receipt(f"P5_A3_RESULT_{worker.upper()}_{model.upper()}",result)


def main():
    parser=cli(__doc__)
    parser.add_argument("--routing",type=json.loads,required=True)
    parser.add_argument("--worker",choices=WORKERS,required=True)
    parser.add_argument("--model",choices=("qwen","gemma","aya"),required=True)
    parser.add_argument("--proxy-dir",type=Path)
    parser.add_argument("--aya-screen",type=json.loads)
    parser.add_argument("--aya-heads",type=json.loads)
    parser.add_argument("--resume",type=json.loads)
    run(parser.parse_args())


if __name__=="__main__":
    main()
