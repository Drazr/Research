"""Freeze the D4 CONFIRM revision while preserving the original lock and cohort."""
import json
from pathlib import Path

import numpy as np

from src.common.contracts import fingerprint
from src.common.storage import file_sha256, within
from src.stage2.schema import check

from ..b4_shared import inventory
from ..d4_shared import COMPANION_ARMS, COMPANIONS, DEPTHS, SEED, load_eval, publish, read
from ..stage2 import cli, receipt

N_DRAWS = 20_000
MIN_DRAWS = 19_000
ALPHA = .05/3
KIND = "confirm_amendment"


def producer():
    return {path.name:file_sha256(path) for path in sorted(Path(__file__).parent.glob("*.py"))}


def design(include_consistent):
    check(type(include_consistent) is bool,"D4 consistent flag must be Boolean")
    return dict(include_consistent=include_consistent,token_limit=1,seed=SEED,draws=N_DRAWS,
                minimum_valid_draws=MIN_DRAWS,alpha=ALPHA,track_e=None,
                comparison_policy="all_language_components_required_within_model",
                analysis_status="post_lock_amendment",
                conflict_negative_arm="consistent" if include_consistent else "no_cue",
                drop_floor=.15,truth_floor=.85,cue_floor=.80,rescue_floor=.05,
                specificity_point_floor=.05,specificity_lower_floor=0.,neutral_floor=-.01)


def draws(n, count=N_DRAWS):
    labels=np.random.Generator(np.random.PCG64(SEED)).integers(n,size=(count,n))
    groups=np.stack([np.bincount(row,minlength=n) for row in labels])
    return groups.astype("<i2")


def original(args):
    check(args.mode=="confirm","D4 amendment authorizes CONFIRM only")
    store,plan,lock=load_eval(args)
    check(lock["scope"]=="balanced" and len(lock["ids"])==720 and lock["design"]["track_e"] is None,
          "Expected the original balanced CONFIRM lock without Track E")
    return store,plan,lock


def amendment_body(args, lock, options):
    return dict(lock=args.lock,plan_ref=args.plan,d1_audit=args.audit,d2=args.d2,d3=args.d3,
                mode="confirm",cohort=fingerprint({key:lock[key] for key in ("ids","panels","companion_panel")}),
                implementation=producer(),design=options)


def bind(args):
    store,plan,lock=original(args)
    amendment=read(store,args.amendment,KIND,{"lock":args.lock,"mode":"confirm"})
    expected=amendment_body(args,lock,design(amendment["design"]["include_consistent"]))
    check(all(amendment[key]==val for key,val in expected.items()),"D4 amendment identity differs")
    return store,plan,lock,amendment


def lanes(options,model):
    return ["no_cue",*(["consistent"] if options["include_consistent"] else []),"contradictory",
            *(COMPANION_ARMS if model in COMPANIONS else ())]


def legacy_identity(args,lock):
    return dict(lock=args.lock,model=args.model,mode="confirm",depth=DEPTHS[args.model],
                prompt_order="image_first",implementation=lock["implementation"])


def revised_identity(args,lock,amendment):
    return dict(legacy_identity(args,lock),implementation=amendment["implementation"],
                amendment=args.amendment,token_limit=1)


def read_marker(store,namespace,artifact,expected):
    markers=list(within(store.root,"phase5/track_d/"+namespace).glob("*/_COMPLETE.json"))
    check(len(markers)<=1,f"Multiple completed D4 receipts for {namespace}")
    if not markers:
        return None,None
    ref=store.ref(markers[0])
    return ref,read(store,ref,artifact,expected)


def chunk_fields(identity, lane, offset, subset, smoke, rescue_refs):
    return dict(identity,lane=lane,offset=offset,rows=len(subset),request_sha256=inventory(subset),
                smoke=smoke,rescue_refs=list(rescue_refs))


def args_for(description,*,amendment=False,model=False,release=False):
    from ..b3_common import worker_cli
    names=[("audit",True),("d2",True),("d3",True),("lock",True)]
    if amendment:
        names.append(("amendment",True))
    if release:
        names.append(("release",True))
    if model:
        parser=worker_cli(description,names)
    else:
        parser=cli(description)
        for name,_ in names:
            parser.add_argument("--"+name,type=json.loads,required=True)
    parser.set_defaults(mode="confirm")
    return parser


def main():
    parser=args_for(__doc__)
    parser.add_argument("--include-consistent",action="store_true")
    args=parser.parse_args()
    store,_,lock=original(args)
    options=design(args.include_consistent)
    body=amendment_body(args,lock,options)
    folder="plans/d4_confirm_amendment"
    ref,_=read_marker(store,folder,KIND,body)
    if not ref:
        mass=draws(len(lock["ids"]))
        first=store.array(args.lock,"bootstrap.npy","<i2",(2000,len(lock["ids"])))
        check(np.array_equal(mass[:len(first)],first),"Amended draws must extend the original draw sequence")
        ref=publish(store,folder,KIND,body,[args.lock,args.plan,args.audit,args.d2,args.d3],{"bootstrap":mass})
    receipt("P5_D4_CONFIRM_AMENDMENT",ref)


if __name__=="__main__":
    main()
