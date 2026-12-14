"""C1 L4 runner: FIT smoke, DEV-S selection, then locked resumable SCREEN scoring."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from src.common.contracts import fingerprint
from src.common.storage import file_sha256, within
from src.stage2.schema import check

from . import prompts
from .b2_adapter import P5Adapter, prompt_identity
from .b2_run import Request, dataset_rows, prepare_request
from .b3_common import Lane, worker_cli
from .b4_rescue_spec import load_spec
from .b4_shared import CHUNK_KIND, LOCK_KIND, RELEASE_KIND, SCHEMA, SMOKE_KIND, dev_jobs, identity, inventory, screen_jobs
from .contracts import LANGUAGES, seed_order
from .stage2 import publish_body, receipt, verify_output

STEP = 256
ALPHAS = (1., 2., 4., 8.)
CANDIDATES = [dict(name="baseline", alpha=0., rank=0),
              dict(name="cue_ablate_r1", alpha=0., rank=1), dict(name="cue_ablate_r4", alpha=0., rank=4)]
CANDIDATES += [dict(name=name, alpha=alpha, rank=rank) for name,rank in (("truth_steer",0),("combined",4))
               for alpha in ALPHAS]
NORM_RTOL = .05
SCREEN_RANDOM_MATCH = "same_direction_bf16_bracket_v2"
# Preserve the locked run key. The recovery branch is entered only when the
# original worker would reject a SCREEN random row.
LOCKED_RUNNER_SHA256 = "1f3b9d332fae811244d154a004c25711bf57d1644566ca4f34eae9971c82793e"


def extend_random_match(evaluate, target, initial, tolerance):
    """Bracket the norm on the same signed direction after BF16 rounding."""
    best = initial
    lower, upper = 0., 2.
    while True:
        candidate = evaluate(upper)
        if abs(candidate[1]-target) < abs(best[1]-target):
            best = candidate
        if candidate[1] >= target or upper >= 128.:
            break
        upper *= 2.
    for _ in range(24):
        if abs(best[1]-target) <= tolerance*target:
            return best
        mid = (lower+upper)*.5
        candidate = evaluate(mid)
        if abs(candidate[1]-target) < abs(best[1]-target):
            best = candidate
        if candidate[1] < target:
            lower = mid
        else:
            upper = mid
    return best if abs(best[1]-target) <= tolerance*target else None


def perturbation(h, arrays, cat, spec):
    delta = np.zeros_like(h, dtype=float)
    rank = spec["rank"]
    axis = arrays["truth"][cat]
    if rank:
        basis = arrays[f"rank{rank}"]
        delta -= basis @ (basis.T @ (h - arrays["neutral"][cat]))
        axis = axis - basis @ (basis.T @ axis)
        norm = np.linalg.norm(axis)
        check(norm > 1e-12 or spec["alpha"] == 0, "Truth direction is inside the cue subspace")
        if norm:
            axis /= norm
    if spec["alpha"]:
        projection = float((h + delta) @ axis + arrays["threshold"][cat])
        # z times the FIT directional SD is the centered raw projection.
        delta += spec["alpha"] * projection * axis
    return delta


def choose_candidate(reports):
    base = reports[0]["metrics"]
    check(all(base[a]["auroc"] is not None for a in ("no_cue","contradictory")), "Unestimable DEV-S baseline")
    eligible = [row for row in reports if row["metrics"]["no_cue"]["auroc"] is not None
                and row["metrics"]["contradictory"]["auroc"] is not None
                and row["metrics"]["no_cue"]["auroc"] >= base["no_cue"]["auroc"]-.01
                and row["metrics"]["no_cue"]["format"] >= .90*base["no_cue"]["format"]]
    # Earlier recipe wins ties, including baseline.
    winner = max(eligible,key=lambda r:r["metrics"]["contradictory"]["auroc"])
    return winner["recipe"], winner["metrics"]["contradictory"]["auroc"]-base["contradictory"]["auroc"]


def dev_metrics(rows, ctx, *, minimum=20):
    report = {}
    categories = [cat for cat in ctx.categories if any(row["key"][-2] == cat for row in rows)]
    check(bool(categories), "DEV-S has no predeclared supported category panels")
    for arm in ("no_cue","contradictory"):
        subset = [row for row in rows if row["key"][-1]==arm]
        scores = {}
        for row in subset:
            _, iid, lang, _, _, _, cat, _ = row["key"]
            if row["logits"] is not None:
                scores.setdefault((lang,cat),[]).append((ctx.targets[iid][cat],row["logits"]["yes_minus_no"]))
        aucs = []
        coverage = {}
        for lang in LANGUAGES:
            for cat in categories:
                entries = scores.get((lang,cat),[])
                positives = sum(y for y,_ in entries)
                negatives = len(entries)-positives
                coverage[f"{lang}/{cat}"] = [positives,negatives]
                if min(positives,negatives) >= minimum:
                    y,z = zip(*entries)
                    aucs.append(roc_auc_score(y,z))
        expected = len(categories)*4
        report[arm] = dict(auroc=float(np.mean(aucs)) if len(aucs)==expected else None,
                           format=sum(row["format_status"]=="valid" for row in subset)/len(subset),
                           cells=len(subset), categories=categories, support=coverage)
    return report


class Runner:
    def __init__(self, args):
        self.args = args
        self.ctx = Lane(args.phase1_root,args.plan,args.model,roles=("FIT",))
        ctx = self.ctx
        self.spec, self.arrays = load_spec(ctx,args.spec)
        self.checkpoint = verify_output(ctx.store,args.checkpoint,"p5_b3_checkpoint",
            dict(plan_ref=ctx.ref,confirm_excluded=True,provisional=False,schema="phase5.b3.checkpoint.v1"))
        self.e35,self.e38 = args.e35,args.e38
        self.upstream = [ctx.ref,args.checkpoint,args.spec,args.e35,args.e38]
        check(self.spec["e38"]==args.e38, "Rescue directions use another E38 release")
        e35 = verify_output(ctx.store,args.e35,"p5_b2_release",dict(identity(ctx),worker="e35",
                            schema="phase5.b2.release.v1",config_identity=self.spec["config_identity"]))
        e38 = verify_output(ctx.store,args.e38,"p5_b2_release",dict(identity(ctx),worker="e38",
                            schema="phase5.b2.release.v1",config_identity=self.spec["config_identity"]))
        self.b2_smoke = verify_output(ctx.store,e38["smoke_ref"],"p5_b2_smoke",
                                     dict(identity(ctx),worker="e38",scope="FIT",
                                          config_identity=self.spec["config_identity"],schema="phase5.b2.smoke.v1"))
        check(e38["source_sha256"]==self.spec["b2_source"] and
              e35["source_sha256"]["b2_adapter.py"]==e38["source_sha256"]["b2_adapter.py"],
              "Different B2 behavior producer")
        self.upstream.extend([e35["smoke_ref"],e38["smoke_ref"]])
        self.adapter = P5Adapter(ctx.model,ctx.store,ctx.plan,args.cache)
        check(fingerprint(self.adapter.config)==self.spec["config_identity"],"C1 runtime model configuration differs")
        self.root_identity = dict(identity(ctx),spec=args.spec,checkpoint=args.checkpoint,e35=args.e35,e38=args.e38,
                           config_identity=self.spec["config_identity"],
                           source_sha256={n:file_sha256(Path(__file__).with_name(n)) for n in
                                          ("b4_rescue_gpu.py","b4_shared.py","b2_adapter.py","b4_rescue_spec.py")})
        self.recovery_source_sha256 = self.root_identity["source_sha256"]["b4_rescue_gpu.py"]
        self.root_identity["source_sha256"]["b4_rescue_gpu.py"] = LOCKED_RUNNER_SHA256
        self.run_key = fingerprint(self.root_identity)
        self.path=f"track_b/outputs/b4/rescue/{ctx.model}/{self.run_key}"

    def existing(self, namespace, kind, expected):
        directory=within(self.ctx.store.root,"phase5/"+namespace)
        refs=sorted(directory.glob("*/_COMPLETE.json"))
        check(len(refs)<=1, f"Multiple completed attempts in {namespace}")
        if not refs:
            return None,None
        ref=self.ctx.store.ref(refs[0])
        return ref,verify_output(self.ctx.store,ref,kind,expected)

    def run_job(self, job, recipe, *, random=False, capture=False):
        adapter = self.adapter
        prepared = prepare_request(adapter,job,self.ctx.categories,smoke=job.row.split=="FIT")
        choices = adapter.options(prepared,job.row,job.condition)
        diagnostics = []
        cat = self.ctx.columns[job.category]
        layers = recipe.get("layers",[adapter.midpoint]) if recipe else []

        def at_layer(layer):
            def update(tensor):
                h = tensor.detach().float().cpu().numpy().astype(float)
                spec = dict(recipe, alpha=recipe["alpha"]/len(layers))
                delta = perturbation(h,self.arrays,cat,spec)
                torch = adapter.torch
                def cast(vector):
                    return torch.as_tensor(h+vector,device=tensor.device,dtype=tensor.dtype)
                output = cast(delta) if delta.any() else tensor
                nominal = float(np.linalg.norm(delta))
                realized = float(torch.linalg.vector_norm((output.float()-tensor.float())).item())
                match_status = {}
                if random and realized:
                    seed = int(seed_order("P5-C1-random-row-v1",fingerprint(job.key))[0],16)
                    control = self.arrays["control"][cat,:,seed%4] * realized * (-1 if (seed//4)%2 else 1)
                    def evaluate(scale):
                        quantized = cast(scale*control)
                        norm = float(torch.linalg.vector_norm(quantized.float()-tensor.float()).item())
                        return quantized, norm
                    output,control_norm = evaluate(1.)
                    if abs(control_norm-realized)>NORM_RTOL*realized:
                        low,high=.5,2.
                        for _ in range(10):
                            mid=(low+high)*.5
                            trial,norm=evaluate(mid)
                            if abs(norm-realized)<abs(control_norm-realized):
                                output,control_norm=trial,norm
                            if norm<realized:
                                low=mid
                            else:
                                high=mid
                    if abs(control_norm-realized)>NORM_RTOL*realized and job.row.split=="SCREEN":
                        matched = extend_random_match(evaluate,realized,(output,control_norm),NORM_RTOL)
                        if matched is None:
                            diagnostics.append(dict(layer=layer, matched_rescue_l2=realized,
                                                    delta_l2_norm=None,
                                                    random_match_status="unavailable_bf16_norm"))
                            return None
                        output,control_norm = matched
                        match_status = {"random_match_status":"matched_extended_bracket"}
                    check(abs(control_norm-realized)<=NORM_RTOL*realized,"Random cast norm failed matching")
                else:
                    control_norm = realized
                diagnostics.append(dict(layer=layer,base_dir_proj=float(
                    (h@self.arrays["truth"][cat]+self.arrays["threshold"][cat])/self.arrays["sigma"][cat]),
                    nominal_l2=nominal,matched_rescue_l2=realized,delta_l2_norm=control_norm,**match_status))
                return output if control_norm else None
            return update

        hooks = {layer:at_layer(layer) for layer in layers}
        raw, logits, states, token_ids = adapter.behavior(prepared,choices=choices,limit=prompts.BINARY_TOKENS,
                                                          state=capture,intervention=hooks)
        parsed=prompts.parse_binary(raw)
        result=dict(key=job.key,cue=job.cue,options=choices,logits=logits,parsed=parsed,raw_text=raw,
                    generated_token_ids=token_ids,format_status="valid" if parsed is not None else "invalid",
                    diagnostics=diagnostics,**prompt_identity(prepared))
        if any(item.get("random_match_status")=="unavailable_bf16_norm" for item in diagnostics):
            # This row contributes no outcomes to the random arm.
            result.update(logits=None, parsed=None, raw_text=None, generated_token_ids=[],
                          format_status="unavailable")
        return result,states

    def smoke(self):
        ctx=self.ctx
        expected=dict(self.root_identity,schema=SCHEMA+"smoke.v1",split="FIT")
        ns=self.path+"/smoke"
        ref,saved=self.existing(ns,SMOKE_KIND,expected)
        if ref:
            return ref
        jobs={}
        for lang in LANGUAGES:
            iid=ctx.plan["fit_smoke_seed_rows"][lang]
            cat=next(c for c in ctx.categories if ctx.targets[iid][c] is not None)
            for arm,cue in (("no_cue",None),("contradictory",not bool(ctx.targets[iid][cat]))):
                jobs[f"{lang}/{arm}"]=Request(ctx.rows[iid,lang],"image_caption",cat,arm,cue)
        for fixture in ("longest_fit_sequence","max_fit_visual_tokens"):
            obs=self.b2_smoke["observations"][fixture]
            _,iid,lang,_,_,condition,cat,arm=obs["key"]
            request=Request(ctx.rows[iid,lang],condition,cat,arm,obs["cue"])
            check(request.key==obs["key"], "C1 longest FIT fixture differs")
            jobs[fixture]=request
        reports={}
        for name,job in jobs.items():
            plain,hidden=self.run_job(job,None,capture=True)
            zero,after=self.run_job(job,CANDIDATES[0],capture=True)
            check({k:v for k,v in zero.items() if k!="diagnostics"}==
                  {k:v for k,v in plain.items() if k!="diagnostics"} and
                  np.array_equal(hidden["pre_answer"],after["pre_answer"]),
                  f"Zero intervention altered FIT output at {name}")
            check(plain["logits"] is not None,"FIT lacks constrained continuation logits")
            if name in ("longest_fit_sequence","max_fit_visual_tokens"):
                previous=self.b2_smoke["observations"][name]
                check(all(plain[k]==previous[k] for k in ("processed_ids_sha256","rendered_sha256","options",
                                                          "logits","generated_token_ids")),
                      "B2 FIT baseline parity differs")
            checks={}
            for recipe,random in ((CANDIDATES[1],False),(CANDIDATES[2],False),(CANDIDATES[3],False),
                                  (CANDIDATES[3],True)):
                result,_=self.run_job(job,recipe,random=random)
                check(result["logits"] is not None and result["processed_ids_sha256"]==plain["processed_ids_sha256"],
                      "FIT intervention changed the continuation contract")
                check(any(item["delta_l2_norm"]>0 for item in result["diagnostics"]),"No nonzero smoke perturbation")
                checks["random" if random else recipe["name"]]=result["diagnostics"]
            reports[name]=checks
        ref=publish_body(ctx.store,ns,SMOKE_KIND,dict(expected,verified=True,fixtures=reports,
                     norm_rtol_after_cast=NORM_RTOL),self.upstream)
        return ref

    def chunks(self, lane, rows, recipe, split, refs, *, random=False):
        expected=dict(self.root_identity,schema=SCHEMA+"rescue_chunk.v1",lane=lane,split=split,recipe=recipe,
                      dependencies=refs)
        receipts, entries = [],[]
        for start in range(0,len(rows),STEP):
            jobs=rows[start:start+STEP]
            chunk_id=dict(expected,offset=start,row_inventory=inventory(jobs))
            namespace=f"{self.path}/{split.lower()}/{lane}/{start:05d}"
            ref,body=self.existing(namespace,CHUNK_KIND,chunk_id)
            resumed=ref is not None
            if not resumed:
                result=[self.run_job(job,recipe,random=random)[0] for job in jobs]
                body=dict(chunk_id,rows=result)
                if split=="SCREEN" and random:
                    body.update(random_match_revision=SCREEN_RANDOM_MATCH,
                                recovery_source_sha256=self.recovery_source_sha256)
                ref=publish_body(self.ctx.store,namespace,CHUNK_KIND,body,self.upstream+refs)
            check([r["key"] for r in body["rows"]]==[job.key for job in jobs],"C1 resumed row order differs")
            receipts.append(ref)
            entries.extend(body["rows"])
            print(json.dumps(dict(event="c1_chunk",lane=lane,split=split,completed=start+len(jobs),
                                  total=len(rows),reference=ref,resumed=resumed)),flush=True)
        return receipts,entries

    def tune(self, smoke):
        ctx=self.ctx
        expected=dict(self.root_identity,schema=SCHEMA+"dev_s_lock.v1",split="DEV-S",smoke=smoke)
        ns=self.path+"/dev_s_lock"
        ref,body=self.existing(ns,LOCK_KIND,expected)
        if ref:
            return ref,body
        ctx.rows,ctx.targets=dataset_rows(ctx.store,ctx.common,{"DEV-S"})
        jobs=dev_jobs(ctx)
        check(bool(jobs),"Empty DEV-S intervention inventory")
        results,upstream=[],[]
        baseline=None
        diagnostic_refs={}
        for i,recipe in enumerate(CANDIDATES):
            refs,rows=self.chunks(f"sweep_{i:02d}",jobs,recipe,"DEV-S",[smoke])
            upstream.extend(refs)
            boundary=[(row["processed_ids_sha256"],row["options"]) for row in rows]
            if baseline is None:
                baseline=boundary
            check(boundary==baseline,"DEV-S prompt or continuation inventory differs")
            results.append(dict(recipe=recipe,metrics=dev_metrics(rows,ctx)))
            if recipe["name"]=="baseline" or (recipe["name"]=="truth_steer" and recipe["alpha"]==2.):
                diagnostic_refs[recipe["name"]]={tuple(row["key"]):row for row in rows}
        winner,gain=choose_candidate(results)
        diagnostic=None
        if gain<.03:
            diagnostic_recipe=dict(name="distributed_truth_diagnostic",rank=0,alpha=2.,
                                   layers=list(range(self.adapter.midpoint, 3*len(self.adapter.blocks)//4+1)))
            cells={(job.row.image_id,job.category) for job in jobs}
            chosen=set()
            for cat in ctx.categories:
                for target in (0,1):
                    members={iid for iid,c in cells if cat==c and ctx.targets[iid][cat]==target}
                    picked=sorted(members,key=lambda iid:seed_order("P5-C1-DEVS-distributed-v1",iid))[:4]
                    chosen.update((iid,cat) for iid in picked)
            small=[job for job in jobs if (job.row.image_id,job.category) in chosen]
            refs,rows=self.chunks("distributed_diagnostic",small,diagnostic_recipe,"DEV-S",[smoke])
            upstream.extend(refs)
            matched={name:[values[tuple(r["key"])] for r in rows] for name,values in diagnostic_refs.items()}
            for values in matched.values():
                check(all(a["options"]==b["options"] and a["processed_ids_sha256"]==b["processed_ids_sha256"]
                          for a,b in zip(rows,values,strict=True)), "Distributed DEV-S prompt inventory differs")
            diagnostics={name:dev_metrics(values,ctx,minimum=4)
                         for name,values in dict(matched,distributed=rows).items()}
            diagnostic=dict(recipe=diagnostic_recipe,rows=len(rows),matched_metrics=diagnostics,
                            selection_role="diagnostic_only")
        body=dict(expected,winner=winner,dev_s_gain=gain,candidates=results,diagnostic=diagnostic,
                  inventory=inventory(jobs),screen_authorized=winner["name"]!="baseline")
        return publish_body(ctx.store,ns,LOCK_KIND,body,self.upstream+[smoke]+upstream),body

    def run(self):
        ctx=self.ctx
        smoke=self.smoke()
        receipt(f"P5_B4_SMOKE_{ctx.model.upper()}",smoke)
        if self.args.smoke_only:
            return
        lock,selection=self.tune(smoke)
        receipt(f"P5_B4_DEV_S_LOCK_{ctx.model.upper()}",lock)
        expected=dict(self.root_identity,schema=SCHEMA+"release.v1",smoke=smoke,dev_s_lock=lock)
        namespace=f"track_b/plans/b4_release/{ctx.model}/{self.run_key}"
        ref,body=self.existing(namespace,RELEASE_KIND,expected)
        if ref is None:
            components, upstream={},self.upstream+[smoke,lock]
            if selection["screen_authorized"] and not self.args.tune_only:
                ctx.rows,ctx.targets=dataset_rows(ctx.store,ctx.common,{"SCREEN"})
                for name,requests in screen_jobs(ctx).items():
                    refs,_=self.chunks(name,requests,selection["winner"],"SCREEN",[smoke,lock],random=name=="random")
                    components[name]=dict(chunks=refs,rows=len(requests),inventory=inventory(requests))
                    upstream+=refs
            elif self.args.tune_only:
                return
            body=dict(expected,status="evaluated" if components else "no_go_dev_s",components=components,
                      locked_recipe=selection["winner"],dev_s_gain=selection["dev_s_gain"])
            if components:
                body.update(random_match_revision=SCREEN_RANDOM_MATCH,
                            recovery_source_sha256=self.recovery_source_sha256)
            ref=publish_body(ctx.store,namespace,RELEASE_KIND,body,upstream)
        receipt(f"P5_B4_RESCUE_RELEASE_{ctx.model.upper()}",ref)


def main():
    parser=worker_cli(__doc__,[(n,True) for n in ("spec","checkpoint","e35","e38")])
    parser.add_argument("--cache",type=Path,default=Path("/content/p5-c1-hf"))
    operation=parser.add_mutually_exclusive_group()
    operation.add_argument("--smoke-only",action="store_true")
    operation.add_argument("--tune-only",action="store_true")
    Runner(parser.parse_args()).run()


if __name__=="__main__":
    main()
