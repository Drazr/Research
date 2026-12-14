"""Run FIT hook checks, lock a DEV-S recipe, and score resumable D3 SCREEN chunks."""
import json
from pathlib import Path

import numpy as np

from src.common.contracts import decoder_depths, fingerprint
from src.common.storage import within
from src.stage2.schema import check

from . import prompts
from .b2_adapter import P5Adapter, prompt_identity
from .b2_run import dataset_rows, prepare_request
from .b3_common import worker_cli
from .b4_rescue_gpu import dev_metrics, extend_random_match
from .b4_shared import inventory, screen_jobs
from .d1_common import open_lane
from .d2_shared import DEPTHS, fit_requests, parity
from .d3_shared import (NORM_RTOL, STEP, SWEEP_SCOPE, choose_candidate, context, dev_jobs,
                        final_layer_recipes, load_spec, perturbation, producer, publish, random_column, read)
from .stage2 import receipt, verify_output


class Runner:
    def __init__(self, args):
        self.args = args
        self.ctx = ctx = open_lane(args.phase1_root, args.plan, args.model, split="FIT")
        self.base, _ = context(ctx, args.audit, args.checkpoint)
        self.grid = final_layer_recipes(ctx.model, self.base["target_depth"])
        self.spec, self.arrays = load_spec(ctx, args.spec, self.base)
        self.identity = dict(self.base, sweep_scope=SWEEP_SCOPE, spec=args.spec, e38_b3=self.spec["e38_b3"],
                             source_sha256=producer("d3_rescue_gpu.py", "d3_shared.py", "b2_adapter.py",
                                                    "b4_rescue_gpu.py", "b4_shared.py"))
        self.key = fingerprint(self.identity)
        self.path = f"outputs/d3_rescue/{ctx.model}/{self.key}"
        self.sources = [*ctx.inputs, args.spec, self.spec["e38_b3"]]
        self.adapter = None

    def existing(self, namespace, artifact, expected):
        path = within(self.ctx.store.root, "phase5/track_d/" + namespace)
        markers = sorted(path.glob("*/_COMPLETE.json"))
        check(len(markers) <= 1, f"Multiple completed D3 artifacts in {namespace}")
        if not markers:
            return None, None
        ref = self.ctx.store.ref(markers[0])
        return ref, read(self.ctx.store, ref, artifact, expected)

    def model(self):
        if self.adapter is None:
            ctx = self.ctx
            adapter = P5Adapter(ctx.model, ctx.store, ctx.plan, self.args.cache)
            check(fingerprint(adapter.config) == self.base["config_identity"]
                  and tuple(decoder_depths(len(adapter.blocks))) == DEPTHS[ctx.model],
                  "D3 model configuration or depth inventory differs")
            self.adapter = adapter
        return self.adapter

    def evaluate(self, job, recipe, *, targets=None, capture=()):
        adapter = self.model()
        ctx = self.ctx
        prepared = prepare_request(adapter, job, ctx.categories, smoke=job.row.split == "FIT")
        choices = adapter.options(prepared, job.row, job.condition)
        diagnostics = []
        cat = ctx.columns[job.category]
        check(targets is None or set(targets) == set(recipe["layers"]), "Invalid D3 random target depths")

        def hook(depth):
            arrays = self.arrays[depth]

            def update(tensor):
                torch = adapter.torch
                h = tensor.detach().float().cpu().numpy().astype(float)

                def cast(vector):
                    output = torch.as_tensor(h + vector, device=tensor.device, dtype=tensor.dtype)
                    check(bool(torch.isfinite(output).all()), "D3 BF16 cast overflow")
                    norm = float(torch.linalg.vector_norm(output.float() - tensor.float()).item())
                    return output, norm

                if targets is None:
                    delta = perturbation(h, arrays, cat, recipe)
                    output, norm = cast(delta) if delta.any() else (None, 0.)
                    diagnostics.append(dict(layer=depth, nominal_l2=float(np.linalg.norm(delta)),
                                            delta_l2_norm=norm))
                else:
                    wanted = targets[depth]
                    check(np.isfinite(wanted) and wanted >= 0, "Invalid stored D3 rescue norm")
                    column = random_column(job, depth)
                    direction = arrays["r_ctrl"][cat, :, column % 4] * (-wanted if column >= 4 else wanted)

                    def scaled(scale):
                        return cast(scale * direction)

                    output, norm = None, 0.
                    status = "matched"
                    if wanted:
                        output, norm = scaled(1.)
                        if abs(norm-wanted) > NORM_RTOL*wanted:
                            matched = extend_random_match(scaled, wanted, (output,norm), NORM_RTOL)
                            if matched is None:
                                output, norm, status = None, None, "unavailable_bf16_norm"
                            else:
                                output, norm = matched
                                status = "matched_extended_bracket"
                    diagnostics.append(dict(layer=depth, matched_rescue_l2=wanted,
                                            delta_l2_norm=norm, random_match_status=status))
                return output if norm else None

            return update

        raw, logits, states, tokens = adapter.behavior(
            prepared, choices=choices, limit=prompts.BINARY_TOKENS,
            intervention={depth: hook(depth) for depth in recipe["layers"]}, state_depths=capture)
        check([item["layer"] for item in diagnostics] == recipe["layers"], "D3 intervention hook order differs")
        parsed = prompts.parse_binary(raw)
        row = dict(key=job.key,cue=job.cue,options=choices,logits=logits,parsed=parsed,raw_text=raw,
                   generated_token_ids=tokens,format_status="valid" if parsed is not None else "invalid",
                   diagnostics=diagnostics,**prompt_identity(prepared))
        if any(item.get("random_match_status") == "unavailable_bf16_norm" for item in diagnostics):
            row.update(logits=None, parsed=None, raw_text=None, generated_token_ids=[], format_status="unavailable")
        return row, states

    def smoke(self):
        ctx, base = self.ctx, self.base
        namespace = f"plans/d3_smoke/{ctx.model}/{self.key}"
        expected = dict(self.identity, split="FIT", verified=True, norm_rtol_after_cast=NORM_RTOL)
        ref, _ = self.existing(namespace, "smoke", expected)
        if ref:
            return ref
        jobs = fit_requests(ctx)
        data, _, b2_smoke = ctx.read(base["e38"], "e38", selected=("fit",), planned_requests={"fit":jobs})
        records = data["fit"][0]
        fixtures = {}
        by_key = {tuple(job.key):job for job in jobs}
        for lang, image in ctx.plan["fit_smoke_seed_rows"].items():
            for arm in ("no_cue","contradictory"):
                candidates = [job for job in jobs if job.row.language == lang and job.arm == arm]
                check(bool(candidates), "D3 FIT fixture lacks the scheduled language and arm")
                fixtures[f"{lang}/{arm}"] = next((job for job in candidates if job.row.image_id==image), candidates[0])
        for name in ("longest_fit_sequence","max_fit_visual_tokens"):
            fixtures[name] = by_key[tuple(b2_smoke["observations"][name]["key"])]
        depths = [base["target_depth"]]
        baseline = self.grid[0]
        reports = {}
        for name, job in fixtures.items():
            plain, before = self.evaluate(job, baseline, capture=depths)
            zero, after = self.evaluate(job, dict(baseline,layers=depths), capture=depths)
            check({k:v for k,v in plain.items() if k!="diagnostics"}
                  == {k:v for k,v in zero.items() if k!="diagnostics"}
                  and set(before) == set(after) == {f"d{d}_pre_answer" for d in depths}
                  and all(np.array_equal(before[k],after[k]) for k in before)
                  and all(item["delta_l2_norm"]==0 for item in zero["diagnostics"]),
                  f"D3 zero-hook FIT parity failed at {name}")
            check(plain["logits"] is not None, f"D3 FIT lacks continuation logits at {name}")
            adapter = self.model()
            saved = records[tuple(job.key)]
            diff = parity(plain, saved, atol=float(adapter.config["repeat_atol"]),
                          rtol=float(adapter.config["repeat_rtol"]))
            if name in b2_smoke["observations"]:
                parity(plain, b2_smoke["observations"][name], atol=float(adapter.config["repeat_atol"]),
                       rtol=float(adapter.config["repeat_rtol"]))
            recipe = dict(name="smoke_combined", layers=depths, alpha=2., rank=4)
            treated, _ = self.evaluate(job, recipe)
            check(treated["logits"] is not None
                  and np.isfinite(list(treated["logits"].values())).all()
                  and treated["processed_ids_sha256"] == plain["processed_ids_sha256"]
                  and all(item["delta_l2_norm"]>0 for item in treated["diagnostics"]),
                  f"D3 nonzero FIT smoke failed at {name}, layers {depths}")
            reports[name] = dict(key=job.key, b2_max_logit_diff=diff,
                                 interventions=[treated["diagnostics"]])
        ref = publish(ctx, namespace, "smoke", dict(expected,fixtures=reports), self.sources)
        read(ctx.store, ref, "smoke", expected)
        return ref

    def chunks(self, lane, jobs, recipe, split, deps, norms=None):
        refs, rows = [], []
        for offset in range(0,len(jobs),STEP):
            subset = jobs[offset:offset+STEP]
            expected = dict(self.identity, lane=lane, split=split, recipe=recipe, offset=offset,
                            row_inventory=inventory(subset), dependencies=deps)
            namespace = f"{self.path}/{split.lower()}/{lane}/{offset:05d}"
            ref, body = self.existing(namespace,"chunk",expected)
            resumed = ref is not None
            if not resumed:
                values = [self.evaluate(job,recipe,targets=None if norms is None else norms[tuple(job.key)])[0]
                          for job in subset]
                ref = publish(self.ctx, namespace, "chunk", dict(expected,rows=values), self.sources+deps)
                body = read(self.ctx.store, ref, "chunk", expected)
            check([item["key"] for item in body["rows"]] == [job.key for job in subset], "D3 chunk rows differ")
            refs.append(ref)
            rows.extend(body["rows"])
            print(json.dumps(dict(event="p5_d3_chunk",model=self.ctx.model,split=split,lane=lane,
                                  completed=offset+len(subset),total=len(jobs),resumed=resumed,reference=ref)),flush=True)
        return refs, rows

    def tune(self, smoke):
        ctx = self.ctx
        namespace = f"plans/d3_dev_s_lock/{ctx.model}/{self.key}"
        expected = dict(self.identity, smoke=smoke, split="DEV-S")
        ref, body = self.existing(namespace, "dev_s_lock", expected)
        if ref:
            return ref, body
        ctx.rows, ctx.targets = dataset_rows(ctx.store, ctx.common, {"DEV-S"})
        jobs = dev_jobs(ctx)
        grid = self.grid
        print(json.dumps(dict(event="p5_d3_dev_s_budget",model=ctx.model,candidates=len(grid),
                              rows_per_candidate=len(jobs),forwards=len(grid)*len(jobs))),flush=True)
        baseline = None
        results, upstream = [], []
        for num, recipe in enumerate(grid):
            refs, rows = self.chunks(f"sweep_{num:02d}", jobs, recipe, "DEV-S", [smoke])
            upstream.extend(refs)
            contract = [(row["processed_ids_sha256"],row["options"]) for row in rows]
            if baseline is None:
                baseline = contract
            check(contract == baseline, "D3 DEV-S prompt boundary differs")
            results.append(dict(recipe=recipe,metrics=dev_metrics(rows,ctx)))
        winner, gain = choose_candidate(results)
        body = dict(expected,winner=winner,dev_s_gain=gain,candidates=results,
                    screen_authorized=winner["name"]!="baseline" and gain>0,inventory=inventory(jobs))
        ref = publish(ctx,namespace,"dev_s_lock",body,[*self.sources,smoke,*upstream])
        return ref, read(ctx.store,ref,"dev_s_lock",expected)

    def run(self):
        ctx = self.ctx
        name = ctx.model.upper()
        smoke = self.smoke()
        receipt(f"P5_D3_SMOKE_{name}", smoke)
        if self.args.smoke_only:
            return
        lock, selection = self.tune(smoke)
        receipt(f"P5_D3_DEV_S_LOCK_{name}", lock)
        if self.args.tune_only:
            return
        namespace = f"plans/d3_release/{ctx.model}/{self.key}"
        expected = dict(self.identity, smoke=smoke, dev_s_lock=lock, locked_recipe=selection["winner"],
                        dev_s_gain=selection["dev_s_gain"])
        ref, _ = self.existing(namespace,"release",expected)
        if not ref:
            components, upstream = {},[smoke,lock]
            if selection["screen_authorized"]:
                ctx.rows,ctx.targets = dataset_rows(ctx.store,ctx.common,{"SCREEN"})
                jobs = screen_jobs(ctx)
                rescue_refs, rows = self.chunks("rescue",jobs["rescue"],selection["winner"],"SCREEN",[smoke,lock])
                random_keys = {tuple(job.key) for job in jobs["random"]}
                norms = {tuple(row["key"]):{d["layer"]:d["delta_l2_norm"] for d in row["diagnostics"]}
                         for row in rows if tuple(row["key"]) in random_keys}
                check(set(norms) == random_keys, "D3 random control lacks paired rescue targets")
                random_refs, _ = self.chunks("random",jobs["random"],selection["winner"],"SCREEN",
                                             [smoke,lock,*rescue_refs],norms=norms)
                neutral_refs, _ = self.chunks("neutral",jobs["neutral"],selection["winner"],"SCREEN",[smoke,lock])
                for lane, refs in (("rescue",rescue_refs),("random",random_refs),("neutral",neutral_refs)):
                    components[lane] = dict(chunks=refs,rows=len(jobs[lane]),inventory=inventory(jobs[lane]))
                    upstream.extend(refs)
            status = "evaluated" if components else "no_go_dev_s"
            ref = publish(ctx,namespace,"release",dict(expected,status=status,components=components),
                          self.sources+upstream)
            read(ctx.store,ref,"release",expected)
        receipt(f"P5_D3_RESCUE_RELEASE_{name}", ref)


def main():
    parser = worker_cli(__doc__, [("audit",True),("checkpoint",True),("spec",True)])
    parser.add_argument("--cache",type=Path,default=Path("/content/p5-d3-hf"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke-only",action="store_true")
    mode.add_argument("--tune-only",action="store_true")
    Runner(parser.parse_args()).run()


if __name__=="__main__":
    main()
