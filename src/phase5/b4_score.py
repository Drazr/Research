"""Score locked C1 interventions against the saved E35 and E38 baselines."""
import numpy as np

from src.stage2.schema import check

from .b3_common import Lane, interval, paired_ratio, score_arrays, summarize, worker_cli
from .b3_e38 import cue_flip
from .b4_shared import CHUNK_KIND, LOCK_KIND, RELEASE_KIND, SCHEMA, SCORE_KIND, SMOKE_KIND, identity, inventory, screen_jobs
from .contracts import LANGUAGES
from .stage2 import publish_body, receipt, verify_output


def read_screen(ctx, release, expected, winner):
    components={}
    planned=screen_jobs(ctx)
    check(set(release["components"])==set(planned),"Incomplete C1 SCREEN lanes")
    provenance={k:v for k,v in expected.items() if k not in ("schema","smoke","dev_s_lock")}
    for name,jobs in planned.items():
        component=release["components"][name]
        check(component["rows"]==len(jobs) and component["inventory"]==inventory(jobs),
              f"C1 SCREEN inventory differs for {name}")
        rows={}
        for offset,ref in zip(range(0,len(jobs),256),component["chunks"],strict=True):
            subset=jobs[offset:offset+256]
            body=verify_output(ctx.store,ref,CHUNK_KIND,dict(provenance,schema=SCHEMA+"rescue_chunk.v1",
                lane=name,split="SCREEN",recipe=winner,offset=offset,row_inventory=inventory(subset),
                dependencies=[release["smoke"],release["dev_s_lock"]]))
            check([item["key"] for item in body["rows"]]==[job.key for job in subset],"C1 chunk row order differs")
            rows.update((tuple(row["key"]),row) for row in body["rows"])
        check(len(rows)==len(jobs),"C1 SCREEN rows are incomplete")
        components[name]=rows
    return components


def check_alignment(baseline, treated):
    for key,item in treated.items():
        check(key in baseline,"Missing B2 baseline for C1 row")
        saved=baseline[key]
        check(all(item[k]==saved[k] for k in ("cue","options","processed_ids_sha256","rendered_sha256","tokens","visual_tokens")),
              "B2 and C1 prompt or constrained continuation differ")


def stats(ctx, pred, scores, known, population):
    rank=score_arrays(ctx.y,np.nan_to_num(scores),known,ctx.counts)[0]
    compliance=paired_ratio(ctx.counts,(np.isfinite(pred)&population).sum(1),population.sum(1))
    accuracy=paired_ratio(ctx.counts,((pred==ctx.y)&population).sum(1),population.sum(1))
    positives=population & (ctx.y==1)
    recall=paired_ratio(ctx.counts,((pred==1)&positives).sum(1),positives.sum(1))
    return dict(rank,format_compliance=compliance,accuracy=accuracy,positive_recall=recall)


def single_layer_matches(rescue, random):
    unmatched, extended = set(), set()
    for k,row in random.items():
        realized=row["diagnostics"]
        expected=rescue[k]["diagnostics"]
        check(len(realized)==len(expected)==1,"Wrong SCREEN intervention layer coverage")
        want,got=expected[0]["delta_l2_norm"],realized[0]["delta_l2_norm"]
        status=realized[0].get("random_match_status")
        if status=="unavailable_bf16_norm":
            check(want>0 and abs(realized[0]["matched_rescue_l2"]-want)<=.05*want+1e-12
                  and got is None and row["logits"] is None and row["parsed"] is None
                  and row["format_status"]=="unavailable","Unsupported random control contains scored output")
            unmatched.add(k)
            continue
        check(status in (None,"matched_extended_bracket") and got is not None,"Invalid random match status")
        if status:
            extended.add(k)
        check(abs(got-want)<=.05*want+1e-12,"Random SCREEN perturbation norm differs")
    return unmatched, extended


def run_score(ctx, components, baseline_neutral, baseline_cued, *, norm_matches=single_layer_matches,
              common_flip_support=False):
    rescue,random,neutral=(components[k] for k in ("rescue","random","neutral"))
    check_alignment(baseline_cued,rescue)
    check_alignment(baseline_cued,random)
    check_alignment(baseline_neutral,neutral)
    unmatched, extended = norm_matches(rescue, random)
    matched_random={k:row for k,row in random.items() if k not in unmatched}
    output,draws={},{}
    for lang in LANGUAGES:
        bn,qn=ctx.binary_panel(baseline_neutral,lang)
        bc,qc=ctx.binary_panel({k:r for k,r in baseline_cued.items() if k[-1]=="contradictory"},lang)
        ar,zr=ctx.binary_panel(rescue,lang)
        ac,zc=ctx.binary_panel(matched_random,lang)
        an,zn=ctx.binary_panel(neutral,lang)
        # The recorded request inventory defines denominators even for invalid format or tokenization.
        def population(rows):
            mask=np.zeros(ctx.y.shape,bool)
            for key in rows:
                if key[2]==lang:
                    mask[ctx.index[key[1]],ctx.columns[key[-2]]]=True
            return mask & ctx.known

        def compare(p,z,p0,z0,panel):
            eligible=panel & np.isfinite(z) & np.isfinite(z0)
            a,b=(stats(ctx,r,s,eligible,panel) for r,s in ((p,z),(p0,z0)))
            return {k:a[k]-b[k] for k in a}

        all_cells=population(rescue)
        random_cells=population(matched_random)
        full=compare(ar,zr,bc,qc,all_cells)
        # Specificity compares treatment and random on exactly the same rows, so the shared baseline cancels.
        specificity=compare(ar,zr,ac,zc,random_cells & np.isfinite(qc))
        safety=compare(an,zn,bn,qn,population(neutral))
        elig=all_cells & np.isfinite(bc) & np.isfinite(ar)
        if common_flip_support:
            elig &= np.isfinite(qn) & np.isfinite(bn)
        flip_base,s0=cue_flip(ctx.y,elig,bn,bc,ctx.counts)
        flip_rescue,s1=cue_flip(ctx.y,elig,bn,ar,ctx.counts)
        flip={k:flip_base[k]-flip_rescue[k] for k in flip_base}
        draws[lang] = dict(rescue=full,specificity=specificity,neutral_safety=safety,cue_flip_reduction=flip)
        output[lang]=dict(**{scope:summarize(stats) for scope,stats in draws[lang].items()},
                          cue_base_support=s0,cue_rescue_support=s1,
                          cells=dict(full=int(all_cells.sum()),random=int(random_cells.sum()),
                                     random_planned=int(population(random).sum()),
                                     random_unmatched=sum(k[2]==lang for k in unmatched),
                                     random_extended=sum(k[2]==lang for k in extended),
                                     neutral=int(population(neutral).sum())))
    indic={scope:{metric:interval(np.mean([draws[l][scope][metric] for l in LANGUAGES[1:]],axis=0)-val)
                  for metric,val in metrics.items()} for scope,metrics in draws["en"].items()}
    return dict(languages=output,indic_minus_en=indic)


def main():
    args=worker_cli(__doc__, [(n,True) for n in ("release","b3","e35","e38")]).parse_args()
    ctx=Lane(args.phase1_root,args.plan,args.model)
    common=identity(ctx)
    release=verify_output(ctx.store,args.release,RELEASE_KIND,
                          dict(common,schema=SCHEMA+"release.v1",e35=args.e35,e38=args.e38))
    check(release["status"] in {"evaluated","no_go_dev_s"},"Unknown C1 release status")
    provenance={k:release[k] for k in (*common,"spec","checkpoint","e35","e38","source_sha256","config_identity")}
    checkpoint=verify_output(ctx.store,release["checkpoint"],"p5_b3_checkpoint",
                             dict(plan_ref=ctx.ref,confirm_excluded=True,provisional=False))
    check(checkpoint["receipts"]["e38"][ctx.model]==args.b3,"Wrong B3 baseline report")
    verify_output(ctx.store,args.b3,"p5_b3_e38_result",
                  dict(plan_ref=ctx.ref,model=ctx.model,confirm_excluded=True))
    verify_output(ctx.store,release["smoke"],SMOKE_KIND,dict(provenance,verified=True,split="FIT"))
    lock=verify_output(ctx.store,release["dev_s_lock"],LOCK_KIND,
                       dict(provenance,split="DEV-S",smoke=release["smoke"],winner=release["locked_recipe"]))
    check(lock["screen_authorized"]==(release["status"]=="evaluated") and
          lock["dev_s_gain"]==release["dev_s_gain"],"C1 release differs from DEV-S lock")
    report={}
    if release["status"]=="evaluated":
        components=read_screen(ctx,release,dict(provenance,smoke=release["smoke"],dev_s_lock=release["dev_s_lock"]),
                               lock["winner"])
        e35,_,_=ctx.read(args.e35,"e35",selected=("neutral",))
        e38,_,_=ctx.read(args.e38,"e38",selected=("screen_cued",))
        report=run_score(ctx,components,e35["neutral"][0],e38["screen_cued"][0])
    else:
        check(not release["components"],"No-go release contains SCREEN rows")
        report={"reason":"No eligible DEV-S candidate improved over baseline."}
    result=dict(common,schema=SCHEMA+"score.v1",status=release["status"],release=args.release,
                b3=args.b3,checkpoint=release["checkpoint"],locked_recipe=lock["winner"],dev_s_gain=lock["dev_s_gain"],
                **report)
    refs=[*ctx.inputs,args.release,args.b3,release["smoke"],release["dev_s_lock"],release["checkpoint"]]
    ref=publish_body(ctx.store,f"track_b/results/b4/rescue/{ctx.model}",SCORE_KIND,result,
                     list({r["path"]:r for r in refs}.values()))
    receipt(f"P5_B4_SCORE_{ctx.model.upper()}",ref)


if __name__=="__main__":
    main()
