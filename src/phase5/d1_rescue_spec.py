"""D1-B. Verify and fit the frozen E38 recipe on FIT vectors only."""
from hashlib import sha256

import numpy as np
from scipy.linalg import svd

from src.stage2.schema import check

from .b3_common import worker_cli
from .b3_e38 import predict, train
from .b4_shared import behavior_panel
from .contracts import LANGUAGES
from .d1_common import SPEC_KIND, open_lane, provenance, read_b3, unique_refs
from .stage2 import publish_body, receipt, verify_output

SCHEMA="phase5.d1.rescue_spec.v1"
ARRAYS=("v_cat","v_cat_orth","b_raw","sigma_dir","mu_no_cue","u_cue","r_ctrl")


def fit_replay(ctx, keys, vectors, ref, cat):
    x=np.stack([vectors[key] for key in keys])
    y=np.asarray([ctx.targets[k[1]][cat] for k in keys],dtype=np.int8)
    folds=np.asarray([ctx.plan["e38"]["fit_folds"][k[1]] for k in keys])
    weights=np.full(len(keys),1/8)
    check(set(folds)==set(range(5)) and len({(k[1],k[2],k[-1]) for k in keys})==len(keys)
          and len(keys)==8*len({k[1] for k in keys}),"Incomplete D1 FIT folds or pooled views")
    actual=[]
    for fold in range(5):
        mask=folds==fold
        z=predict(train(x[~mask],y[~mask],weights[~mask],1.),x[mask])
        valid=np.isfinite(z)
        actual.append(dict(fold=fold,views=int(mask.sum()),estimable=bool(valid.all()),
                           accuracy=float(((z[valid]>0)==y[mask][valid]).mean()) if valid.any() else None))
    check(ref==dict(images=len(keys)//8,folds=actual),f"D1 FIT CV differs from B3 for {cat}")
    stats,coef,bias,valid=train(x,y,weights,1.)
    raw=coef/stats["scale"]
    norm=np.linalg.norm(raw)
    check(valid and norm>0,f"Unestimable FIT direction for {cat}")
    axis=raw/norm
    sigma=float(np.std(x@axis))
    check(np.isfinite(sigma) and sigma>0,"Invalid directional scale")
    return axis,float((bias-stats["mean"]@raw)/norm),sigma


def fit_spec(ctx, records, vectors, expected):
    check(set(records)==set(vectors) and 0<len(records)<=8064 and
          all(key[0]=="FIT" for key in records),"D1 direction vectors must come entirely from FIT")
    plan=ctx.plan["e38"]
    check(plan["pooled_languages"]==list(LANGUAGES) and plan["regularization_c"]==1.0
          and set(expected)==set(ctx.categories),"Unexpected E38 probe recipe")
    shifts,polarity,neutral,truth,offset,scales=[],[],[],[],[],[]
    for cat in ctx.categories:
        category_keys=[key for key in vectors if key[-2]==cat]
        keys=[key for key in category_keys if key[-1] in ("consistent","contradictory")]
        check(bool(keys),f"No D1 FIT examples for {cat}")
        v,b,sigma=fit_replay(ctx,keys,vectors,expected[cat]["cue_invariant"],cat)
        truth.append(v)
        offset.append(b)
        scales.append(sigma)
        for key in category_keys:
            if key[-1]!="no_cue":
                continue
            a,b=((*key[:-1],arm) for arm in ("consistent","contradictory"))
            y=ctx.targets[key[1]][cat]
            check(records[key]["cue"] is None and y in (0,1) and
                  records[a]["cue"] is bool(y) and records[b]["cue"] is not bool(y),"D1 FIT cue polarity differs")
            h0,ha,hb=(vectors[k].astype(float) for k in (key,a,b))
            neutral.append(h0)
            shifts.append(hb-h0)
            polarity.append(ha-hb if y else hb-ha)
    x=np.stack(shifts)
    x-=x.mean(0)
    check(min(x.shape)>=4,"D1 conflict panel cannot support four axes")
    _,singular,right=svd(x,full_matrices=False,check_finite=True,lapack_driver="gesdd")
    check(singular[3]>1e-12,"D1 conflict basis is rank deficient")
    basis=right[:4].T.copy()
    pivot=basis[np.abs(basis).argmax(0),np.arange(4)]
    basis*=np.sign(pivot)
    axes=np.stack(truth)
    orth=axes-(axes@basis)@basis.T
    norm=np.linalg.norm(orth,axis=1)
    check((norm>1e-12).all(),"Truth axis is in the cue subspace")
    orth/=norm[:,None]
    controls=[]
    for cat,axis in zip(ctx.categories,axes,strict=True):
        guide=np.column_stack((basis,axis))
        q,_=np.linalg.qr(guide)
        seed=int(sha256(f"P5-D1-ctrl-v1|{ctx.model}|{cat}".encode()).hexdigest(),16)
        rng=np.random.Generator(np.random.PCG64(seed))
        raw=rng.standard_normal((len(axis),4))
        raw-=q@(q.T@raw)
        control=np.linalg.qr(raw)[0]
        check(np.allclose(control.T@control,np.eye(4),atol=1e-6,rtol=0)
              and np.max(np.abs(guide.T@control))<=1e-6,"Invalid D1 orthogonal controls")
        controls.append(control)
    polar=np.mean(polarity,axis=0)
    magnitude=np.linalg.norm(polar)
    metadata=dict(fit_rows=len(records),fit_cells=len(shifts),
                  explained_variance_ratio=(singular[:4]**2/np.sum(singular**2)).tolist(),
                  rank1_polarity_mean_cosine=float(basis[:,0]@polar/magnitude) if magnitude else None,
                  fit_cv_accuracy_parity=True,mu_no_cue_scope="pooled_fit")
    arrays=dict(v_cat=axes,v_cat_orth=orth,b_raw=offset,sigma_dir=scales,
                mu_no_cue=np.mean(neutral,axis=0),u_cue=basis,r_ctrl=np.stack(controls))
    return {k:np.ascontiguousarray(value,dtype="<f8") for k,value in arrays.items()},metadata


def load_spec(ctx, ref):
    body=verify_output(ctx.store,ref,SPEC_KIND,
                       dict(schema=SCHEMA,plan_ref=ctx.ref,plan_sha256=ctx.ref["sha256"],confirm_excluded=True,
                            model=ctx.model,split="FIT",categories=ctx.categories))
    k,d=len(ctx.categories),body["width"]
    shapes=((k,d),(k,d),(k,),(k,),(d,),(d,4),(k,d,4))
    arrays={name:ctx.store.array(ref,name+".npy","<f8",shape) for name,shape in zip(ARRAYS,shapes,strict=True)}
    basis=arrays["u_cue"]
    control=arrays["r_ctrl"]
    check(np.all(arrays["sigma_dir"]>0) and np.allclose(basis.T@basis,np.eye(4),atol=1e-6,rtol=0)
          and np.allclose(np.linalg.norm(arrays["v_cat"],axis=1),1,atol=1e-6,rtol=0)
          and np.allclose(np.linalg.norm(arrays["v_cat_orth"],axis=1),1,atol=1e-6,rtol=0)
          and np.max(np.abs(arrays["v_cat_orth"]@basis))<=1e-6
          and np.max(np.abs(np.einsum("kdi,dj->kij",control,basis)))<=1e-6
          and np.max(np.abs(np.einsum("kdi,kd->ki",control,arrays["v_cat"])))<=1e-6
          and np.allclose(control.transpose(0,2,1)@control,np.eye(4),atol=1e-6,rtol=0),
          "Invalid D1 direction geometry")
    return body,arrays


def main():
    args=worker_cli(__doc__,[("e38",True),("e38-b3",True),("resume",False)]).parse_args()
    ctx=open_lane(args.phase1_root,args.plan,args.model,split="FIT")
    name=f"P5_D1_RESCUE_SPEC_{args.model.upper()}"
    if args.resume:
        body,_=load_spec(ctx,args.resume)
        check(body["e38"]==args.e38 and body["e38_b3"]==args.e38_b3
              and body["source_sha256"]==provenance(ctx,"d1_rescue_spec.py")["source_sha256"],
              "D1 resume dependencies differ")
        receipt(name,args.resume)
        return
    report=read_b3(ctx,args.e38_b3,"e38",args.e38)
    data,root,_=ctx.read(args.e38,"e38",selected=("fit",),sites=("pre_answer",),
                         planned_requests=behavior_panel(ctx,"e38","fit"))
    rows,features=data["fit"]
    arrays,summary=fit_spec(ctx,rows,features["pre_answer"],report["fit_cv"])
    body=dict(provenance(ctx,"d1_rescue_spec.py"),schema=SCHEMA,split="FIT",model=ctx.model,
              categories=ctx.categories,depth=ctx.common["midpoints"][ctx.model],width=arrays["u_cue"].shape[0],
              config_identity=root["config_identity"],e38=args.e38,e38_b3=args.e38_b3,**summary)
    ref=publish_body(ctx.store,f"track_d/plans/d1_rescue/{ctx.model}",SPEC_KIND,body,
                     unique_refs([*ctx.inputs,args.e38_b3]),arrays)
    load_spec(ctx,ref)
    receipt(name,ref)


if __name__=="__main__":
    main()
