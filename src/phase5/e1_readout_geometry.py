"""Measure frozen output-readout geometry using only selected safetensors slices."""
from collections import Counter
import json
import struct

import numpy as np

from src.stage2.schema import check

from .b3_common import interval
from .b3_e38 import cue_flip
from .contracts import AYA, LANGUAGES
from .d1_audit import cue_audit
from .d1_common import AUDIT_KIND, read_b3
from .d3_shared import load_spec
from .e1_shared import begin, cli, emit, localization, sources
from .stage2 import verify_output


def unit(x):
    length=np.linalg.norm(x)
    check(np.isfinite(length) and length>0,"Degenerate E1 readout axis")
    return x/length


def header(path):
    with open(path,"rb") as stream:
        length=struct.unpack("<Q",stream.read(8))[0]
        check(0<length<=100_000_000,"Invalid safetensors header length")
        return 8+length,json.loads(stream.read(length))


def tensor_slice(path, name, index=None):
    origin,index_map=header(path)
    item=index_map[name]
    shape=tuple(item["shape"])
    kind=item["dtype"]
    dtypes={"BF16":"<u2","F16":"<f2","F32":"<f4"}
    check(kind in dtypes and len(shape)==(1 if index is None else 2),"Unsupported E1 tensor shape or dtype")
    dtype=np.dtype(dtypes[kind])
    start,stop=item["data_offsets"]
    check(stop-start==int(np.prod(shape))*dtype.itemsize and (index is None or 0<=index<shape[0]),
          "Invalid E1 tensor offsets or token index")
    offset=start+(0 if index is None else index*shape[-1]*dtype.itemsize)
    v=np.asarray(np.memmap(path,dtype=dtype,mode="r",offset=origin+offset,shape=(shape[-1],))).copy()
    if kind=="BF16":
        v=(v.astype(np.uint32)<<16).view(np.float32)
    return v.astype(float)


def select_output_tensor(mapping, config_path):
    heads=[name for name in mapping if name.endswith("lm_head.weight")]
    if heads:
        check(len(heads)==1,"Could not uniquely identify output embedding tensor")
        return heads[0], "stored_lm_head"

    from transformers import AutoConfig

    # A serialized text config may omit fields equal to its architecture defaults.
    configuration=AutoConfig.from_pretrained(config_path,local_files_only=True,trust_remote_code=False)
    decoder=configuration.get_text_config(decoder=True)
    check(getattr(decoder,"tie_word_embeddings",True) is True,
          "Checkpoint has no lm_head.weight and the resolved text config disables weight tying")
    heads=[name for name in mapping if name.endswith("embed_tokens.weight")
           and not any(token in name for token in ("vision","visual","projector"))]
    check(len(heads)==1,"Could not uniquely identify tied text embeddings")
    return heads[0], "tied_text_embeddings"


def readout(ctx, pairs, cache):
    from huggingface_hub import HfApi, hf_hub_download
    cfg=AYA if ctx.model=="aya" else ctx.plan["models"][ctx.model]
    repo,rev=cfg["checkpoint_id"],cfg["revision"]
    def get(name):
        return hf_hub_download(repo,name,revision=rev,cache_dir=cache)
    files=HfApi().list_repo_files(repo,revision=rev)
    if "model.safetensors.index.json" in files:
        mapping=json.loads(open(get("model.safetensors.index.json"),encoding="utf-8").read())["weight_map"]
    else:
        check("model.safetensors" in files,"Expected pinned safetensors weights")
        mapping={name:"model.safetensors" for name in header(get("model.safetensors"))[1] if name!="__metadata__"}
    candidates=[name for name in mapping if name.endswith(".norm.weight")
                and not any(token in name for token in ("vision","visual","projector"))]
    check(len(candidates)==1,"Could not uniquely identify final decoder norm")
    head,output_source=select_output_tensor(mapping,get("config.json"))
    norm=candidates[0]
    scale=tensor_slice(get(mapping[norm]),norm)
    # Gemma's RMSNorm applies (1 + weight) to its normalized state.
    if ctx.model=="gemma":
        scale=1+scale
    path=get(mapping[head])
    out={}
    for yes,no in pairs:
        delta=tensor_slice(path,head,yes)-tensor_slice(path,head,no)
        check(delta.shape==scale.shape,"Readout width differs from final norm")
        out[yes,no]=(unit(delta),unit(scale*delta))
    return out,dict(repository=repo,revision=rev,norm_tensor=norm,output_tensor=head,output_source=output_source,
                    norm_scale="one_plus_weight" if ctx.model=="gemma" else "weight")


def alignment(axis, polarity, arrays):
    cue=float(axis@polarity)
    truth=arrays["v_cat"]@axis
    basis=arrays["u_cue"].T@axis
    mean=float(np.abs(truth).mean())
    return dict(cue_polarity_cosine=cue,absolute_cue_polarity=abs(cue),
                rank1_projection=abs(float(basis[0])),rank4_projection=float(np.linalg.norm(basis)),
                truth_cosines=truth.tolist(),absolute_truth_cosines=np.abs(truth).tolist(),
                mean_absolute_truth=mean,cue_to_truth_ratio=abs(cue)/mean if mean else None)


def logit(row):
    return float(row["logits"]["yes_minus_no"]) if row["logits"] is not None else np.nan


def main():
    parser=cli(__doc__)
    parser.add_argument("--cache",default="/content/p5-e1-hf")
    args=parser.parse_args()
    ctx,base,model,release=begin(args,("FIT","SCREEN"))
    spec,arrays=load_spec(ctx,model["spec"],base)
    values=arrays[base["target_depth"]]
    rows,features=localization(ctx,base,"fit")
    polarity=[]
    shifts={0:[],1:[]}
    for key,row in rows.items():
        if key[-1]!="contradictory":
            continue
        label=ctx.targets[key[1]][key[-2]]
        consistent=(*key[:-1],"consistent")
        neutral=(*key[:-1],"no_cue")
        check(row["cue"] is not bool(label) and rows[consistent]["cue"] is bool(label),"Wrong FIT polarity")
        delta=features[consistent].astype(float)-features[key].astype(float)
        polarity.append(delta if label else -delta)
        shifts[label].append(logit(row)-logit(rows[neutral]))
    axis=unit(np.mean(polarity,axis=0))
    neutral,_,_=ctx.read(base["e35"],"e35",selected=("neutral",))
    cues,_,_=ctx.read(base["e38"],"e38",selected=("screen_cued",))
    neutral=neutral["neutral"][0]
    contradiction={k:r for k,r in cues["screen_cued"][0].items() if k[-1]=="contradictory"}
    verified=read_b3(ctx,spec["e38_b3"],"e38",base["e38"])
    behavior=cue_audit(verified)
    audit=verify_output(ctx.store,args.audit,AUDIT_KIND,dict(plan_ref=ctx.ref,confirm_excluded=True))
    check(audit["models"][ctx.model]["cue_override"]==behavior,"B3 behavior differs from the D1 audit")
    pairs=Counter((r["options"]["ids"]["Yes"],r["options"]["ids"]["No"])
                  for r in contradiction.values() if r["options"] is not None)
    check(bool(pairs),"No verified Yes/No continuation IDs")
    vectors,weights=readout(ctx,pairs,args.cache)
    geometry=[dict(yes=y,no=n,screen_frequency=count,raw=alignment(vectors[y,n][0],axis,values),
                   norm_weighted=alignment(vectors[y,n][1],axis,values))
              for (y,n),count in sorted(pairs.items())]
    for lang in LANGUAGES:
        rates,counts=cue_flip(ctx.y,ctx.known,ctx.binary_panel(neutral,lang)[0],
                             ctx.binary_panel(contradiction,lang)[0],ctx.counts)
        check(behavior[lang]["support"]==counts,"Paired B3 behavior counts differ")
        behavior[lang]["positive_minus_negative_flip"]=interval(rates["positive"]-rates["negative"])
    audit={}
    for label,entries in shifts.items():
        eligible=np.asarray(entries)
        eligible=eligible[np.isfinite(eligible)]
        audit[str(label)]=dict(rows=len(eligible),mean_shift=float(eligible.mean()) if len(eligible) else None)
    ctx.inputs.append(spec["e38_b3"])
    emit(ctx,base,args,"geometry",dict(categories=ctx.categories,geometry=geometry,behavior=behavior,weights=weights,
          fit_logit_shift_by_label=audit,source_sha256=sources("e1_readout_geometry.py","e1_shared.py")))


if __name__=="__main__":
    main()
