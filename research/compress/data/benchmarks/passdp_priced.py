"""Price copy spans using the actual v18.2 arithmetic intervals, then rescore the chosen parse."""
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"data/benchmarks")]
from passdp_bench import VERSION, decode, tick, write
from passdp_data import OUT,corpus
from passdp_parse import plan
from ilogs import gb_archive as archive,versions,pairs,dedup
from ilogs.engine_coder import EngineCoder
from ilogs.vllm_coder import _read_varint

POLICIES={"rate":(0.,28.),"work":(0.8,19.),"reach":(1.8,14.)}


def record_costs(coder, raw_parse):
    state={}
    def parse(x,*args):
        mask, commands=raw_parse(x,*args)
        state["mask"]=mask
        state["base_cp"]=commands
        return mask,commands
    raw_bounds=coder._zip_bounds_mk
    def bounds(segs,marks):
        b=raw_bounds(segs,marks)
        widths=[]
        for events,(lo,hi) in zip(segs,b,strict=True):
            n=1+(np.asarray(events)>=pairs.BASE).astype(np.int8)
            bits=(30.-np.log2(np.asarray(hi,np.int64)-lo))/n
            widths.append(np.repeat(bits.astype(np.float32),n))
        mask=state.pop("mask")
        state["prices"]=np.zeros(len(mask),np.float32)
        state["prices"][mask]=np.concatenate(widths)
        return b
    return state,parse,bounds


def doc_groups(blob,stats):
    # About 2 MiB per decision. The same document boundaries apply to both candidate encodings.
    pos=stats["hdr_bytes"]; groups=[]; ends=[]; size=tok=0
    for i,n in enumerate(stats["in_bytes"]):
        n_tok,p=_read_varint(blob,pos)
        body,p=_read_varint(blob,p)
        pos=p+body;tok+=n_tok;size+=n
        if size>=2_000_000 or i==len(stats["in_bytes"])-1:
            groups.append(i+1);ends.append(tok);size=0
    assert pos==len(blob)
    return np.asarray(groups),np.asarray(ends)


def grouped_values(values,ends):
    return np.diff(np.r_[0,np.cumsum(np.asarray(values,dtype=np.int64))[ends-1]])


def copy_groups(cp,ends):
    bounds=np.r_[0,np.searchsorted(cp[:,0],ends)]
    return [cp[a:b] for a,b in zip(bounds,bounds[1:])]


def group_price(cp,left):
    if not len(cp):return 0
    # Local target origin for measuring gap bytes; backward distances themselves are preserved.
    local=cp.copy();local[:,:2]-=left
    return len(dedup.encode_copies_cols(local))


def portfolio(base,trial,cmd,grp,ends):
    a,b=copy_groups(cmd["base_cp"],ends),copy_groups(cmd["candidate"],ends)
    body_delta=grouped_values(trial["body"],grp)-grouped_values(base["body"],grp)
    price=np.array([group_price(y,left)-group_price(x,left) for x,y,left in zip(a,b,np.r_[0,ends[:-1]])])
    gain=np.array([int(y[:,2].sum()-x[:,2].sum()) for x,y in zip(a,b)])
    delta=body_delta+price
    # Buy the work-saving groups that also save bytes first, then spend 80% of that credit on
    # the best remaining tokens/byte. No corpus-specific thresholds or evaluation labels.
    take=(delta<=0)&(gain>0)
    credit=int(-delta[take].sum()*.8)
    for i in np.argsort(-gain/np.maximum(1,delta),kind="stable"):
        if not take[i] and gain[i]>0 and 0<delta[i]<=credit:
            take[i]=True;credit-=delta[i]
    chosen=[b[i] if keep else a[i] for i,keep in enumerate(take)]
    mixed=np.concatenate(chosen)
    return mixed,dict(groups=len(take),selected=int(take.sum()),estimated_bytes=int(delta[take].sum()),
                      selected_tokens=int(gain[take].sum()),potential_tokens=int(gain.sum()))


def run(split,rank_sources=False):
    import passdp_source as source_codec
    frozen_file=OUT/"priced_frozen.json"
    choice=None
    texts,info=corpus(split)
    conf=versions.VERSIONS[VERSION]
    start=tick()
    coder=EngineCoder(conf["model"],**conf["coder"])
    assert coder.decompress_many(coder.compress_many(["hello\n"*48]))==["hello\n"*48]
    load=tick()-start
    t=tick()
    for price in (None,np.ones(64,np.float32)):
        plan(np.arange(64,dtype=np.int32),np.ones(64,np.bool_),np.empty((0,3),np.int64),1.,20.,21,price)
    jit=tick()-t
    native_unzip=archive.decompress_archive
    native_header=dedup.encode_copies_cols
    raw_parse=archive.parse
    raw_fit=archive.tune_gains
    cached_fit=[]
    def fit(*args,**kwargs):
        if not cached_fit:
            with patch.object(archive,"parse",raw_parse):
                cached_fit.append(raw_fit(*args,**kwargs))
        return cached_fit[0]
    state,save_parse,save_bounds=record_costs(coder,raw_parse)
    path=OUT/("priced_"+split+".json")
    result=dict(version=VERSION,input=info,job=os.environ.get("SLURM_JOB_ID"),host=os.uname().nodename,
                load_s=load,jit_s=jit,arms={})
    blobs={};meta={}
    def encode(name,arm=None,mixed=None):
        note={}
        raw={}
        def encode_columns(cp):
            legacy=native_header(cp)
            wire,modes=source_codec.pack(raw.pop("x"),cp)
            note.update(native_copy_bytes=len(legacy),rank_copy_bytes=len(wire),source_modes=modes,
                        ranked_wire=len(wire)<len(legacy))
            return wire if note["ranked_wire"] else legacy
        def parse(x,s,far,near):
            t=time.perf_counter()
            if mixed is None:
                orig=state["base_cp"];mask=np.ones(len(x),np.bool_)
                # plan only consults the anchor list; the keep output must mask those targets.
                for i,j,n in orig:mask[i:i+n]=False
                cp,extra,small,bridges=plan(x,mask,orig,*POLICIES[arm],21,state["prices"])
                note.update(extra_tokens=int(extra),small_commands=int(small),gap_commands=int(bridges))
            else:
                cp=mixed;mask=archive._keep_from(cp,len(x))
            if rank_sources:raw["x"]=x
            state["candidate"]=cp
            note["plan_s"]=time.perf_counter()-t
            return mask,cp
        gc.collect()
        with ExitStack() as stack:
            stack.enter_context(patch.object(archive,"tune_gains",fit))
            if name=="baseline":
                stack.enter_context(patch.object(archive,"parse",save_parse))
                stack.enter_context(patch.object(coder,"_zip_bounds_mk",save_bounds))
            else:
                stack.enter_context(patch.object(archive,"parse",parse))
                if rank_sources:stack.enter_context(patch.object(dedup,"encode_copies_cols",encode_columns))
            t=tick();blob=archive.compress_archive(coder,texts,**conf["archive"]);elapsed=tick()-t
        if note.get("ranked_wire"):blob=source_codec.MAGIC+blob[4:]
        st=coder.archive_stats
        if name=="baseline":
            global_groups=doc_groups(blob,st)
            state["groups"],state["ends"]=global_groups
        row=dict(bytes=len(blob),ratio=info["bytes"]/len(blob),sha=hashlib.sha256(blob).hexdigest(),
                 zip_stage_s=elapsed,parse=note,zip_stats={k:st.get(k) for k in ("events","tokens","residual","markers","copies","copy_bytes","zip_gpu_s","parse_s","copies_s","gains_s","hdr_bytes","mask_bytes")},decode=[])
        result["arms"][name]=row;blobs[name]=blob;meta[name]=dict(body=st["body_bytes"])
        write(path,result);print("ZIP",name,elapsed,row["bytes"],row["zip_stats"],flush=True)
        return row
    def timed_decode(name):
        # The magic identifies the wire. No writer state is visible to the decoder.
        with patch.object(archive,"decompress_archive",lambda c,b:source_codec.decompress(c,b,native_unzip,archive)):
            decode(coder,texts,blobs[name],result["arms"][name])
    base=encode("baseline")
    timed_decode("baseline");write(path,result)
    if split=="gb":
        choice=json.loads(frozen_file.read_text())["arm"]
    names=list(POLICIES) if split=="dev" else [choice]
    for arm in names:
        trial=encode(arm,arm)
        timed_decode(arm);write(path,result)
    if split=="dev":
        def pick_metric(a):
            r=result["arms"][a]
            return r["decode"][0]["slot_steps"]
        winners=[a for a in names if result["arms"][a]["bytes"]<=base["bytes"] and pick_metric(a)<base["decode"][0]["slot_steps"]]
        choice=min(winners,key=pick_metric) if winners else min(names,key=lambda a:result["arms"][a]["bytes"])
        write(frozen_file,dict(arm=choice,prices=POLICIES[choice],winners=winners,sha=info["sha"]))
        # Interleave the winning raw arm and the baseline in the reverse order.
        for name in (choice,"baseline"):
            timed_decode(name);write(path,result)
    else:
        # If the raw policy grows the actual archive, use the same priced command candidates and
        # exact per-document body charges to mix routes. Then recompress and verify the actual result.
        if trial["bytes"]>base["bytes"]:
            t=tick()
            mixed,stats=portfolio(meta["baseline"],meta[choice],state,state["groups"],state["ends"])
            result["portfolio"]=dict(stats,search_s=tick()-t)
            if 0<stats["selected"]<stats["groups"]:
                row=encode("portfolio",mixed=mixed)
                timed_decode("portfolio");write(path,result)
        feasible=[k for k,r in result["arms"].items() if r["bytes"]<=base["bytes"]]
        result["zero_growth"]=min(feasible,key=lambda a:result["arms"][a]["decode"][0]["slot_steps"])
        # Always report raw candidates. Never substitute a model or dictionary from a different format.
    result["chosen"]=choice
    result["complete"]=True;write(path,result)


if __name__=="__main__":
    run(sys.argv[1],rank_sources="--source-ranks" in sys.argv[2:])
