"""Closed-loop A/B on the actual GB archive, with a zip-only copy policy."""
import argparse
from contextlib import nullcontext
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"data/benchmarks")]
from passdp_data import corpus, OUT
from passdp_parse import plan
from ilogs import gb_archive as archive, versions
from ilogs.engine_coder import EngineCoder

ARMS={"conservative":(0.0,36.0),"balanced":(2.0,20.0),"fast":(5.0,12.0)}
VERSION="ilogs-gpu-v18.2-short-window-model"


def tick():
    torch.cuda.synchronize()
    return time.perf_counter()


def write(path, value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2)+"\n")
    tmp.replace(path)


def run(split, version=VERSION):
    # Freeze the choice before opening any target texts. The check uses the selected parse even when it lost on dev.
    if split=="gb":
        frozen=json.loads((OUT/"frozen.json").read_text())
        names=["baseline",frozen["arm"]]
    else:
        names=["baseline","greedy24",*ARMS]
    texts,info=corpus(split)
    path=OUT/(split+".json")
    conf=versions.VERSIONS[version]
    t=tick()
    coder=EngineCoder(conf["model"],**conf["coder"])
    assert coder.decompress_many(coder.compress_many(["hello\n"*48]))==["hello\n"*48]
    load_s=tick()-t
    # Warm the compiled CPU parser separately from the per-archive zip clock.
    t=tick()
    ids=np.arange(64,dtype=np.int32)
    plan(ids,np.ones(64,np.bool_),np.empty((0,3),np.int64),0.,36.)
    jit_s=tick()-t
    outputs={}
    original=archive.parse
    fit=archive.tune_gains
    cached=[]
    def gain_fit(*args,**kw):
        if cached: return cached[0]
        v=fit(*args,**kw);cached.append(v);return v
    results=dict(split=split,version=version,job=os.environ.get("SLURM_JOB_ID"),host=os.uname().nodename,
                 input=info,hardware=torch.cuda.get_device_name(0),load_s=load_s,jit_s=jit_s,arms={})
    for name in names:
        note={}
        def parse(x,seg,far,near):
            mask,orig=original(x,seg,far,near)
            t=time.perf_counter()
            cp,extra,small,bridges=plan(x,mask,orig,*ARMS[name])
            note.update(anchor_count=len(orig),extra_tokens=int(extra),small_commands=int(small),
                        gap_commands=int(bridges),dp_s=time.perf_counter()-t)
            return mask,cp
        settings=dict(conf["archive"])
        if name=="greedy24":settings.update(m_far=24,m_near=64)
        # Development isolates policies with one shared full-price gain fit. GB runs each production fit.
        with (patch.object(archive,"parse",parse) if name in ARMS else nullcontext()):
            with (patch.object(archive,"tune_gains",gain_fit) if split=="dev" else nullcontext()):
                t=tick(); blob=archive.compress_archive(coder,texts,**settings); zip_s=tick()-t
        st=coder.archive_stats
        if split=="dev" and name!="baseline":zip_s+=results["arms"]["baseline"]["zip_stats"]["gains_s"]-st.get("gains_s",0.)
        row=dict(bytes=len(blob),ratio=info["bytes"]/len(blob),sha=hashlib.sha256(blob).hexdigest(),
                 zip_s=zip_s,zip_stats={k:st.get(k) for k in ("events","tokens","residual","markers","copies","copy_bytes","zip_gpu_s","parse_s","copies_s","gains_s","mask_bytes","hdr_bytes","present_ids")},
                 parse=note,decode=[])
        results["arms"][name]=row
        outputs[name]=blob
        write(path,results);print("ZIP",name,zip_s,len(blob),row["zip_stats"],note,flush=True)
        gc.collect()
        # At scale each zip runs immediately before its decode to keep independent memory lifetimes.
        if split=="gb":
            decode(coder,texts,blob,row);write(path,results);outputs.clear();del blob;gc.collect()
    if split=="dev":
        for name in names+list(reversed(names)):
            decode(coder,texts,outputs[name],results["arms"][name]);write(path,results)
        arms=results["arms"]
        def mean_u(v):return sum(r["s"] for r in v["decode"])/len(v["decode"])
        baseline=arms["baseline"]
        winners=[a for a in ARMS if arms[a]["bytes"]<=baseline["bytes"] and mean_u(arms[a])<mean_u(baseline)]
        # If none improve both, inspect the strongest frontier candidate at scale. Report the raw result.
        if winners: choose=min(winners,key=lambda a:mean_u(arms[a]))
        else: choose=min(ARMS,key=lambda a:mean_u(arms[a])/mean_u(baseline)+6*max(0.,arms[a]["bytes"]/baseline["bytes"]-1))
        write(OUT/"frozen.json",dict(arm=choose,params=ARMS[choose],strict_winners=winners,dev_sha=info["sha"]))
    results["complete"]=True;write(path,results)


def decode(coder,texts,blob,row):
    t=tick();out=archive.decompress_archive(coder,blob);wall=tick()-t
    assert out==texts
    st=coder.stats
    snap=dict(s=wall,exact=True,**{k:st.get(k) for k in ("unzip_steps","slot_steps","steady_tokens","steady_s","capture_s","drain_s","accepted_per_step","n_jobs","cap_slots","unzip_gpu_s")})
    row["decode"].append(snap)
    print("UNZIP",wall,snap,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("split",choices=("dev","gb"));args=ap.parse_args()
    run(args.split)
