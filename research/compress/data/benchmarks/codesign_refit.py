"""Fit two existing int8 output projections to the native integer attention outputs.

The teacher and candidate execute exactly the same tokens, slots and positions.
The decoder geometry, output row scales and the kernel instruction count stay fixed.
"""
import cProfile
import hashlib
import json
import os
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch

ROOT=Path(__file__).resolve().parents[2]
BENCH=ROOT/"data/benchmarks"
sys.path[:0]=[str(ROOT),str(BENCH)]
from codesign_head_zip import SHORT, VERSION, MASKS, i3, ia, load_kernel, merged, specialise, dataset
from passdp_bench import tick,write
from passdp_data import CACHE,corpus
from ilogs import engine_coder,versions,gb_archive as archive
from ilogs.engine_coder import EngineCoder
from ilogs.finetune.archive_gains import cut_texts

OUT=BENCH/"results/fk/codesign_refit.json"


def capture(coder, cfg, texts, layers):
    data={i:[] for i in layers}
    parts={id(coder.eng.layers[i]):i for i in layers}
    schedule=hashlib.sha256()
    orig_forward=coder.eng.forward
    orig_gemm=coder.eng._gemm
    def forward(tokens,slots,pos,tiles,qt=8):
        for arr in (tokens,slots,pos,tiles):
            raw=arr.contiguous().cpu().numpy().tobytes()
            schedule.update(len(raw).to_bytes(8,"little"))
            schedule.update(raw)
        return orig_forward(tokens,slots,pos,tiles,qt)
    def gemm(p,k,x,rs,rs0,out=None,static=False):
        if k=="o" and id(p) in parts:
            assert static and x.dtype==torch.int8
            data[parts[id(p)]].append(x[::16].contiguous().cpu())
        return orig_gemm(p,k,x,rs,rs0,out=out,static=static)
    with patch.object(engine_coder,"ZIP_GRAPH",0),patch.object(coder.eng,"forward",forward),patch.object(coder.eng,"_gemm",gemm):
        archive.compress_archive(coder,texts,**cfg)
    return {i:torch.cat(parts) for i,parts in data.items()},schedule.hexdigest()


def fit(teacher,student,weight):
    # In these layers input quantizer scales are static and the output multiplier
    # is fixed per output row. Solve in the engine's integer weight units.
    gram=torch.zeros(weight.shape[1],weight.shape[1],device="cuda",dtype=torch.float64)
    cross=torch.zeros_like(gram)
    for x,t in zip(student.split(4096),teacher.split(4096)):
        x=x.cuda().double()
        residual=t.cuda().double()-x
        gram.addmm_(x.T,x)
        cross.addmm_(x.T,residual)
    penalty=float(.10*gram.diag().mean())
    gram.diagonal().add_(penalty)
    delta=torch.cholesky_solve(cross@weight.T.double(),torch.linalg.cholesky(gram)).T
    new=(weight.double()+delta).round().clamp(-127,127).to(torch.int8)
    return new,dict(rows=len(student),ridge=penalty,changed=float((new!=weight).float().mean()))


def run(path):
    ranks=json.loads((BENCH/"results/fk/codesign_routes.json").read_text())["ranked"]
    mod=load_kernel(path,ranks)
    def dispatch(*args,**kwargs):
        if kwargs["W"] in SHORT and kwargs["recomp"]:
            return mod.iattn(*args,**kwargs)
        return specialise(*args,**kwargs,ranks=ranks)
    txt,meta=corpus("dev")
    train=[]
    offset=0
    for src in meta["sources"].values():
        train.extend(cut_texts(txt[offset:offset+src["documents"]],4_000_000))
        offset+=src["documents"]
    val,info=dataset()
    v=versions.VERSIONS[VERSION]
    cfg=dict(v["archive"])
    del cfg["gains"]
    coder=EngineCoder(v["model"],**v["coder"])
    basewin=list(coder.eng.win)
    basefp=coder.fp
    headfp=hashlib.sha256(basefp+repr((MASKS["locals"],SHORT,ranks,4)).encode()).digest()[:8]
    layers=(3,10)
    weights={i:coder.eng.layers[i]["o8"][0] for i in layers}
    originals={i:w.clone() for i,w in weights.items()}
    t=tick()
    target,order=capture(coder,cfg,train,layers)
    result=dict(job=os.environ["SLURM_JOB_ID"],input=info,train_bytes=sum(len(s.encode()) for s in train),
                training_schedule=order,fit={},arms={})
    coder.eng.win=[(MASKS["locals"].get(w,w),s) for w,s in basewin]
    coder.fp=headfp
    coder._graphs.clear()
    fitted={}
    with patch.object(i3,"iattn",dispatch),patch.object(ia,"iattn_loc",merged):
        for i in layers:
            actual,key=capture(coder,cfg,train,[i])
            assert key==order and actual[i].shape==target[i].shape
            fitted[i],result["fit"][i]=fit(target[i],actual[i],weights[i])
            weights[i].copy_(fitted[i])
        result["fit_s"]=tick()-t
        sha=hashlib.sha256()
        for i in layers:
            sha.update(fitted[i].cpu().numpy().tobytes())
        digest=sha.hexdigest()
        asset=CACHE/"codesign-refit.pt"
        torch.save({i:w.cpu() for i,w in fitted.items()},asset)
        result.update(weight_hash=digest,asset_bytes=asset.stat().st_size)
        write(OUT,result)
        print("FIT",result["fit_s"],result["fit"],flush=True)
        for name,params,fp in (("refit",fitted,hashlib.sha256(headfp+bytes.fromhex(digest)).digest()[:8]),
                               ("unfitted",originals,headfp)):
            for i in layers:
                weights[i].copy_(params[i])
            coder.fp=fp
            coder._graphs.clear()
            warm=["small integer projection test " * 250]
            assert coder.decompress_many(coder.compress_many(warm))==warm
            t=tick()
            blob=archive.compress_archive(coder,val,**cfg)
            z=tick()-t
            hash_=hashlib.sha256(blob).hexdigest()
            if name=="unfitted":
                assert hash_==json.loads((BENCH/"results/fk/codesign_heads.json").read_text())["arms"]["learned4"]["sha256"]
            t=tick()
            restored=archive.decompress_archive(coder,blob)
            u=tick()-t
            assert val==restored
            result["arms"][name]=dict(ratio=info["bytes"]/len(blob),zip_s=z,unzip_s=u,bytes=len(blob),sha256=hash_,
                exact=True,steps=coder.stats["unzip_steps"],steady_s=coder.stats["steady_s"],steady_tokens=coder.stats["steady_tokens"])
            write(OUT,result)
            print("ARCHIVE",name,z,u,result["arms"][name]["ratio"],flush=True)
    result["complete"]=True
    write(OUT,result)


if __name__=="__main__":
    with tempfile.TemporaryDirectory(prefix="ilogs-projection-") as scratch:
        run(Path(scratch)/"codesign_head_zip_kernel.py")
