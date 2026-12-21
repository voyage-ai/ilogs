"""v18.5 integer archive with a learned static split of the KV heads in its two long layers."""
import cProfile
import hashlib
import itertools
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
import triton

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "data/benchmarks"
sys.path[:0] = [str(ROOT),str(BENCH)]
from codesign_tiles import VERSION, dataset, MASKS, merged, _loc_p
from passdp_bench import tick, write
from ilogs import engine_int_attn as ia, engine_intv3 as i3, gb_archive as archive, versions
from ilogs.engine_coder import EngineCoder

OUT = BENCH / "results/fk/codesign_heads.json"
SHORT = {512:117,1024:181}
ORIGINAL = i3.iattn


def specialise(qh, ql, kc, vc, tiles, tab, sh, osh, G, qt, *, ranks, verify=False,
               W, nsink, ring, poly, recomp, qe, km, ke, scratch, bskip, oreq, warps=4, stages=3):
    full = dict(W=W,nsink=nsink,ring=ring,poly=poly,recomp=recomp,qe=qe,km=km,ke=ke,
                scratch=scratch,bskip=bskip,oreq=oreq,warps=warps,stages=stages)
    if W not in SHORT:
        return ORIGINAL(qh,ql,kc,vc,tiles,tab,sh,osh,G,qt,**full)
    assert km is None and qe is not None and oreq is None and G==2 and nsink==4
    t = tiles.shape[1]
    nh = qh.shape[1]
    d = vc.shape[-1]
    lmax = triton.cdiv(kc.shape[1],64)*64
    keep = ranks[str(W)][:4]
    out = torch.zeros(qh.shape[0],nh*d,dtype=torch.int32,device=qh.device)
    for distant, group in itertools.groupby(range(vc.shape[2]),lambda h:h in keep):
        heads = list(group)
        h = heads[0]
        count = len(heads)
        w = W if distant else SHORT[W]
        # Slice the base pointers once at launch. Row/slot/position strides below
        # stay those of the full cache, so the output lands in the original head order.
        q8, low = qh[:,h*G:], ql[:,h*G:]
        keys, vals = kc[:,:,h:], vc[:,:,h:]
        e = qe[:,h*G:]
        o = out[:,h*G*d:]
        if not distant and qt==8:
            _loc_p[(t,count)](q8,keys,vals,o,e,*tiles.unbind(0),w,sh,osh,*poly,
                 qh.stride(0),qh.stride(1),vc.stride(0),vc.stride(1),vc.stride(2),
                 kc.stride(0),kc.stride(1),kc.stride(2),out.stride(0),d,G=G,QT=qt,D=d,
                 KB=triton.next_power_of_2(w+qt-1+nsink),NSINK=nsink,NHQ=nh,BN=64,
                 RING=ring,STAGE=5,MERGE=1,num_warps=ia.LOC_WARPS,num_stages=1)
        else:
            sc = scratch if scratch is not None else torch.empty(1 if recomp else t*count*qt*G*lmax,dtype=torch.int32,device=qh.device)
            bmx = torch.empty(t*count*qt*G*(lmax//64) if bskip else 1,dtype=torch.int32,device=qh.device)
            ia._iattn[(t,count)](q8,low,keys,vals,sc,tab,o,*tiles.unbind(0),w,sh,tab.numel(),osh,
                 qh.stride(0),qh.stride(1),vc.stride(0),vc.stride(1),vc.stride(2),kc.stride(0),
                 kc.stride(1),kc.stride(2),out.stride(0),d,lmax,G=G,QT=qt,D=d,BN=64,NSINK=nsink,
                 RING=ring,EXPM=1,C1=poly[0],C2=poly[1],C3=poly[2],RECOMP=int(recomp),Q8=1,
                 QE=e,NHQ=nh,KM=q8,KE=q8,BSKIP=int(bool(bskip)),BMX=bmx,NBM=lmax//64,
                 DIVM=ia.DIVM,VKEY=ia.VKEY,TMASK=ia.TMASK,num_warps=warps,num_stages=stages)
    if verify:
        # Independent reference: evaluate both ordinary all-head windows; stitch the two
        # output tensors in PyTorch. Only valid rows are used by the engine.
        ref = ORIGINAL(qh,ql,kc,vc,tiles,tab,sh,osh,G,qt,**full).reshape(-1,nh//G,G*d)
        near = ORIGINAL(qh,ql,kc,vc,tiles,tab,sh,osh,G,qt,**{**full,"W":SHORT[W]}).reshape_as(ref)
        near[:,keep] = ref[:,keep]
        assert torch.equal(out,near.reshape_as(out))
    return out


def run():
    from functools import partial
    ranks = json.loads((BENCH/"results/fk/codesign_routes.json").read_text())["ranked"]
    texts, info = dataset()
    v = versions.VERSIONS[VERSION]
    cfg = dict(v["archive"])
    del cfg["gains"]
    coder = EngineCoder(v["model"],**v["coder"])
    wins = list(coder.eng.win)
    fp = coder.fp
    assert not i3.SPLITW
    patchfp = hashlib.sha256(fp+repr((MASKS["locals"],SHORT,ranks,4)).encode()).digest()[:8]
    result = dict(job=os.environ["SLURM_JOB_ID"],version=VERSION,ranks=ranks,input=info,arms={})
    blobs = {}
    warm = ["archive head window graphics with both recent and distant input " * 180]
    for arm in ("native","learned4","learned4","native"):
        candidate = arm=="learned4"
        coder.fp = patchfp if candidate else fp
        coder.eng.win = [(MASKS["locals"].get(w,w),s) for w,s in wins] if candidate else wins
        coder._graphs.clear()
        with ExitStack() as stack:
            if candidate:
                stack.enter_context(patch.object(ia,"iattn_loc",merged))
                fn = partial(specialise,ranks=ranks)
                if arm not in blobs:
                    # Tensor-by-tensor reference check on zip's full prefill rows.
                    with patch.object(i3,"iattn",partial(fn,verify=True)):
                        coder.compress_many(warm)
                stack.enter_context(patch.object(i3,"iattn",fn))
            if arm not in blobs:
                assert coder.decompress_many(coder.compress_many(warm))==warm
                t=tick()
                blobs[arm]=archive.compress_archive(coder,texts,**cfg)
                z=tick()-t
                stats=coder.archive_stats
                result["arms"][arm]=dict(zip_s=z,zip_gpu_s=stats["zip_gpu_s"],ratio=info["bytes"]/len(blobs[arm]),
                         bytes=len(blobs[arm]),sha256=hashlib.sha256(blobs[arm]).hexdigest(),
                         events=stats["events"],decode=[])
                print("ZIP",arm,z,result["arms"][arm]["ratio"],flush=True)
                write(OUT,result)
            t=tick()
            restored=archive.decompress_archive(coder,blobs[arm])
            s=tick()-t
            assert restored==texts
            row=dict(s=s,exact=True,**{k:coder.stats[k] for k in
                     ("unzip_steps","steady_s","steady_tokens","accepted_per_step","unzip_gpu_s","drain_s")})
            result["arms"][arm]["decode"].append(row)
            write(OUT,result)
            print("DECODE",arm,row,flush=True)
    result["complete"]=True
    write(OUT,result)


if __name__=="__main__":
    run()
