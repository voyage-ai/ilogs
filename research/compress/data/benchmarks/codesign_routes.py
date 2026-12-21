"""Screen two kernel-friendly ways to keep distant keys in v18.5's two long layers.

A rate diagnostic, using the checkpoint's QAT path. No archive uses the oracle.
"""
import cProfile
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "data/benchmarks")]
from codesign_memory import BASE_WINDOW, WIDTHS, dataset, samples
from codesign_tiles import VERSION
from passdp_bench import write
from passdp_data import corpus
from quality_diag import bits_of, load_model
from ilogs import versions
from ilogs.finetune import kernels
from ilogs.finetune.splice import MARKER

OUT = ROOT / "data/benchmarks/results/fk/codesign_routes.json"
SHORT = {512: 117, 1024: 181}
TILE = 16


def attend(q, k, v, scale, window, heads, route):
    n, hk, d = k.shape
    assert n % TILE == 0 and q.shape[1] == hk * 2 and hk == 8
    pos = torch.arange(n, device=q.device)
    block = pos // TILE
    bpos = torch.arange(n // TILE, device=q.device)
    qq = q.transpose(0, 1).float()
    kk = k.transpose(0, 1).repeat_interleave(2, dim=0).float()
    vv = v.transpose(0, 1).repeat_interleave(2, dim=0).float()
    keep = torch.zeros(hk, device=q.device, dtype=torch.bool)
    keep[heads] = True
    width = torch.where(keep.repeat_interleave(2), window, SHORT[window])
    pieces = []
    for i in range(0, n, 128):
        sl = slice(i, i+128)
        p = pos[sl]
        dist = p[:, None] - pos
        valid = (dist >= 0) & ((dist < window) | (pos < 4))
        logits = (qq[:, sl] @ kk.transpose(1, 2)) * scale
        if route:
            # One decision for each aligned group of 16 query positions and paired
            # query heads. Keep two completed near blocks, this block, and four sinks.
            groups = p[::TILE] // TILE
            delta = groups[:, None] - bpos
            far = (delta >= 3) & (delta <= window // TILE)
            if route == "oracle":
                prob = logits.masked_fill(~valid, -torch.inf).softmax(-1)
                prob = prob * (pos >= 4)
                score = prob.reshape(hk, 2, len(groups), TILE, n//TILE, TILE).sum((1, 3, 5))
            elif route == "centroid":
                means = k.float().reshape(n//TILE,TILE,hk,d).mean(1)
                query = q[p[::TILE]].float().reshape(len(groups),hk,2,d)
                score = torch.einsum("bhgd,thd->hbgt",query,means).amax(2)
            else:
                raise ValueError(route)
            # 4 or 12 selected 16-key blocks, up to 48 local keys and 4 sinks:
            # <=116 / 244 keys. Per-row mask enforces the teacher's causal horizon.
            count = {512: 4, 1024: 12}[window]
            idx = score.masked_fill(~far, -torch.inf).topk(count).indices
            chosen = torch.zeros_like(score,dtype=torch.bool).scatter_(-1,idx,True) & far
            chosen = chosen.repeat_interleave(2,0).repeat_interleave(TILE,1)
            vis = ((block[sl,None]-block < 3) | (pos < 4) | chosen[:,:,block]) & valid
        else:
            vis = (dist >= 0) & ((dist < width[:, None, None]) | (pos < 4))
        prob = logits.masked_fill(~vis, -torch.inf).softmax(-1)
        pieces.append((prob @ vv).transpose(0,1).to(q.dtype))
    return torch.cat(pieces)


def measure(model, eos, clips, assignment, route=None):
    def call(q,k,v,cu,maxlen,scale,window=1024):
        if window not in WIDTHS:
            return BASE_WINDOW(q,k,v,cu,maxlen,scale,window)
        assert int(cu[1]) == len(q)
        return attend(q,k,v,scale,window,assignment[window],route)

    result = {}
    with torch.no_grad(), patch.object(kernels,"fa4_window",call):
        for name, seqs in clips.items():
            vals = [float(bits_of(model,e,eos).sum()) for e in seqs]
            result[name] = dict(bits=sum(vals), per_clip=vals,
                                events=sum(int((e!=MARKER).sum()) for e in seqs))
    return result


def run():
    torch.manual_seed(97)
    torch.backends.cuda.matmul.allow_tf32 = False
    t = time.perf_counter()
    model, tok, dictionary, *_ = load_model(SimpleNamespace(model=versions.VERSIONS[VERSION]["model"],qat=None,master=None))
    train, info = corpus("dev")
    training = samples(train,{k:d["documents"] for k,d in info["sources"].items()},dictionary,10)
    texts, info = dataset()
    # Disjoint documents from the first 12 clips per source in codesign_memory.py.
    test = {k:v[12:] for k,v in samples(texts,info["sources"],dictionary,24).items()}
    assert all(len(clips) == 12 for clips in test.values())
    short = {w:[] for w in WIDTHS}
    fit = {}
    for w in WIDTHS:
        fit[w] = []
        for h in range(8):
            scores = measure(model,tok.eos_token_id,training,{**short,w:[h]})
            fit[w].append(sum(r["bits"] for r in scores.values()))
    ranked = {w:sorted(range(8),key=lambda h:fit[w][h]) for w in WIDTHS}
    result = dict(job=os.environ["SLURM_JOB_ID"], train={k:len(v) for k,v in training.items()},
                  clips={k:len(v) for k,v in test.items()},fit_bits=fit,ranked=ranked,modes={})
    print("LEARNED",ranked,flush=True)
    for name, headsets, route in [
        ("dense",{w:list(range(8)) for w in WIDTHS},None),
        ("short",short,None),
        ("fixed2",{w:[0,4] for w in WIDTHS},None),
        ("learned2",{w:ranked[w][:2] for w in WIDTHS},None),
        ("learned4",{w:ranked[w][:4] for w in WIDTHS},None),
        ("centroid",short,"centroid"),("oracle",short,"oracle")]:
        scores = measure(model,tok.eos_token_id,test,headsets,route)
        result["modes"][name]=scores
        write(OUT,result)
        print("RATE",name,sum(r["bits"] for r in scores.values()),flush=True)
    result.update(complete=True,wall_s=time.perf_counter()-t)
    write(OUT,result)


if __name__ == "__main__":
    run()
