"""Train a small selector for one distant KV representative per eight positions.

Pilot on event likelihood under the QAT checkpoint, with attention on the H100 in PyTorch.
Only the independent integer archive experiment in codesign_tiles.py measures codec time.
"""
import cProfile
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "data/benchmarks")]
from codesign_tiles import VERSION, dataset
from copy_entropy import tok_coder
from passdp_data import corpus
from passdp_bench import write
from quality_diag import bits_of, load_model
from ilogs import gb_archive, gb_fields, hoist, versions
from ilogs.finetune import kernels
from ilogs.finetune.splice import MARKER

OUT = ROOT / "data/benchmarks/results/fk/codesign_memory.json"
WIDTHS = (512, 1024)
LENGTH = 2047
BASE_WINDOW = kernels.fa4_window


def samples(texts, counts, dictionary, limit):
    # Tokenize after field folding and hoisting, keep the native global copy mask, then
    # pack pairs independently within each document. Pick one full clip per distinct document.
    tok = tok_coder()
    strings, _ = gb_fields.extract([hoist.hoist(t, 64)[0] for t in texts], ("auto", "lnum2"))
    tokens = tok.encode_texts(strings)
    ends = np.r_[0,np.cumsum([len(t) for t in tokens])]
    g = np.concatenate([np.asarray(t,np.int32) for t in tokens])
    keep,_ = gb_archive.parse(g,4096,48,128)
    marks = gb_archive.markers(keep,ends)
    result = {}
    first = 0
    for source, n in counts.items():
        clips = []
        indices = sorted(range(first,first+n), key=lambda i: hashlib.sha256(f"tile-memory/{source}/{i-first}".encode()).digest())
        for i in indices:
            a,b = ends[i:i+2]
            residual = g[a:b][keep[a:b]]
            if len(residual) < LENGTH:
                continue
            e,_ = dictionary.pack(np.insert(residual,marks[i],MARKER))
            if len(e) >= LENGTH:
                clips.append(e[:LENGTH])
            if len(clips) == limit:
                break
        if not clips:
            raise ValueError("no eligible clips in " + source)
        result[source] = clips
        first += n
    return result


def capture(data, model, eos):
    bank = {w:[] for w in WIDTHS}
    def collect(q,k,v,cu,maxlen,scale,window=1024):
        if window in bank:
            assert q.shape[0] == LENGTH+1
            # The target is teacher attention mass from every eighth query that can later
            # see the block. Four sinks are always retained in the student, so omit them here.
            t,h,d = k.shape
            ids = torch.arange(t,device=k.device)
            pos = ids[7::8]
            scores = torch.einsum("phgd,thd->phgt", q[pos].reshape(-1,h,2,d).float(), k.float()) * scale
            visible = (ids <= pos[:,None]) & ((ids >= pos[:,None]-window+1) | (ids < 4))
            attn = scores.masked_fill(~visible[:,None,None,:],-torch.inf).softmax(-1)
            distant = (ids//8 < pos[:,None]//8-6) & (ids//8 >= pos[:,None]//8-window//8+1) & (ids>=4)
            mass = (attn*distant[:,None,None,:]).sum(0).reshape(h,2,-1,8).permute(2,0,1,3)
            f = torch.cat((k,v),dim=-1).view(-1,8,h,2*d).transpose(1,2)
            bank[window].append((f.cpu(),mass.cpu()))
        return BASE_WINDOW(q,k,v,cu,maxlen,scale,window)
    with torch.no_grad(), patch.object(kernels,"fa4_window",collect):
        for clips in data.values():
            for e in clips:
                bits_of(model,e,eos)
    return bank


def train(bank):
    params = {}
    for width, samples_ in bank.items():
        x = torch.cat([v[0] for v in samples_]).cuda().float()
        mass = torch.cat([v[1] for v in samples_]).cuda()
        std = x.square().mean((0,2)).sqrt().clamp(min=.01)
        x /= std[None,:,None,:]
        target = mass.sum(2)
        w = torch.zeros_like(std,requires_grad=True)
        bias = torch.zeros_like(target[0],requires_grad=True)
        opt = torch.optim.Adam([w,bias],lr=.012)
        for _ in range(120):
            idx = torch.randint(len(x),(256,),device="cuda")
            score = torch.einsum("bhid,hd->bhi",x[idx],w)+bias
            y = target[idx]
            loss = -(score.log_softmax(-1)*y).sum() / y.sum().clamp(min=1e-9) + .0005*w.square().mean()
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            score = torch.einsum("bhid,hd->bhi",x,w)+bias
            # All clips contain 256 equal-sized blocks. The first four positions of
            # block zero are sinks even once the block is far from the current query.
            first = torch.arange(len(x),device="cuda") % ((LENGTH+1)//8) == 0
            score[first,:,:4] = -torch.inf
            winner = score.argmax(-1)
            picked = torch.gather(mass,3,winner[:,:,None,None].expand(-1,-1,2,1)).squeeze(-1)
            picked[first] *= .5
            ratio = mass.sum((0,3)) / picked.sum(0).clamp(min=1e-9)
            exponents = ratio.clamp(1,16).log2().round()
            params[width] = ((w/std).detach(),bias.detach(),exponents.flatten())
    return params


def attention(q,k,v,scale,width,mode,params):
    # This is a dense reference for the proposed visibility rule, never a timing kernel.
    t,h,d = k.shape
    ids = torch.arange(t,device=q.device)
    b = ids//8
    raw = (ids[None,:] <= ids[:,None]) & ((b[None,:] >= b[:,None]-6) | (ids[None,:]<4))
    distant = (b[None,:] < b[:,None]-6) & (b[None,:]>=b[:,None]-width//8+1) & (ids[None,:]>=4)
    if mode in ("dense","short"):
        recent = width if mode=="dense" else {512:117,1024:181}[width]
        raw = (ids[None,:] <= ids[:,None]) & ((ids[None,:]>=ids[:,None]-recent+1) | (ids[None,:]<4))
        ok = raw[None,:,:]
        add = 0
    else:
        w,bias,expo = params[width]
        if mode=="last":
            chosen = torch.full((t//8,h),7,dtype=torch.long,device=q.device)
            expo = torch.full_like(expo,3)
        else:
            f = torch.cat((k,v),-1).view(-1,8,h,2*d).float()
            choice = torch.einsum("bihd,hd->bhi",f,w) + bias
            choice[0,:,:4] = -torch.inf
            chosen = choice.argmax(-1)
        rep = ((ids%8)[:,None] == chosen[b]).T.repeat_interleave(2,0)
        old = rep[:,None,:] & distant[None,:,:]
        ok = old | raw[None,:,:]
        add = old * ((expo[:,None,None] - (b==0).to(expo.dtype)[None,None,:])*math.log(2.))
    kk = k.transpose(0,1).repeat_interleave(2,0).float()
    vv = v.transpose(0,1).repeat_interleave(2,0).float()
    # Chunk rows to bound scratch space for the dense reference.
    pieces = []
    for i in range(0,t,128):
        sl = slice(i,i+128)
        logits = (q[sl].transpose(0,1).float() @ kk.transpose(1,2))*scale
        if mode not in ("dense","short"):
            logits = logits + add[:,sl,:]
        prob = logits.masked_fill(~ok[:,sl,:],-torch.inf).softmax(-1)
        pieces.append((prob@vv).transpose(0,1).to(q.dtype))
    return torch.cat(pieces)


def run():
    started = time.perf_counter()
    torch.manual_seed(4321)
    torch.backends.cuda.matmul.allow_tf32 = False
    model, tok, dictionary, _, _, _ = load_model(SimpleNamespace(model=versions.VERSIONS[VERSION]["model"],qat=None,master=None))
    train_txt, info = corpus("dev")
    fitting = samples(train_txt,{k:d["documents"] for k,d in info["sources"].items()},dictionary,20)
    test_txt, test_info = dataset()
    evaluation = samples(test_txt,test_info["sources"],dictionary,12)
    params = train(capture(fitting,model,tok.eos_token_id))
    result = dict(job=os.environ["SLURM_JOB_ID"],train={k:len(v) for k,v in fitting.items()},
                  eval={k:len(v) for k,v in evaluation.items()},modes={},
                  mass_exponents={k:p[2].tolist() for k,p in params.items()})
    for mode in ("teacher","dense","short","last","learned"):
        def lookup(q,k,v,cu,maxlen,scale,window=1024):
            if window not in WIDTHS or mode=="teacher":
                return BASE_WINDOW(q,k,v,cu,maxlen,scale,window)
            assert len(q) == LENGTH+1 and int(cu[1])==len(q)
            return attention(q,k,v,scale,window,mode,params)
        arm = {}
        with torch.no_grad(), patch.object(kernels,"fa4_window",lookup):
            for name, clips in evaluation.items():
                summed = [float(bits_of(model,e,tok.eos_token_id).sum()) for e in clips]
                arm[name] = dict(bits=sum(summed), per_clip=summed, events=sum(int((e!=MARKER).sum()) for e in clips))
        result["modes"][mode]=arm
        write(OUT,result)
        print(mode,{s:round(v["bits"]/v["events"],4) for s,v in arm.items()},flush=True)
    result.update(complete=True, wall_s=time.perf_counter()-started)
    write(OUT,result)


if __name__ == "__main__":
    run()
