"""specx GPU dumps for the acceptance simulation (token ids and probabilities only, no text).

  model <set>   int-v3 v18wd_long (engine_intv3.IntV3Fast, the model of ilogs-gpu-v16.8-l18-s8k) over every 8K segment of the
                specx stream (research/compress/ilogs_research/specx/data.py; EOS start, markers fed): per stream position the top-8 ids of the int logits
                and their probabilities in the int CDF (exp_cdf weights / row total; no vocabulary mask), and the true
                token's bits. -> /data20/chandan.singh/runs/specx/model/<set>.npz (top int32 [n, 8], ptop float16 [n, 8],
                bits float32 [n]); row i predicts y[i] from y[:i] of its segment.
  head <set>    the v15b-l2 draft head (ilogs-draft-v15b-l2, EAGLE style, 2 layers) on the float hidden state of its v15b
                trunk (QAT spec), first 128 segments: per row p (the trunk at p predicts y[p]) and depth j = 1..3, the head's
                top-4 ids for the token y[p + j] given the true tokens before it (teacher forced, as draft_eval_v15b's ok_j), and its top-1
                probability. -> /data20/chandan.singh/runs/specx/head/<set>.npz (top int32 [3, n, 4], conf float16 [3, n]).
Run: .venv/bin/python -P data/benchmarks/specx/dump.py model agent   (sbatch slurm_scripts/il02_specx_dump.sbatch)
"""
import cProfile  # noqa: F401  (first: data/agent_logs has a profile.py)
import json, os, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from ilogs_research.specx import data as D  # noqa: E402

EOS = 151643
HEAD = "/data20/chandan.singh/models/ilogs-draft-v15b-l2/head.pt"
INT_V15B = "/data20/chandan.singh/models/ilogs-int-v3-v15b-l20h-full/model.safetensors"


def model(name, S=8192, K=8):
    from ilogs.engine.qwen3 import tiles_for
    from ilogs.engine.intv3 import IntV3Fast
    st = D.stream(name, S)
    y, seg = st["y"], st["seg"]
    m = IntV3Fast(D.INT, 1, S + 8)
    n_all = len(y)
    top = np.zeros((n_all, K), np.int32); ptop = np.zeros((n_all, K), np.float16); bits = np.zeros(n_all, np.float32)
    t0 = time.time()
    starts = np.flatnonzero(np.r_[True, seg[1:] != seg[:-1]])
    ends = np.r_[starts[1:], n_all]
    exp_cdf = m.exp_cdf.to("cuda")
    for a0, b0 in zip(starts, ends):
        sg = y[a0:b0]
        n = len(sg)
        ids = torch.from_numpy(np.concatenate([[EOS], sg]).astype(np.int64)).cuda()
        X = torch.empty(n, 1024, dtype=torch.int64, device="cuda")
        with torch.no_grad():
            for a in range(0, n, 2048):
                k = min(2048, n - a)
                rs, rp, tl_ = tiles_for([0], [a], [k], qt=16)
                X[a:a + k] = m.forward_rows(ids[a:a + k], rs, rp, tl_, 16)
            yt = ids[1:]
            for a in range(0, n, 512):
                lg = m.head_logits(X[a:a + 512]).to(torch.int64)
                d = (lg.amax(-1, keepdim=True) - lg).clamp(max=exp_cdf.shape[0] - 1)
                w = exp_cdf[d].double()
                C = w.sum(-1, keepdim=True)
                v, ix = lg.topk(K, -1)
                pt = w.gather(1, ix) / C
                yy = yt[a:a + 512]
                py = w.gather(1, yy.clamp(max=lg.shape[1] - 1)[:, None])[:, 0] / C[:, 0]
                sl = slice(a0 + a, a0 + a + len(yy))
                top[sl] = ix.cpu().numpy(); ptop[sl] = pt.cpu().numpy().astype(np.float16)
                bits[sl] = (-torch.log2(py.clamp(min=1e-12)) * (yy != D.MARKER)).cpu().numpy()
    out = D.RUN / "model" / f"{name}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    info = dict(st["info"], int=D.INT, K=K, seconds=round(time.time() - t0, 1), bpt=float(bits.sum() / max((y != D.MARKER).sum(), 1)),
                top1=float(((top[:, 0] == y) & (y != D.MARKER)).sum() / max((y != D.MARKER).sum(), 1)))
    np.savez(out, top=top, ptop=ptop, bits=bits, info=json.dumps(info))
    os.chmod(out, 0o644)
    print(name, json.dumps(info), flush=True)


def head(name, S=8192, nseg=128, K=4, DEP=3):
    from ilogs_research.finetune import qwen3 as Q
    from ilogs_research.finetune.draft_head import DraftHead, memory_mask
    import torch.nn.functional as F  # noqa: F401
    dev = torch.device("cuda")
    st = torch.load(HEAD, map_location=dev, weights_only=False)
    ha = st["args"]
    trunk = Q.load(ha["trunk"], 0, 0, dev, attn="fa4")
    trunk.requires_grad_(False)
    c = trunk.config
    if c.get("ilogs_qat"):
        Q.set_qat(",".join(f"{k}={v}" for k, v in c["ilogs_qat"].items()))
    E = trunk.embed
    V, d = E.shape
    hd = DraftHead(d, ha["width"], ha["ff"], ha["blocks"], layers=ha.get("layers", 1)).to(dev)
    hd.load_state_dict(st["head"]); hd.eval()
    keep = st["keep"].to(dev); Kf = len(keep)
    Wh = torch.cat([E[keep], st["esc"].to(dev, E.dtype)[None]]).contiguous()
    sd = D.stream(name, S)
    y, seg = sd["y"], sd["seg"]
    hid = torch.compile(trunk.hidden, dynamic=False)
    T = -(-(S + 1) // 128) * 128
    tops, confs, ys = [], [], []
    t0 = time.time()
    for s in range(min(nseg, int(seg.max()) + 1)):
        sg = y[seg == s].astype(np.int64)
        n = len(sg)
        ids = np.full(T, EOS, np.int64); ids[1:n + 1] = sg
        doc = np.zeros(T, np.int32); doc[n + 1:] = 1
        pos = np.concatenate([np.arange(n + 1), np.arange(T - n - 1)])
        ids_t, doc_t, pos_t = (torch.from_numpy(x)[None].to(dev) for x in (ids, doc, pos))
        with torch.no_grad():
            hf = hid(ids_t, pos_t, trunk.make_mask(doc_t, T, pos_t))
            qpos = torch.arange(T, device=dev)[None]
            bm = memory_mask(doc_t, qpos)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f = hd(hf, E, ids_t, qpos, bm, DEP)[:, 0]
            tp = torch.zeros(DEP, n, K, dtype=torch.int32, device=dev); cf = torch.zeros(DEP, n, dtype=torch.float32, device=dev)
            for j in range(DEP):
                for a in range(0, n, 4096):
                    b = min(n, a + 4096)
                    lg = (f[j, a:b].to(Wh.dtype) @ Wh.T).float()
                    v, ix = lg.topk(K, -1)
                    cf[j, a:b] = 1.0 / torch.exp(lg - v[:, :1]).sum(-1)
                    tid = torch.where(ix < Kf, keep[ix.clamp(max=Kf - 1)], torch.full_like(ix, -1))  # escape -> -1
                    tp[j, a:b] = tid.int()
        # row p, depth index j (0-based) predicts y[p + j + 1] of this segment (row p has read y[:p]; checked empirically)
        tops.append(tp.cpu().numpy()); confs.append(cf.cpu().numpy().astype(np.float16)); ys.append(sg.astype(np.int32))
    out = D.RUN / "head" / f"{name}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, top=np.concatenate(tops, 1), conf=np.concatenate(confs, 1), y=np.concatenate(ys),
             info=json.dumps(dict(head=HEAD, trunk=ha["trunk"], segments=len(ys), seconds=round(time.time() - t0, 1))))
    os.chmod(out, 0o644)
    yy = np.concatenate(ys); tp = np.concatenate(tops, 1)
    for j in range(DEP):
        tgt = yy[j + 1:]; t = tp[j, :len(yy) - j - 1]
        okm = tgt != D.MARKER
        print(name, "depth", j + 1, "top1", round(float((t[:, 0] == tgt)[okm].mean()), 4), "top4", round(float((t == tgt[:, None]).any(1)[okm].mean()), 4), flush=True)


if __name__ == "__main__":
    {"model": model, "head": head}[sys.argv[1]](sys.argv[2])
