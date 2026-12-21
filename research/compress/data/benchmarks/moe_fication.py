"""MoE feasibility, step 2: MoEfication of the float pair model's SwiGLU MLPs (no training beyond a linear router fit).

Model: the float checkpoint of ilogs-gpu-v17.6-s4k (pair_v26p4096/merged), evaluated as data/benchmarks/pair_eval.py does
(--mode ev: the residual stream packed with the model's 4,096-pair dictionary, cut into 4,096-event segments, one row per segment,
fa4 attention with the per-layer windows, the checkpoint's QAT spec on). Bits = -log2 q(event) over V + N head rows.
Data: enwik8 and pairlogs (cached GB residual streams) and heldout agent (pair_eval.stream_of). FIT = the last NF segments of each set
(clustering statistics and router fit), EVAL = the first NE segments (disjoint).
Per layer, with h = SiLU(gate) * up as the down GEMM sees it (b128 block grid), and w_j = ||W_down[:, j]||:
  sparsity     mean over tokens of the share of sum_j |h_j| in the top 10 / 25 / 50% neurons of that token
  partition    E equal experts of the routed neurons: balanced spherical k-means on co-activation (|h_j| w_j over 16K FIT
               tokens, one vector per neuron); "shared" s: the s neurons with the largest mean |h_j| w_j stay always on
  oracle       per token, the k experts with the largest sum_j |h_j| w_j (true activations of the current, MoEfied, model)
  router       linear map of the MLP input (the int8-grid x2) to E scores, fit on FIT tokens of the dense model (soft cross
               entropy to each token's normalized expert mass; Adam, 600 steps); top-k of its scores
  MoE MLP      plain sum of the selected experts' neurons (= h masked to the selected neurons and the shared ones); every layer at once
Reported per config and set: bits change vs the dense model (%), MLP output relative error ||down(h_m) - down(h)|| / ||down(h)||,
router recall of the oracle's experts and expert load max / mean. Writes data/benchmarks/results/moe/moefication.json (incremental).
Run (1 GPU): .venv/bin/python data/benchmarks/moe_fication.py [--ne 32 --nf 8]"""
import argparse, json, math, os, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
from ilogs_research.finetune import qwen3 as Q, pairs as PP  # noqa: E402
from ilogs_research.finetune.splice import MARKER  # noqa: E402
import pair_eval  # noqa: E402

MODEL = "/data20/chandan.singh/runs/lp03_ft/pair_v26p4096/merged"
OUT = Path(os.environ.get("MOE_OUT", ROOT / "data/benchmarks/results/moe/moefication.json"))
S = 4096
CONFIGS = [(8, 1, 0), (8, 2, 0), (8, 4, 0), (16, 1, 0), (16, 2, 0), (16, 4, 0), (32, 1, 0), (32, 2, 0), (32, 4, 0),
           (16, 1, 768), (16, 2, 768), (16, 4, 768), (16, 2, 384), (16, 4, 384)]


class St:
    mode = "dense"   # dense | collect | oracle | router
    cfg = None       # per layer dict(eid [NI] long (-1 shared), E, k, W, b)
    collect = None   # per layer lists of (x2, h) chunks
    err = None       # per layer [sum ||dy||^2, sum ||y||^2]
    load = None      # per layer expert counts
    rec = None       # [hits, total] router recall of the oracle experts


def install(model):
    for li, L in enumerate(model.layers):
        wn = L.down.weight.float().norm(dim=0)  # [NI] ||W_down[:, j]||

        def pre_gu(mod, inp, L=L):
            L._x2 = inp[0]

        def pre_down(mod, inp, L=L, li=li, wn=wn):
            h = inp[0]
            if St.mode == "dense":
                return None
            if St.mode == "collect":
                St.collect[li].append((L._x2.reshape(-1, L._x2.shape[-1]).to(torch.bfloat16), h.reshape(-1, h.shape[-1]).to(torch.bfloat16)))
                return None
            c = St.cfg[li]
            E, k, eid = c["E"], c["k"], c["eid"]
            hf = h.reshape(-1, h.shape[-1]).float()
            mass = torch.zeros(hf.shape[0], E, device=h.device).index_add_(1, eid.clamp(min=0), (hf.abs() * wn) * (eid >= 0))
            otop = mass.topk(k, dim=1).indices
            if St.mode == "oracle":
                top = otop
            else:
                sc = L._x2.reshape(-1, L._x2.shape[-1]).float() @ c["W"] + c["b"]
                top = sc.topk(k, dim=1).indices
                hit = torch.zeros(hf.shape[0], E, device=h.device, dtype=torch.bool).scatter_(1, otop, True).gather(1, top)
                St.rec[0] += int(hit.sum()); St.rec[1] += hit.numel()
            sel = torch.zeros(hf.shape[0], E + 1, device=h.device, dtype=torch.bool)
            sel[:, :E].scatter_(1, top, True); sel[:, E] = True  # column E: the shared neurons
            St.load[li] += torch.bincount(top.reshape(-1), minlength=E).double()
            keep = sel[:, torch.where(eid >= 0, eid, E)]
            hm = (hf * keep).to(h.dtype).reshape(h.shape)
            W = mod.weight.float()
            y, ym = hf @ W.t(), hm.reshape(-1, h.shape[-1]).float() @ W.t()
            St.err[li][0] += float(((ym - y) ** 2).sum()); St.err[li][1] += float((y ** 2).sum())
            return (hm,)
        L.gate_up.register_forward_pre_hook(pre_gu)
        L.down.register_forward_pre_hook(pre_down)


def seg_bits(model, segs, eos):
    bits = 0.0; n_ev = 0
    for e in segs:
        n = len(e)
        T = -(-(n + 1) // 128) * 128
        ids = np.full(T, eos, np.int64); ids[1:n + 1] = e
        lab = np.full(T, -100, np.int64); lab[:n] = np.where(e == MARKER, -100, e)
        pos = np.arange(T, dtype=np.int64); doc = np.zeros(T, np.int32); doc[n + 1:] = 1
        ids_t, pos_t, doc_t, lab_t = (torch.from_numpy(x)[None].cuda() for x in (ids, pos, doc, lab))
        bits += float(PP.event_bits(model, ids_t, pos_t, doc_t, lab_t, T).sum()); n_ev += int((e != MARKER).sum())
    return bits, n_ev


def balanced_kmeans(X, E, iters=20, seed=0):
    """Spherical k-means with exactly n / E members per cluster (rows of X normalized). Assignment by rounds: each unassigned row
    proposes to its best cluster with room; a full cluster keeps its best proposers."""
    n = X.shape[0]; cap = n // E
    g = torch.Generator(device="cpu").manual_seed(seed)
    C = X[torch.randperm(n, generator=g)[:E].to(X.device)].clone()
    lab = None
    for _ in range(iters):
        Sm = X @ C.t()
        lab = torch.full((n,), -1, dtype=torch.long, device=X.device)
        room = torch.full((E,), cap, dtype=torch.long, device=X.device)
        while (lab < 0).any():
            un = torch.nonzero(lab < 0).squeeze(1)
            sc = Sm[un].masked_fill((room <= 0)[None, :], -1e9)
            best = sc.argmax(1); bv = sc.max(1).values
            for e in torch.unique(best).tolist():
                cand = un[best == e]; v = bv[best == e]
                take = cand[v.argsort(descending=True)[:int(room[e])]]
                lab[take] = e; room[e] -= len(take)
        C = F.normalize(torch.zeros(E, X.shape[1], device=X.device).index_add_(0, lab, X), dim=1)
    return lab


def fit_router(X, M, steps=600, lr=3e-3, bs=8192, seed=0):
    """Linear scores X W + b, soft cross entropy to M / sum M (normalized expert mass)."""
    torch.manual_seed(seed)
    d, E = X.shape[1], M.shape[1]
    W = torch.zeros(d, E, device=X.device, requires_grad=True); b = torch.zeros(E, device=X.device, requires_grad=True)
    P = M / M.sum(1, keepdim=True).clamp(min=1e-12)
    opt = torch.optim.Adam([W, b], lr=lr)
    for _ in range(steps):
        i = torch.randint(0, X.shape[0], (bs,), device=X.device)
        loss = -(P[i] * torch.log_softmax(X[i].float() @ W + b, 1)).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return W.detach(), b.detach(), float(loss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ne", type=int, default=32); ap.add_argument("--nf", type=int, default=8)
    ap.add_argument("--sets", nargs="+", default=["pairlogs", "enwik8", "agent"])
    a = ap.parse_args()
    from ilogs_research.finetune import prepare as P
    cfg = json.loads((Path(MODEL) / "config.json").read_text())
    spec = ",".join(f"{k}={v}" for k, v in cfg.get("ilogs_qat", {}).items())
    tok = P.tokenizer(MODEL); eos = tok.eos_token_id
    model = Q.load(MODEL, 0, 0, torch.device("cuda"), attn="fa4")
    if "e=" in spec:
        Q.embed_qat(model, dict(x.split("=") for x in spec.split(","))["e"])
    pd = PP.PairDict(cfg["ilogs_pairs"]["path"])
    Q.set_qat(spec); Q.MAX_UNIT = 8193 * 2
    install(model)
    nL = len(model.layers); NI = model.layers[0].down.weight.shape[1]
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res.update(model=MODEL, ne=a.ne, nf=a.nf, S=S)

    def save():
        OUT.parent.mkdir(parents=True, exist_ok=True); OUT.write_text(json.dumps(res, indent=1) + "\n")
    data = {}
    for name in a.sets:
        segs, nbytes = pair_eval.stream_of(name, tok)
        ev = pd.pack(np.concatenate(segs))[0]
        packed = [ev[i:i + S] for i in range(0, len(ev), S)]
        assert len(packed) >= a.ne + a.nf, (name, len(packed))
        data[name] = dict(eval=packed[:a.ne], fit=packed[-a.nf:])
        print(name, "segments", len(packed), flush=True)
    t0 = time.time()
    with torch.no_grad():
        # dense reference bits
        St.mode = "dense"
        for name in a.sets:
            if f"dense_{name}" not in res:
                b, n = seg_bits(model, data[name]["eval"], eos)
                res[f"dense_{name}"] = dict(bits=b, events=n, bits_per_event=b / n)
                save()
        # FIT statistics from the dense model
        St.mode = "collect"; St.collect = [[] for _ in range(nL)]
        for name in a.sets:
            for e in data[name]["fit"]:
                seg_bits(model, [e], eos)
        X2 = [torch.cat([x for x, _ in St.collect[li]]) for li in range(nL)]
        H = [torch.cat([h for _, h in St.collect[li]]) for li in range(nL)]
        St.collect = None
    # sparsity (|h| mass in the top fraction of neurons per token), per layer, on FIT tokens
    if "sparsity" not in res:
        sp = []
        for li in range(nL):
            hs = H[li].float().abs().sort(1, descending=True).values
            cs = hs.cumsum(1); tot = cs[:, -1:].clamp(min=1e-12)
            sp.append({f"top{int(100 * f)}": round(float((cs[:, int(f * NI) - 1:int(f * NI)] / tot).mean()), 4) for f in (0.1, 0.25, 0.5)})
            del hs, cs
        res["sparsity"] = sp; save()
        print("sparsity", sp, flush=True)
    wn = [model.layers[li].down.weight.float().norm(dim=0) for li in range(nL)]
    g = torch.Generator(device="cpu").manual_seed(1)
    sub = torch.randperm(H[0].shape[0], generator=g)[:16384].cuda()
    parts = {}

    def partition(E, s, how="coact"):
        key = (E, s, how)
        if key in parts:
            return parts[key]
        out = []
        for li in range(nL):
            A = H[li][sub].float().abs() * wn[li]  # [16K, NI]
            eid = torch.full((NI,), -1, dtype=torch.long, device="cuda")
            shared = A.mean(0).argsort(descending=True)[:s] if s else torch.empty(0, dtype=torch.long, device="cuda")
            routed = torch.ones(NI, dtype=torch.bool, device="cuda"); routed[shared] = False
            ri = torch.nonzero(routed).squeeze(1)
            if how == "coact":
                Xn = F.normalize(A[:, ri].t(), dim=1)
            else:  # gate and up weight rows of each neuron
                Wg = model.layers[li].gate_up.weight.float()
                Xn = F.normalize(torch.cat([Wg[:NI][ri], Wg[NI:][ri]], 1), dim=1)
            eid[ri] = balanced_kmeans(Xn, E)
            out.append(eid)
        parts[key] = out
        return out
    configs = [(E, k, s, "coact") for E, k, s in CONFIGS] + [(16, 2, 0, "wgt")]
    for E, k, s, how in configs:
        key = f"E{E}_k{k}_s{s}" + ("" if how == "coact" else f"_{how}")
        n_exp = (NI - s) // E
        active = (k * n_exp + s) / NI
        r = res.setdefault(key, dict(E=E, k=k, shared=s, cluster=how, active_frac=round(active, 4)))
        eids = partition(E, s, how)
        need = how == "coact" and any(f"router_{nm}" not in r for nm in a.sets)
        if need:
            routers, rf = [], []
            for li in range(nL):
                hf = H[li].float().abs() * wn[li]
                eid = eids[li]
                M = torch.zeros(hf.shape[0], E, device="cuda").index_add_(1, eid.clamp(min=0), hf * (eid >= 0))
                W, b, loss = fit_router(X2[li], M)
                routers.append((W, b)); rf.append(round(loss, 4))
                del hf, M
            r["router_fit"] = rf
            parts[(E, s, how, "router")] = routers
        modes = ["oracle", "router"] if how == "coact" else ["oracle"]
        for mode in modes:
            for name in a.sets:
                kk = f"{mode}_{name}"
                if kk in r:
                    continue
                St.cfg = [dict(E=E, k=k, eid=eids[li], W=(parts.get((E, s, how, "router")) or [(None, None)] * nL)[li][0],
                               b=(parts.get((E, s, how, "router")) or [(None, None)] * nL)[li][1]) for li in range(nL)]
                St.mode = mode; St.err = [[0.0, 0.0] for _ in range(nL)]; St.load = [torch.zeros(E, dtype=torch.float64, device="cuda") for _ in range(nL)]
                St.rec = [0, 0]
                with torch.no_grad():
                    b, n = seg_bits(model, data[name]["eval"], eos)
                St.mode = "dense"
                d = res[f"dense_{name}"]["bits"]
                r[kk] = dict(bits_change_pct=round(100 * (b / d - 1), 3),
                             mlp_rel_err=[round(math.sqrt(e / max(y, 1e-12)), 4) for e, y in St.err],
                             load_max_over_mean=[round(float(l.max() / l.mean()), 3) for l in St.load],
                             recall=round(St.rec[0] / St.rec[1], 4) if St.rec[1] else None)
                print(key, mode, name, r[kk]["bits_change_pct"], "err", np.mean(r[kk]["mlp_rel_err"]).round(4), "recall", r[kk]["recall"],
                      f"{time.time() - t0:.0f}s", flush=True)
                save()
    save()


if __name__ == "__main__":
    main()
