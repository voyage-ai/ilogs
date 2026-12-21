"""Factored LM head for cheaper coder steps (v9 co-design, report 01b): how much ratio does it cost?

The coder's LM head and CDF over 151,643 tokens are about half of an unzip step with drafts (results/v8_prof). A factored
head keeps the tokenizer and the trunk:
  top level: the exact logits h.W_t of the first Ns ids (singletons) and one learned logit per group of the rare ids
             (K groups of equal size: contiguous id ranges, or balanced k-means on the rows of W), g_k(h) = log-sum-exp over
             r prototypes h.U_kj + b_kj (a single linear logit misses the group mass when the model is sure of one member);
  in a group: the exact softmax of h.W_t over its members.
P(t) = q(top(t)) * p(t | group). Only g is trained: KL(p_top || q_top) on the frozen trunk, where p_top puts the exact
log-sum-exp of each group's logits in place of g (the full model's group mass). The bits lost are exactly that KL. U_kj
start at the mean of the group's rows of W and b_kj at log(group size / r)
(r > 1: prototypes halfway between the centroid and members spread over the group). Configs "<Ns>x<K>r<r><range|km>".

Training: units (<|endoftext|> + one 8,192-token coder segment) of the fine-tuning train split (every catalog source, as
research/compress/ilogs_research/finetune/draft_head.py; split 0), one unit per step, HF transformers bf16 sdpa, Adam. Several (Ns, K) heads train on
the same forward. Evaluation: teacher-forced bits of the full head and each factored head on enwik8, PairLogsLong at
1 MB and held-out Python code and MongoDB documents at 4 MB (as vocab_trunc_bits.py), plus validation units (split 1).
Writes data/benchmarks/results/v9_vocab/factored_<model>.json and the heads to --save (a .pt per config).
    python data/benchmarks/factored_head.py [--steps 3000] [--configs 16384x512,...]
"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
sys.path.append(str(ROOT / "data" / "agent_logs"))  # last: its profile.py would shadow the stdlib module
from long_bench import inputs  # noqa: E402
from ilogs_research.minify import minify_exact  # noqa: E402
from ilogs_research.finetune import data as D  # noqa: E402

START = 151643
PARTS = [("enwik8", "1m"), ("pairlogs", "1m"), ("code", "ho4m"), ("mongo", "ho4m")]
LN2 = math.log(2)


def balanced_kmeans(X, k, iters=8, seed=0):
    """Rows of X (unit-normalized) -> group id per row, floor or ceil(len(X) / k) rows per group (capacities sum to len(X),
    so no group is empty): k-means centroids, then a capacity-limited greedy assignment (rows with the largest margin to
    their second choice first)."""
    n = len(X)
    g = torch.Generator(device=X.device).manual_seed(seed)
    C = X[torch.randperm(n, generator=g, device=X.device)[:k]].clone()
    for _ in range(iters):
        a = torch.cat([(X[i:i + 8192] @ C.T).argmax(1) for i in range(0, n, 8192)])
        C = torch.zeros_like(C).index_add_(0, a, X); C = F.normalize(C, dim=1)
    left = torch.full((k,), n // k, device=X.device); left[:n % k] += 1
    out = torch.full((n,), -1, dtype=torch.long, device=X.device)
    todo = torch.arange(n, device=X.device)
    while len(todo):
        S = torch.cat([X[todo[i:i + 8192]] @ C.T for i in range(0, len(todo), 8192)])
        S[:, left == 0] = float("-inf")
        top2 = S.topk(2, 1).values if (left > 0).sum() > 1 else torch.cat([S.max(1, keepdim=True).values] * 2, 1)
        best = S.argmax(1)
        order = torch.argsort(top2[:, 0] - top2[:, 1], descending=True)
        b, t = best[order].tolist(), todo[order].tolist()
        lc = left.tolist(); rest = []
        for bi, ti in zip(b, t):
            if lc[bi] > 0:
                out[ti] = bi; lc[bi] -= 1
            else:
                rest.append(ti)
        left = torch.tensor(lc, device=X.device)
        todo = torch.tensor(rest, dtype=torch.long, device=X.device)
    return out


class Head(torch.nn.Module):
    """config "<Ns>x<K>r<r><range|km>": Ns singletons, K groups of the rare ids (contiguous id ranges, or balanced k-means
    on the unit-normalized rows of W), group logit = log-sum-exp over r prototypes h.U_kj + b_kj."""
    def __init__(self, W, cfg):
        super().__init__()
        import re
        ns, k, r, kind = re.fullmatch(r"(\d+)x(\d+)r(\d+)(range|km)", cfg).groups()
        ns, k, r = int(ns), int(k), int(r)
        V = W.shape[0]
        self.ns, self.k, self.r, self.V = ns, k, r, V
        self.gs = -(-(V - ns) // k)
        n = self.gs * k  # rare slots; the padding slots point at column V (a -inf logit)
        ids = torch.arange(ns, V, device=W.device)
        if kind == "range":
            gid = torch.arange(V - ns, device=W.device) * k // (V - ns)  # sizes differ by at most one, none empty
        else:
            gid = balanced_kmeans(F.normalize(W[ns:].float(), dim=1), k)
        order = torch.argsort(gid, stable=True)
        mem = torch.full((n,), V, dtype=torch.long, device=W.device)
        # group j's members fill slots [j * gs, ...), the rest of its gs places point at column V (-inf)
        cnt = torch.bincount(gid, minlength=k)
        start = torch.cumsum(cnt, 0) - cnt
        slot = gid[order] * self.gs + (torch.arange(V - ns, device=W.device) - start[gid[order]])
        mem[slot] = ids[order]
        self.register_buffer("mem", mem.view(k, self.gs))
        self.register_buffer("gid", torch.cat([torch.full((ns,), -1, device=W.device, dtype=torch.long), gid]))
        Wx = torch.cat([W.float(), torch.zeros(1, W.shape[1], device=W.device)])
        M = Wx[self.mem]  # [k, gs, d]
        valid = (self.mem < V).float()
        cen = (M * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
        U = cen[:, None].repeat(1, r, 1)
        if r > 1:  # prototypes: centroid plus member rows spread over the group
            pick = torch.linspace(0, self.gs - 1, r, device=W.device).long()
            U = 0.5 * U + 0.5 * M[:, pick]
        self.U = torch.nn.Parameter(U.reshape(k * r, -1))
        self.b = torch.nn.Parameter((valid.sum(1).clamp(min=1) / r).log()[:, None].repeat(1, r).reshape(-1))

    def lse(self, l):
        """full logits [n, V] fp32 -> (singleton logits [n, ns], exact group log-sum-exp [n, k])."""
        lx = F.pad(l, (0, 1), value=float("-inf"))
        return l[:, :self.ns], torch.logsumexp(lx[:, self.mem], -1)

    def g(self, h):
        return torch.logsumexp((h.float() @ self.U.T + self.b).view(len(h), self.k, self.r), -1)

    def kl(self, l, h):
        """KL(p_top || q_top) per row, in nats."""
        s, z = self.lse(l)
        lp = torch.log_softmax(torch.cat([s, z], 1), 1)
        lq = torch.log_softmax(torch.cat([s, self.g(h)], 1), 1)
        return torch.where(lp > float("-inf"), lp.exp() * (lp - lq), torch.zeros_like(lp)).sum(1)  # empty groups: p = 0

    def nll(self, l, h, y):
        """-log P(y) under the factored head, per row (nats)."""
        s, z = self.lse(l)
        lq = torch.log_softmax(torch.cat([s, self.g(h)], 1), 1)
        gk = self.gid[y]
        rare = gk >= 0
        top = torch.where(rare, self.ns + gk.clamp(min=0), y)
        n = -lq.gather(1, top[:, None])[:, 0]
        within = l.gather(1, y[:, None])[:, 0] - z.gather(1, gk.clamp(min=0)[:, None])[:, 0]
        return n - torch.where(rare, within, torch.zeros_like(within))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data20/chandan.singh/models/ilogs-lm-0.02")
    ap.add_argument("--configs", default="16384x512r1range,16384x512r1km,16384x512r4km,8192x1024r1km,8192x1024r4km")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--val-units", type=int, default=64)
    ap.add_argument("--seg", type=int, default=8192)
    ap.add_argument("--save", default="/data20/chandan.singh/models/tmp/factored_head")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--parts", default="enwik8,pairlogs,code,mongo", help="benchmark parts to score ('' for a smoke test)")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import catalog
    torch.manual_seed(a.seed)
    lm = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    for p in lm.parameters():
        p.requires_grad_(False)
    W = lm.lm_head.weight[:START]  # the coder never codes special tokens
    with torch.no_grad():
        heads = {c: Head(W, c).cuda() for c in a.configs.split(",")}
    for c, hd in heads.items():
        assert (hd.mem < hd.V).any(1).all() and torch.isfinite(hd.U).all(), f"{c}: empty group"
    opt = torch.optim.Adam([p for h in heads.values() for p in h.parameters()], lr=a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))

    sources = sorted(s for s in {**catalog.SOURCES, **catalog.GENERAL} if (D.TOK_ROOT / s).is_dir())
    assert not set(sources) & set(catalog.TOKENIZER_ONLY)
    corpus = D.Corpus(sources)
    rng = np.random.default_rng(a.seed)
    tr = corpus.units(corpus.select(0)); tr = tr[rng.permutation(len(tr))[:a.steps]]
    va = corpus.units(corpus.select(1)); va = va[rng.permutation(len(va))[:a.val_units]]
    print(f"train units {len(tr)} ({int(tr[:, 2].sum())} tokens), val units {len(va)}", flush=True)

    def fwd(ids):
        x = torch.tensor([[START] + ids[:-1]], device="cuda")
        with torch.no_grad():
            return lm.model(x).last_hidden_state[0]

    def chunks(h, y, c=2048):
        for i in range(0, len(y), c):
            hc = h[i:i + c]
            with torch.no_grad():
                l = (hc @ W.T).float()
            yield hc, l, y[i:i + c]  # outside no_grad: the caller trains on it

    t0 = time.time(); hist = []
    for step, (fid, off, n) in enumerate(tr):
        ids = corpus.tokens(int(fid), int(off), int(n)).astype(np.int64).tolist()
        h = fwd(ids); y = torch.tensor(ids, device="cuda")
        tot = {c: 0.0 for c in heads}
        for hc, l, yc in chunks(h, y):
            loss = 0
            for c, hd in heads.items():
                k = hd.kl(l, hc).sum()
                tot[c] += k.item(); loss = loss + k
            (loss / len(y)).backward()
        torch.nn.utils.clip_grad_norm_([p for h in heads.values() for p in h.parameters()], 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if step % 100 == 0 or step + 1 == len(tr):
            rec = dict(step=step, minutes=round((time.time() - t0) / 60, 1), **{c: v / len(y) / LN2 for c, v in tot.items()})
            hist.append(rec); print(json.dumps(rec), flush=True)

    res = dict(model=Path(a.model).name, steps=len(tr), lr=a.lr, configs=list(heads), history=hist, parts={}, val={})
    # validation units: KL bits per token (the bits the factored head adds), rare-token share
    with torch.no_grad():
        kl = {c: 0.0 for c in heads}; ntok = 0; rare = {c: 0 for c in heads}; mass = {c: 0.0 for c in heads}
        for fid, off, n in va:
            ids = corpus.tokens(int(fid), int(off), int(n)).astype(np.int64).tolist()
            h = fwd(ids); y = torch.tensor(ids, device="cuda"); ntok += len(ids)
            for hc, l, yc in chunks(h, y):
                pl = torch.log_softmax(l, 1)
                for c, hd in heads.items():
                    kl[c] += hd.kl(l, hc).sum().item()
                    rare[c] += int((yc >= hd.ns).sum())
                    mass[c] += pl[:, hd.ns:].exp().sum().item()
        res["val"] = dict(tokens=ntok, **{c: dict(kl_bits_per_tok=kl[c] / ntok / LN2, rare_tok_share=rare[c] / ntok,
                                                 rare_mass=mass[c] / ntok) for c in heads})
        print(json.dumps(res["val"]), flush=True)
        # benchmark parts: bits of the full head vs each factored head -> ratio
        for p, size in [x for x in PARTS if x[0] in a.parts.split(",")]:
            tok = AutoTokenizer.from_pretrained(a.model)
            ts = [minify_exact(raw)[0].decode("utf-8", "ignore") for raw in inputs(p, size).values()]
            nbytes = sum(len(t.encode()) for t in ts)
            bits = {"full": 0.0, **{c: 0.0 for c in heads}}; ntok = 0; rare = {c: 0 for c in heads}
            for t in ts:
                ids = tok(t, add_special_tokens=False)["input_ids"]; ntok += len(ids)
                for s in range(0, len(ids), a.seg):
                    seg = ids[s:s + a.seg]
                    h = fwd(seg); y = torch.tensor(seg, device="cuda")
                    for hc, l, yc in chunks(h, y):
                        bits["full"] += F.cross_entropy(l, yc, reduction="sum").item() / LN2
                        for c, hd in heads.items():
                            bits[c] += hd.nll(l, hc, yc).sum().item() / LN2
                            rare[c] += int((yc >= hd.ns).sum())
            row = res["parts"][p] = dict(bytes=nbytes, tokens=ntok, ratio={k: nbytes * 8 / v for k, v in bits.items()},
                                         rare_tok_share={c: rare[c] / ntok for c in heads})
            print(p, json.dumps({k: round(v, 4) for k, v in row["ratio"].items()}), flush=True)
    if not a.parts:
        return
    out = ROOT / "data/benchmarks/results/v9_vocab"; out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / f"factored_{Path(a.model).name}.json", "w"), indent=1)
    sv = Path(a.save); sv.mkdir(parents=True, exist_ok=True)
    for c, hd in heads.items():
        torch.save(dict(U=hd.U.detach().cpu(), b=hd.b.detach().cpu(), mem=hd.mem.cpu(), ns=hd.ns, k=hd.k, r=hd.r, gs=hd.gs, model=a.model), sv / f"{c}.pt")


if __name__ == "__main__":
    main()
