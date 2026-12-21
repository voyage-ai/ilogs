"""Two-level (cluster -> token) output head probe on frozen v18wd_long hidden states (il02, 2026-12-10).

Goal: cut the LM head's share of the unzip step (13.4% now, ~25% at 10 layers; tied int8 head, 151,669 coded rows x 1,024)
without changing the tokenizer, keeping every probability exact for the range coder.
  p(t | h) = q(c(t) | h) * p(t | c(t), h),   p(t | c, h) = softmax of the TRUE tied-head logits h.e_t over the members of c,
  q(c | h) = softmax(h W_c^T + b) over C clusters (W_c fitted by KD to the true cluster marginals P_c = sum_{t in c} p_full(t|h)).
  bits(t) = bits_full(t) + log2 P_c(t) - log2 q(c(t)): the only loss is q != P (KL(P || q) in expectation; q = P is exact).
  Unzip computes C + |c(t)| head rows per token instead of 151,669.

Maps (C clusters over the 151,669 coded rows; rows 151,669.. are the input-only marker / padding):
  km     balanced spherical k-means on the unit-normalised tied rows (factored_head.balanced_kmeans: sizes floor/ceil V / C)
  freq   tokens sorted by training-mix unigram count (+0.5), cut into C contiguous runs of equal smoothed mass
  sk     top C / 2 tokens by count as singletons + balanced k-means of the rest into C / 2 groups
  s<F>   top F tokens by count as singletons (exact logits) + balanced k-means of the rest into C - F groups
  L<base> learned: from <base>, R rounds of (fit W_c; reassign every token to argmax_c M[t, c] = sum_n p_full(t | h_n) log q(c | h_n)
         under the base map's cluster sizes as capacities (greedy, largest margin first); refit). For a fixed q this
         reassignment minimises the KD loss CE(P, q) = -sum_t sum_n p(t | h_n) log q(c(t) | h_n) exactly (capacity aside).
Cluster logit: linear (r = 1) or log-sum-exp of r prototypes per cluster (C r rows; option --r).

Data (all from v18wd_long/merged under its own QAT forward, h = final RMSNorm output after h=int8, fp16 on /data20):
  heldout_agent, heldout_syslog: the GB stream of splice_damage.py (gb_archive dedup, marker B, S = 8,192), every non-marker
      residual token (1.38M / 2.02M positions). Evaluation only.
  train: ROWS packed rows of v18wd_long's heal data cache (plain rows, T = 16,512), every labelled position. Fitting only.

  cache                    -> CACHE/{train,heldout_agent,heldout_syslog}_{h.f16,y.i32}.npy, CACHE/embed.f32.npy
  fit MAP C [--r R]        -> results/head2/<MAP>_C<C>[_r<R>].json (+ CACHE/maps/<...>.pt: map, W_c, b)
  table                    -> results/head2/summary.json + printed table
Run: slurm_scripts/il02_head2.sbatch (CMD="cache" | CMD="fit km 256 ..." | CMD="diag TAG" | CMD="table").

Hybrid (--k K): q(c | h) = softmax over C of z'_c, with z'_c = the EXACT cluster log-sum-exp of the member logits for the K
clusters with the largest z_c (set S; their member rows are computed anyway), z_c = h W_c + b for the rest (absolute
logit scale, fitted with S in the loop). Still exact for the coder: z' is a deterministic function of h. --R R: choose S by
rank-R logits instead of z (worse; kept for the record). diag TAG: the extra bits split by target cluster in / out of S.

Results (2026-12-10, results/head2/summary.json; bits % vs the full tied head on the GB residual stream at 8K):
  plain cluster head (K = 0): km +28 / +22% (C 1024), sk similar, freq +100%, learned map worse on held-out (+42 / +40%)
  hybrid km C 16384 K 512: +0.73% agent / +0.49% syslog at 21.1K rows per token (7.2x fewer head MACs);
  km C 8192 K 256: +1.9 / +0.8% at 12.9K rows; km C 4096 K 128: +2.8 / +1.5% at 8.8K rows.
  diag: with S exact, positions whose target cluster is in S lose ~0 bits; all the loss is from targets outside S.

Engine / format spec (for ilogs-main; nothing here is implemented in the engine):
  file: head.w / head.m rows permuted so each cluster is contiguous (head2.order int32 [V]: token id of each row;
        head2.start int32 [C + 1]; input lookup via head2.row int32 [V], the inverse); cluster scorer head2.w int8 [C, 1024],
        head2.m int32 [C] (m63 rule, own log2 step head2.log2step), head2.bias int32 [C] in the logit's Q.10 nats; meta
        head2 = {C, K}. Padding and input-only rows (marker 151669) belong to no cluster.
  step: X8 (the head's int8 input, unchanged) -> z_c = the int8 head rule on head2.w (+ bias, clamp as logits) ->
        S = top-K of z (ties: lower cluster id) -> member logits l_t of S by the existing head rule on their contiguous rows
        -> M = max(max_{c not in S} z_c, max_{t in S} l_t); cluster weight w_c = sum_{t in c} exp_cdf[min(M - l_t, 17407)]
        for c in S, exp_cdf[min(M - z_c, 17407)] otherwise -> cluster CDF with the existing formula over C symbols
        (prefix sums, k = max(0, bitlen(total) - 32), B = 2^30 - 2 C', 2-count floor) -> decode c -> if c not in S compute
        its member logits -> in-cluster CDF over its members with the cluster's OWN max (same formula, V -> |c|).
  vocab bitmap: an absent token gets weight 0 in both stages; a cluster with no present member is dropped from the
        cluster CDF (C' = clusters with a present member; both sides derive it from the bitmap); z_c of a partly present
        cluster is used as is.
"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data/benchmarks"))
MODEL = "/data20/chandan.singh/runs/lp03_ft/v18wd_long/merged"
DCACHE = "/data20/chandan.singh/runs/lp03_ft/data_cache/c8b1ca76082f4f6c.pkl"  # v18wd_long's heal data cache
CACHE = Path("/data20/chandan.singh/runs/head2/v18wd_long")
OUT = ROOT / "data/benchmarks/results/head2"
V, D, S, T, ROWS = 151669, 1024, 8192, 16512, 128
SETS = ("heldout_agent", "heldout_syslog")
LN2 = math.log(2)
B = 4096  # positions per batch


# ---------------------------------------------------------------- cache
def cache():
    import pickle
    from ilogs_research.finetune import heldout_eval as H, qwen3 as Q, prepare as P, data as Dd
    from ilogs_research.finetune.prepare_zip import zip_tokens
    from ilogs_research.finetune.splice import MARKER
    from ilogs_research.finetune.train import FileCorpus
    from ilogs.archive.gb import parse
    CACHE.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((Path(MODEL) / "config.json").read_text())
    spec = ",".join(f"{k}={v}" for k, v in cfg["ilogs_qat"].items())
    tok = P.tokenizer(MODEL); eos = tok.eos_token_id
    m = Q.load(MODEL, 0, 0, torch.device("cuda"), attn="fa4")
    Q.embed_qat(m, cfg["ilogs_qat"]["e"]); Q.set_qat(spec); Q.MAX_UNIT = 32769
    np.save(CACHE / "embed.f32.npy", m.embed[:V].float().cpu().numpy())
    meta = dict(model=MODEL, qat=spec, sets={})

    def run(ids, pos, doc):
        ids_t, pos_t, doc_t = (torch.from_numpy(x)[None].cuda() for x in (ids, pos, doc))
        with torch.no_grad():
            return m.hidden(ids_t, pos_t, m.make_mask(doc_t, len(ids), pos_t))[0]

    sets = json.loads(H.SETS.read_text())["sets"]
    for name in SETS:  # splice_damage.py's GB stream, marker B, S = 8192
        t0 = time.time()
        texts = [t for _, t in H.read_docs(sets[name]["docs"])]
        G = np.concatenate([np.asarray(zip_tokens(tok, t, 8192, 0, 0)[0], np.int64) for t in texts])
        keep, _ = parse(G.astype(np.int32), S, 64, 192)
        first = np.zeros(len(G), bool); first[1:] = keep[1:] & ~keep[:-1]
        res_ids = G[keep]
        at = np.flatnonzero(first[np.flatnonzero(keep)])
        stream = np.insert(res_ids, at, MARKER)
        is_mk = np.zeros(len(stream), bool); is_mk[at + np.arange(len(at))] = True
        hs, ys = [], []
        Tp = -(-(S + 1) // 128) * 128
        for a in range(0, len(stream), S):
            seg = stream[a:a + S]; n = len(seg)
            ids = np.full(Tp, eos, np.int64); ids[1:n + 1] = seg
            doc = np.zeros(Tp, np.int32); doc[n + 1:] = 1
            h = run(ids, np.arange(Tp, dtype=np.int64), doc)[:n]
            ok = torch.from_numpy(~is_mk[a:a + n]).cuda()
            hs.append(h[ok].half().cpu()); ys.append(seg[~is_mk[a:a + n]].astype(np.int32))
        h = torch.cat(hs).numpy(); y = np.concatenate(ys)
        assert y.max() < V
        np.save(CACHE / f"{name}_h.f16.npy", h); np.save(CACHE / f"{name}_y.i32.npy", y)
        meta["sets"][name] = dict(positions=len(y), markers=int(is_mk.sum()), tokens_G=len(G),
                                  bytes=sum(len(t.encode("utf-8")) for t in texts), seconds=round(time.time() - t0))
        print(name, meta["sets"][name], flush=True)
    c = pickle.loads(Path(DCACHE).read_bytes())
    corpus, units = FileCorpus(c["files"], c["counts"]), c["units"]
    rows = [r for _, rs in c["batches"] for r in rs if int(units[r, 2].sum()) + len(r) <= T][:ROWS]
    hs, ys = [], []
    for r in rows:
        ids, pos, doc, lab = Dd.make_row(corpus, units, r, T, eos)
        h = run(ids, pos, doc)
        ok = lab != -100
        hs.append(h[torch.from_numpy(ok).cuda()].half().cpu()); ys.append(lab[ok].astype(np.int32))
    h = torch.cat(hs).numpy(); y = np.concatenate(ys)
    np.save(CACHE / "train_h.f16.npy", h); np.save(CACHE / "train_y.i32.npy", y)
    meta["sets"]["train"] = dict(positions=len(y), rows=len(rows), cache=DCACHE, out_of_vocab=int((y >= V).sum()))
    (CACHE / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print("train", meta["sets"]["train"], flush=True)


# ---------------------------------------------------------------- fit / eval
class Data:
    def __init__(self, dev="cuda"):
        self.E = torch.from_numpy(np.load(CACHE / "embed.f32.npy")).to(dev)
        self.sets = {}
        for name in ("train",) + SETS:
            h = torch.from_numpy(np.load(CACHE / f"{name}_h.f16.npy")).to(dev)
            y = torch.from_numpy(np.load(CACHE / f"{name}_y.i32.npy").astype(np.int64)).to(dev)
            ok = y < V  # train labels beyond the coded rows (marker): none expected
            self.sets[name] = (h[ok], y[ok])
        y = self.sets["train"][1]
        self.count = torch.bincount(y, minlength=V).double()

    def logits(self, h):
        return h.float() @ self.E.T  # fp32, TF32 off: [n, V]


SEL = dict(R=0)  # selector of the exact set S: R = 0: the cluster logits z; R > 0: the cluster log-sum-exp of rank-R logits


def set_selector(d, cmap, C, R):
    """Rank-R logits (h Q)(E Q)^T with Q the top R right singular vectors of the tied rows E (cost V R MACs per token)."""
    SEL.clear(); SEL["R"] = R
    if R:
        _, _, Vt = torch.linalg.svd(d.E.double(), full_matrices=False)
        Q = Vt[:R].T.float().contiguous()
        SEL.update(Q=Q, EQ=(d.E @ Q).contiguous(), cmap=cmap, C=C)


def sel_score(h):
    lt = (h.float() @ SEL["Q"]) @ SEL["EQ"].T
    mx = lt.max(1, keepdim=True).values
    return torch.zeros(len(h), SEL["C"], device=h.device).index_add_(1, SEL["cmap"], (lt - mx).exp()).clamp(min=1e-30).log()


def hybrid(z, lP, l, k, h=None):
    """k > 0: the exact cluster log-sum-exp (log P_c + lse(l), absolute logit scale) replaces the approximate logit z_c of
    the k clusters with the largest z (the coder computes their members' rows anyway); other clusters keep z_c."""
    if not k:
        return z, None
    S = (sel_score(h) if SEL.get("R") else z.detach()).topk(k, 1).indices
    ex = lP.gather(1, S) + torch.logsumexp(l, 1, keepdim=True)
    return z.scatter(1, S, ex), S


def marginals(l, cmap, C):
    """full logits [n, V] -> (log P_c [n, C], log p_full [n, V])."""
    lp = torch.log_softmax(l, 1)
    P = torch.zeros(len(l), C, device=l.device).index_add_(1, cmap, lp.exp())
    return P.clamp(min=1e-30).log(), lp


class Head(torch.nn.Module):
    def __init__(self, E, cmap, C, r, w):
        super().__init__()
        self.C, self.r = C, r
        Wm = torch.zeros(C, D, device=E.device, dtype=torch.float64).index_add_(0, cmap, (E * w[:, None]).double())
        Wm = (Wm / torch.zeros(C, device=E.device, dtype=torch.float64).index_add_(0, cmap, w.double())[:, None]).float()
        size = torch.bincount(cmap, minlength=C).float()
        U = Wm[:, None].repeat(1, r, 1)
        if r > 1:  # prototypes: centroid + small noise (broken symmetry)
            U = U + 0.02 * U.norm(dim=-1, keepdim=True) / math.sqrt(D) * torch.randn_like(U)
        self.U = torch.nn.Parameter(U.reshape(C * r, D))
        self.b = torch.nn.Parameter((size / r).log()[:, None].repeat(1, r).reshape(-1))
        if r == 1:  # singleton clusters keep the token's own tied row and bias 0 (their logit is exact, shared with the head)
            free = (size > 1).float()
            self.U.register_hook(lambda g: g * free[:, None]); self.b.register_hook(lambda g: g * free)

    def forward(self, h):
        z = h.float() @ self.U.T + self.b
        return torch.logsumexp(z.view(len(h), self.C, self.r), -1) if self.r > 1 else z


def fit_head(d, cmap, C, r, epochs=4, lr=3e-3, head=None, log=None, k=0):
    h, _ = d.sets["train"]
    w = d.count.float() + 0.5
    head = head or Head(d.E, cmap, C, r, w)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    n = len(h); steps = epochs * (n // B)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    g = torch.Generator(device=h.device).manual_seed(0)
    s = 0
    for ep in range(epochs):
        perm = torch.randperm(n, device=h.device, generator=g)
        tot = 0.0
        for i in range(0, n - B + 1, B):
            hb = h[perm[i:i + B]]
            with torch.no_grad():
                l = d.logits(hb)
                lP, _ = marginals(l, cmap, C)
            lq = torch.log_softmax(hybrid(head(hb), lP, l, k, hb)[0], 1)
            loss = (lP.exp() * (lP - lq)).sum(1).mean()  # KL(P || q), nats
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); s += 1
            tot += loss.item()
        if log is not None:
            log.append(dict(epoch=ep, kl_bits=tot / (n // B) / LN2))
    return head


@torch.no_grad()
def evaluate(d, cmap, C, head, topk=(1, 2, 4), k=0):
    size = torch.bincount(cmap, minlength=C)
    out = {}
    for name in SETS:
        h, y = d.sets[name]
        full = fact = orac = rows = 0.0
        hitk = {kk: 0 for kk in topk}; amaxk = {kk: 0 for kk in topk}; rowsk = {kk: 0.0 for kk in topk}
        for i in range(0, len(h), B):
            hb, yb = h[i:i + B], y[i:i + B]
            l = d.logits(hb)
            lP, lp = marginals(l, cmap, C)
            cy = cmap[yb]
            bf = -lp.gather(1, yb[:, None])[:, 0]
            if head is not None:
                zh, S = hybrid(head(hb), lP, l, k, hb)
                lq = torch.log_softmax(zh, 1)
                if k:  # rows: C r + members of the k exact clusters + the target's cluster when it is outside them
                    inS = (S == cy[:, None]).any(1)
                    rows += float((size[S].sum(1) + torch.where(inS, 0, size[cy])).double().sum())
                else:
                    rows += float(size[cy].double().sum())
            else:
                lq = lP
                rows += float(size[cy].double().sum())
            # factored: -log q(c) - (l_y - lse_c(l)); lse_c over the members of c(y) by a mask (not the index_add path, so
            # the oracle q = P checks the marginals)
            inc = l.gather(1, yb[:, None])[:, 0] - torch.logsumexp(l.masked_fill(cmap[None, :] != cy[:, None], float("-inf")), 1)
            fact += float((-lq.gather(1, cy[:, None])[:, 0] - inc).double().sum())
            orac += float((-lP.gather(1, cy[:, None])[:, 0] - inc).double().sum())
            full += float(bf.double().sum())
            top = lq.topk(max(topk), 1).indices
            am = cmap[l.argmax(1)]
            for kk in topk:
                hitk[kk] += int((top[:, :kk] == cy[:, None]).any(1).sum())
                amaxk[kk] += int((top[:, :kk] == am[:, None]).any(1).sum())
                rowsk[kk] += float(size[top[:, :kk]].sum(1).double().sum())
        n = len(y)
        out[name] = dict(positions=n, bits_full=full / LN2, bits_fact=fact / LN2, bits_oracle=orac / LN2,
                         pct=round(100 * (fact - full) / full, 3), pct_oracle=round(100 * (orac - full) / full, 6),
                         rows_per_token=round(C * head.r if head is not None else C, 1) + round(rows / n, 1) + (V * SEL["R"] / D if head is not None and k else 0),
                         mean_cluster_rows=round(rows / n, 1),
                         top_k={str(kk): dict(target_in=round(hitk[kk] / n, 4), argmax_in=round(amaxk[kk] / n, 4),
                                              rows_per_token=round(C * (head.r if head is not None else 1) + rowsk[kk] / n, 1)) for kk in topk})
    return out


def balanced(X, k):
    from factored_head import balanced_kmeans
    return balanced_kmeans(F.normalize(X, dim=1), k)


def base_map(d, kind, C):
    if kind == "km":
        return balanced(d.E, C)
    w = d.count + 0.5
    order = torch.argsort(d.count, descending=True, stable=True)
    if kind == "freq":
        cm = torch.cumsum(w[order], 0); cm = cm / cm[-1]
        gid = torch.clamp((cm * C - 1e-9).floor().long(), max=C - 1)
        # every cluster non-empty: a run can be skipped when one token's mass exceeds 1 / C; renumber the runs present
        gid = torch.unique(gid, return_inverse=True)[1]
        cmap = torch.empty(V, dtype=torch.long, device=d.E.device); cmap[order] = gid
        return cmap
    if kind == "sk" or kind[:1] == "s" and kind[1:].isdigit():  # sk: C / 2 singletons; s<F>: F singletons + C - F groups
        ns = C // 2 if kind == "sk" else int(kind[1:])
        cmap = torch.empty(V, dtype=torch.long, device=d.E.device)
        cmap[order[:ns]] = torch.arange(ns, device=d.E.device)
        cmap[order[ns:]] = ns + balanced(d.E[order[ns:]], C - ns)
        return cmap
    raise ValueError(kind)


@torch.no_grad()
def reassign(d, cmap, C, head, npos=262144):
    """M[t, c] = sum_n p_full(t | h_n) log q(c | h_n) over npos training positions; capacity-limited greedy argmax
    (capacities = the current cluster sizes, largest margin first). Returns (new map, moved tokens)."""
    h, _ = d.sets["train"]
    idx = torch.randperm(len(h), device=h.device, generator=torch.Generator(device=h.device).manual_seed(1))[:npos]
    M = torch.zeros(V, C, device=h.device)
    for i in range(0, len(idx), B):
        hb = h[idx[i:i + B]]
        p = torch.softmax(d.logits(hb), 1)
        M.addmm_(p.T, torch.log_softmax(head(hb), 1))
    M[torch.arange(V, device=h.device), cmap] += 1e-9  # ties (tokens with no mass): stay
    left = torch.bincount(cmap, minlength=C).clone()
    out = torch.full((V,), -1, dtype=torch.long, device=h.device)
    todo = torch.arange(V, device=h.device)
    while len(todo):
        Sx = M[todo].clone(); Sx[:, left == 0] = float("-inf")
        t2 = Sx.topk(2, 1).values if int((left > 0).sum()) > 1 else torch.cat([Sx.max(1, keepdim=True).values] * 2, 1)
        best = Sx.argmax(1)
        order = torch.argsort(t2[:, 0] - t2[:, 1], descending=True)
        b, t = best[order].tolist(), todo[order].tolist()
        lc = left.tolist(); rest = []
        for bi, ti in zip(b, t):
            if lc[bi] > 0:
                out[ti] = bi; lc[bi] -= 1
            else:
                rest.append(ti)
        left = torch.tensor(lc, device=h.device)
        todo = torch.tensor(rest, dtype=torch.long, device=h.device)
    return out, int((out != cmap).sum())


def fit(kind, C, r=1, rounds=3, epochs=4, k=0, R=0):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(0)
    d = Data()
    t0 = time.time()
    tag = f"{kind}_C{C}" + (f"_r{r}" if r > 1 else "") + (f"_k{k}" if k else "") + (f"_e{epochs}" if epochs != 4 else "") + (f"_R{R}" if R else "")
    OUT.mkdir(parents=True, exist_ok=True); (CACHE / "maps").mkdir(exist_ok=True)
    res = dict(map=kind, C=C, r=r, k=k, V=V, train_positions=len(d.sets["train"][1]), epochs=epochs)
    learned = kind.startswith("L")
    cmap = base_map(d, kind[1:] if learned else kind, C)
    C = int(cmap.max()) + 1; res["C_eff"] = C; res["R"] = R
    set_selector(d, cmap, C, R)
    res["sizes"] = dict(min=int(torch.bincount(cmap, minlength=C).min()), max=int(torch.bincount(cmap, minlength=C).max()))
    res["oracle"] = evaluate(d, cmap, C, None)
    log = []
    head = fit_head(d, cmap, C, r, epochs, log=log, k=k)
    res["rounds"] = [dict(round=0, train=log[-1], eval={s: v["pct"] for s, v in evaluate(d, cmap, C, head, k=k).items()})]
    if learned:
        for rd in range(1, rounds + 1):
            cmap, moved = reassign(d, cmap, C, head)
            set_selector(d, cmap, C, R)
            log = []
            head = fit_head(d, cmap, C, r, epochs, log=log, k=k)  # refit from the new map's weighted-mean init
            ev = evaluate(d, cmap, C, head, k=k)
            res["rounds"].append(dict(round=rd, moved=moved, train=log[-1], eval={s: v["pct"] for s, v in ev.items()}))
            print(tag, res["rounds"][-1], flush=True)
    res["eval"] = evaluate(d, cmap, C, head, k=k)
    res["seconds"] = round(time.time() - t0)
    torch.save(dict(cmap=cmap.int().cpu(), U=head.U.detach().cpu(), b=head.b.detach().cpu(), C=C, r=r, k=k), CACHE / "maps" / f"{tag}.pt")
    (OUT / f"{tag}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(tag, {k: (v["pct"], v["pct_oracle"], v["rows_per_token"]) for k, v in res["eval"].items()}, res["seconds"], "s", flush=True)


@torch.no_grad()
def diag(tag):
    """Where the extra bits of a fitted head come from (held-out): by target cluster in / out of the exact top-k set S,
    by the full model's p(y) (bins), and by whether y occurred in the previous 1,024 stream tokens (copy-like)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    d = Data()
    z = torch.load(CACHE / "maps" / f"{tag}.pt")
    cmap, C, r, k = z["cmap"].long().cuda(), z["C"], z["r"], z.get("k", 0)
    set_selector(d, cmap, C, int(tag.split("_R")[1]) if "_R" in tag else 0)
    head = Head(d.E, cmap, C, r, d.count.float() + 0.5)
    head.U.data.copy_(z["U"]); head.b.data.copy_(z["b"])
    out = {}
    for name in SETS:
        h, y = d.sets[name]
        yc = y.cpu().numpy()
        last = {}
        seen = np.zeros(len(yc), bool)
        for i, t in enumerate(yc):  # y seen within the previous 1,024 positions of the stream
            j = last.get(t)
            seen[i] = j is not None and i - j <= 1024
            last[t] = i
        seen = torch.from_numpy(seen).cuda()
        ex, pf, ins = [], [], []
        for i in range(0, len(h), B):
            hb, yb = h[i:i + B], y[i:i + B]
            l = d.logits(hb)
            lP, lp = marginals(l, cmap, C)
            cy = cmap[yb]
            zh, S = hybrid(head(hb), lP, l, k, hb)
            lq = torch.log_softmax(zh, 1)
            ex.append((lP.gather(1, cy[:, None])[:, 0] - lq.gather(1, cy[:, None])[:, 0]) / LN2)
            pf.append(lp.gather(1, yb[:, None])[:, 0].exp())
            ins.append((S == cy[:, None]).any(1) if k else (lq.argmax(1) == cy))
        ex, pf, ins = torch.cat(ex), torch.cat(pf), torch.cat(ins)
        tot = float(ex.sum())
        res = dict(extra_bits=tot, extra_per_token=tot / len(ex), in_S=dict(frac=float(ins.float().mean()), share=float(ex[ins].sum()) / tot),
                   copy=dict(frac=float(seen.float().mean()), share=float(ex[seen].sum()) / tot), p_bins={})
        for lo, hi in ((0, 0.1), (0.1, 0.5), (0.5, 0.9), (0.9, 0.99), (0.99, 1.01)):
            m = (pf >= lo) & (pf < hi)
            res["p_bins"][f"{lo}-{min(hi, 1)}"] = dict(frac=round(float(m.float().mean()), 4), share=round(float(ex[m].sum()) / tot, 4),
                                                      extra_per_token=round(float(ex[m].mean()), 4) if m.any() else None)
        out[name] = res
        print(tag, name, json.dumps(res), flush=True)
    (OUT / "diag").mkdir(exist_ok=True)
    (OUT / "diag" / f"{tag}.json").write_text(json.dumps(out, indent=1) + "\n")


def table():
    rows = []
    for f in sorted(OUT.glob("*_C*.json")):
        r = json.loads(f.read_text())
        e = r["eval"]
        rows.append(dict(tag=f.stem, map=r["map"], C=r["C_eff"], r=r["r"], k=r.get("k", 0), R=r.get("R", 0),
                         agent_pct=e["heldout_agent"]["pct"], syslog_pct=e["heldout_syslog"]["pct"],
                         oracle_pct=max(abs(e[s]["pct_oracle"]) for s in SETS),
                         rows_agent=e["heldout_agent"]["rows_per_token"], rows_syslog=e["heldout_syslog"]["rows_per_token"],
                         top4_rows_agent=e["heldout_agent"]["top_k"]["4"]["rows_per_token"],
                         top4_argmax_in_agent=e["heldout_agent"]["top_k"]["4"]["argmax_in"],
                         top1_argmax_in_agent=e["heldout_agent"]["top_k"]["1"]["argmax_in"],
                         speedup_head=round(V / ((e["heldout_agent"]["rows_per_token"] + e["heldout_syslog"]["rows_per_token"]) / 2), 1),
                         seconds=r["seconds"]))
    for share in (0.134, 0.25):
        for x in rows:
            x[f"step_speedup_{share}"] = round(1 / (1 - share + share / x["speedup_head"]), 4)
    (OUT / "summary.json").write_text(json.dumps(rows, indent=1) + "\n")
    for x in rows:
        print(x)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cache", "fit", "table", "diag"])
    ap.add_argument("args", nargs="*", help="fit: MAP C [MAP C ...]")
    ap.add_argument("--r", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--R", type=int, default=0, help="select the exact set by rank-R logits (V R MACs) instead of the cluster logits")
    ap.add_argument("--k", type=int, default=0, help="exact log-sum-exp for the k best clusters (hybrid)")
    a = ap.parse_args()
    if a.cmd == "cache":
        cache()
    elif a.cmd == "table":
        table()
    elif a.cmd == "diag":
        for t in a.args:
            diag(t)
    else:
        for i in range(0, len(a.args), 2):
            tag = f"{a.args[i]}_C{a.args[i + 1]}" + (f"_r{a.r}" if a.r > 1 else "") + (f"_k{a.k}" if a.k else "") + (f"_e{a.epochs}" if a.epochs != 4 else "") + (f"_R{a.R}" if a.R else "")
            if (OUT / f"{tag}.json").exists():
                print("skip", tag); continue
            fit(a.args[i], int(a.args[i + 1]), a.r, a.rounds, a.epochs, a.k, a.R)
