"""E8: a cheap, attention-free draft head for v10 (s2_main_h) and its stepping acceptance (report 02 Sec. 6.11 follow-up).

Why: the draft head of draft_head.py accepts 1.2-1.5 drafts per step but reads an attention memory of earlier positions,
which made each engine step too expensive. This head has no attention: each draft costs one small MLP plus one GEMM row
against 32,768 output rows.

Head (spec of the engine session). A chain at token index i has decoded x_0..x_i; the trunk hidden u_0 = h_i, taken BEFORE
the final RMSNorm, is what predicted x_i. Step j = 1..D:
  z_j = W2 SiLU(W1 [RMSNorm(u_{j-1}); RMSNorm(E x_{i+j-1})] + b1) + b2      (width 1024, back to d = 1024)
  q_j = softmax(RMSNorm_out(z_j) [E_fast; e_esc]^T)                         (tied LM head, 32,767 frequent ids + 1 escape row)
  u_j = z_j (fed back: the pre-head hidden), x_{i+j} = the drafted token (true token while the chain is accepted)
The escape row is the scaled mean of the other embeddings (as draft_head.py); an escape draft is never accepted.
RMSNorm_out starts from the trunk's final-norm weights.

Training: v10's own training batches (the data cache of s2_main_h: units, packed rows of 3 x 16,512 or 1 x 49,536 tokens),
trunk frozen (qwen3.load fa4, windows applied), pre-norm hidden states computed on the fly (not stored: 1 GB per 0.5M
tokens); chains at a random FRAC of the positions with all three targets in the unit; loss = depth-weighted CE to the true
token (weights 1, 0.8, 0.64, normalised; targets outside the fast set train the escape row). LR: warmup, then cosine over
the wall-time budget (--minutes).

Eval (stepping, as draft_accept.py): segments of up to 8,192 tokens, each row starting with the start token like training;
greedy drafts of the head for every chain start i >= 1,024 (exact: the drafts of a chain depend only on h_i, x_i and its own
drafts, so all starts are computed in one batch); accepted k(i) = matching prefix; a decoder with D drafts steps
i <- i + min(k(i), D) + 1 from i = 1,024. Also depth-1 top-1 over all starts and the trunk's own top-1.
N-gram baseline on the same segments and starts: the drafter of vllm_coder._NgramDrafter / gpu_draft.py (orders 32, 16, 8,
4, 2, 1, longest first, latest window wins, continuation cut at the decoded length), scope = the segment itself.

Sets: heldout_agent_0.1, pairlogs_long2, enwik8_long2 (texts of draft_accept.py: minified, no hoist / dedup).

  prep (CPU):  python -m ilogs_research.finetune.draft_mlp prep  --out RUN     eval segments, fast vocabulary, n-gram stepping
  train (GPU): python -m ilogs_research.finetune.draft_mlp train --out RUN --minutes 15   train, then eval -> RESULT json
"""
import argparse, datetime, json, math, pickle, sys, time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
TRUNK = "/data20/chandan.singh/runs/lp03_ft/s2_main_h/merged"
CACHE = "/data20/chandan.singh/runs/lp03_ft/data_cache/1ab49572404cb456.pkl"  # s2_main_h's train.py --data-cache
RESULT = REPO / "data/agent_logs/results/draft_mlp_v10.json"
OLD = REPO / "data/agent_logs/results/draft_accept_lm002.json"
SEG, START, DMAX, ORDERS = 8192, 1024, 3, (32, 16, 8, 4, 2, 1)
PEAK = 989e12


def now_et():
    return datetime.datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M:%S")


class MLPDraft(nn.Module):
    def __init__(self, d=1024, w=1024, gamma=None):
        super().__init__()
        self.nh, self.ne, self.no = nn.RMSNorm(d, eps=1e-6), nn.RMSNorm(d, eps=1e-6), nn.RMSNorm(d, eps=1e-6)
        self.fc1, self.fc2 = nn.Linear(2 * d, w), nn.Linear(w, d)
        if gamma is not None:
            self.no.weight.data.copy_(gamma)

    def step(self, u, e):
        """u: trunk pre-norm hidden or previous z; e: embedding of the last token -> z (pre-head hidden, fed back)."""
        return self.fc2(F.silu(self.fc1(torch.cat([self.nh(u.float()), self.ne(e.float())], -1))))

    def flops_per_draft(self, rows):
        return 2 * (self.fc1.weight.numel() + self.fc2.weight.numel()) + 2 * rows * self.fc2.out_features


# ---------------------------------------------------------------- eval data and the n-gram baseline (CPU)
def ngram_k(s, D=DMAX, start=START):
    """k[i] for i >= start: matching drafts (<= D) of the n-gram drafter at a chain with x_0..x_i decoded."""
    n = len(s)
    tabs = {o: {} for o in ORDERS}
    k = np.zeros(n, np.int8)
    for i in range(n):
        for o in ORDERS:  # windows whose continuation x_i is now decoded: s[i-o:i] -> i
            if i >= o:
                tabs[o][tuple(s[i - o:i])] = i
        if i < start or i + D >= n:
            continue
        for o in ORDERS:
            if i + 1 >= o:
                q = tabs[o].get(tuple(s[i + 1 - o:i + 1]))
                if q is not None:
                    j = 0
                    while j < D and q + j <= i and s[q + j] == s[i + 1 + j]:
                        j += 1
                    k[i] = j
                    break
    return k


def stepping(k, n, Ds=(1, 2, 3), start=START):
    """Mean accepted drafts per step of a decoder walking from start with D drafts (draft_accept.py's stepping)."""
    out = {}
    for D in Ds:
        acc = steps = 0
        i = start
        while i < n - D - 1:
            kk = min(int(k[i]), D)
            acc += kk; steps += 1
            i += kk + 1
        out[D] = (acc, steps)
    return out


def prep(a):
    from transformers import AutoTokenizer
    from ilogs_research.finetune import draft_accept as DA
    from ilogs_research.finetune.train import FileCorpus
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(TRUNK)
    ha, nd, ns = DA.texts_heldout_agent()
    sets = {"heldout_agent_0.1": ha, "pairlogs_long2": DA.texts_pairlogs(), "enwik8_long2": DA.texts_enwik8()}
    segs, meta, ng = {}, dict(heldout_agent_docs=nd, heldout_agent_sources=ns), {}
    for name, texts in sets.items():
        ss = []
        for t in texts:
            ids = tok(t, add_special_tokens=False)["input_ids"]
            ss += [np.asarray(ids[s:s + SEG], np.int64) for s in range(0, len(ids), SEG) if len(ids[s:s + SEG]) >= START + 64]
        ss = ss[:a.max_segs]
        segs[name] = ss
        tot = {D: [0, 0] for D in (1, 2, 3)}
        for s in ss:
            for D, (x, y) in stepping(ngram_k(s.tolist()), len(s)).items():
                tot[D][0] += x; tot[D][1] += y
        ng[name] = dict(segments=len(ss), tokens=int(sum(map(len, ss))), stepping={D: round(x / y, 3) for D, (x, y) in tot.items()})
        print(name, ng[name], flush=True)
    pickle.dump(segs, open(out / "eval_segs.pkl", "wb"))
    # fast vocabulary: token frequencies over a seeded sample of v10's training units
    c = pickle.load(open(CACHE, "rb"))
    corpus, units = FileCorpus(c["files"], c["counts"]), c["units"]
    V = 151936
    cnt = np.zeros(V, np.int64)
    rng = np.random.default_rng(7)
    for ui in rng.permutation(len(units))[:a.vocab_units]:
        fid, off, n = units[ui]
        cnt += np.bincount(np.asarray(corpus.tokens(int(fid), int(off), int(n)), np.int64), minlength=V)[:V]
    keep = np.sort(np.argsort(-cnt, kind="stable")[:a.vocab])
    np.save(out / "keep.npy", keep)
    meta.update(vocab_sample_tokens=int(cnt.sum()), vocab_coverage=round(float(cnt[keep].sum() / cnt.sum()), 4), ngram=ng)
    (out / "prep.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(meta, flush=True)


# ---------------------------------------------------------------- train + eval (GPU)
def train(a):
    from ilogs_research.finetune import data as D
    from ilogs_research.finetune import qwen3 as Q
    from ilogs_research.finetune.train import FileCorpus
    from transformers import AutoTokenizer
    T0 = time.time()
    out = Path(a.out)
    dev = torch.device("cuda")
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch._dynamo.config.cache_size_limit = 64
    log = open(out / "log.jsonl", "a")

    def emit(rec):
        rec["time_et"] = now_et()
        print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()

    eos = AutoTokenizer.from_pretrained(TRUNK).eos_token_id
    trunk = Q.load(TRUNK, 0, 0, dev, attn="fa4")
    trunk.requires_grad_(False)
    gamma = trunk.norm.weight.detach().float().clone()
    final_norm = trunk.norm
    trunk.norm = nn.Identity()  # hidden() now returns the pre-norm final hidden state
    hidden = torch.compile(trunk.hidden, dynamic=False)
    E = trunk.embed
    V, d = E.shape
    keep = torch.from_numpy(np.load(out / "keep.npy")).to(dev)
    K = len(keep)
    vmap = torch.full((V,), K, dtype=torch.long, device=dev); vmap[keep] = torch.arange(K, device=dev)
    rest = torch.ones(V, dtype=torch.bool, device=dev); rest[keep] = False
    esc = E[rest].float().mean(0)
    esc = (esc / esc.norm() * E.float().norm(dim=1).mean()).to(E.dtype)
    Wh = torch.cat([E[keep], esc[None]]).contiguous()  # [K + 1, d]
    head = MLPDraft(d, a.width, gamma).to(dev)
    nparam = sum(p.numel() for p in head.parameters())
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    dw = torch.tensor([a.decay ** j for j in range(DMAX)], device=dev); dw = dw / dw.sum()
    c = trunk.config
    nl = c["num_hidden_layers"]
    lin = nl * (d * (c["num_attention_heads"] + 2 * c["num_key_value_heads"]) * c["head_dim"] +
                c["num_attention_heads"] * c["head_dim"] * d + 3 * d * c["intermediate_size"])
    f_draft = head.flops_per_draft(K + 1)
    emit(dict(event="model", head_params=nparam, out_rows=K + 1, flops_per_draft=f_draft, trunk_linear_params=lin,
              trunk_flops_per_token_no_lmhead=2 * lin, trunk_lmhead_flops=2 * V * d))

    # data: v10's training batches in its order
    cache = pickle.load(open(CACHE, "rb"))
    corpus, units, batches = FileCorpus(cache["files"], cache["counts"]), cache["units"], cache["batches"]
    del cache
    Tn, Bn = 16512, 3
    loader = iter(D.BatchLoader(corpus, units, batches, Tn, eos, long_T=Tn * Bn))
    budget = a.minutes * 60
    tstart, step, tok_seen, chains_seen = time.time(), 0, 0, 0
    tw, lw, nw, flw, tok_w = time.time(), torch.zeros(DMAX, device=dev), 0, 0.0, 0
    while True:
        el = time.time() - tstart
        if el > budget or (a.max_steps and step >= a.max_steps):
            break
        lr = a.lr * min(1.0, (step + 1) / a.warmup) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, el / budget))))
        for g in opt.param_groups:
            g["lr"] = lr
        batch, real, pairs, kind = next(loader)
        ids, pos, doc, lab = (x.to(dev, non_blocking=True) for x in batch)
        doc = doc.to(torch.int32)
        with torch.no_grad():
            h = hidden(ids, pos, trunk.make_mask(doc, ids.shape[1], pos))
        B, T = lab.shape
        lf, hf = lab.reshape(-1), h.reshape(-1, d)
        ok = torch.ones(B, T, dtype=torch.bool, device=dev)
        for j in range(DMAX + 1):
            ok[:, :T - j] &= lab[:, j:] >= 0
        ok[:, T - DMAX:] = False
        P = int(B * T * a.frac) // 128 * 128
        r = torch.rand(B * T, device=dev) + ok.reshape(-1).float()
        idx = torch.topk(r, P).indices
        idx = idx[ok.reshape(-1)[idx]]
        P = idx.numel() // 128 * 128
        idx = idx[:P]
        u = hf[idx]
        loss = 0.0
        nlls = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for j in range(DMAX):
                z = head.step(u, F.embedding(lf[idx + j], E))
                f = head.no(z.float())
                nll = Q.fused_ce(f.to(torch.bfloat16), Wh, vmap[lf[idx + j + 1]]) / P
                nlls.append(nll.detach()); loss = loss + dw[j] * nll
                u = z
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        step += 1; tok_seen += real; chains_seen += P
        lw += torch.stack(nlls); nw += 1
        flw += real * 2 * lin + pairs * 4 * c["num_attention_heads"] * c["head_dim"] * nl + P * DMAX * 3 * f_draft
        if step % a.log_every == 0:
            torch.cuda.synchronize()
            dt = time.time() - tw
            l = (lw / nw).tolist()
            emit(dict(event="train", step=step, loss=[round(x, 4) for x in l], lr=lr, tok_s=round((tok_seen - tok_w) / dt),
                      mfu=round(flw / dt / PEAK, 4), tokens=tok_seen, chains=chains_seen, elapsed_min=round((time.time() - tstart) / 60, 2)))
            tw, nw, flw, tok_w = time.time(), 0, 0.0, tok_seen; lw.zero_()
    train_min = (time.time() - tstart) / 60
    torch.save(dict(head=head.state_dict(), keep=keep.cpu(), esc=esc.cpu(), args=vars(a), trunk=TRUNK), out / "head.pt")
    emit(dict(event="trained", steps=step, tokens=tok_seen, chains=chains_seen, minutes=round(train_min, 2)))

    # ---------------------------------------------------------------- eval
    head.eval()
    segs = pickle.load(open(out / "eval_segs.pkl", "rb"))
    prep_meta = json.loads((out / "prep.json").read_text())
    res = dict(trunk=TRUNK, head=str(out / "head.pt"), head_params=nparam, out_rows=K + 1, flops_per_draft=f_draft,
               trunk_flops_per_token=2 * lin + 2 * V * d, draft_cost_vs_trunk_token=round(f_draft / (2 * lin + 2 * V * d), 4),
               vocab_coverage=prep_meta["vocab_coverage"], train=dict(steps=step, tokens=tok_seen, chains=chains_seen,
               minutes=round(train_min, 2), args=vars(a)), seg=SEG, start=START,
               heldout_agent_docs=prep_meta["heldout_agent_docs"], heldout_agent_sources=prep_meta["heldout_agent_sources"],
               note="stepping = mean accepted drafts per propose/verify step of a decoder walking each segment from token 1,024 "
                    "(draft_accept.py); chains start only where the decoder is; greedy drafts, accepted if equal to the true token. "
                    "top1 = teacher-forced top-1 of the true token at chain depths 1-3 over every start >= 1,024. "
                    "ngram: same segments and starts, orders 32-1, segment scope. old_head: draft_accept_lm002.json (lm-0.02 trunk, "
                    "starts from 64, D = 3/7/8).", sets={})
    old = json.loads(OLD.read_text())["sets"]
    Tpad = SEG + 128
    with torch.no_grad():
        for name, ss in segs.items():
            st = {Dd: [0, 0] for Dd in (1, 2, 3)}
            top1, nval, ttop = np.zeros(DMAX), np.zeros(DMAX), [0, 0]
            for s in ss:
                n = len(s)
                ids = np.full(Tpad, eos, np.int64); ids[1:n + 1] = s
                pos = np.arange(Tpad); pos[n + 1:] = np.arange(Tpad - n - 1)
                doc = np.zeros(Tpad, np.int32); doc[n + 1:] = 1
                ids_t, pos_t, doc_t = (torch.from_numpy(x[None]).to(dev) for x in (ids, pos, doc))
                h = hidden(ids_t, pos_t, trunk.make_mask(doc_t, Tpad, pos_t))[0]  # row r predicts s[r]
                st_t = torch.from_numpy(s).to(dev)
                # trunk top-1 at rows >= START
                lg_ok = 0
                for c0 in range(START, n, 2048):
                    c1 = min(n, c0 + 2048)
                    lg_ok += int(((final_norm(h[c0:c1]) @ E.T).argmax(-1) == st_t[c0:c1]).sum())
                ttop[0] += lg_ok; ttop[1] += n - START
                # chains at every i in [START, n - DMAX - 1): input h[i] (predicted s[i]) and E[s[i]] -> drafts of s[i+1..i+3]
                I = torch.arange(START, n - DMAX, device=dev)
                u, x = h[I].float(), st_t[I]
                corr = []
                for j in range(DMAX):
                    z = head.step(u, F.embedding(x, E).float())
                    pr = (head.no(z) @ Wh.float().T).argmax(-1)
                    dtok = torch.where(pr < K, keep[pr.clamp(max=K - 1)], torch.full_like(pr, -1))
                    corr.append(dtok == st_t[I + j + 1])
                    u, x = z, torch.where(dtok >= 0, dtok, st_t[I + j + 1])  # x after a miss does not matter (chain stopped)
                cm = torch.stack(corr)  # [DMAX, n_I]
                top1 += cm.float().sum(1).cpu().numpy(); nval += cm.shape[1]
                kk = np.zeros(n, np.int64)
                kk[START:n - DMAX] = cm.int().cumprod(0).sum(0).cpu().numpy()
                for Dd, (x1, y1) in stepping(kk, n).items():
                    st[Dd][0] += x1; st[Dd][1] += y1
            o = old.get(name, {})
            res["sets"][name] = dict(segments=len(ss), tokens=int(sum(map(len, ss))),
                                     stepping={Dd: round(x1 / y1, 3) for Dd, (x1, y1) in st.items()},
                                     top1=[round(float(v), 4) for v in top1 / nval], trunk_top1=round(ttop[0] / ttop[1], 4),
                                     ngram_stepping=prep_meta["ngram"][name]["stepping"],
                                     old_head_stepping_lm002=o.get("stepping"))
            emit(dict(event="eval", set=name, **res["sets"][name]))
    best = {nm: max(v["stepping"].values()) for nm, v in res["sets"].items()}
    gate = best["heldout_agent_0.1"] >= 1.0 and best["pairlogs_long2"] >= 1.0 and best["enwik8_long2"] >= 0.6
    res.update(best_stepping=best, gate=dict(rule="a >= 1.0 on agent and PairLogs and a >= 0.6 on enwik8 (best of 1-3 drafts)", passed=gate),
               job_minutes=round((time.time() - T0) / 60, 2), finished_et=now_et())
    Path(a.result).write_text(json.dumps(res, indent=1) + "\n")
    emit(dict(event="done", gate=gate, best=best, job_minutes=res["job_minutes"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prep", "train"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-segs", type=int, default=48)
    ap.add_argument("--vocab", type=int, default=32767)
    ap.add_argument("--vocab-units", type=int, default=3000)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--decay", type=float, default=0.8)
    ap.add_argument("--frac", type=float, default=0.5, help="share of row positions that start a training chain")
    ap.add_argument("--minutes", type=float, default=15.0, help="training wall-time budget (cosine LR over it)")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--result", default=str(RESULT))
    a = ap.parse_args()
    prep(a) if a.mode == "prep" else train(a)


if __name__ == "__main__":
    main()
