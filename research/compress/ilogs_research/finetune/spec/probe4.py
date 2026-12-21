"""Probe 4: the recurrent draft head of probe2 plus slim attention over a memory of verified positions
(key: hidden + token at g', value: also the token that followed), 8 heads x 64 dims = 2 KB of KV per token (1.8% of the
trunk's). Chains start at every position; trained on a stream of fresh segments; same eval arrays (out4/)."""
import math, os, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).parent))
os.environ["OUT"] = str(Path(__file__).resolve().parents[3] / "data/agent_logs/results/spec" / "out4")
import probe as P
from probe import D, SEG, DEPTH, Head, log, RES, save, dev

BUDGET = float(os.environ.get("HEAD_BUDGET", 500))
KV, TD, NH, DH = 32768, 4, 8, 64


class AHead(Head):
    def __init__(self, **kw):
        super().__init__(**kw)
        w, d = 1536, 1024
        self.mk, self.mv = nn.Linear(2 * d, NH * DH, bias=False), nn.Linear(3 * d, NH * DH, bias=False)
        self.q, self.o, self.nq = nn.Linear(w, NH * DH, bias=False), nn.Linear(NH * DH, w, bias=False), nn.RMSNorm(w)
        nn.init.zeros_(self.o.weight)

    def memory(self, H, e, enext):
        """H [B, L, d] hidden predicting token g; e = E(x_g); enext = E(x_{g+1}). Entry g serves queries at index > g."""
        h, e, en = self.nh(H), self.ne(e), self.ne(enext)
        B, L, _ = H.shape
        k = self.mk(torch.cat([h, e], -1)).view(B, L, NH, DH).transpose(1, 2)
        v = self.mv(torch.cat([h, e, en], -1)).view(B, L, NH, DH).transpose(1, 2)
        k = torch.cat([torch.zeros_like(k[:, :, :1]), k[:, :, :-1]], 2)  # shift: query g sees entries <= g - 1
        v = torch.cat([torch.zeros_like(v[:, :, :1]), v[:, :, :-1]], 2)
        return k, v

    def astep(self, s, e, k, v):
        s = s + self.emb(self.ne(e))
        B, L, _ = s.shape
        q = self.q(self.nq(s)).view(B, L, NH, DH).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, L, NH * DH)
        s = s + self.o(a)
        for b in self.blocks:
            s = s + b(s)
        return s, self.no(self.out(s))


def batchify(Hs, segs, eos_emb, E):
    L = max(len(s) for s in segs); B = len(segs)
    H = torch.zeros(B, L, 1024, device=dev, dtype=torch.float16); x = torch.zeros(B, L + DEPTH + 1, dtype=torch.long, device=dev)
    n = torch.tensor([len(s) for s in segs], device=dev)
    for b, s in enumerate(segs):
        H[b, :len(s)] = Hs[b]; x[b, :len(s)] = torch.from_numpy(s).to(dev)
    return H, x, n


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(P.BASE)
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    sets = P.eval_sets(tok)
    val_src = ["swe_chat", "codex_desktop", "terminal_trials", "forum_swarm", "dataclaw_pom", "openresearcher", "pybot_swarm", "longtail_swe"]
    sets["valmix"] = P.corpus_segs(val_src, 1, 80_000, seed=1)
    srcs = sorted(p.name for p in D.TOK_ROOT.iterdir() if p.name != "pairlogs")
    c = D.Corpus(srcs)
    rng = np.random.default_rng(0)
    tr = np.nonzero(c.docs["split"] == 0)[0]
    units = []
    cnt = np.zeros(151936 + 8, np.int64)
    for s in srcs:
        idx = tr[c.src[tr] == s]
        if not len(idx):
            continue
        for i in idx[rng.integers(len(idx), size=120)]:
            d = c.docs[i]; nseg = (int(d["ntok"]) + SEG - 1) // SEG; k = int(rng.integers(nseg))
            n = min(SEG, int(d["ntok"]) - k * SEG)
            if n >= 256:
                units.append((int(c.fid[i]), int(d["offset"]) + k * SEG, n))
    units = [units[i] for i in rng.permutation(len(units))]
    for u in units[:600]:
        cnt += np.bincount(np.asarray(c.tokens(*u), np.int64), minlength=len(cnt))
    keep = np.sort(np.argsort(-cnt)[:KV])
    m = AutoModelForCausalLM.from_pretrained(P.PILOT, dtype=torch.bfloat16).to(dev).eval(); m.requires_grad_(False)
    W, E = m.lm_head.weight.detach(), m.model.embed_tokens.weight.detach()
    keep_t = torch.from_numpy(keep).to(dev)
    Wk = W[keep_t].contiguous()
    vmap = torch.full((W.shape[0],), KV, dtype=torch.long, device=dev); vmap[keep_t] = torch.arange(KV, device=dev)
    torch.manual_seed(0)
    head = AHead(gamma=m.model.norm.weight.float()).to(dev)
    esc = nn.Parameter(torch.zeros(1, 1024, device=dev))
    opt = torch.optim.AdamW(list(head.parameters()) + [esc], lr=1e-3, weight_decay=0.01, fused=True)

    def logits(f):
        return torch.cat([f.to(Wk.dtype) @ Wk.T, f.to(Wk.dtype) @ esc.to(Wk.dtype).T], -1)

    def chain(H, x, depth):
        """states for chains started at every position g (knows target g): yields (j, feature [B, L, d]) for j = 1..depth."""
        L = H.shape[1]
        k, v = head.memory(H.float(), E[x[:, :L]].float(), E[x[:, 1:L + 1]].float())
        s = head.init(H.float())
        for j in range(1, depth + 1):
            s, f = head.astep(s, E[x[:, j - 1:j - 1 + L]].float(), k, v)
            yield j, f

    step, t0, ui, seen = 0, time.time(), 0, 0
    while time.time() - t0 < BUDGET and ui + 8 <= len(units):
        segs = [np.asarray(c.tokens(*u), np.int64) for u in units[ui:ui + 8]]; ui += 8
        Hs, _ = P.forward(m, segs, eos, stats=False)
        H, x, n = batchify(Hs, segs, None, E); seen += int(n.sum())
        L = H.shape[1]; ar = torch.arange(L, device=dev)
        for _ in range(4):
            p = (time.time() - t0) / BUDGET
            lr = 1e-3 * min(1, (step + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(p, 1))))
            for g in opt.param_groups:
                g["lr"] = lr
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = 0.0
                for j, f in chain(H, x, TD):
                    ok = (ar[None, :] + j < n[:, None]) & (torch.rand(len(segs), L, device=dev) < 0.125)
                    bi, gi = torch.nonzero(ok, as_tuple=True)
                    lg = logits(f[bi, gi])
                    loss = loss + F.cross_entropy(lg.float(), vmap[x[bi, gi + j]]) / TD
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(list(head.parameters()) + [esc], 1.0); opt.step(); step += 1
            if step % 200 == 0:
                log("head step", step, "loss(nats)", round(loss.item(), 4), "seen tokens", seen)
    RES["head"] = dict(kind="recurrent MLP + slim memory attention (8x64)", steps=step, stream_tokens=int(seen),
                       params=sum(p.numel() for p in head.parameters()), train_s=time.time() - t0,
                       final_loss_nats=float(loss.item()), train_depth=TD, out_vocab=KV)
    log("head trained", RES["head"]); save()
    head.eval()
    ESC = math.log(W.shape[0] - KV)
    for name, (segs, nb) in sets.items():
        tk = np.concatenate(segs); seglen = np.array([len(s) for s in segs]); N = len(tk); starts = np.concatenate([[0], np.cumsum(seglen)])
        lpq = np.full((DEPTH, N), np.nan, np.float32); cq = np.zeros((DEPTH, N), bool); conf = np.zeros((DEPTH, N), np.float32)
        top = np.zeros((DEPTH, N), np.int32); pst, ptop = [None] * len(segs), [None] * len(segs)
        order = np.argsort(-seglen, kind="stable")
        for b in range(0, len(segs), 4):
            ii = order[b:b + 4]; ss = [segs[i] for i in ii]
            Hs, st = P.forward(m, ss, eos, bs=4)
            for r, i in enumerate(ii):
                pst[i] = st[r][:, :5]; ptop[i] = st[r][:, 5]
            H, x, n = batchify(Hs, ss, None, E); L = H.shape[1]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for j, f in chain(H, x, DEPTH):
                    for r, i in enumerate(ii):
                        nn_ = int(n[r]) - j
                        if nn_ <= 0:
                            continue
                        for c0 in range(0, nn_, 8192):
                            sl = slice(c0, min(nn_, c0 + 8192))
                            lp = F.log_softmax(logits(f[r, sl]).float(), -1)
                            t = x[r, sl.start + j:sl.stop + j]; tm = vmap[t]
                            tp = lp.max(-1)
                            l = lp.gather(1, tm[:, None])[:, 0] - (tm == KV).float() * ESC
                            idx = starts[i] + np.arange(sl.start, sl.stop) + j
                            lpq[j - 1, idx] = l.cpu().numpy(); cq[j - 1, idx] = ((tp.indices == tm) & (tm < KV)).cpu().numpy()
                            conf[j - 1, idx] = tp.values.exp().cpu().numpy(); top[j - 1, idx] = keep_t[tp.indices.clamp(max=KV - 1)].cpu().numpy()
        pil = np.concatenate(pst).astype(np.float32)
        np.savez_compressed(P.OUT / f"arrays_{name}.npz", tok=tk, seglen=seglen, pilot=pil, pilot_top1=np.concatenate(ptop).astype(np.int32),
                            q_lp=lpq, q_ok=cq, q_ok2=cq, q_conf=conf, q_top=top)
        v = ~np.isnan(lpq)
        RES.setdefault("head_eval", {})[name] = dict(top1=[float(cq[j][v[j]].mean()) for j in range(DEPTH)],
                                                     bits=[float(-lpq[j][v[j]].mean() / math.log(2)) for j in range(DEPTH)],
                                                     p_top1=float(pil[:, 1].mean()))
        log("head eval", name, RES["head_eval"][name]); save()
    log("done")


if __name__ == "__main__":
    main()
