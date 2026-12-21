"""Probe 2: the draft head of probe.py trained on a stream of fresh corpus segments (no reuse beyond a short ring buffer),
with a 32,768-token output vocabulary plus an escape row. Same eval arrays as probe.py (out2/)."""
import math, os, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).parent))
os.environ["OUT"] = str(Path(__file__).resolve().parents[3] / "data/agent_logs/results/spec" / "out2")
import probe as P
from probe import D, SEG, DEPTH, TRAIN_D, Head, forward, flat, log, RES, save, dev

BUDGET = float(os.environ.get("HEAD_BUDGET", 520))
KV = 32768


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
    # units: per source equal share, random docs, random segment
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
    log("units", len(units), "tokens", sum(u[2] for u in units), "keep coverage", cnt[keep].sum() / cnt.sum())
    m = AutoModelForCausalLM.from_pretrained(P.PILOT, dtype=torch.bfloat16).to(dev).eval()
    W, E = m.lm_head.weight, m.model.embed_tokens.weight
    keep_t = torch.from_numpy(keep).to(dev)
    Wk = W.detach()[keep_t].contiguous(); m.requires_grad_(False)
    vmap = torch.full((W.shape[0],), KV, dtype=torch.long, device=dev); vmap[keep_t] = torch.arange(KV, device=dev)  # KV = escape
    arrays, EH = {}, {}
    for k, (s, nb) in sets.items():
        Hs, st = forward(m, s, eos)
        a = np.concatenate(st)
        arrays[k] = {"tok": np.concatenate(s), "seglen": np.array([len(x) for x in s]), "pilot": a[:, :5].astype(np.float32),
                     "pilot_top1": a[:, 5].astype(np.int32)}
        EH[k] = flat(Hs, s)
    log("eval hidden done")
    torch.manual_seed(0)
    head = Head(gamma=m.model.norm.weight.float()).to(dev)
    esc = nn.Parameter(torch.zeros(1, 1024, device=dev))
    opt = torch.optim.AdamW(list(head.parameters()) + [esc], lr=1e-3, weight_decay=0.01, fused=True)
    ring, B, step, t0, ui, seen = [], 4096, 0, time.time(), 0, 0

    def logits(f):
        return torch.cat([f.to(Wk.dtype) @ Wk.T, f.to(Wk.dtype) @ esc.to(Wk.dtype).T], -1)

    while time.time() - t0 < BUDGET and ui + 8 <= len(units):
        segs = [np.asarray(c.tokens(*u), np.int64) for u in units[ui:ui + 8]]; ui += 8
        Hs, _ = forward(m, segs, eos, stats=False)
        ring.append(flat(Hs, segs)); ring = ring[-12:]; seen += sum(len(s) for s in segs)
        H = torch.cat([r[0] for r in ring]); N = torch.cat([r[1] for r in ring]); L = torch.cat([r[2] for r in ring])
        valid = torch.nonzero(L > TRAIN_D)[:, 0]
        for _ in range(10):
            p = (time.time() - t0) / BUDGET
            lr = 1e-3 * min(1, (step + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(p, 1))))
            for g in opt.param_groups:
                g["lr"] = lr
            gi = valid[torch.randint(len(valid), (B,), device=dev)]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s = head.init(H[gi].float()); feats = []
                for j in range(1, TRAIN_D + 1):
                    s, f = head.step(s, E[N[gi + j - 1]].float()); feats.append(f)
                lg = logits(torch.stack(feats, 1))
                tg = vmap[torch.stack([N[gi + j] for j in range(1, TRAIN_D + 1)], 1)]
                loss = F.cross_entropy(lg.float().flatten(0, 1), tg.flatten())
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(list(head.parameters()) + [esc], 1.0); opt.step(); step += 1
            if step % 500 == 0:
                log("head step", step, "loss(nats)", round(loss.item(), 4), "seen tokens", seen)
    RES["head"] = dict(steps=step, starts=step * B, stream_tokens=int(seen), params=sum(p.numel() for p in head.parameters()),
                       train_s=time.time() - t0, final_loss_nats=float(loss.item()), train_depth=TRAIN_D, out_vocab=KV)
    log("head trained", RES["head"]); save()
    del ring, H, N, L
    head.eval()
    ESC_BITS = math.log(W.shape[0] - KV)  # nats: uniform over the tokens outside the head's vocabulary
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for k, (H, nxt, left) in EH.items():
            N = len(nxt)
            lpq = np.full((DEPTH, N), np.nan, np.float32); cq = np.zeros((DEPTH, N), bool); c2 = np.zeros((DEPTH, N), bool)
            conf = np.zeros((DEPTH, N), np.float32); top = np.zeros((DEPTH, N), np.int32)
            for cst in range(0, N, 16384):
                g = torch.arange(cst, min(N, cst + 16384), device=dev)
                s = head.init(H[g].float())
                for j in range(1, DEPTH + 1):
                    ok = left[g] > j
                    s, f = head.step(s, E[nxt[(g + j - 1).clamp(max=N - 1)]].float())
                    lp = F.log_softmax(logits(f).float(), -1)
                    t = nxt[(g + j).clamp(max=N - 1)]; tm = vmap[t]
                    tp = lp.topk(2, -1)
                    l = lp.gather(1, tm[:, None])[:, 0] - (tm == KV).float() * ESC_BITS
                    idx = (g + j)[ok].cpu().numpy()
                    lpq[j - 1, idx] = l[ok].cpu().numpy()
                    cq[j - 1, idx] = ((tp.indices[:, 0] == tm) & (tm < KV))[ok].cpu().numpy()
                    c2[j - 1, idx] = ((tp.indices == tm[:, None]).any(-1) & (tm < KV))[ok].cpu().numpy()
                    conf[j - 1, idx] = tp.values[:, 0].exp()[ok].cpu().numpy()
                    top[j - 1, idx] = keep_t[tp.indices[:, 0].clamp(max=KV - 1)][ok].cpu().numpy()
            arrays[k].update(q_lp=lpq, q_ok=cq, q_ok2=c2, q_conf=conf, q_top=top)
            v = ~np.isnan(lpq)
            RES.setdefault("head_eval", {})[k] = dict(
                top1=[float(cq[j][v[j]].mean()) for j in range(DEPTH)], top2=[float(c2[j][v[j]].mean()) for j in range(DEPTH)],
                bits=[float(-lpq[j][v[j]].mean() / math.log(2)) for j in range(DEPTH)],
                p_top1=float(arrays[k]["pilot"][:, 1].mean()))
            log("head eval", k, RES["head_eval"][k])
            np.savez_compressed(P.OUT / f"arrays_{k}.npz", **arrays[k])
    save(); log("done")


if __name__ == "__main__":
    main()
