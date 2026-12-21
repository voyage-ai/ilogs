"""Single-GPU probe for the draft-head / co-design analysis (design.md). Not bit-exact (HF bf16, no vLLM): statistics only.

1. base and pilot model: per-token log p(true), top-1 / top-2 hit, top-1 prob on eval sets (PairLogsLong first 2 minified,
   enwik8 1 MB first 2, validation docs of 8 corpus sources), 8,192-token segments from [EOS] as the coder codes them.
2. pilot: a recurrent MLP draft head (state from the last verified hidden h_i, then one step per known token embedding;
   tied frozen LM head) trained for a time budget on ~3M corpus training tokens, evaluated teacher-forced at depths 1..8.
3. pilot: unhealed layer-drop and local-window attention probes (NLL on 16 segments).
Outputs: OUT/arrays_<set>.npz, OUT/probe.json
"""
import glob, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

REPO = Path("/data/chandan.singh/misc/ilogs")
sys.path.insert(0, str(REPO))
from ilogs_research.finetune import data as D
from ilogs_research.minify import minify_exact

OUT = Path(os.environ.get("OUT", "data/agent_logs/results/spec/out"))
OUT.mkdir(parents=True, exist_ok=True)
BASE = sorted(glob.glob("/data20/chandan.singh/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/"))[0]
PILOT = "/data20/chandan.singh/runs/lp03_ft/pilot_2656298/merged"
SEG, DEPTH, TRAIN_D = 8192, 8, 6
HEAD_BUDGET = float(os.environ.get("HEAD_BUDGET", 300))
T0 = time.time()
RES = {}
dev = "cuda"


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def save():
    (OUT / "probe.json").write_text(json.dumps(RES, indent=1))


def cut(ids):
    return [np.asarray(ids[s:s + SEG], np.int64) for s in range(0, len(ids), SEG)]


def eval_sets(tok):
    sets = {}
    pl = [f"/data20/chandan.singh/data/pairlogs/sessions/{f}.jsonl" for f in ("entire-97a8457ea218b225", "entire-e389a4297c937e50")]
    segs, nb = [], 0
    for f in pl:
        raw, _ = minify_exact(Path(f).read_bytes()); nb += len(raw)
        segs += cut(tok(raw.decode("utf-8"), add_special_tokens=False)["input_ids"])
    sets["pairlogs_long2"] = (segs, nb)
    segs, nb = [], 0
    for k in range(2):
        raw = Path(f"/data20/chandan.singh/data/enwik8/enwik8_{k}.xml").read_bytes(); nb += len(raw)
        segs += cut(tok(raw.decode("utf-8", "ignore"), add_special_tokens=False)["input_ids"])
    sets["enwik8_long2"] = (segs, nb)
    return sets


def corpus_segs(sources, split, per_source, seed=0, random_seg=False):
    rng = np.random.default_rng(seed)
    c = D.Corpus(sources)
    out, nb = [], 0
    for s in sources:
        idx = np.nonzero((c.docs["split"] == split) & (c.src == s))[0]
        idx = idx[rng.permutation(len(idx))]
        got = 0
        for i in idx:
            d = c.docs[i]
            nseg = (int(d["ntok"]) + SEG - 1) // SEG
            ks = [int(rng.integers(nseg))] if random_seg else range(min(nseg, 4))
            for k in ks:
                n = min(SEG, int(d["ntok"]) - k * SEG)
                if n < 64:
                    continue
                out.append(np.asarray(c.tokens(int(c.fid[i]), int(d["offset"]) + k * SEG, n), np.int64))
                got += n; nb += int(d["nbytes"] * n / max(1, d["ntok"]))
            if got >= per_source:
                break
    return out, nb


@torch.no_grad()
def forward(model, segs, eos, keep_h=True, stats=True, bs=8):
    """Per segment: prompt [EOS] + seg; h_i (post-norm) at input i predicts seg[i]. Returns flat arrays over targets."""
    W = model.lm_head.weight
    order = np.argsort([-len(s) for s in segs], kind="stable")
    Hs, st = [None] * len(segs), [None] * len(segs)
    for b in range(0, len(order), bs):
        ii = order[b:b + bs]
        L = max(len(segs[i]) for i in ii)
        ids = torch.full((len(ii), L + 1), eos, dtype=torch.long, device=dev)
        for r, i in enumerate(ii):
            ids[r, 1:1 + len(segs[i])] = torch.from_numpy(segs[i]).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.model(input_ids=ids).last_hidden_state
        for r, i in enumerate(ii):
            n = len(segs[i])
            hi = h[r, :n]
            if keep_h:
                Hs[i] = hi.to(torch.float16)
            if stats:
                tgt = torch.from_numpy(segs[i]).to(dev)
                o = []
                for c in range(0, n, 4096):
                    lg = (hi[c:c + 4096].to(W.dtype) @ W.T).float()
                    lp = F.log_softmax(lg, -1)
                    t = tgt[c:c + 4096]
                    top = lp.topk(2, -1)
                    ent = -(lp.exp() * lp).sum(-1)
                    o.append(torch.stack([lp.gather(1, t[:, None])[:, 0], (top.indices[:, 0] == t).float(),
                                          (top.indices == t[:, None]).any(-1).float(), top.values[:, 0].exp(), ent,
                                          top.indices[:, 0].float()], 1))
                st[i] = torch.cat(o).cpu().numpy()
    return Hs, st


def nll_only(model, segs, eos, bs=8):
    _, st = forward(model, segs, eos, keep_h=False)
    return float(-np.concatenate([s[:, 0] for s in st]).sum() / math.log(2) / sum(len(s) for s in segs))  # bits per token


class Head(nn.Module):
    def __init__(self, d=1024, w=1536, ff=4096, nb=2, gamma=None):
        super().__init__()
        self.nh, self.ne = nn.RMSNorm(d), nn.RMSNorm(d)
        self.inp, self.emb = nn.Linear(d, w), nn.Linear(d, w, bias=False)
        self.blocks = nn.ModuleList(nn.Sequential(nn.RMSNorm(w), nn.Linear(w, ff), nn.SiLU(), nn.Linear(ff, w)) for _ in range(nb))
        self.out, self.no = nn.Linear(w, d), nn.RMSNorm(d)
        if gamma is not None:
            self.no.weight.data.copy_(gamma)
        for b in self.blocks:
            nn.init.zeros_(b[3].weight); nn.init.zeros_(b[3].bias)

    def init(self, h):
        return self.inp(self.nh(h))

    def step(self, s, e):
        s = s + self.emb(self.ne(e))
        for b in self.blocks:
            s = s + b(s)
        return s, self.no(self.out(s))


def flat(Hs, segs):
    H = torch.cat(Hs)
    nxt = torch.from_numpy(np.concatenate(segs)).to(dev)
    left = torch.from_numpy(np.concatenate([np.arange(len(s), 0, -1) for s in segs])).to(dev)  # targets left in segment incl. this
    return H, nxt, left


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE)
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    sets = eval_sets(tok)
    val_src = ["swe_chat", "codex_desktop", "terminal_trials", "forum_swarm", "dataclaw_pom", "openresearcher", "pybot_swarm", "longtail_swe"]
    sets["valmix"] = corpus_segs(val_src, 1, 80_000, seed=1)
    for k, (s, nb) in sets.items():
        log(k, "segments", len(s), "tokens", sum(len(x) for x in s), "bytes", nb)
        RES.setdefault("sets", {})[k] = dict(segments=len(s), tokens=int(sum(len(x) for x in s)), bytes=int(nb))
    train_src = ["swe_chat", "codex_desktop", "terminal_trials", "forum_swarm", "dataclaw_pom", "dataclaw_woc", "openresearcher",
                 "pybot_swarm", "longtail_swe", "agentlogs", "swebl_traces", "tidyup_tango", "nemotron_search", "pi_sessions",
                 "swe_rebench_lb", "fineweb_edu"]
    train_segs, _ = corpus_segs(train_src, 0, 190_000, seed=0, random_seg=True)
    log("train segs", len(train_segs), "tokens", sum(len(x) for x in train_segs))

    arrays = {k: {"tok": np.concatenate(s[0]), "seglen": np.array([len(x) for x in s[0]])} for k, s in sets.items()}
    # ---- 1. base stats
    m = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16).to(dev).eval()
    for k, (s, nb) in sets.items():
        t = time.time()
        _, st = forward(m, s, eos, keep_h=False)
        a = np.concatenate(st)
        arrays[k]["base"] = a[:, :5].astype(np.float32); arrays[k]["base_top1"] = a[:, 5].astype(np.int32)
        RES.setdefault("base", {})[k] = dict(bits_per_token=float(-a[:, 0].mean() / math.log(2)), ratio=float(8 * nb / (-a[:, 0].sum() / math.log(2))),
                                             top1=float(a[:, 1].mean()), top2=float(a[:, 2].mean()), fwd_s=time.time() - t)
        log("base", k, RES["base"][k])
    del m; torch.cuda.empty_cache(); save()
    # ---- 2. pilot stats + hidden
    m = AutoModelForCausalLM.from_pretrained(PILOT, dtype=torch.bfloat16).to(dev).eval()
    EH = {}
    for k, (s, nb) in sets.items():
        Hs, st = forward(m, s, eos)
        a = np.concatenate(st)
        arrays[k]["pilot"] = a[:, :5].astype(np.float32); arrays[k]["pilot_top1"] = a[:, 5].astype(np.int32)
        RES.setdefault("pilot", {})[k] = dict(bits_per_token=float(-a[:, 0].mean() / math.log(2)), ratio=float(8 * nb / (-a[:, 0].sum() / math.log(2))),
                                              top1=float(a[:, 1].mean()), top2=float(a[:, 2].mean()))
        EH[k] = flat(Hs, s)
        log("pilot", k, RES["pilot"][k])
    save()
    Hs, _ = forward(m, train_segs, eos, stats=False)
    Htr, Ntr, Ltr = flat(Hs, train_segs); del Hs
    log("train hidden", tuple(Htr.shape))
    W, E = m.lm_head.weight, m.model.embed_tokens.weight
    # ---- head training (CE to the true token at every depth, teacher-forced tokens, the head's own states)
    torch.manual_seed(0)
    head = Head(gamma=m.model.norm.weight.float()).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01, fused=True)
    valid = torch.nonzero(Ltr > TRAIN_D)[:, 0]
    B, step, t0 = 1536, 0, time.time()
    while True:
        p = (time.time() - t0) / HEAD_BUDGET
        if p >= 1:
            break
        lr = 1e-3 * min(1, (step + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p)))
        for g in opt.param_groups:
            g["lr"] = lr
        gi = valid[torch.randint(len(valid), (B,), device=dev)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s = head.init(Htr[gi].float())
            feats = []
            for j in range(1, TRAIN_D + 1):
                s, f = head.step(s, E[Ntr[gi + j - 1]].float())
                feats.append(f)
            lg = torch.stack(feats, 1).to(W.dtype) @ W.T  # [B, D, V]
            tg = torch.stack([Ntr[gi + j] for j in range(1, TRAIN_D + 1)], 1)
            loss = F.cross_entropy(lg.float().flatten(0, 1), tg.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step(); step += 1
        if step % 200 == 0:
            log("head step", step, "loss(nats)", round(loss.item(), 4), "lr", round(lr, 6))
    RES["head"] = dict(steps=step, starts=step * B, train_tokens=int(len(Ntr)), params=sum(p.numel() for p in head.parameters()),
                       train_s=time.time() - t0, final_loss_nats=float(loss.item()), train_depth=TRAIN_D)
    log("head trained", RES["head"]); save()
    # ---- head eval: depth j prediction of target g + j from h_g and tokens nxt[g .. g+j-1]
    head.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for k, (H, nxt, left) in EH.items():
            N = len(nxt)
            lpq = np.full((DEPTH, N), np.nan, np.float32); cq = np.zeros((DEPTH, N), bool); c2 = np.zeros((DEPTH, N), bool)
            conf = np.zeros((DEPTH, N), np.float32); top = np.zeros((DEPTH, N), np.int32)
            for c in range(0, N, 6144):
                g = torch.arange(c, min(N, c + 6144), device=dev)
                s = head.init(H[g].float())
                for j in range(1, DEPTH + 1):
                    ok = left[g] > j  # target g + j in the same segment
                    src = (g + j - 1).clamp(max=N - 1)
                    s, f = head.step(s, E[nxt[src]].float())
                    lp = F.log_softmax((f.to(W.dtype) @ W.T).float(), -1)
                    t = nxt[(g + j).clamp(max=N - 1)]
                    tp = lp.topk(2, -1)
                    idx = (g + j)[ok].cpu().numpy()
                    lpq[j - 1, idx] = lp.gather(1, t[:, None])[:, 0][ok].cpu().numpy()
                    cq[j - 1, idx] = (tp.indices[:, 0] == t)[ok].cpu().numpy()
                    c2[j - 1, idx] = (tp.indices == t[:, None]).any(-1)[ok].cpu().numpy()
                    conf[j - 1, idx] = tp.values[:, 0].exp()[ok].cpu().numpy()
                    top[j - 1, idx] = tp.indices[:, 0][ok].cpu().numpy()
            arrays[k].update(q_lp=lpq, q_ok=cq, q_ok2=c2, q_conf=conf, q_top=top)
            v = ~np.isnan(lpq)
            RES.setdefault("head_eval", {})[k] = dict(
                top1=[float(cq[j][v[j]].mean()) for j in range(DEPTH)], top2=[float(c2[j][v[j]].mean()) for j in range(DEPTH)],
                bits=[float(-lpq[j][v[j]].mean() / math.log(2)) for j in range(DEPTH)])
            log("head eval", k, RES["head_eval"][k])
    for k, a in arrays.items():
        np.savez_compressed(OUT / f"arrays_{k}.npz", **a)
    save()
    del EH, Htr, head, opt; torch.cuda.empty_cache()
    # ---- 3. unhealed structure probes on 8 + 8 segments
    ps = sets["pairlogs_long2"][0][:8] + sets["valmix"][0][:8]
    layers = list(m.model.layers)
    ref = nll_only(m, ps, eos)
    RES["struct"] = dict(ref_bits_per_token=ref, drop={}, window={})
    log("struct ref", ref)
    for n in (2, 4, 8, 12):
        for st in range(2, 28 - n + 1, 2 if n < 8 else 3):
            m.model.layers = nn.ModuleList(layers[:st] + layers[st + n:])
            RES["struct"]["drop"][f"{n}@{st}"] = nll_only(m, ps, eos)
        save(); log("drop", n, {k: round(v, 3) for k, v in RES["struct"]["drop"].items() if k.startswith(f"{n}@")})
    m.model.layers = nn.ModuleList(layers[:14] + layers[14::2]); RES["struct"]["drop"]["upper_alternate(7)"] = nll_only(m, ps, eos)
    m.model.layers = nn.ModuleList(layers[::2]); RES["struct"]["drop"]["alternate(14)"] = nll_only(m, ps, eos)
    m.model.layers = nn.ModuleList(layers); save()
    # local-window attention in some layers (others full): additive mask via a pre-hook on the layer
    Lmax = SEG + 1
    ar = torch.arange(Lmax, device=dev)

    def mask(Wn, sink):
        d = ar[:, None] - ar[None, :]
        keep = (d >= 0) & ((d < Wn) | (ar[None, :] < sink))
        return torch.zeros(Lmax, Lmax, device=dev, dtype=torch.bfloat16).masked_fill(~keep, float("-inf"))[None, None]

    cur = {}

    def hook(mod, args, kwargs):
        mk = cur.get(id(mod))
        if mk is not None:
            T = args[0].shape[1] if args else kwargs["hidden_states"].shape[1]
            kwargs["attention_mask"] = mk[:, :, :T, :T]
        return args, kwargs

    hs = [l.register_forward_pre_hook(hook, with_kwargs=True) for l in layers]
    configs = {"all W1024 sink0": (range(28), 1024, 0), "all W1024 sink4": (range(28), 1024, 4),
               "odd W512 sink4": (range(1, 28, 2), 512, 4), "odd W1024 sink4": (range(1, 28, 2), 1024, 4),
               "odd W128 sink4": (range(1, 28, 2), 128, 4),
               "3of4 W512 sink4": ([i for i in range(28) if i % 4 != 0], 512, 4),
               "lower14 W512 sink4": (range(14), 512, 4), "upper14 W512 sink4": (range(14, 28), 512, 4)}
    for name, (ls, Wn, sink) in configs.items():
        if time.time() - T0 > 800:
            break
        mk = mask(Wn, sink)
        cur.clear(); cur.update({id(layers[i]): mk for i in ls})
        try:
            RES["struct"]["window"][name] = nll_only(m, ps, eos, bs=4)
        except Exception as e:  # noqa
            RES["struct"]["window"][name] = f"error {type(e).__name__}: {e}"[:200]
        save(); log("window", name, RES["struct"]["window"][name])
    for h in hs:
        h.remove()
    log("done")


if __name__ == "__main__":
    main()
