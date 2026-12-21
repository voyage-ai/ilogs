"""Probe D (transductive adapter ceiling): tune a small set of parameters of v15b on the first half of a held-out archive set and score the
second half, vs the untuned model. Two adapters: "gains" = every RMSNorm gain (both norms, q / k norms, final norm: about 47K values);
"lora8" = LoRA r = 8 on every linear group. The model runs its QAT forward (the int-equivalent float path, straight-through gradients).

Data: /data20/chandan.singh/data/heldout_engine/<set>/*.txt, files in sorted name order; "tune" = the first files up to half the bytes,
"test" = the rest (split by file). Each half is coded as ilogs v15.3 codes a chunk: hoist + tokenize (prepare_zip.zip_tokens, no segment
dedup), one GB dedup parse over the half (gb_archive.parse, m_far 64, m_near 192, S = 8192), one marker token (151669, input only) after
each hole, the residual stream cut into 8,192-token segments. bits = LM bits of the residual tokens (copies are not charged: they cost the
same for tuned and untuned), bpb = bits / bytes of the half.
Training: plain CE on the tune half, one 8K segment per step, segments shuffled per epoch, Adam, cosine lr; test scored after each epoch.
PYTHONPATH=<repo> python -P v15_transductive.py <set> <gains|lora8> <out.json> [epochs=3] [lr]"""
import cProfile, json, math, os, sys, time
import numpy as np, torch
from ilogs_research.finetune import qwen3 as Q, prepare as P
from ilogs_research.finetune.prepare_zip import zip_tokens
from ilogs_research.finetune.splice import MARKER
from ilogs.archive.gb import parse

name, kind, out = sys.argv[1:4]
EP = int(sys.argv[4]) if len(sys.argv) > 4 else 3
LR = float(sys.argv[5]) if len(sys.argv) > 5 else dict(gains=1e-3, lora8=2e-4)[kind]
MODEL = "/data20/chandan.singh/runs/lp03_ft/v15b_heal/merged"
ROOT = f"/data20/chandan.singh/data/heldout_engine/{name}"
S, V = 8192, 151669
dev = torch.device("cuda")
tok = P.tokenizer(MODEL)
eos = tok.eos_token_id
files = sorted(f for f in os.listdir(ROOT) if f.endswith(".txt"))
sizes = [os.path.getsize(f"{ROOT}/{f}") for f in files]
cut = int(np.searchsorted(np.cumsum(sizes), sum(sizes) / 2)) + 1
halves = dict(tune=files[:cut], test=files[cut:])


SRC = {}  # per half: (source names, source index of every stream token, bytes per source)


def by_source(fs, tokbits):
    names, idx, nb = SRC[id(fs)]
    return {n: float(tokbits[idx == i].sum()) for i, n in enumerate(names)}


def stream_of(fs):
    """-> (segments [(ids incl. [EOS] first, label mask)], bytes, residual tokens, holes)"""
    texts = [open(f"{ROOT}/{f}", encoding="utf-8", errors="replace").read() for f in fs]
    toks = [np.asarray(zip_tokens(tok, t, 8192, 0, 0)[0], np.int64) for t in texts]
    G = np.concatenate(toks)
    names = sorted({f[5:-4] for f in fs})                                  # source = the file name without its number
    src = np.concatenate([np.full(len(t), names.index(f[5:-4]), np.int32) for f, t in zip(fs, toks)])
    keep, _ = parse(G.astype(np.int32), S, 64, 192)
    first = np.zeros(len(G), bool); first[1:] = keep[1:] & ~keep[:-1]
    res = G[keep]
    at = np.flatnonzero(first[np.flatnonzero(keep)])
    st = np.insert(res, at, MARKER)
    SRC[id(fs)] = (names, np.insert(src[keep], at, src[keep][at]), {n: sum(len(t.encode("utf-8")) for f, t in zip(fs, texts) if f[5:-4] == n) for n in names})
    segs = [st[a:a + S] for a in range(0, len(st), S)]
    return segs, sum(len(t.encode("utf-8")) for t in texts), len(res), len(at)


def rows(seg):
    n = len(seg)
    T = -(-(S + 1) // 128) * 128
    ids = np.full(T, eos, np.int64); ids[1:n + 1] = seg
    lab = np.full(T, -100, np.int64); lab[:n] = seg
    lab[:n][seg == MARKER] = -100                       # the marker is never coded
    doc = np.zeros(T, np.int32); doc[n + 1:] = 1
    return tuple(torch.from_numpy(x)[None].to(dev) for x in (ids, np.arange(T, dtype=np.int64), doc, lab))


def score(m, segs, per_token=None):
    bits = 0.0
    if per_token is not None:
        per_token.clear()
    with torch.no_grad():
        for seg in segs:
            ids, pos, doc, lab = rows(seg)
            h = m.hidden(ids, pos, m.make_mask(doc, ids.shape[1], pos))[0]
            for c in range(0, len(seg), 2048):
                e = min(c + 2048, len(seg))
                y = lab[0, c:e]; ok = y >= 0
                lg = (h[c:e] @ m.embed[:V].t()).float()
                nll = torch.logsumexp(lg, -1) - lg.gather(1, y.clamp(min=0)[:, None])[:, 0]
                bits += float(nll[ok].double().sum()) / math.log(2)
                if per_token is not None:
                    per_token.append((nll * ok).double().cpu().numpy() / math.log(2))
    return bits


data = {k: stream_of(fs) for k, fs in halves.items()}
cfg = json.load(open(MODEL + "/config.json"))
spec = ",".join(f"{k}={v}" for k, v in cfg["ilogs_qat"].items())
m = Q.load(MODEL, 8 if kind == "lora8" else 0, 8 if kind == "lora8" else 0, dev, attn="fa4")
Q.set_qat(spec)
if kind == "gains":
    params = []
    for mod in m.modules():
        if isinstance(mod, Q.RMSNorm):
            mod.weight = torch.nn.Parameter(mod.weight.data.float(), requires_grad=True)
            params.append(mod.weight)
else:
    params = m.lora_parameters()
res = dict(set=name, adapter=kind, params=sum(p.numel() for p in params), model=MODEL, qat=spec, lr=LR, epochs=EP, S=S,
           split={k: dict(files=len(fs), first=fs[0], last=fs[-1], bytes=data[k][1], residual_tokens=data[k][2], holes=data[k][3], segments=len(data[k][0])) for k, fs in halves.items()},
           note="bpb = LM bits of the GB-dedup residual stream (marker fed, copies not charged) / bytes of the half", bpb={}, pct_vs_untuned={})
pt = []
base = {k: score(m, data[k][0]) for k in ("tune",)}
base["test"] = score(m, data["test"][0], pt)
src0 = by_source(halves["test"], np.concatenate(pt))
res["test_sources"] = dict(bytes=SRC[id(halves["test"])][2], in_tune={n: n in SRC[id(halves["tune"])][0] for n in src0}, bpb_untuned={n: round(b / SRC[id(halves["test"])][2][n], 5) for n, b in src0.items()}, pct_vs_untuned={})
res["bpb"]["untuned"] = {k: round(base[k] / data[k][1], 5) for k in data}
print(res["split"], res["bpb"], flush=True)
opt = torch.optim.Adam(params, lr=LR, betas=(0.9, 0.99))
segs = data["tune"][0]
total = EP * len(segs)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 20) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / total)))))
rng = np.random.default_rng(0)
t0 = time.time()
for ep in range(EP):
    tot = n = 0.0
    for i in rng.permutation(len(segs)):
        ids, pos, doc, lab = rows(segs[i])
        h = m.hidden(ids, pos, m.make_mask(doc, ids.shape[1], pos))
        cnt = int((lab >= 0).sum())
        loss = Q.fused_ce(h, m.embed, lab) / cnt
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        tot += float(loss) * cnt; n += cnt
    b = {"tune": score(m, data["tune"][0]), "test": score(m, data["test"][0], pt)}
    key = f"epoch{ep + 1}"
    res["test_sources"]["pct_vs_untuned"][key] = {n: round(100 * (v / src0[n] - 1), 3) for n, v in by_source(halves["test"], np.concatenate(pt)).items()}
    res["bpb"][key] = {k: round(b[k] / data[k][1], 5) for k in data}
    res["pct_vs_untuned"][key] = {k: round(100 * (b[k] / base[k] - 1), 3) for k in data}
    res["train_bits_per_token_" + key] = round(tot / n / math.log(2), 4)
    res["seconds"] = round(time.time() - t0)
    print(key, res["pct_vs_untuned"][key], res["train_bits_per_token_" + key], res["seconds"], res["test_sources"]["pct_vs_untuned"][key], flush=True)
    json.dump(res, open(out, "w"), indent=1)
