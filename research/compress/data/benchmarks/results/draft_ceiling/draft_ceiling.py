"""Draft ceiling for speculative unzip of v15b (ilogs-gpu-v15.3) GB streams: how many tokens per step could a better drafter give?

Data: the held-out engine sets (agent, syslog), alternate-file split, test half (files[1::2]), coded as the GB stream
(archive_gains.stream_of_texts: hoist, GB dedup parse over the whole half with segment S, marker 151669 fed at each hole,
not coded), cut into segments of S = 8192 or 32768 stream tokens, each scored from an EOS start (v16_gains_sweep.int_bits).

Two stages:
  gpu <set> <S>   int model (engine_intv3.IntV3Fast on the int-v3 v15b file) over every segment: per stream position the
                  argmax of the int logits, p_max = (hi - lo) / 2^30 of the argmax token in the int CDF, and the bits of
                  the true token. Writes /data20/chandan.singh/runs/draft_ceiling/<set>_<S>.npz (token ids, no text).
  sim [out.json]  CPU, from the npz files. Coded positions = stream positions whose target is not the marker.
     top-1        argmax == true token; p_max >= 0.9 share and its accuracy.
     oracle       draft = the model's own argmax chain. While the chain matches, the model's input equals the truth, so
                  draft j is accepted iff top-1 holds at that position: accepted = run of correct positions from the
                  step's first position, capped at D.  oracle_p90 = the same chain cut at the first p_max < 0.9.
     n-gram       Python re-implementation of gpu_draft.GpuDrafter / vllm_coder._NgramDrafter: orders 32, 16, 8, 4, 2, 1,
                  longest first; the window's most recent occurrence in any segment's decoded tokens (batch scope, one
                  shared table); draft = the D tokens that followed it, cut at that segment's decoded length. Exact
                  dict keyed by a 64-bit polynomial hash (the GPU's direct-mapped 2^20-slot table also loses entries
                  to collisions, so this is an upper bound for it). Decoded logs hold coded tokens only (no markers).
     stepping     all segments of a set decode in lockstep (all fit in the engine's slots: 251-711 segments vs a cap of
                  >= 1,766 at spec 7). Per step and segment at coded index i: drafts proposed, accepted = matching prefix,
                  tokens = accepted + 1. As engine_coder._graph_spec: when a hole precedes i, one row is the marker, so
                  D - 1 drafts; no draft is taken for a token at or past the next hole (at most h - 1 - i drafts, h = the
                  coded index after the next hole).  tokens/step = coded tokens / steps.
     teacher-forced n-gram: every segment advances one token per step and drafts its next token from the true history
                  (same table rule): coverage (a draft exists), accuracy over all coded positions, and the overlap with
                  the model's top-1.
first_segments: the same on the first 128 x 8192 / S segments alone (the subset of research/compress/ilogs_research/finetune/draft_eval_v15b.py).
Run: sbatch slurm_scripts/il02_draft_ceiling.sbatch; then python draft_ceiling.py sim
"""
import cProfile  # noqa: F401  (first: data/agent_logs has a profile.py that would shadow the stdlib one)
import json, os, sys, time

import numpy as np

RUN = "/data20/chandan.singh/runs/draft_ceiling"
INT = "/data20/chandan.singh/models/ilogs-int-v3-v15b-l20h-full/model.safetensors"
MARKER = 151669
ORDERS = (32, 16, 8, 4, 2, 1)
SPECS = (3, 5, 7)
HERE = os.path.dirname(os.path.abspath(__file__))


def gpu(name, S):
    import torch
    from ilogs_research.finetune import qwen3  # noqa: F401  (before prepare, see archive_gains.Tuner)
    from ilogs_research.finetune import prepare as P
    from ilogs_research.finetune import archive_gains as AG
    from ilogs.engine.intv2 import tiles_for
    from ilogs.engine.intv3 import IntV3Fast
    root = f"/data20/chandan.singh/data/heldout_engine/{name}"
    files = sorted(f for f in os.listdir(root) if f.endswith(".txt"))[1::2]
    texts = [open(f"{root}/{f}", encoding="utf-8", errors="replace").read() for f in files]
    meta = json.loads(AG.load_int(INT)[1]["ilogs"])
    tok = P.tokenizer(meta["source"])
    st, nbytes, info = AG.stream_of_texts(tok, texts, S)
    segs = AG.segments(st, S)
    m = IntV3Fast(INT, 1, S + 8)
    out = dict(y=[], am=[], pmax=[], bits=[], seg=[])
    t0 = time.time()
    for si, seg in enumerate(segs):
        n = len(seg)
        ids = torch.from_numpy(np.concatenate([[tok.eos_token_id], seg])).cuda()
        X = torch.empty(n, 1024, dtype=torch.int64, device="cuda")
        for a in range(0, n, 2048):
            k = min(2048, n - a)
            rs, rp, tl_ = tiles_for([0], [a], [k], 16)
            X[a:a + k] = m.forward_rows(ids[a:a + k], rs, rp, tl_, 16)
        y = ids[1:]
        ok = y != MARKER
        am = torch.empty(n, dtype=torch.int64, device="cuda"); pm = torch.empty(n, dtype=torch.float64, device="cuda")
        b = torch.empty(n, dtype=torch.float64, device="cuda")
        for a in range(0, n, 512):
            lg = m.head_logits(X[a:a + 512]).to(torch.int64)
            am[a:a + 512] = lg.argmax(1)
            lo, hi = m.bounds(lg, am[a:a + 512])
            pm[a:a + 512] = (hi - lo).double() / 2 ** 30
            lo, hi = m.bounds(lg, torch.where(ok[a:a + 512], y[a:a + 512], 0))
            b[a:a + 512] = -(torch.log2((hi - lo).double()) - 30) * ok[a:a + 512]
        out["y"].append(seg.astype(np.int32)); out["am"].append(am.cpu().numpy().astype(np.int32))
        out["pmax"].append(pm.cpu().numpy().astype(np.float32)); out["bits"].append(b.cpu().numpy().astype(np.float32))
        out["seg"].append(np.full(n, si, np.int32))
    sec = time.time() - t0
    np.savez(f"{RUN}/{name}_{S}.npz", **{k: np.concatenate(v) for k, v in out.items()},
             info=json.dumps(dict(set=name, S=S, files=len(files), bytes=nbytes, segments=len(segs), seconds=round(sec, 1),
                                  **{k: v for k, v in info.items() if k not in ("src", "names")})))
    print(name, S, "segments", len(segs), "bpb", round(float(np.concatenate(out["bits"]).sum()) / nbytes, 6), f"{sec:.0f}s", flush=True)


# ------------------------------------------------------------------ CPU simulation
def wkeys(t):
    """{order: uint64 [n + 1] key of the window t[i - m, i) (valid for i >= m)} (polynomial hash mod 2^64, order in the key)."""
    B = np.uint64(1000003)
    n = len(t)
    with np.errstate(over="ignore"):
        Binv = np.uint64(pow(1000003, -1, 1 << 64))
        pw = np.cumprod(np.full(n + 1, B, np.uint64)); pw = np.concatenate([[np.uint64(1)], pw[:-1]])  # B^i
        pinv = np.cumprod(np.full(n + 1, Binv, np.uint64)); pinv = np.concatenate([[np.uint64(1)], pinv[:-1]])
        G = np.concatenate([[np.uint64(0)], np.cumsum((t.astype(np.uint64) + np.uint64(1)) * pinv[1:n + 1], dtype=np.uint64)])
        out = {}
        for m in ORDERS:
            k = np.zeros(n + 1, np.uint64)
            if n >= m:
                k[m:] = (G[m:] - G[:n + 1 - m]) * pw[m:] + np.uint64(m) * np.uint64(0x9E3779B97F4A7C15)
            out[m] = k.tolist()
    return out


class Streams:
    """Coded tokens of each segment, hole flags, window keys, and the next-hole index."""

    def __init__(self, y, seg):
        self.tok, self.hole, self.nexth, self.keys = [], [], [], []
        for s in range(seg.max() + 1):
            ys = y[seg == s]
            code = ys != MARKER
            t = ys[code].astype(np.int64)
            hole = np.zeros(len(t), bool)
            prev_mk = np.concatenate([[False], ys[:-1] == MARKER])[code]
            hole[:] = prev_mk
            idx = np.flatnonzero(hole)
            nh = np.full(len(t), len(t) + 1, np.int64)  # coded index after the next hole strictly after i (none: n + 1)
            j = np.searchsorted(idx, np.arange(len(t)), side="right")
            has = j < len(idx); nh[has] = idx[j[has]]
            self.tok.append(t.tolist()); self.hole.append(hole.tolist()); self.nexth.append(nh.tolist())
            self.keys.append(wkeys(t))


def ngram_step(S, D):
    """Lockstep speculative decode with the n-gram drafter; -> dict (tokens/step, accept rate)."""
    tabs = {m: {} for m in ORDERS}
    ns = len(S.tok)
    pos = [0] * ns; done = [0] * ns
    steps = toks = prop = acc_tot = 0
    live = list(range(ns))
    while live:
        nxt = []
        for s in live:
            t, keys, i = S.tok[s], S.keys[s], pos[s]
            for m in ORDERS:  # insert windows ending at q - 1 -> q for q in [max(done, m), i)
                km, tb = keys[m], tabs[m]
                for q in range(max(done[s], m), i):
                    tb[km[q]] = (s, q)
            done[s] = i
            d = S.hole[s][i]
            Deff = D - int(d)
            lim = min(Deff, S.nexth[s][i] - 1 - i, len(t) - 1 - i)
            dr = None
            for m in ORDERS:
                if m <= i:
                    hit = tabs[m].get(keys[m][i])
                    if hit is not None:
                        src, q = hit
                        L = min(pos[src] - q, Deff)
                        if L > 0:
                            dr = S.tok[src][q:q + L]
                            break
            a = 0
            if dr:
                prop += len(dr)
                for j in range(min(len(dr), max(lim, 0))):
                    if dr[j] == t[i + j]:
                        a += 1
                    else:
                        break
            acc_tot += a
            adv = a + 1
            pos[s] = i + adv; toks += adv; steps += 1
            if pos[s] < len(t):
                nxt.append(s)
        live = nxt
    return dict(tokens_per_step=toks / steps, accepted_per_step=acc_tot / steps, drafted_per_step=prop / steps,
                accept_rate=acc_tot / max(prop, 1), steps=steps)


def oracle_step(S, ok_list, D):
    """Stepping with drafts accepted while ok (per coded position) holds."""
    steps = toks = 0
    for s in range(len(S.tok)):
        ok, hole, nh = ok_list[s], S.hole[s], S.nexth[s]
        n = len(ok)
        run = np.zeros(n + 1, np.int64)  # run[i] = consecutive ok from i
        for i in range(n - 1, -1, -1):
            run[i] = run[i + 1] + 1 if ok[i] else 0
        i = 0
        while i < n:
            lim = min(D - int(hole[i]), nh[i] - 1 - i, n - 1 - i)
            a = min(int(run[i]), max(lim, 0))
            i += a + 1; toks += a + 1; steps += 1
    return toks / steps


def ngram_tf(S):
    """Teacher-forced n-gram next-token proposal per coded position (lockstep, one token per step): has / correct arrays."""
    tabs = {m: {} for m in ORDERS}
    ns = len(S.tok)
    has = [np.zeros(len(t), bool) for t in S.tok]; cor = [np.zeros(len(t), bool) for t in S.tok]
    L = max(len(t) for t in S.tok)
    for i in range(L):
        for s in range(ns):
            t = S.tok[s]
            if i >= len(t):
                continue
            keys = S.keys[s]
            if i >= 1:
                for m in ORDERS:
                    if i - 1 >= m:
                        tabs[m][keys[m][i - 1]] = (s, i - 1)
            for m in ORDERS:
                if m <= i:
                    hit = tabs[m].get(keys[m][i])
                    if hit is not None:
                        src, q = hit
                        if q < min(i, len(S.tok[src])):
                            has[s][i] = True; cor[s][i] = S.tok[src][q] == t[i]
                            break
    return has, cor


def sim(out):
    res = {}
    for name in ("agent", "syslog"):
        for S_ in (8192, 16384, 32768):
            f = f"{RUN}/{name}_{S_}.npz"
            if not os.path.exists(f):
                continue
            z = np.load(f)
            info = json.loads(str(z["info"]))
            y, am, pm, seg = z["y"], z["am"], z["pmax"], z["seg"]
            code = y != MARKER
            c = (am == y)[code]; p = pm[code]
            S = Streams(y, seg)
            segc = seg[code]
            okc = [c[segc == s] for s in range(len(S.tok))]
            okg = [(c & (p >= 0.9))[segc == s] for s in range(len(S.tok))]
            t0 = time.time()
            has, cor = ngram_tf(S)
            has, cor = np.concatenate(has), np.concatenate(cor)
            r = dict(info, coded_tokens=int(code.sum()), bpb=round(float(z["bits"].sum()) / info["bytes"], 6),
                     top1=round(float(c.mean()), 4), p90_share=round(float((p >= 0.9).mean()), 4),
                     p90_acc=round(float(c[p >= 0.9].mean()), 4), p50_share=round(float((p >= 0.5).mean()), 4),
                     p50_acc=round(float(c[p >= 0.5].mean()), 4),
                     ngram_tf=dict(coverage=round(float(has.mean()), 4), acc_all=round(float(cor.mean()), 4),
                                   acc_when_drafted=round(float(cor[has].mean()), 4),
                                   ngram_ok_model_wrong=round(float((cor & ~c).mean()), 4),
                                   model_ok_ngram_wrong=round(float((c & ~cor).mean()), 4), either=round(float((c | cor).mean()), 4)),
                     oracle={}, oracle_p90={}, ngram={})
            for D in SPECS:
                r["oracle"][D] = round(oracle_step(S, okc, D), 4)
                r["oracle_p90"][D] = round(oracle_step(S, okg, D), 4)
                g = ngram_step(S, D)
                r["ngram"][D] = {k: round(v, 4) if isinstance(v, float) else v for k, v in g.items()}
            nsub = 128 * 8192 // S_  # the draft head eval's subset (draft_eval_v15b --segs 128): first segments only, run alone
            sub = seg < nsub
            Ss = Streams(y[sub], seg[sub])
            cs = c[segc < nsub]
            r["first_segments"] = dict(segments=nsub, top1=round(float(cs.mean()), 4),
                                       oracle={D: round(oracle_step(Ss, okc[:nsub], D), 4) for D in SPECS},
                                       ngram={D: round(ngram_step(Ss, D)["tokens_per_step"], 4) for D in SPECS})
            r["sim_seconds"] = round(time.time() - t0, 1)
            res[f"{name}_{S_}"] = r
            print(name, S_, {k: r[k] for k in ("top1", "p90_share", "p90_acc")}, r["ngram_tf"], r["oracle"], r["oracle_p90"],
                  {D: r["ngram"][D]["tokens_per_step"] for D in SPECS}, flush=True)
    json.dump(dict(model=INT, split="alternate files, test half files[1::2]", doc=__doc__.split("Run:")[0], results=res),
              open(out, "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "gpu":
        gpu(sys.argv[2], int(sys.argv[3]))
    else:
        sim(sys.argv[2] if len(sys.argv) > 2 else f"{HERE}/draft_ceiling.json")
