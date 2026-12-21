"""traffic-cuts check on CPU (report 01b, v4): does placing segment cuts by predicted unzip time beat eq-rounds?

For each part of the 1 MB benchmark (minified, Qwen3 tokens) and segment length, cut sets are simulated with the C drafter
(ilogs/native/draft.c simulate, lockstep speculative unzip with k = 8, the drafter of spec8) and scored with the step-cost
model of report 01b Sec. 1:
    T = c0 * steps + c1 * rounds + kappa * traffic,   steps = max(slowest segment's rounds, traffic / cap)
traffic: the context tokens read, summed over every round of every segment (a round reads its segment's KV so far);
cap: KV cache capacity in tokens (650k at gpu_memory_utilization 0.92), so a step can read at most cap context tokens.
Cut sets: uniform; eq-rounds (vllm_coder._n3_cuts: equal simulated rounds, (1 + n3) times the segments); equal-traffic
(the same greedy with each segment's own traffic as the cost, same segment count). Also eq-rounds for several n3.
Writes data/benchmarks/results/traffic_cuts/<part>.json.
Run: .venv/bin/python data/benchmarks/traffic_cuts_sim.py
"""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
from long_bench import inputs  # noqa: E402
from ilogs import _native  # noqa: E402
from ilogs_research.minify import minify_exact  # noqa: E402
from ilogs.engine import vllm_coder as vc  # noqa: E402

OUT = ROOT / "data/benchmarks/results/traffic_cuts"
TOK_CACHE = Path("/data20/chandan.singh/runs/ilogs_tokens")
MODEL = next(Path("/data20/chandan.singh/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots").iterdir())
C0, C1, KAPPA, CAP = 1.9e-3, 10e-6, 114688 / 3.2e12, 650_000
ORDERS = np.array(vc._NgramDrafter.ORDERS, dtype=np.int32)


def tokens(part):
    f = TOK_CACHE / f"{part}_1m_min.npz"
    if f.exists():
        z = np.load(f)
        return [z[k] for k in sorted(z.files, key=int)]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    out = [np.array(tok.encode(minify_exact(v)[0].decode("utf-8"), add_special_tokens=False), dtype=np.int32)
           for v in inputs(part, "1m").values()]
    TOK_CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, **{str(i): t for i, t in enumerate(out)})
    return out


def simulate(tl, cuts, k=8):
    allt = np.concatenate(tl).astype(np.int32)
    offs = np.concatenate([[0], np.cumsum([len(t) for t in tl])]).astype(np.int64)
    starts = np.array([offs[i] + a for i, c in enumerate(cuts) for a in c[:-1]] + [offs[-1]], dtype=np.int64)
    r = np.zeros(len(starts) - 1, dtype=np.int32); m = np.zeros(len(allt), dtype=np.uint8)
    steps = _native.simulate(allt, starts, k, ORDERS, r, m)
    pos = np.arange(len(allt), dtype=np.int64)
    seg_start = np.repeat(starts[:-1], np.diff(starts))
    traffic = int(((pos - seg_start) * m).sum())
    T = C0 * max(steps, traffic / CAP) + C1 * int(r.sum()) + KAPPA * traffic
    return dict(segments=len(starts) - 1, steps=int(steps), rounds=int(r.sum()), traffic=traffic, pred_s=T), m


def score(tl, cuts, spec):
    if spec:
        return simulate(tl, cuts)[0]
    starts = [(a, b) for c in cuts for a, b in zip(c[:-1], c[1:])]  # plain: every token is a round
    traffic = sum((b - a) * (b - a - 1) // 2 for a, b in starts)
    steps, rounds = max(b - a for a, b in starts), sum(b - a for a, b in starts)
    return dict(segments=len(starts), steps=steps, rounds=rounds, traffic=traffic,
                pred_s=C0 * max(steps, traffic / CAP) + C1 * rounds + KAPPA * traffic)


def greedy_cost(tl, marks, segment, target, kind):
    """Greedy cuts at threshold tau on each segment's cost (rounds or traffic), tau bisected to `target` segments."""
    offs = np.concatenate([[0], np.cumsum([len(t) for t in tl])])
    per = []
    for i, t in enumerate(tl):
        m = marks[offs[i]:offs[i + 1]].astype(np.int64)
        A = np.concatenate([[0], np.cumsum(m)]); B = np.concatenate([[0], np.cumsum(m * np.arange(len(m)))])
        per.append((A, B, len(m)))

    def cut(tau):
        out = []
        for A, B, n in per:
            b, a = [0], 0
            while a < n:
                lo, hi = a + 1, min(a + segment, n)  # largest e in [a+1, hi] with cost(a, e) <= tau
                if kind == "rounds":
                    f = lambda e: A[e] - A[a]  # noqa: E731
                else:
                    f = lambda e: (B[e] - B[a]) - a * (A[e] - A[a])  # noqa: E731
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if f(mid) <= tau:
                        lo = mid
                    else:
                        hi = mid - 1
                a = lo
                b.append(a)
            out.append(b)
        return out
    lo, hi = 0.0, float(max(per[i][1][-1] for i in range(len(per))) * segment + 1)
    for _ in range(60):
        mid = (lo + hi) / 2
        if sum(len(b) - 1 for b in cut(mid)) <= target:
            hi = mid
        else:
            lo = mid
    return cut(hi)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for part in ("pairlogs", "enwik8"):
        tl = tokens(part)
        lens = [len(t) for t in tl]
        res = {"part": part, "tokens": int(sum(lens)), "model": dict(c0=C0, c1=C1, kappa=KAPPA, cap=CAP), "rows": []}
        for segment in (2048, 4096, 8192):
            uni = [list(range(0, n, segment)) + [n] for n in lens]
            for spec in (True, False):
                u = score(tl, uni, spec)
                res["rows"].append(dict(segment=segment, spec=spec, cuts="uniform", n3=0, **u))
                if not spec:
                    print(part, segment, "plain uniform", u, flush=True)
                    continue
                _, marks = simulate(tl, uni)
                for n3 in (0.1, 0.25, 0.5, 1.0):
                    me = SimpleNamespace(segment=segment, n3=n3, n3_k=8)
                    eq = vc.VllmCoder._n3_cuts(me, tl)
                    e = score(tl, eq, True)
                    target = e["segments"]
                    res["rows"].append(dict(segment=segment, spec=True, cuts="eq-rounds", n3=n3, used=me.n3_stats["used"], **e))
                    tr = greedy_cost(tl, marks, segment, target, "traffic")
                    t = score(tl, tr, True)
                    res["rows"].append(dict(segment=segment, spec=True, cuts="eq-traffic", n3=n3, **t))
                    print(part, segment, n3, "uniform", round(u["pred_s"], 1), "eq-rounds", round(e["pred_s"], 1), e["segments"],
                          "eq-traffic", round(t["pred_s"], 1), t["segments"], flush=True)
        (OUT / f"{part}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
