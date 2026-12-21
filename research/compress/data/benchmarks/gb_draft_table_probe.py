"""Per-archive draft table probe (report 01b Table 0b row 15, lever d): would a table of (4-token context -> next token) built
at zip time over the whole archive's residual, shipped in the header, add unzip hits beyond the model and the in-segment
history? Uses the base GB score of gb_fields_score.py (residual tokens, bits, 4K segments). A token counts as already hit when
the model gives it p > 0.5 or the in-segment longest-suffix predictor (orders 4, 2, 1, most recent follower; reset per
segment) proposes it; the table then adds a hit where it proposes the token and neither does. Slot-steps are simulated at
depth 7 (gb_fields_probe.rounds). Header cost: 7 bytes per entry before LZMA (estimated with LZMA on the entries).
Run: .venv/bin/python data/benchmarks/gb_draft_table_probe.py SET
"""
import json, lzma, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
from gb_fields_probe import CACHE, rounds, seglens_of  # noqa: E402


def local_hits(toks, seglens):
    out = np.zeros(len(toks), dtype=bool)
    a = 0
    for L in seglens.tolist():
        tabs = [{}, {}, {}]
        t = toks[a:a + L].tolist()
        for i in range(L):
            p = None
            for o, tb in zip((4, 2, 1), tabs):
                if i >= o and tuple(t[i - o:i]) in tb:
                    p = tb[tuple(t[i - o:i])]; break
            out[a + i] = p == t[i]
            for o, tb in zip((4, 2, 1), tabs):
                if i >= o:
                    tb[tuple(t[i - o:i])] = t[i]
        a += L
    return out


def main(gset, mb=64):
    S = np.load(CACHE / f"score_{gset}_{mb}_base.npz")
    bits = S["bits"]
    if "toks" in S:
        toks, sl = S["toks"], S["seglens"]
    else:  # early base scores: residual tokens and 4K cuts from the CPU prep (same parse)
        P = np.load(CACHE / f"{gset}_{mb}_prep.npz"); toks, sl = P["G"][P["keep"]], seglens_of(P)
    model = bits < 1
    loc = local_hits(toks, sl)
    base_hit = model | loc
    starts = np.concatenate([[0], np.cumsum(sl)[:-1]])
    pos_in_seg = np.arange(len(toks)) - np.repeat(starts, sl)
    ok = pos_in_seg >= 4
    ctx = np.stack([toks[np.maximum(np.arange(len(toks)) - k, 0)] for k in (4, 3, 2, 1)], 1).astype(np.int64)
    key = np.array([hash(tuple(r)) for r in ctx[ok].tolist()], dtype=np.int64)
    nxt = toks[ok]
    cnt = defaultdict(Counter)
    for k, n in zip(key.tolist(), nxt.tolist()):
        cnt[k][n] += 1
    res = []
    r0 = rounds(base_hit, sl)
    ent = sorted(((c.most_common(1)[0][1], k, c.most_common(1)[0][0], sum(c.values())) for k, c in cnt.items()), reverse=True)
    for N in (10_000, 50_000, 200_000):
        top = {k: (n, f, tot) for f, k, n, tot in ent[:N] if f >= 4 and f >= 0.6 * tot}
        prop = np.full(len(toks), -1, dtype=np.int64)
        idx = np.flatnonzero(ok)
        for j, k in zip(idx.tolist(), key.tolist()):
            e = top.get(k)
            if e:
                prop[j] = e[0]
        add = (prop == toks) & ~base_hit
        r1 = rounds(base_hit | add, sl)
        raw = b"".join(int(k & 0xFFFFFFFF).to_bytes(4, "little") + int(v[0]).to_bytes(3, "little") for k, v in top.items())
        res.append(dict(set=gset, entries=len(top), added_hit_pct=round(100 * add.mean(), 2), steps_pct=round(100 * (r1 - r0) / r0, 2),
                        table_kb=round(len(lzma.compress(raw)) / 1000, 1), archive_kb=round(float(bits.sum()) / 8000, 1)))
        print(json.dumps(res[-1]), flush=True)
    return res


if __name__ == "__main__":
    main(sys.argv[1])
