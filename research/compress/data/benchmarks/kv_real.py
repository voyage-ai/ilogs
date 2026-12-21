"""KV reads per token with real row lengths (round 3 of the KV-read cuts, ilogs-main 2026-12-09). CPU only.

For heldout_agent / heldout_syslog and S in 8K / 16K / 32K, the GB stream is built as splice_damage.py builds it (documents hoisted
and tokenized, concatenated into G, gb_archive.parse m_far 64 / m_near 192, one marker token per hole) and cut into rows two ways:
  gb    the GB stream cut into S-token rows, as splice_damage segments it (one chunk: every row but the last is full)
  doc   each document's own residual stream cut into S-token rows (row ends at file boundaries, as the per-file engine sets do)
Each row is [EOS] + n tokens; the token at position p (1..n) reads, per layer and KV head, p + 1 positions on a global layer and
min(p + 1, W) + min(4, max(0, p + 1 - W)) on a layer with window W (W keys incl. the query, plus 4 sinks). K + V: x 2; bytes: x 128.
Per config (KV heads per layer: 8, or HEADS), the mean K+V head-positions read per coded token, by layer group: lower-8 windowed (stored 0,2,3,4,5,7,9,10), upper-8
windowed (11,12,13,15-19), globals 1/8, globals 6/14. Writes data/benchmarks/results/v18_kv/kv_real.json and prints a table.
Run: .venv/bin/python data/benchmarks/kv_real.py
"""
import json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs_research.finetune import heldout_eval as H, prepare as P  # noqa: E402
from ilogs_research.finetune.prepare_zip import zip_tokens  # noqa: E402
from ilogs.archive.gb import parse  # noqa: E402

TOK = "/data20/chandan.singh/runs/lp03_ft/v18w2q_heal/merged"
LO8, HI8 = [0, 2, 3, 4, 5, 7, 9, 10], [11, 12, 13, 15, 16, 17, 18, 19]
GROUPS = {"lower8": LO8, "upper8": HI8, "g1_8": [1, 8], "g6_14": [6, 14]}
HK, SINKS = 8, 4


def cfg(over):
    """per-layer windows of v17w (lower 8 at 512, upper 8 at 1024, globals 1,6,8,14 full) with {layers: W} overrides."""
    w = [0] * 20
    for i in LO8:
        w[i] = 512
    for i in HI8:
        w[i] = 1024
    for ids, W in over:
        for i in ids:
            w[i] = W
    return w


CONFIGS = {"v17w": cfg([]), "v18w2": cfg([([1, 8], 8192)]), "v18w2q": cfg([([1, 8], 4096)]),
           "v18w2q_a": cfg([([1, 8], 2048)]), "v18w2q_b": cfg([([1, 8], 4096), (LO8, 256)]),
           "v18w2q_c": cfg([([1, 8], 2048), (LO8, 256)]), "v18w2q_d": cfg([([1, 8], 4096), (HI8, 512)]),
           "v18w3": cfg([([1, 6, 8], 8192)])}
WA, WC = [([1, 8], 2048)], [([1, 8], 2048), (LO8, 256)]
CONFIGS.update({"v18wa": cfg(WA), "v18wc": cfg(WC)})
# round 4 (KV heads on the full globals 6, 14): HEADS {config: per-layer KV heads}; e = 4 heads on 6 and 14, f = 4 heads on 14 + 6 at 8192
HEADS = {}
for b, w in (("v18wa", WA), ("v18wc", WC)):
    CONFIGS[f"{b}_e"], CONFIGS[f"{b}_f"] = cfg(w), cfg(w + [([6], 8192)])
    HEADS[f"{b}_e"] = [4 if i in (6, 14) else HK for i in range(20)]
    HEADS[f"{b}_f"] = [4 if i == 14 else HK for i in range(20)]
# layer drop (v18wd = v18wc without stored layers 3 and 16): DROP {config: stored layers removed}
CONFIGS["v18wd"] = cfg(WC)
DROP = {"v18wd": {3, 16}}
for _w in (4096, 8192):  # mlp_prune.py window arms on v18wc_long (= v18wc windows): global 6 windowed
    CONFIGS[f"v18wc_g6w{_w}"] = cfg(WC + [([6], _w)])
for _w in (1024, 512):  # 8K-shaped heal probes on v18wc_long: globals 1, 8 at _w
    CONFIGS[f"v18wc_g18w{_w}"] = cfg([([1, 8], _w), (LO8, 256)])
CONFIGS["v18wg_kv4g6"] = cfg(WC + [([6], 8192)])  # v18wg (= v18wc_g6w8192) with 4 KV heads on stored 6 (kv_merge --init mean)
HEADS["v18wg_kv4g6"] = [4 if i == 6 else HK for i in range(20)]
for _j in (4, 7, 9, 10, 11, 12, 15, 17):  # layerdrop_probes.py LD_BASE=v18wd single drops (v18wc numbering)
    CONFIGS[f"v18wd_d{_j}"], DROP[f"v18wd_d{_j}"] = cfg(WC), {3, 16, _j}


def reads_per_row(n, W):
    """sum over positions p = 1..n of the positions a token at p reads (W = 0: global)."""
    p1 = np.arange(2, n + 2, dtype=np.int64)  # p + 1
    if not W:
        return int(p1.sum())
    return int((np.minimum(p1, W) + np.minimum(SINKS, np.maximum(0, p1 - W))).sum())


def main():
    tok = P.tokenizer(TOK)
    sets = json.loads(H.SETS.read_text())["sets"]
    out = {}
    for name in ("heldout_agent", "heldout_syslog"):
        texts = [t for _, t in H.read_docs(sets[name]["docs"])]
        docs = [np.asarray(zip_tokens(tok, t, 8192, 0, 0)[0], np.int64) for t in texts]
        G = np.concatenate(docs)
        bounds = np.cumsum([0] + [len(d) for d in docs])
        for S in (8192, 16384, 32768):
            keep, _ = parse(G.astype(np.int32), S, 64, 192)
            first = np.zeros(len(G), bool); first[1:] = keep[1:] & ~keep[:-1]
            stream_len = int(keep.sum() + first.sum())  # residual tokens + one marker per hole
            per_doc = [int(keep[a:b].sum() + first[a:b].sum()) for a, b in zip(bounds[:-1], bounds[1:])]
            rows = {"gb": [min(S, stream_len - a) for a in range(0, stream_len, S)],
                    "doc": [min(S, L - a) for L in per_doc for a in range(0, L, S)]}
            for mode, ns in rows.items():
                ntok = sum(ns)
                r = dict(rows=len(ns), tokens=ntok, mean_row=round(ntok / len(ns), 1), full_rows=sum(n == S for n in ns), configs={})
                for c, w in CONFIGS.items():
                    hk = HEADS.get(c, [HK] * 20)
                    dr = DROP.get(c, set())
                    g = {k: round(2 * sum(hk[i] * reads_per_row(n, w[i]) for i in ids if i not in dr for n in ns) / ntok, 1) for k, ids in GROUPS.items()}
                    g["total"] = round(sum(g.values()), 1)
                    r["configs"][c] = g
                out.setdefault(name, {}).setdefault(str(S), {})[mode] = r
                print(name, S, mode, {k: r[k] for k in ("rows", "mean_row", "full_rows")}, flush=True)
    path = ROOT / "data/benchmarks/results/v18_kv/kv_real.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    for name, d in out.items():
        for S, m in d.items():
            for mode, r in m.items():
                base = r["configs"]["v18w2q"]["total"]
                print(f"{name[8:]:6} {int(S) // 1024:2}K {mode:3} " + "  ".join(
                    f"{c}:{g['total']:.0f}({100 * (g['total'] / base - 1):+.1f}%)" for c, g in r["configs"].items()))


if __name__ == "__main__":
    main()
