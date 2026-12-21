"""Splice-robust training data (v15 item 2): training units with long repeats cut out, as ilogs v15's GB-scale dedup
cuts them before the LM sees the stream (ilogs/archive/gb.py: one dedup parse over the whole chunk, copies of at least
m_far = 64 tokens, m_near = 192 when the source sits in the residual segment the copy starts in).

Opt-in (train.py --splice A|B; default none, which leaves data.make_row and the data cache untouched). For a training unit
(one segment of one document, tokens t) data.make_row calls splice_unit with its context: the tokens before the unit in
its token shard (the end of the same document and the documents before it in that shard, up to CTX tokens: a GB's earlier
inputs are mostly of the same source) and the units placed before it in the same row (the "batch" scope). The rule:
  parse   dedup.dedup over concat(shard context, earlier row units, t) with m_far = m_near = 64 (dedup's greedy parse)
  keep    the copies whose target lies in t, clipped to t; a copy whose source lies inside t (near: the engine's
          residual segment is the unit) needs L >= 192 (M_NEAR), any other L >= 64 (M_FAR)
  select  each kept copy with probability rate (seeded per unit: default_rng([seed, fid, off, n]); deterministic)
  splice  A: the copy's tokens are removed (plain splice);
          B: they are replaced by one MARKER token, an input only: its own label is masked (the engine knows the copy
             positions from the copy list, so the marker is never coded); the token after it is a normal target.
The unit keeps its slot in the row: the freed positions at its end are filled with [EOS] inputs and masked labels, in
the same unit (positions continue), so the row layout, the masks and --one-layout's graph are those of the unspliced row
(causal attention: the filler after the unit's last token changes no prediction).

MARKER = 151669: the first Qwen3 embedding row with no tokenizer entry (rows 151669..151935 are padding of the vocabulary;
the tokenizer has 151,669 ids), so no text tokenizes to it. Every one of the 26 Qwen3 special ids 151643..151668 does occur
in the training shards (<|quad_start|> 5 times, <think> 226,665; results/v15_splice/marker_check.json); check_marker counts
every id >= 151643 in every token shard a data-cache entry reads. Run:
    .venv/bin/python -m ilogs_research.finetune.splice check-marker --cache <data_cache entry .pkl>   (CPU, 32 procs)
    .venv/bin/python -m ilogs_research.finetune.splice stats --cache <entry> [--rows 2000]           (holes per 1K tokens, span lengths)
"""
import argparse, json, pickle
from pathlib import Path

import numpy as np

M_FAR, M_NEAR = 64, 192
CTX = 16384
MARKER = 151669  # no tokenizer entry
LO, HI = 151643, 151936  # Qwen3 special ids and the unused rows


def copies_in(stream, u0, m_far=M_FAR):
    """Copies (i, j, L) of a parse of stream whose target lies at or after u0, clipped to start at u0, filtered by the
    engine's far / near minimum (near: source at or after u0). m_far (train.py --splice-min): the minimum copy length of
    the parse and of a far copy, to follow the GB archive's m_far; a near copy needs max(M_NEAR, m_far)."""
    from ilogs.archive import dedup as DD
    m_near = max(M_NEAR, m_far)
    _, cp = DD.dedup(np.asarray(stream, np.int32), 1 << 30, m_far, m_far)
    out = []
    for i, j, L in cp.tolist():
        if i + L <= u0:
            continue
        if i < u0:
            j, L, i = j + (u0 - i), L - (u0 - i), u0
        if L >= (m_near if j >= u0 else m_far):
            out.append((i - u0, j, L))
    return out


def splice_unit(t, ctx, mode, rate, rng, marker=MARKER, m_far=M_FAR):
    """t: the unit's tokens; ctx: tokens before it (any length). -> (tokens, label mask (False = masked), [hole lengths])."""
    t = np.asarray(t)
    cps = copies_in(np.concatenate([np.asarray(ctx, np.int64), t.astype(np.int64)]) if len(ctx) else t, len(ctx), m_far)
    sel = [c for c in cps if rng.random() < rate]
    if not sel:
        return t, np.ones(len(t), bool), []
    keep = np.ones(len(t), bool)
    starts = np.zeros(len(t), bool)
    for i, _, L in sel:
        keep[i:i + L] = False
        starts[i] = True
    if mode == "A":
        return t[keep], np.ones(int(keep.sum()), bool), [L for _, _, L in sel]
    at = np.cumsum(keep)[starts] - keep[starts]  # B: one marker where each removed run starts (index among the kept tokens)
    out = np.insert(t[keep], at, marker).astype(t.dtype)
    lab = np.insert(np.ones(int(keep.sum()), bool), at, False)
    return out, lab, [L for _, _, L in sel]


def row_tokens(corpus, units, row, spl):
    """[(tokens, label mask, n slot)] of a row's units, spliced (spl = dict(mode, rate, seed, ctx))."""
    out, prev = [], []
    for ui in row:
        fid, off, n = (int(x) for x in units[ui])
        t = np.asarray(corpus.tokens(fid, off, n))
        c0 = max(0, off - spl.get("ctx", CTX))
        shard_ctx = np.asarray(corpus.tokens(fid, c0, off - c0)) if off > c0 else np.zeros(0, t.dtype)
        ctx = np.concatenate([shard_ctx.astype(np.int64)] + [p.astype(np.int64) for p in prev]) if prev else shard_ctx
        rng = np.random.default_rng([spl.get("seed", 0), fid, off, n])
        t2, lab, holes = splice_unit(t, ctx, spl["mode"], spl.get("rate", 1.0), rng, m_far=spl.get("m_far", M_FAR))
        out.append((t2, lab, n, holes))
        prev.append(t)
    return out


def check_marker(a):
    """Counts of the 26 Qwen3 special ids in every token shard a data-cache entry reads."""
    from multiprocessing import Pool
    c = pickle.loads(Path(a.cache).read_bytes())
    files = sorted({f for _, f in c["files"]})
    with Pool(a.procs) as p:
        res = p.map(_count, files, chunksize=1)
    tot = np.sum(res, 0)
    out = dict(cache=a.cache, shards=len(files), tokens=int(sum(r[-1] for r in res)),
               counts_ge_151643={str(LO + i): int(n) for i, n in enumerate(tot[:-2]) if n}, ids_ge_vocab=int(tot[-2]),
               marker=MARKER, marker_count=int(tot[MARKER - LO]))
    print(json.dumps(out, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


def _count(f):
    t = np.memmap(f + ".bin", dtype=np.uint32, mode="r")
    cnt = np.zeros(HI - LO + 2, np.int64)  # ids LO..HI-1, then ids >= HI, then the token count
    for s in range(0, len(t), 1 << 26):
        x = np.asarray(t[s:s + (1 << 26)]).astype(np.int64)
        x = x[x >= LO]
        cnt[:-1] += np.bincount(np.minimum(x - LO, HI - LO), minlength=HI - LO + 1)
    cnt[-1] = len(t)
    return cnt


def stats(a):
    """Holes per 1,000 unit tokens and hole lengths on the first --rows training rows of a data-cache entry."""
    from ilogs_research.finetune.train import FileCorpus
    c = pickle.loads(Path(a.cache).read_bytes())
    corpus = FileCorpus(c["files"], c["counts"])
    units = c["units"]
    rows = [r for _, rs in c["batches"][:a.rows] for r in rs][:a.rows]
    n = rem = 0
    holes = []
    for r in rows:
        for t2, lab, nslot, h in row_tokens(corpus, units, r, dict(mode="A", rate=1.0, seed=0)):
            n += nslot; rem += nslot - len(t2); holes += h
    h = np.asarray(holes)
    out = dict(rows=len(rows), tokens=n, holes=len(h), holes_per_1k=round(1000 * len(h) / n, 3), removed_share=round(rem / n, 4),
               hole_len=dict(p10=int(np.percentile(h, 10)), p50=int(np.median(h)), p90=int(np.percentile(h, 90)), max=int(h.max())) if len(h) else None)
    print(json.dumps(out))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check-marker", "stats"])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--rows", type=int, default=2000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dict(**{"check-marker": check_marker, "stats": stats})[a.cmd](a)


if __name__ == "__main__":
    main()
