"""How small could the GB archive's copy list be with a context-modeled integer coder, and what does per-input framing cost?
CPU only (tokenizer + native dedup parse; no GPU, no model).

Per set, the copies are produced exactly as ilogs/archive/gb.py compress_archive does (hoist 64, the coder's encode_texts on the
Qwen tokenizer with its normalizer removed, one native dedup parse over the chunk with m_far / m_near, segment 32768), and checked
against stats.copies / stats.copy_bytes in data/benchmarks/results/v15_gb/bench.jsonl. Then:

  current : dedup.encode_copies_cols bytes (three varint columns, each raw LZMA2), bits per copy
  adaptive: ideal adaptive arithmetic coding cost, sum of -log2 p with each model updated after its symbol (KT-style counts,
            p = (c + a) / (N + a K) over a known alphabet of K symbols), plus raw bits at 1 bit each: an achievable cost (an
            arithmetic coder adds about 2 bytes per stream), not a static entropy. Values are bucketed as
            bucket(v, m) = v exactly when v < 2^(m+1), else (bit length b, the m bits after the leading 1) + (b - 1 - m) raw bits.
            Fields in decode order: gap (tokens since the previous copy end), distance (i - j), length (L - m_far, or L - m_near
            when the source is near: decodable, the decoder knows the residual map of earlier copies).
  framing : per input bytes in the archive (varint full count, varint body length) and in the body (varint residual count,
            hoist byte, frame2 field, per-segment varints, encoder termination); exact where the format fixes the size,
            estimated (from the archive's bits per residual token) where it needs the model's coded bit lengths.

Writes / updates data/benchmarks/results/v15_gb/copy_entropy.json (one key per set).
Run: .venv/bin/python data/benchmarks/copy_entropy.py SET[:MB] ...   (default MB 64; heldout sets are smaller, i.e. all of them)
"""
import json, math, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as GP  # noqa: E402
from ilogs.archive import gb as gb_archive
from ilogs.archive import dedup as dedup_mod
from ilogs.archive import hoist as hoist_mod  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402
from ilogs.engine.vllm_coder import _varint  # noqa: E402

M_FAR, M_NEAR = 64, 192
VER = "ilogs-gpu-v15.3"
OUT = ROOT / "data/benchmarks/results/v15_gb/copy_entropy.json"
BENCH = ROOT / "data/benchmarks/results/v15_gb/bench.jsonl"
MARKER = 151669
ALPHAS = (0.5, 0.05)


def tok_coder():
    """An EngineCoder shell with only the tokenizer (as EngineCoder.__init__ sets it up) and the format settings: no model."""
    from transformers import AutoTokenizer
    V = versions.VERSIONS[VER]
    c = EngineCoder.__new__(EngineCoder)
    c.tok = AutoTokenizer.from_pretrained(V["model"])
    fast = getattr(c.tok, "_tokenizer", None)
    if fast is not None and fast.normalizer is not None and os.environ.get("ILOGS_TOK_NORM", "0") != "1":
        fast.normalizer = None
    c.segment, c.hoist = V["coder"]["segment"], V["coder"]["hoist"]
    return c


# ------------------------------------------------------------------ adaptive models
class KT:
    """Adaptive count model over a known alphabet of K symbols: p(s) = (c_s + a) / (N + a K), updated after each symbol."""
    __slots__ = ("c", "n", "a", "K")

    def __init__(self, K, a):
        self.c, self.n, self.a, self.K = {}, 0, a, K

    def code(self, s):
        c = self.c.get(s, 0)
        bits = -math.log2((c + self.a) / (self.n + self.a * self.K))
        self.c[s] = c + 1; self.n += 1
        return bits

    def peek(self, s):
        return -math.log2((self.c.get(s, 0) + self.a) / (self.n + self.a * self.K))


class Ctx:
    def __init__(self, K, a):
        self.K, self.a, self.m = K, a, {}

    def get(self, ctx):
        m = self.m.get(ctx)
        if m is None:
            m = self.m[ctx] = KT(self.K, self.a)
        return m


def bucket(v, m):
    """(symbol, raw bits): v exactly below 2^(m+1), else (bit length, m bits after the leading 1) and b - 1 - m raw bits."""
    b = int(v).bit_length()
    if b <= m + 1:
        return v, 0
    return (b, (v >> (b - 1 - m)) - (1 << m)), b - 1 - m


def bucket_K(m):
    return (1 << (m + 1)) + 64 * (1 << m)


def bclass(v):  # coarse context: bit length capped at 24
    return min(int(v).bit_length(), 24)


# ------------------------------------------------------------------ copies as the archive makes them
def near_flags(G_keep, copies, S):
    """near[k]: the C parse's test (dedup.c): the source's first m_far tokens are kept literals inside the residual segment the
    copy starts in (residual index >= (r // S) * S, r = residual tokens before the copy). Positions >= i were not parsed yet (-1)."""
    ridx = np.where(G_keep, np.cumsum(G_keep) - 1, -1).astype(np.int64)
    r_before = np.cumsum(G_keep)  # r_before[p] = kept tokens in [0, p]
    out = np.zeros(len(copies), dtype=bool)
    for k, (i, j, L) in enumerate(copies.tolist()):
        r = int(r_before[i - 1]) if i > 0 else 0
        seg0 = (r // S) * S
        if j + M_FAR > i:
            continue
        out[k] = ridx[j:j + M_FAR].min() >= seg0
    return out


def schemes(copies, near, a):
    """{field: {variant: bits}} plus rep / source-continue statistics."""
    i_, j_, L_ = copies[:, 0].tolist(), copies[:, 1].tolist(), copies[:, 2].tolist()
    n = len(i_)
    res = {"gap": {}, "dist": {}, "len": {}}
    gaps, dists, srcd, repcat = [], [], [], []
    prev_end, pj_end = 0, 0
    mru = []
    hits = {1: 0, 4: 0, 16: 0}
    for k in range(n):
        i, j, L = i_[k], j_[k], L_[k]
        d = i - j
        gaps.append(i - prev_end); dists.append(d); srcd.append(j - pj_end)
        pos = mru.index(d) if d in mru else -1
        for R in hits:
            hits[R] += 0 <= pos < R
        repcat.append(0 if pos == 0 else (1 if 0 < pos < 4 else (2 if 4 <= pos < 16 else 3)))
        if pos >= 0:
            mru.pop(pos)
        mru.insert(0, d); del mru[16:]
        prev_end, pj_end = i + L, j + L
    # gap
    for m in (0, 1, 2, 3):
        for ctxn in ("none", "prev_gap_bucket"):
            mdl, tot, pg = Ctx(bucket_K(m), a), 0.0, 0
            for g in gaps:
                s, raw = bucket(g, m)
                tot += mdl.get(pg if ctxn != "none" else 0).code(s) + raw
                pg = bclass(g)
            res["gap"][f"m{m}/{ctxn}"] = tot
    # distance
    res["dist"]["uniform_log2_i"] = float(sum(math.log2(i) for i in i_))
    for m in (0, 1, 2, 3):
        for ctxn in ("none", "prev_dist_bucket"):
            mdl, tot, pd = Ctx(bucket_K(m), a), 0.0, 0
            for d in dists:
                s, raw = bucket(d, m)
                tot += mdl.get(pd if ctxn != "none" else 0).code(s) + raw
                pd = bclass(d)
            res["dist"][f"abs_m{m}/{ctxn}"] = tot
        # d: source relative to the previous copy's source end (signed)
        mdl, tot = Ctx(2 * bucket_K(m) + 1, a), 0.0
        for v in srcd:
            if v == 0:
                tot += mdl.get(0).code(0)
            else:
                s, raw = bucket(abs(v) - 1, m)
                tot += mdl.get(0).code((v > 0, s)) + raw
        res["dist"][f"rel_m{m}"] = tot
        # a: rep (last 1/4/16 distinct distances, MRU) or new + bucketed distance; c: + rel/abs choice for new ones
        for R in (1, 4, 16):
            for combo in (False, True):
                flag, newabs, newrel, which = Ctx(R + 1, a), Ctx(bucket_K(m), a), Ctx(2 * bucket_K(m) + 1, a), Ctx(2, a)
                mru, tot, pc, pd, pj_end = [], 0.0, 0, 0, 0
                for k in range(n):
                    d, v = dists[k], srcd[k]
                    pos = mru.index(d) if d in mru[:R] else -1
                    sym = pos if pos >= 0 else R
                    tot += flag.get(pc).code(sym)
                    if pos < 0:
                        sa, ra = bucket(d, m)
                        ca = newabs.get(pd).peek(sa) + ra
                        if combo:
                            sr, rr = (0, 0) if v == 0 else (lambda t: ((v > 0, t[0]), t[1]))(bucket(abs(v) - 1, m))
                            cr = newrel.get(0).peek(sr) + rr
                            use_rel = cr < ca
                            tot += which.get(0).code(int(use_rel))
                            if use_rel:
                                tot += newrel.get(0).code(sr) + rr
                            else:
                                tot += newabs.get(pd).code(sa) + ra
                        else:
                            tot += newabs.get(pd).code(sa) + ra
                    if d in mru:
                        mru.remove(d)
                    mru.insert(0, d); del mru[16:]
                    pc = min(sym, 2) if R > 1 else sym
                    pd = bclass(d)
                    pj_end = j_[k] + L_[k]
                res["dist"][f"rep{R}_m{m}" + ("+rel" if combo else "")] = tot
    # length: L - m_near when near else L - m_far
    off = [M_NEAR if nr else M_FAR for nr in near.tolist()]
    if any(L < o for L, o in zip(L_, off)):
        raise AssertionError("a near copy shorter than m_near: near test differs from the parse")
    for m in (0, 1, 2, 3):
        for ctxn in ("none", "near", "near+rep", "near+rep+prev_len"):
            mdl, tot, pl = Ctx(bucket_K(m), a), 0.0, 0
            for k in range(n):
                s, raw = bucket(L_[k] - off[k], m)
                c = 0 if ctxn == "none" else (bool(near[k]),) + ((repcat[k],) if "rep" in ctxn else ()) + ((pl,) if "prev_len" in ctxn else ())
                tot += mdl.get(c).code(s) + raw
                pl = min(bclass(L_[k] - off[k]), 12)
            res["len"][f"m{m}/{ctxn}"] = tot
    stats = dict(rep_hit_rate={str(R): hits[R] / max(n, 1) for R in hits},
                 src_continue_rate=float(np.mean(np.array(srcd) == 0)) if n else 0.0,
                 src_within_64=float(np.mean(np.abs(np.array(srcd)) < 64)) if n else 0.0,
                 gap0_rate=float(np.mean(np.array(gaps) == 0)) if n else 0.0,
                 near_rate=float(near.mean()) if n else 0.0,
                 median=dict(gap=float(np.median(gaps)), dist=float(np.median(dists)), len=float(np.median(L_))) if n else None)
    return res, stats


def col_sizes(copies):
    c = copies
    i, j, L = c[:, 0], c[:, 1], c[:, 2]
    gap = i - np.concatenate([[0], i[:-1] + L[:-1]])
    out = {}
    for name, col in (("gap", gap), ("dist", i - j), ("len", L)):
        b = bytearray()
        for v in col.tolist():
            dedup_mod._put(v, b)
        out[name] = dict(varint_bytes=len(b), lzma_bytes=len(dedup_mod._lz(b)))
    return out


# ------------------------------------------------------------------ framing
def vlen(v):
    return len(_varint(int(v)))


def framing(c, counts, keep, offs, bpt, marker):
    """Per-input framing bytes (archive + body) for one archive, with segment bit lengths estimated as bpt * tokens."""
    mk = gb_archive.markers(keep, offs) if marker else None
    tot = dict(arch_count_varint=0, arch_bodylen_varint=0, body_rescount_varint=0, hoist_byte=0, frame2=0, seg_len_varints=0,
               seg_bitlen_varints=0, encoder_termination_est=0.0, segments=0)
    for k in range(len(counts)):
        n_res = int(keep[offs[k]:offs[k + 1]].sum())
        if marker:
            cuts = c._mk_cuts(n_res, np.asarray(mk[k], dtype=np.int64))
        else:
            cuts = list(range(0, n_res, c.segment)) + [n_res]
        segl = [b - a for a, b in zip(cuts[:-1], cuts[1:])]
        bits = [max(1, round(bpt * s)) for s in segl]
        seg_bytes = sum((b + 7) // 8 for b in bits)
        f_bitlen = sum(vlen(b) for b in bits)  # 8 * len(data) + padding == the coded bit count
        f_seglen = sum(vlen(s) for s in segl) if marker else 0
        f2 = 1 if marker else vlen(n_res + 1)
        body = vlen(n_res) + 1 + f2 + f_seglen + f_bitlen + seg_bytes
        tot["arch_count_varint"] += vlen(counts[k]); tot["arch_bodylen_varint"] += vlen(body)
        tot["body_rescount_varint"] += vlen(n_res); tot["hoist_byte"] += 1; tot["frame2"] += f2
        tot["seg_len_varints"] += f_seglen; tot["seg_bitlen_varints"] += f_bitlen; tot["segments"] += len(segl)
        tot["encoder_termination_est"] += len(segl) * (1 + 3.5) / 8  # 1 termination bit + the left padding to a byte (mean 3.5)
    exact = sum(v for kk, v in tot.items() if kk in ("arch_count_varint", "body_rescount_varint", "hoist_byte", "frame2", "seg_len_varints"))
    tot["exact_bytes"] = exact
    tot["estimated_bytes"] = tot["arch_bodylen_varint"] + tot["seg_bitlen_varints"] + tot["encoder_termination_est"]
    tot["total_bytes"] = exact + tot["estimated_bytes"]
    tot["per_input_bytes"] = tot["total_bytes"] / max(len(counts), 1)
    return tot


def bench_rows(gset, mb):
    rows = [json.loads(l) for l in open(BENCH)]
    # arms whose copies are the plain 64/192 parse (marker and vocab mask do not change the copies; /bits and /keep select copies)
    plain = {"gb64/192", "gb64/192/marker", "gb64/192/nomask", "gb64/192/marker/nomask"}
    return [r for r in rows if r["set"] == gset and r["mb"] == mb and r["arm"].split(" [")[0] in plain]


def pick_archive(rows):
    """The archive the user asked for: v15.3 (the [v15b] tag) with marker, else v14.1 gb64/192 (latest job)."""
    for r in reversed(rows):
        if r["arm"] == "gb64/192/marker [v15b]" or (r.get("version") == "ilogs-gpu-v15.3" and r["arm"] == "gb64/192/marker"):
            return r, True
    for r in reversed(rows):
        if r["arm"] == "gb64/192" and r["version"] == "ilogs-gpu-v14.1":
            return r, False
    return None, False


def run(gset, mb):
    t0 = time.time()
    c = tok_coder()
    texts = [d.decode("utf-8", "replace") for d in GP.docs(gset, int(mb * (1 << 20)))]
    nbytes = sum(len(t.encode()) for t in texts)
    hs = [hoist_mod.hoist(x, c.hoist) for x in texts]
    ids = c.encode_texts([o for o, _ in hs])
    counts = np.array([len(x) for x in ids], dtype=np.int64)
    offs = np.concatenate([[0], np.cumsum(counts)])
    G = np.fromiter((v for x in ids for v in x), dtype=np.int32, count=int(offs[-1]))
    del ids, hs
    t_tok = time.time() - t0
    keep, copies = gb_archive.parse(G, c.segment, M_FAR, M_NEAR)
    cb = dedup_mod.encode_copies_cols(copies)
    rows = bench_rows(gset, mb)
    ref = rows[-1]["stats"] if rows else None
    check = dict(bench_copies=ref and ref["copies"], bench_copy_bytes=ref and ref["copy_bytes"], bench_tokens=ref and ref["tokens"],
                 bench_residual=ref and ref["residual"])
    if ref:
        assert ref["copies"] == len(copies) and ref["copy_bytes"] == len(cb) and ref["tokens"] == len(G) and ref["residual"] == int(keep.sum()), (check, len(copies), len(cb))
    n = len(copies)
    near = near_flags(keep, copies, c.segment)
    out = dict(set=gset, mb=mb, bytes=nbytes, inputs=len(texts), tokens=int(len(G)), residual=int(keep.sum()), copies=n,
               copied_tokens=int(copies[:, 2].sum()) if n else 0, check_against_bench=check, tokenize_parse_s=round(t_tok, 1),
               current=dict(copy_bytes=len(cb), bits_per_copy=8 * len(cb) / max(n, 1), columns=col_sizes(copies) if n else None))
    by_a = {}
    for a in ALPHAS:
        sc, st = schemes(copies, near, a)
        best = {f: min(v.items(), key=lambda kv: kv[1]) for f, v in sc.items()}
        rep_only = {f: min(((k, v) for k, v in sc[f].items() if f != "dist" or (k.startswith("rep") and "+rel" not in k)), key=lambda kv: kv[1]) for f in sc}
        tb = sum(v for _, v in best.values())
        by_a[str(a)] = dict(fields_bits_per_copy={f: {k: v / n for k, v in sorted(d.items(), key=lambda kv: kv[1])} for f, d in sc.items()},
                            best={f: dict(variant=k, bits_per_copy=v / n) for f, (k, v) in best.items()},
                            best_total_bits_per_copy=tb / n,
                            best_total_bytes=math.ceil(tb / 8) + 2 * 3 + vlen(n),  # + range coder termination (~2 bytes per stream, 3 streams) + count
                            rep_only_best_total_bits_per_copy=sum(v for _, v in rep_only.values()) / n)
        out["rep_stats"] = st
    out["adaptive"] = by_a
    ba = min(by_a, key=lambda a: by_a[a]["best_total_bytes"])
    best_bytes = by_a[ba]["best_total_bytes"]
    out["best"] = dict(alpha=float(ba), bytes=best_bytes, bits_per_copy=by_a[ba]["best_total_bits_per_copy"],
                       saving_bytes=len(cb) - best_bytes, saving_frac_of_copy_bytes=1 - best_bytes / len(cb))
    # archive and framing
    arch, marker = pick_archive(rows)
    if arch:
        ab = arch["out_bytes"]
        mbytes = arch["stats"].get("mask_bytes") or 0
        hdr = 4 + 1 + 8 + 1 + ((vlen(mbytes) + mbytes) if arch["stats"].get("present_ids") is not None else 0) + (vlen(MARKER) if marker else 0) \
            + vlen(M_FAR) + vlen(M_NEAR) + vlen(len(texts)) + vlen(len(cb))
        bpt = 8 * (ab - len(cb) - hdr) / max(int(keep.sum()), 1)
        fr = framing(c, counts.tolist(), keep, offs, bpt, marker)
        fr_other = framing(c, counts.tolist(), keep, offs, bpt, not marker)
        new = ab - len(cb) + best_bytes
        out["archive"] = dict(row=dict(arm=arch["arm"], version=arch["version"], job=arch.get("job"), out_bytes=ab, ratio=arch["ratio"]),
                              marker=marker, header_bytes_excl_copies=hdr, est_bits_per_residual_token=bpt,
                              copy_share=len(cb) / ab, ratio_with_best_copy_coder=nbytes / new, ratio_change_frac=ab / new - 1,
                              framing=fr, framing_share=fr["total_bytes"] / ab,
                              framing_other_marker_setting=dict(marker=not marker, total_bytes=fr_other["total_bytes"], share=fr_other["total_bytes"] / ab))
    return out


if __name__ == "__main__":
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for arg in sys.argv[1:]:
        gset, _, mb = arg.partition(":")
        mb = float(mb or 64)
        r = run(gset, mb)
        key = gset if mb == 64 else f"{gset}:{mb:g}"
        res[key] = r
        b = r["best"]
        print(json.dumps(dict(set=key, copies=r["copies"], cur_bytes=r["current"]["copy_bytes"], cur_bpc=round(r["current"]["bits_per_copy"], 2),
                              best_bytes=b["bytes"], best_bpc=round(b["bits_per_copy"], 2), rep=r["rep_stats"]["rep_hit_rate"],
                              archive=r.get("archive", {}).get("ratio_change_frac"), framing=r.get("archive", {}).get("framing_share"))), flush=True)
        OUT.write_text(json.dumps(res, indent=1))
