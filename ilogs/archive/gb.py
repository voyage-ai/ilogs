"""GB archive (ilogs v15 work, report 01b Sec. 10.5): many inputs (up to about 1 GB) in one container whose header carries
one dedup copy list for the whole chunk, so a long repeat is coded as a copy wherever its source sits in the GB.

Zip: hoist and tokenize every input, concatenate the token streams (G), run one dedup parse over G (copies of at least m_far
tokens, m_near when the source sits in the residual segment the model already sees), then code each input's residual tokens
with the coder exactly as a single input today (per-input dedup off). Unzip: decode every residual segment in one batch,
concatenate, expand the copies over G, split by the stored token counts, detokenize and unhoist. Copies are expanded after
the model has decoded everything, so they add no dependency between segments: sources may sit in any earlier input.

Active-vocabulary mask (version 2): the header lists the token ids that occur in the coded residual (a bitmap over the
vocabulary, packed and LZMA-coded); the int-v3 head gives every other id the lowest logit, so its CDF weight is 0 and the
probability the model put on ids that never occur in the chunk goes to the ones that do (exact: the same integers on any device;
+0.5-0.7% ratio on agent traces and +5.7% on syslog in the 64 MB probe, data/benchmarks/vocab_mask_probe.py).

Layout: b"ILGB" | version | coder fingerprint (8 bytes) | mask flag | [varint len(mask) | mask] | varint m_far | varint m_near | varint n inputs |
varint len(copies) | copies (dedup.encode_copies_cols, global token coordinates) | per input: varint full token count |
varint len(body) | body = the coder's single-input container without its 12-byte magic and fingerprint.

    blob = compress_archive(coder, texts); texts == decompress_archive(coder, blob)
"""
from ilogs import _research  # research options only (ilogs/_research.py)
import os
import time

import numpy as np

from ilogs.procs import can_fork
from ilogs import _native
from ilogs.archive import copy_dp
from ilogs.archive import cpu_par
from ilogs.archive import dedup as dedup_mod
from ilogs.tok import detok as fast_detok
from ilogs.archive import hoist as hoist_mod
from ilogs.archive import unzip_stream
from ilogs.engine.vllm_coder import MAGIC, _read_varint, _varint

TOKSPEC_SKIP = os.environ.get("ILOGS_TOKSPEC_SKIP", "1") == "1"  # default on since v19.7 # [prep speed] zip: no tok_seg speculation when the native tokenizer runs
PARSE_FAST = os.environ.get("ILOGS_PARSE_FAST", "1") == "1"  # default on since v19.7 (falls back to _native when ilogs._dedupf is not built) # [prep speed] zip: ilogs._dedupf copy parse (same copies)
AMAGIC, VERSION = b"ILGB", 2  # 2: active-vocabulary mask in the header


def parse(G, S, m_far, m_near):
    """(keep bool [n], copies int64 [k, 3]): dedup.dedup's parse over the whole chunk, with the keep mask."""
    keep = np.zeros(len(G), dtype=np.uint8)
    cp = np.zeros(3 * (len(G) // m_far + 1), dtype=np.int64)
    fast = None
    if PARSE_FAST:  # [prep speed] the same parse with a compact prefetched table (ilogs/native/dedup_fast.c; same copies)
        try:
            from ilogs import _dedupf as fast
        except ImportError:  # extension not built (python setup.py build_ext --inplace): the original parse
            fast = None
    k = (fast or _native).dedup_parse(G, int(S), int(m_far), int(m_near), keep, cp, 0)
    return keep.astype(bool), cp[:3 * k].reshape(k, 3)


def expand(res, copies, total):
    """G (int32 [total]) from the residual tokens and the copies (targets in order, sources earlier), with numpy slices."""
    out = np.empty(total, dtype=np.int32)
    o = p = 0
    for i, j, L in copies.tolist():
        need = i - o
        if need < 0 or p + need > len(res) or not 0 <= j < i or i + L > total:
            raise ValueError("bad GB copy")
        out[o:i] = res[p:p + need]; p += need
        if j + L <= i:
            out[i:i + L] = out[j:j + L]
        else:  # the source overlaps the target: in steps of the distance
            d = i - j
            for q in range(0, L, d):
                n = min(d, L - q)
                out[i + q:i + q + n] = out[j + q:j + q + n]
        o = i + L
    if total - o != len(res) - p:
        raise ValueError("GB residual length mismatch")
    out[o:] = res[p:]
    return out


def token_bits(coder, G, offs):
    """Bits the coder spends on each token of G (float64 [n]) when every input is coded whole (no dedup): log2(2^30 / width)
    of each token's integer CDF interval from the zip pass (coder._zip_bounds), segments of coder.segment tokens per input."""
    segs, where = [], []
    for k in range(len(offs) - 1):
        for a in range(int(offs[k]), int(offs[k + 1]), coder.segment):
            b = min(a + coder.segment, int(offs[k + 1]))
            segs.append(G[a:b].tolist()); where.append(a)
    lohi = coder._zip_bounds(segs)
    bits = np.zeros(len(G), dtype=np.float64)
    for a, (lo, hi) in zip(where, lohi):
        bits[a:a + len(lo)] = 30.0 - np.log2(np.maximum(np.asarray(hi, dtype=np.float64) - np.asarray(lo, dtype=np.float64), 1.0))
    return bits


def select_by_bits(copies, bits, thr, keep_len=None):
    """Keep a copy iff the coder would spend more than thr bits on its target tokens (the splice damage plus the copy-list
    cost a hole adds, about 36-52 bits; report 01b Table 57): zip-only, unzip is unchanged."""
    if not len(copies):
        return copies
    cs = np.concatenate([[0.0], np.cumsum(bits)])
    i, L = copies[:, 0], copies[:, 2]
    sel = (cs[i + L] - cs[i]) > thr
    if keep_len:  # v15.2 arm: long copies always stay (they save decode steps even where the model predicts them well)
        sel |= L >= keep_len
    return copies[sel]


def _vocab_enc(present):
    """the archive's vocabulary record: the smallest of the bitmap (flag bits 16, 32 clear), the list of kept ids (16) or the
    list of removed ids (16 | 32); a list is gaps between increasing ids as varints. All three are LZ-compressed."""
    bm = dedup_mod._lz(np.packbits(present).tobytes())
    best, fl = bm, 0
    for rm in (False, True):
        ids = np.nonzero(~present if rm else present)[0]
        gaps = np.diff(np.concatenate([[-1], ids])) - 1
        lb = dedup_mod._lz(b"".join(_varint(int(g)) for g in gaps))
        if len(lb) < len(best):
            best, fl = lb, 16 | 32 * int(rm)
    return best, fl


def _vocab_dec(blob, fl, V):
    raw = dedup_mod._unlz(blob)
    if not fl & 16:
        return np.unpackbits(np.frombuffer(raw, dtype=np.uint8))[:V].astype(bool)
    ids, pos, prev = [], 0, -1
    while pos < len(raw):
        g, pos = _read_varint(raw, pos)
        prev += g + 1; ids.append(prev)
    m = np.zeros(V, dtype=bool); m[np.asarray(ids, dtype=np.int64)] = True
    return ~m if fl & 32 else m


def _set_mask(coder, present, pack=False):
    """present: bool [V] or None; sets the engine's head mask (int-v3 engines only). Returns whether a mask is active.
    pack (v17.5, header flag 8): a packed vocabulary instead (head, CDF and decode over the present ids only)."""
    eng = coder.eng
    eng._hg_key = None  # the compact head (ILOGS_HGATHER) recomputes its column lists and refills its buffers
    if hasattr(eng, "set_pack"):
        eng.set_pack(present if pack else None)
    if present is None or not hasattr(eng, "head_logits") or pack:
        eng.vmask = None
        return present is not None and pack
    import torch
    eng.vmask = torch.from_numpy(present[:eng.V].astype(np.int8)).cuda()
    return True


# encoder-side rule for writing the vocabulary bitmap (the decoder only reads the flag): ILOGS_VMASK_MAX_FRAC / _MIN_TOKENS override
VMASK_MAX_FRAC = float(os.environ.get("ILOGS_VMASK_MAX_FRAC", 0.10))  # mask chunks using at most this share of the ids (CLP: 3%)
VMASK_MIN_TOKENS = int(os.environ.get("ILOGS_VMASK_MIN_TOKENS", 4_000_000))  # the bitmap (3-19 KB) must be small next to the archive


def _keep_from(copies, total):
    d = np.zeros(total + 1, dtype=np.int64)
    if len(copies):
        np.add.at(d, copies[:, 0], 1); np.add.at(d, copies[:, 0] + copies[:, 2], -1)
    return np.cumsum(d[:-1]) == 0


def markers(keep, offs):
    """Per input: residual indices of the first kept token after each removed span inside the input (the splice marker goes
    before them; ilogs/finetune SPLICE=B trains the model with the same rule)."""
    out = []
    for k in range(len(offs) - 1):
        kp = keep[offs[k]:offs[k + 1]]
        if not len(kp):
            out.append(np.zeros(0, dtype=np.int64)); continue
        after = np.zeros(len(kp), dtype=bool); after[1:] = kp[1:] & ~kp[:-1]
        out.append((np.cumsum(kp) - 1)[after].astype(np.int64))
    return out


def _set_gains(eng, deltas, sign):
    """v16: add (sign=1) or remove (-1) per-archive norm-gain deltas in place (research/compress/ilogs_research/finetune/archive_gains.py names: l{i}.G1/G2/
    Gq/Gk, Gf), in the reference int64 G and the engine's int32 copies, so tensors keep their addresses."""
    import torch
    for n, d in (deltas or {}).items():
        d = torch.as_tensor(np.asarray(d), dtype=torch.int64) * sign
        if n == "Gf":
            pairs = [eng.Gf, getattr(eng, "Gf32", None)]
        else:
            i, k = n[1:].split(".")
            p = eng.layers[int(i)]
            pairs = [p[k], p.get(k + "32")]
        for t in pairs:
            if t is not None:
                t.add_(d.to(t.device, t.dtype))


def _set_scales(coder, ks, sign, st=None):
    """archive version 4: fold (sign 1) / restore (-1) per-archive channel scales (research/compress/ilogs_research/archive_scales.py) in the engine's
    multipliers, before graph capture; st: also record which fast epilogues stayed on (epi3, qkr32)."""
    if ks is None:
        return
    AS = _research.load('archive_scales')
    AS.set_scales(coder.eng, ks, sign)
    if st is not None:
        st["scale_flags"] = AS.engine_flags(coder.eng)


def tune_gains(coder, texts, sample_bytes=16_000_000, epochs=1, lr=1e-3, seed=0, sample_texts=None):
    """v16 zip side: tune the int model's norm gains on the first sample_bytes of the archive's texts (one Tuner per coder)."""
    AG = _research.load('finetune.archive_gains')
    if getattr(coder, "_gtuner", None) is None:
        coder._gtuner = AG.Tuner(coder.int_model, head_windows=getattr(getattr(coder, "eng", None), "head_windows", None) or None)  # tune under the windows the archive codes with
    src = list(sample_texts or texts)
    nb = [len(t.encode()) for t in src]
    if sample_bytes and sum(nb) > sample_bytes:  # spread the sample over the whole chunk (every source), not its first MBs
        k = max(1, int(sum(nb) // sample_bytes))
        pick = [i for o in range(k) for i in range(o, len(src), k)]  # strided passes; the first passes span the chunk
        src = [src[i] for i in pick]
    d, info = coder._gtuner.tune(src, sample_bytes=sample_bytes, epochs=epochs, lr=lr, seed=seed)
    return {n: v for n, v in d.items() if np.any(np.asarray(v))}, info


HEAD_SHARE = 0.44  # the head's share of a token's multiply-adds at the full vocabulary (159 M of 363 M, v21.1)


def _record_bytes_est(m):
    """estimate of len(_vocab_enc(m)[0]): log2 of every gap and run length plus 2 bits, per run of kept ids (the encoder itself
    takes ~80 ms)"""
    d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    a, b = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    gaps = a - np.concatenate([[0], b[:-1]])
    return float((np.log2(gaps + 1) + np.log2(b - a) + 2).sum()) / 8


def vocab_superset(present, tokens, weight):
    """head columns for a fast setting: a superset of the ids that occur that trades the vocabulary record against the head's
    work. Candidates: every id below K (BPE ids are roughly in order of frequency) and / or every gap of at most g ids filled,
    so runs of ids cost nothing and only isolated ids are listed. Score: record bytes + weight x (the archive's bytes, taken
    as 0.35 a token) x (work a token relative to the full vocabulary): 0.3 pays 1% of size for 3.3% of time."""
    n, unit = len(present), weight * 0.35 * tokens
    ids = np.flatnonzero(present)
    best = None
    for K in (0, 10_000, 20_000, 40_000, 80_000, VSUPER_CAP):
        q = present.copy()
        q[:min(K, VSUPER_CAP, n)] = True
        q[VSUPER_CAP + 1000:] |= K > 0  # the token pairs (the ids past the special tokens)
        for g in (0, 8, 16, 32, 64):
            m = q
            if g:
                if K == VSUPER_CAP:
                    continue
                k = np.flatnonzero(q)
                gp = np.diff(k)
                d = np.zeros(n + 1, np.int32)
                sel = (gp > 1) & (gp <= g)
                np.add.at(d, k[:-1][sel], 1); np.add.at(d, k[1:][sel], -1)
                m = q | (np.cumsum(d[:n]) > 0)
            c = _record_bytes_est(m) + unit * (1 - HEAD_SHARE + HEAD_SHARE * m.sum() / n)
            if best is None or c < best[0]:
                best = (c, m)
    assert best[1][ids].all()
    return best[1]


def _residual_events(coder, G, offs, counts, keep, copies, marker, pairs, vmask, vpack, vmask_min_tokens, vmask_max_frac, st, t, vfull_max_tokens=0, vtime=0.0):
    """The CPU part of zip between the copy parse and coding (no CUDA, so it may run in a forked worker): splice markers, pair
    packing, residual events per input, copy list and vocabulary record. The vocabulary size is the one P.set_engine will set."""
    mk = markers(keep, offs) if marker is not None else None
    pr, prule, prec, ecuts, pst_ = None, None, b"", None, {}
    if pairs:  # token pairs: residual -> events (markers and token-mode segment cuts move to event coordinates)
        from ilogs.archive import pairs as P
        if not (vpack and vmask and hasattr(coder.eng, "set_pack")):
            raise ValueError("pair packing needs the packed vocabulary")
        resn = [G[offs[k]:offs[k + 1]][keep[offs[k]:offs[k + 1]]] for k in range(len(counts))]
        evs, mk, ecuts, pr, prule, prec, pst_ = P.zip_side(coder, pairs, resn, mk, [len(r) for r in resn])
        st.update(pst_, pair_s=round(time.time() - t, 2))
        res = list(evs) if ZIP_NP else [e.tolist() for e in evs]
        Ev = np.concatenate(evs) if len(evs) else np.zeros(0, np.int64)
    else:
        res = [G[offs[k]:offs[k + 1]][keep[offs[k]:offs[k + 1]]] for k in range(len(counts))]
        res = [r.astype(np.int64) for r in res] if ZIP_NP else [r.tolist() for r in res]
    cb = dedup_mod.encode_copies_cols(copies)
    st["copies_s"] = time.time() - t
    present = None
    vmin = VMASK_MIN_TOKENS if vmask_min_tokens is None else vmask_min_tokens  # per version (ilogs/versions.py archive=...)
    vfrac = VMASK_MAX_FRAC if vmask_max_frac is None else vmask_max_frac
    if vmask and hasattr(coder.eng, "head_logits") and (len(G) >= vmin or pr is not None):  # pairs: always (the head must cover the pair ids)
        present = np.zeros(P.BASE + len(pr) if pr is not None else coder.eng.V, dtype=bool)  # = coder.eng.V after P.set_engine
        present[G[keep] if pr is None else Ev] = True
    if present is not None and VSUPER:  # [small-archive probe, zip side only] code over a superset: every id below K (decoders unchanged)
        present[:min(VSUPER, VSUPER_CAP)] = True
        if VSUPER_PAIRS and pr is not None:  # and every pair of the dictionary
            present[P.BASE:] = True
    elif present is not None and vtime:
        n_ev = len(Ev) if pr is not None else int(keep.sum())
        present = vocab_superset(present, n_ev, vtime)
        st["vocab_cols"] = int(present.sum())
    elif present is not None and vfull_max_tokens and len(G) < vfull_max_tokens:  # small archives: the full vocabulary as head
        # columns (every regular token and every pair) instead of the ids that occur: the record shrinks to the few special ids
        # (3-10 KB less at 1 MB), which pays more than the bits the model then spends on absent ids (small-archive probe 2026-12-12)
        present[:VSUPER_CAP] = True
        if pr is not None:
            present[P.BASE:] = True
    pack = bool(vpack) and present is not None and hasattr(coder.eng, "set_pack")  # v17.5: packed vocabulary (speed); no share cap
    # (the splice marker, id V, is never coded: both sides place it from the copy list, so it needs no packed index)
    if present is not None and not pack and present.sum() > vfrac * len(present):
        present = None  # v15.1-v15.3 (10%): the bitmap cost more than it gained on 64 MB agent archives; at 1 GB it is ~0.05%
    if pr is not None and not pack:
        raise ValueError("pair packing needs the packed vocabulary (archive too small for the vocabulary record?)")
    mb, vfl = _vocab_enc(present) if present is not None else (b"", 0)
    return dict(mk=mk, pr=pr, prule=prule, prec=prec, ecuts=ecuts, res=res, cb=cb, present=present, pack=pack, mb=mb, vfl=vfl)


COMPACT_CHECK = os.environ.get("ILOGS_COMPACT_CHECK", "1") == "1"  # zip: re-read a compact archive's header before returning it
VSUPER = int(os.environ.get("ILOGS_VSUPER", "0"))  # [small-archive probe] head columns: every id below this (0 = only the ids that occur)
VSUPER_PAIRS = os.environ.get("ILOGS_VSUPER_PAIRS", "0") == "1"
VSUPER_CAP = 151643  # Qwen3's regular tokens (special tokens and the splice marker stay out unless they occur)
ZIP_NP = os.environ.get("ILOGS_ZIP_NP", "1") == "1"  # zip: residual events stay numpy arrays into the coder (engine_coder.ZIP_NP)
UNZIP_NP = os.environ.get("ILOGS_UNZIP_NP", "1") == "1"  # unzip: decoded tokens stay numpy arrays (no tolist and list concatenation)
TOK_PROC = int(os.environ.get("ILOGS_TOK_PROC", "16"))  # zip: tokenize pieces in this many forked workers (same ids; 0 = one encode_batch)
HOIST_LEAN = os.environ.get("ILOGS_HOIST_LEAN", "1") == "1"  # default on since v19.4  # [prep speed] hoist workers return None for texts they leave unchanged (same texts)
TOK_NATIVE = os.environ.get("ILOGS_TOK_NATIVE", "1") == "1"  # [prep speed] zip: native C tokenizer (ilogs/tok/native.py; same ids, HF fallback per text)
TOK_SEG = os.environ.get("ILOGS_TOK_SEG", "1") == "1"  # default on since v19.4  # [prep speed] zip: tokenize distinct line segments once, speculatively during fields (research/compress/ilogs_research/tok_seg.py; same ids)
PREP_PROC = os.environ.get("ILOGS_PREP_PROC", "1") == "1"  # zip: PREP_OVERLAP with hoist and field extraction in forked processes (no GIL contention with the gains tuner)
PREP_OVERLAP = os.environ.get("ILOGS_PREP_OVERLAP", "0") == "1" or PREP_PROC  # zip: hoist + tokenize + parse concurrent with gains tuning (same bytes); off: no gain (gains tuning slowed by as much as the overlap hid, job 2669806)
GAINS_DROP_PCT = float(os.environ.get("ILOGS_GAINS_DROP_PCT", "-0.1"))  # keep tuned gains only if they cut the archive's bytes (header included, est.) by more than 0.1%
if os.environ.get("ILOGS_FIELDS_SCAN", "nb") == "nb":  # [prep speed] load the numba field scan once per process (0.3 s from cache)
    from ilogs.archive import fields_scan as _fs
    _fs.warm()


TIER_VERSION = 6  # a compact archive (gb_compact, version byte 5) zipped at another segment length: varint segment after the flags


def _tier_pick(texts, size_tiers):
    """the overrides of the first tier (max input bytes, dict) that holds the archive's input bytes, else None"""
    nb = sum(len(t.encode("utf-8", "surrogateescape")) if isinstance(t, str) else len(t) for t in texts)
    for mx, ov in sorted(size_tiers, key=lambda x: x[0]):
        if nb <= mx:
            return dict(ov)
    return None


_POS = ("m_far", "m_near", "select_thr", "vmask", "keep_len", "marker")  # _compress_archive's positional options, in order


def compress_archive(coder, texts, *args, nmix=None, nmix_probe=False, nmix_skip_seg=0, **kw):
    """nmix (archive option, None = off): id of an n-gram draft mixture table (ilogs/engine/ngram_mix.py TABLES). The archive is then
    wrapped as version byte ngram_mix.NMIX_VERSION + varint id + the archive from its own version byte; without it the bytes
    are exactly as before.
    nmix_probe (v20.3): decide per archive at zip time; the coder zips plain, derives the mixed bounds from the plain ones on the
    CPU and keeps the mixture only if the whole archive is shorter with it (EngineCoder._zip_nmix_choice). Off: the plain
    archive, no wrapper (decodes with any coder of the same weights). Nothing new in the format."""
    if nmix is not None and nmix_probe and nmix_skip_seg and not kw.get("prep_only"):
        # nmix_skip_seg (archive option, last round 2026-12-13): with the per-archive choice on, segments of at most this many
        # tokens skip the probe and code plain, the archive the probe gives when it switches the mixture off (no wrapper); the
        # probe's CPU pass cost 37-105 s per 64 MB at 512 / 1K segments and switched the mixture off on every set there
        ov = _tier_pick(texts, kw["size_tiers"]) if kw.get("size_tiers") and kw.get("prepped") is None else None
        if int((ov or {}).get("segment", coder.segment)) <= nmix_skip_seg:
            nmix = None
    if nmix is None or kw.get("prep_only"):
        return _compress_archive_t(coder, texts, *args, **kw)
    from ilogs.engine import ngram_mix
    saved = getattr(coder, "_nmix", None)
    coder._nmix = ngram_mix.table(nmix)
    coder._nmix_probe = int(nmix_probe)  # 2 (v21.1): batched probe, same decision (EngineCoder._zip_nmix_choice)
    coder.stats.pop("nmix", None)
    coder.stats.pop("nmix_probe", None)
    try:
        b = _compress_archive_t(coder, texts, *args, **kw)
        off = coder._nmix is None  # the zip-time choice switched it off
    finally:
        coder._nmix = saved
        coder._nmix_probe = False
    if off:
        return b
    return b[:4] + bytes([ngram_mix.NMIX_VERSION]) + _varint(int(nmix)) + b[4:]


def _compress_archive_t(coder, texts, *args, size_tiers=None, **kw):
    """size_tiers (archive option, small inputs; None = off): [(max input bytes, overrides), ..] sorted by size; the first tier
    that holds the inputs' total bytes replaces compress_archive options (pairs, fields, vfull_max_tokens, m_far, ...) and may set
    "segment" (coder segment length, at most the coder's own: the KV cache is sized for it). Archives above every tier are
    exactly as without size_tiers. Options the format already records (pairs, fields, vocabulary flags) need nothing more;
    another segment needs the compact layout and is written as archive version 6 = version 5 with varint segment after the
    flags byte, which decompress_archive reads (only the derived per-segment cuts and the zip-side dedup parse use it)."""
    if len(args) > len(_POS):
        raise TypeError("compress_archive: too many positional arguments")
    kw.update(zip(_POS, args))
    ov = _tier_pick(texts, size_tiers) if size_tiers and kw.get("prepped") is None and not kw.get("prep_only") else None
    if not ov:
        return _compress_archive(coder, texts, **kw)
    seg = int(ov.pop("segment", coder.segment))
    ov.pop("decode", None)  # decoder-side settings of the tier (not part of the bytes)
    kw.update(ov)
    if seg == coder.segment:
        return _compress_archive(coder, texts, **kw)
    if seg > coder.segment or seg < 16:
        raise ValueError(f"tier segment {seg} outside 16 .. {coder.segment}")
    kw["compact_max_bytes"] = 0
    from ilogs.archive import compact as gb_compact
    saved = coder.segment
    coder.segment = seg
    try:
        b = _compress_archive(coder, texts, **dict(kw, fmt=1))
    finally:
        coder.segment = saved
    if b[4] != gb_compact.VERSION:
        raise ValueError("tier segment needs the compact layout (no gains / scales)")
    out = b[:4] + bytes([TIER_VERSION]) + b[5:14] + _varint(seg) + b[14:]
    coder.archive_stats["tier_segment"] = seg
    return out


def _compress_archive(coder, texts, m_far=64, m_near=192, select_thr=None, vmask=True, keep_len=None, marker=None,
                     vmask_min_tokens=None, vmask_max_frac=None, gains=None, vpack=False, pairs=None, fields=None, copy_dp_on=None,
                     scales=None, prep_only=False, prepped=None, fmt=0, vfull_max_tokens=0, compact_max_bytes=0, vtime=0.0):
    """prep_only / prepped (research/compress/ilogs_research/gb_multi.py pipelining; plain archives only: no gains, scales, select_thr or copy hints):
    prep_only returns the CPU state up to the GPU (a dict, picklable); prepped=that dict codes it, giving the same bytes.
    scales (research/compress/ilogs_research/archive_scales.py; archive version byte VERSION + 2): per-archive channel scales, dict(lr=4e-3,
    sample_bytes=16e6, seed=0, sample_texts=None); alone, or tuned jointly with the norm gains when gains is set too. The k blob
    follows the (optional) gains blob in the header; kept only if the tuner's held-out estimate pays for it (GAINS_DROP_PCT).
    copy_dp_on: zip-time copy hints (ilogs/archive/copy_dp.py, gated); None = env ILOGS_COPY_DP (default off), True/False = the version's choice.
    pairs (ilogs/archive/pairs.py; header flag 64): token-pair packing of the residual, dict(dict="archive" | "model" | path of a
    shared pairs.npy, n=4096, seg="tokens" | "events", rule="file" | "a" | "mean"); needs the packed vocabulary (vpack).
    fields (ilogs/archive/fields.py; header flag 128): kinds of typed fields ("ts", "hex") moved from the hoisted texts into side
    streams before tokenization.
    fmt (archive version byte 5, ilogs/archive/compact.py): 1 = the compact layout (one LZMA2 block for the side streams, derived
    segment counts; same decode, fewer bytes); archives it does not cover (gains, scales) stay version 2.
    compact_max_bytes (size gate, 0 = none): archives of at least this many bytes (texts after hoist and fields) stay version 2,
    byte-identical to fmt=0: there re-coding the side streams costs more zip time than the bytes it saves (+0.16% ratio for
    +0.4-0.6 s at 64 MB; small-archive probe, gate 32 MiB checked on pl64 / e864, job 2678856).
    vfull_max_tokens (zip side only; decoders unchanged): chunks of fewer tokens code over the full vocabulary (every regular id
    and every pair) instead of the packed set of ids that occur.
    vtime (zip side only; decoders unchanged): > 0 = the set of head columns by vocab_superset with this weight, in place of
    vfull_max_tokens' choice (the fast setting, ilogs/versions.py fast_options)."""
    fside = [b""]
    st = {}
    t = time.time()
    gd, gb = None, b""
    sd, sb = None, b""  # channel scales (archive_scales): k per column, header blob

    def tune_g(texts):
        nonlocal sd
        if scales:
            AS = _research.load('archive_scales')
            o = dict(scales)
            if gains:
                for k_ in ("sample_bytes", "sample_texts"):
                    o.setdefault(k_, gains.get(k_))
            d, ks, info = AS.tune_scales(coder, texts, gains=bool(gains), **o)
            sd = ks
            return (d if gains else None), info
        return tune_gains(coder, texts, **gains)

    def prep(texts):
        """hoist, tokenize and the global copy parse (CPU; the Rust tokenizer runs without the GIL)."""
        pst, t = {}, time.time()
        t00 = t
        flags = None
        ntk = None
        if coder.hoist:
            th = coder.hoist
            if HOIST_LEAN and (cpu_par.ON or PREP_PROC):  # [prep speed] workers send back only hoisted texts (unchanged ones stay here: no pickling)
                hs = cpu_par.pmap(lambda x: (lambda r: r if r[1] else (None, False))(hoist_mod.hoist(x, th)), texts)
                hs = [(x if o is None else o, f) for x, (o, f) in zip(texts, hs)]
            else:
                hs = cpu_par.pmap(lambda x: hoist_mod.hoist(x, th), texts) if cpu_par.ON or PREP_PROC else [hoist_mod.hoist(x, coder.hoist) for x in texts]
            texts, flags = [o for o, _ in hs], [f for _, f in hs]
        pst["hoist_s"] = time.time() - t; t = time.time()
        if TOK_NATIVE and fast_detok.ON and os.environ.get("ILOGS_TOK_CHECK", "decode") != "nfc":
            from ilogs.tok import native as tok_native  # [prep speed] tables load in a background thread while fields run (in a child)
            ntk = tok_native.start(coder.tok)
        sgt = None
        seg_ok = TOK_SEG and fast_detok.ON and fast_detok.get(coder.tok) is not None and os.environ.get("ILOGS_TOK_CHECK", "decode") != "nfc"
        if seg_ok and not (TOKSPEC_SKIP and ntk is not None):  # TOKSPEC_SKIP: the native tokenizer's ids are used, so no speculation
            tok_seg = _research.load("tok_seg")  # [prep speed] segment-cached tokenization; the hoisted texts' segments tokenize while fields run
            sgt = tok_seg.SegTok(coder.tok)
            if fields and tok_seg.SPEC:
                sgt.speculate(texts)
            pst["tok_spec_s"] = time.time() - t; t = time.time()
        if fields:  # typed fields -> placeholders + side streams (after hoist: hoisted JSON stays valid)
            from ilogs.archive import fields as gb_fields
            texts, fside[0] = cpu_par.in_child(gb_fields.extract, texts, tuple(fields)) if PREP_PROC and not gb_fields.PAR else gb_fields.extract(texts, tuple(fields))  # PAR: its own workers
            pst["fields_s"] = time.time() - t; pst["fields_bytes"] = len(fside[0]); t = time.time()
        if ntk is not None:
            try:
                sgt = ntk.result()
            except (ValueError, ImportError):
                ntk = None
                if sgt is None and seg_ok:  # TOKSPEC_SKIP fallback: the segment tokenizer without speculation (same ids)
                    tok_seg = _research.load("tok_seg")
                    sgt = tok_seg.SegTok(coder.tok)
        ids = sgt.encode(texts) if sgt is not None else encode_np(coder, texts) if fast_detok.ON else coder.encode_texts(texts)
        pst["tokenize_s"] = time.time() - t; t = time.time()
        if ntk is not None:
            pst.update({"tok_native_" + k: v for k, v in sgt.stats().items()})  # fallback_texts: texts tokenized by HF instead
        elif sgt is not None and tok_seg.tok_tiktoken.ON:
            pst["tok_fallbacks"] = sgt.fallbacks  # texts retokenized with HF after the tiktoken ids failed the byte check
        counts = np.array([len(x) for x in ids], dtype=np.int64)
        offs = np.concatenate([[0], np.cumsum(counts)])
        G = (np.concatenate([np.asarray(x, dtype=np.int32) for x in ids]) if len(ids) else np.zeros(0, np.int32)).astype(np.int32, copy=False)
        del ids
        keep, copies = parse(G, coder.segment, m_far, m_near)
        pst["parse_s"] = time.time() - t
        pst["prep_s"] = round(time.time() - t00, 2)
        return texts, flags, counts, offs, G, keep, copies, pst

    tun = bool(gains or scales)
    if tun:  # v16: per-archive norm gains (and / or channel scales), tuned on a sample of this archive's texts; the deltas travel in the header.
        # ILOGS_PREP_OVERLAP (default on): the CPU prep runs in a worker thread while the GPU tunes the gains (same bytes)
        AG = _research.load('finetune.archive_gains')
        if PREP_OVERLAP:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(1) as ex:
                fut = ex.submit(prep, texts)
                gd, ginfo = tune_g(texts)
                tg = time.time() - t
                tw = time.time()
                texts, flags, counts, offs, G, keep, copies, pst = fut.result()
            st.update(gains_s=tg, gains_info=ginfo, prep_overlap_s=round(time.time() - t, 2), prep_wait_s=round(time.time() - tw, 2))
        else:
            gd, ginfo = tune_g(texts)
            st.update(gains_s=time.time() - t, gains_info=ginfo)
        gb = AG.serialize(gd) if gd is not None else b""
        st["gains_bytes"] = len(gb); t = time.time()
        if sd is not None:
            AS = _research.load('archive_scales')
            sb = AS.serialize(sd, len(coder.eng.layers))
            st["scales_bytes"] = len(sb)
    if (prep_only or prepped is not None) and (tun or select_thr is not None):
        raise ValueError("prep_only / prepped: plain archives only (no gains, scales or select_thr)")
    if prepped is not None:
        R = prepped
        flags, counts, offs, copies, fside[0] = (R[k] for k in ("flags", "counts", "offs", "copies", "fside"))
        texts = [None] * R["n_texts"]  # (only their number goes in the header)
        G = keep = None
        st.update(R["st"]); t = time.time()
    else:
        if not tun or not PREP_OVERLAP:
            texts, flags, counts, offs, G, keep, copies, pst = prep(texts)
        st.update(pst); t = time.time()
    if gd is not None or sd is not None:  # the tuner's held-out bits scaled to this archive's residual tokens, header included: keep only if they pay
        AG = _research.load('finetune.archive_gains')
        ng = AG.net_gain_pct(ginfo, int(keep.sum()))
        st["gains_net_pct"] = ng
        if ng is not None and ng >= GAINS_DROP_PCT:
            gd, gb, sd, sb = None, b"", None, b""
            st.update(gains_bytes=0, scales_bytes=0, gains_dropped=True)
    if select_thr is not None:  # v15.1: pass 1 codes everything to get each token's bits, then keeps the copies worth a hole
        bits = token_bits(coder, G, offs)
        st["candidates"] = int(len(copies)); st["bits_pass_s"] = time.time() - t; t = time.time()
        copies = select_by_bits(copies, bits, select_thr, keep_len)
        keep = np.ones(len(G), dtype=bool)
        for i, j, L in copies.tolist():
            keep[i:i + L] = False
    if prepped is None:
        R = _residual_events(coder, G, offs, counts, keep, copies, marker, pairs, vmask, vpack, vmask_min_tokens, vmask_max_frac, st, t, vfull_max_tokens, vtime)
        if prep_only:  # gb_multi's pipelined zip: everything up to the GPU, from a forked worker (no CUDA; G and keep stay here)
            return dict(n_texts=len(texts), in_bytes=[len(x.encode("utf-8", "surrogateescape")) if isinstance(x, str) else len(x) for x in texts],
                        flags=flags, counts=counts, offs=offs, copies=copies, residual=int(keep.sum()), fside=fside[0], st=st, **R)
    mk, pr, prule, prec, ecuts, res, cb, present, pack, mb, vfl = (R[k] for k in ("mk", "pr", "prule", "prec", "ecuts", "res", "cb", "present", "pack", "mb", "vfl"))
    if pr is not None:
        from ilogs.archive import pairs as P
        P.set_engine(coder.eng, pr, prule, getattr(coder, "int_model", None))
    saved = coder.dedup
    coder.dedup = 0
    try:
        _set_mask(coder, present, pack)
        _set_gains(coder.eng, gd, 1)
        _set_scales(coder, sd, 1, st)
        coder._graphs.clear()  # captured graphs hold the head's mask pointer and flag
        coder._hflags = flags
        coder.marker, coder._mk = marker, mk
        coder._cuts = ecuts if pr is not None else None  # pairs, seg "tokens": the segments of today's token cuts
        dp = None
        if (copy_dp.ON if copy_dp_on is None else copy_dp_on) and prepped is None and mk is not None and coder._cuts is None and not coder.n3 and not (pr is not None and (
                float(os.environ.get("ILOGS_PAIRS_MIN_PER_M") or pairs.get("min_per_m", 0) or 0) > 0)):
            dp = copy_dp.run(coder, G, offs, keep, copies, res, mk, pr, prec, present, flags, st, cb)  # zip-time copy hints
            coder._hflags = None
            bodies = dp["bodies"]
        else:
            bodies = coder.compress_tokens_many(res)
    finally:
        coder.dedup = saved
        coder.marker, coder._mk, coder._cuts = None, None, None
        _set_mask(coder, None)
        _set_gains(coder.eng, gd, -1)
        _set_scales(coder, sd, -1)
        if pr is not None:
            P.set_engine(coder.eng, None, None)
    st.update(coder.stats)
    if dp is not None and dp["changed"]:  # the copy hints' parse: copy list, markers and pair record
        copies, keep, mk, prec, cb = dp["copies"], dp["keep"], dp["mk"], dp["prec"], dp["cb"]
        st["events"] = dp["events"]
    head = MAGIC + coder.fp
    out = bytearray(AMAGIC + bytes([VERSION + (2 if sd is not None else int(gd is not None))]) + coder.fp + bytes([int(present is not None) | 2 * int(marker is not None) | 4 * int(gd is not None) | 8 * int(pack) | vfl | 64 * int(pr is not None) | 128 * int(bool(fside[0]))]) + (_varint(len(mb)) + mb if present is not None else b"") + (_varint(marker) if marker is not None else b"") + (_varint(len(gb)) + gb if gd is not None else b"") + (_varint(len(sb)) + sb if sd is not None else b"") + (_varint(len(prec)) + prec if pr is not None else b"") + (_varint(len(fside[0])) + fside[0] if fside[0] else b"") + _varint(m_far) + _varint(m_near) + _varint(len(texts)) + _varint(len(cb)) + cb)
    hdr_bytes = len(out)  # shared: magic, flags, vocabulary bitmap, marker, gains, copy list (charged to inputs by their bytes)
    body_bytes = []
    for n, b in zip(counts.tolist(), bodies):
        if b[:12] != head:
            raise RuntimeError("unexpected single-input container head")
        piece = _varint(n) + _varint(len(b) - 12) + b[12:]
        out += piece; body_bytes.append(len(piece))
    st.update(hdr_bytes=hdr_bytes, body_bytes=body_bytes, in_bytes=R["in_bytes"] if prepped is not None else [len(t.encode("utf-8", "surrogateescape")) if isinstance(t, str) else len(t) for t in texts])
    st.update(tokens=int(offs[-1]), residual=int(keep.sum()) if keep is not None else R["residual"], copies=int(len(copies)), copy_bytes=len(cb), inputs=len(texts),
              present_ids=int(present.sum()) if present is not None else None, mask_bytes=len(mb), vpack=pack,
              markers=int(sum(map(len, mk))) if mk is not None else None)
    if fmt == 1 and gd is None and sd is None and not (compact_max_bytes and sum(st["in_bytes"]) >= compact_max_bytes):  # compact layout (gb_compact): a transcoding of the version-2 bytes
        from ilogs.archive import compact as gb_compact
        tc = time.time()
        v2 = bytes(out)
        out = gb_compact.to_compact(coder, v2)
        if COMPACT_CHECK and len(v2) <= 8 << 20:  # the decoder's parse gives the same counts, copies and coder containers
            Rc = gb_compact.read(coder, out)
            H2 = gb_compact._parse_v2(v2)
            if Rc["counts"] != H2["counts"] or [b[12:] for b in Rc["bodies"]] != H2["bodies"] or not np.array_equal(Rc["copies"], copies.reshape(-1, 3)):
                raise RuntimeError("compact archive check failed")
        st.update(compact_s=round(time.time() - tc, 3), v2_bytes=len(v2), compact_bytes=len(out))
    coder.archive_stats = st
    return bytes(out)


def _read_v2(coder, blob):
    """a version 2-4 header: (fl, marker, gains, scales, pairs, rule, marker pair counts, fields side, m_far, m_near, counts,
    coder containers, copies, LZ vocabulary record)"""
    if blob[:4] != AMAGIC or blob[4] not in (VERSION, VERSION + 1, VERSION + 2) or blob[5:13] != coder.fp:
        raise ValueError("not a GB archive of this coder")
    pos = 13
    marker = None
    fl = blob[pos]; pos += 1
    if fl & ~255:
        raise ValueError(f"unknown GB archive flags {fl}")
    mblob, prule, mkp = None, None, None
    if fl & 1:
        L, pos = _read_varint(blob, pos)
        mblob = bytes(blob[pos:pos + L])  # decoded below, once the pair record has set the vocabulary size
        pos += L
    if fl & 2:  # splice marker id
        marker, pos = _read_varint(blob, pos)
    gd = None
    if fl & 4:  # v16 (archive version 3): per-archive norm-gain deltas
        AG = _research.load('finetune.archive_gains')
        L, pos = _read_varint(blob, pos)
        gd = {n: v for n, v in AG.deserialize(bytes(blob[pos:pos + L])).items() if np.any(v)}
        pos += L
    sd = None
    if blob[4] == VERSION + 2:  # archive version 4: per-archive channel scales (archive_scales), after the gains blob
        AS = _research.load('archive_scales')
        L, pos = _read_varint(blob, pos)
        sd = AS.deserialize(bytes(blob[pos:pos + L]))
        pos += L
    pr = None
    if fl & 64:  # token pairs (ilogs/archive/pairs.py)
        from ilogs.archive import pairs as P
        L, pos = _read_varint(blob, pos)
        pr, pseg, prule, mkp = P.decode_record(bytes(blob[pos:pos + L]))
        pos += L
    fside = None
    if fl & 128:  # typed-field side streams (ilogs/archive/fields.py)
        L, pos = _read_varint(blob, pos)
        fside = bytes(blob[pos:pos + L]); pos += L
    m_far, pos = _read_varint(blob, pos)
    m_near, pos = _read_varint(blob, pos)
    n, pos = _read_varint(blob, pos)
    nb, pos = _read_varint(blob, pos)
    copies = dedup_mod.decode_copies_cols(bytes(blob[pos:pos + nb])) if nb else np.zeros((0, 3), dtype=np.int64)
    pos += nb
    counts, bodies = [], []
    for _ in range(n):
        c, pos = _read_varint(blob, pos)
        L, pos = _read_varint(blob, pos)
        counts.append(c); bodies.append(MAGIC + coder.fp + bytes(blob[pos:pos + L])); pos += L
    if pos != len(blob):
        raise ValueError("trailing data in GB archive")
    return fl, marker, gd, sd, pr, prule, mkp, fside, m_far, m_near, counts, bodies, copies, mblob


def decompress_archive(coder, blob):
    from ilogs.engine import ngram_mix
    if blob[:4] == AMAGIC and len(blob) > 5 and blob[4] == ngram_mix.NMIX_VERSION:  # ngram-mix wrapper (compress_archive nmix)
        tid, p = _read_varint(blob, 5)
        saved = getattr(coder, "_nmix", None)
        coder._nmix = ngram_mix.table(tid)
        try:
            return _decompress_archive_t(coder, blob[:4] + blob[p:])
        finally:
            coder._nmix = saved
    return _decompress_archive_t(coder, blob)


def _decompress_archive_t(coder, blob):
    if blob[:4] == AMAGIC and len(blob) > 14 and blob[4] == TIER_VERSION:  # size tier: the compact archive at its own segment length
        seg, p = _read_varint(blob, 14)
        if seg > coder.segment or seg < 16:
            raise ValueError(f"archive segment {seg} outside 16 .. {coder.segment}")
        from ilogs.archive import compact as gb_compact
        saved = coder.segment
        coder.segment = seg
        try:
            return _decompress_archive(coder, blob[:4] + bytes([gb_compact.VERSION]) + blob[5:14] + blob[p:])
        finally:
            coder.segment = saved
    return _decompress_archive(coder, blob)


def _decompress_archive(coder, blob):
    from ilogs.archive import compact as gb_compact
    if blob[:4] == AMAGIC and len(blob) > 13 and blob[4] == gb_compact.VERSION:  # compact layout (ilogs/archive/compact.py)
        C = gb_compact.read(coder, blob)
        fl, marker, gd, sd, pr, fside = C["fl"], C["marker"], None, None, C["pr"], C["fside"]
        if pr is not None:
            prule, mkp = C["prule"], C["mkp"]
        m_far, m_near, counts, bodies, copies = C["m_far"], C["m_near"], C["counts"], C["bodies"], C["copies"]
        n = len(counts)
        mblob = None
        vraw = C["vraw"]
        if pr is not None:
            from ilogs.archive import pairs as P
    else:
        fl, marker, gd, sd, pr, prule, mkp, fside, m_far, m_near, counts, bodies, copies, mblob = _read_v2(coder, blob)
        n = len(counts)
        vraw = None
        if pr is not None:
            from ilogs.archive import pairs as P
    if fl & 8 and not fl & 1:
        raise ValueError("packed vocabulary without a bitmap")
    present = None
    total = sum(counts)
    dedup_mod.check_copies(copies, total)
    offs = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    mk = markers(_keep_from(copies, total), offs) if marker is not None else None
    if pr is not None:
        P.set_engine(coder.eng, pr, prule, getattr(coder, "int_model", None))
        if mk is not None:
            mk = P.unzip_mk(mk, mkp)
    if fl & 1:
        present = _vocab_dec(mblob, fl, coder.eng.V) if vraw is None else gb_compact.vocab_from_raw(vraw, fl, coder.eng.V)
    sm = None
    if unzip_stream.ON and can_fork() and fast_detok.get(coder.tok) is not None and hasattr(coder, "_decode_spec") and coder.spec:
        try:
            if fside is not None:
                from ilogs.archive import fields as gb_fields
                gb_fields.Restorer(fside)  # every kind has a streaming restorer
            sm = unzip_stream.Stream(coder, counts, copies, pr, fside)
        except NotImplementedError:
            sm = None
    saved = coder.dedup
    coder.dedup = 0
    try:
        _set_mask(coder, present, bool(fl & 8))
        _set_gains(coder.eng, gd, 1)
        _set_scales(coder, sd, 1)
        coder._graphs.clear()
        coder.marker, coder._mk = marker, mk
        coder._np_log = UNZIP_NP or sm is not None
        coder._stream = sm
        res = coder.decompress_tokens_many(bodies)
        if sm is not None:
            out = sm.finish()
            coder.stats["unzip_stream"] = sm.stats
    except BaseException:
        if sm is not None:
            sm.close()
        raise
    finally:
        coder.dedup = saved
        coder._np_log = False
        coder._stream = None
        coder.marker, coder._mk = None, None
        _set_mask(coder, None)
        _set_gains(coder.eng, gd, -1)
        _set_scales(coder, sd, -1)
        if pr is not None:
            P.set_engine(coder.eng, None, None)
    if sm is not None:  # the worker already gave every text (same steps, one input at a time)
        return out
    if pr is not None:  # events -> residual tokens, before the copies are spliced in
        res = [P.expand(r, pr) for r in res]
    flags = coder._hflags_dec if coder.hoist else None
    R = np.concatenate([np.asarray(r, dtype=np.int32) for r in res]) if res else np.zeros(0, np.int32)
    G = expand(R, copies, total)
    offs = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    fast = getattr(coder.tok, "_tokenizer", None)
    if fast_detok.ON and fast is not None and not getattr(coder.tok, "clean_up_tokenization_spaces", False):  # same strings, numpy gather
        out = fast_detok.decode_many(coder.tok, [G[offs[k]:offs[k + 1]] for k in range(n)])
    else:
        toks = [G[offs[k]:offs[k + 1]].tolist() for k in range(n)]
        out = fast.decode_batch(toks, skip_special_tokens=False) if fast is not None and not getattr(coder.tok, "clean_up_tokenization_spaces", False) \
            else [coder.tok.decode(t, clean_up_tokenization_spaces=False) for t in toks]
    if fside is not None:  # fields back in before unhoist (extraction ran on the hoisted texts)
        from ilogs.archive import fields as gb_fields
        out = gb_fields.restore(out, fside)
    if flags is not None:
        out = [hoist_mod.unhoist(x) if f else x for x, f in zip(out, flags)]  # (forked workers: slower, the strings travel back pickled)
    return out


def encode_np(coder, texts):
    """ILOGS_FAST_DETOK: coder.encode_texts with int32 arrays per input and the decode check by fast_detok (same pieces, same
    ids, same check result: decode_batch's strings are fast_detok's wherever it gives one)."""
    fast = getattr(coder.tok, "_tokenizer", None)
    if fast is None or fast_detok.get(coder.tok) is None or coder.tok.decode([], clean_up_tokenization_spaces=False) != "" \
            or os.environ.get("ILOGS_TOK_CHECK", "decode") == "nfc":
        return [np.asarray(x, dtype=np.int32) for x in coder.encode_texts(texts)]
    parts = [coder._text_chunks(t, max(1, len(t) // (1 << 16))) for t in texts]
    flat = [c for p in parts for c in p]
    if TOK_PROC and sum(len(c) for c in flat) >= 4 << 20:  # ILOGS_TOK_PROC: encode, id arrays and the decode check in forked workers
        fd = fast_detok.get(coder.tok)

        def one(c):
            e = np.array(fast.encode(c, add_special_tokens=False).ids, dtype=np.int32)
            return e if fast_detok.decode_many(coder.tok, [e])[0] == c else None
        enc = cpu_par.pmap(one, flat, procs=TOK_PROC, min_chars=0)
        if fd is None or any(e is None for e in enc):
            raise ValueError("text does not survive tokenization")
    else:
        enc = [np.array(e.ids, dtype=np.int32) for e in fast.encode_batch(flat, add_special_tokens=False)]
        if fast_detok.decode_many(coder.tok, enc) != flat:
            raise ValueError("text does not survive tokenization")
    out, k = [], 0
    for p in parts:
        out.append(np.concatenate(enc[k:k + len(p)]) if len(p) else np.zeros(0, dtype=np.int32)); k += len(p)
    return out
