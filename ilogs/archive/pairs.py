"""Token-pair packing for the GB archive (report 01c Sec. 2; report 01b Table 0b): one model step per common adjacent pair.

Ids. A pair of rank r in the archive's dictionary is the event id BASE + r (BASE = 151936, one past Qwen3's embedding rows).
Ids >= SPECIAL (Qwen3's added tokens, the splice marker 151669) are never packed.

Packing rule (canonical; the same as data/benchmarks/pair_dict.py and training): scan a region left to right; at position i,
if (t[i], t[i + 1]) is in the dictionary emit BASE + rank and skip two, else emit t[i]. Regions: a pair never crosses
  - an input's end,
  - a splice marker (the marker sits before the first residual token after a hole, so the pair (h - 1, h) is not formed),
  - a segment cut when segments count original tokens (seg "tokens": today's cuts, <= `segment` tokens + markers, then
    packed inside each segment). With seg "events" an input is packed whole and the coder cuts the event stream into
    segments of <= `segment` events + markers.
Greedy left to right on a run of consecutive packable positions s .. e takes s, s + 2, s + 4, .. (vectorized below).

Dictionaries. "shared": a ranked pairs.npy (int32 [N, 2]); the archive names it by sha256 of its first N rows (8 bytes).
"archive": the top N pairs of this archive's residual stream (counts over the packable positions; ties by key), stored in
the header (varints, LZMA). "model": the dictionary named by the int file's metadata ("pairs": {"path", "n"}).

Rows of the model. The int file either has trained pair rows (intv3_ref 1b: meta "pairs", tensors pair.in.* for the input
rows and pair.out.* for the head rows: rule "file"), or the engine builds them at load from the constituents' rows (ROW_RULES;
untrained rows for speed tests):
  "a"    : embedding row and head row of the pair = constituent a's rows
  "mean" : embedding row = floor((x0[a] + x0[b]) / 2) (integer, exact), head row = a's
A compositional trained model adds its own exact integer rule to ROW_RULES and names it in the archive (rule byte).

Header record (GB archive flag 64), after the gains record:
  byte dict mode (1 shared, 2 archive) | byte seg (0 tokens, 1 events) | byte rule (ROW_RULES index) |
  shared: 8-byte sha + varint N | archive: varint N + varint len + LZ(varints a, b per pair) |
  varint len + LZ(varints): per splice marker, the pairs packed between the previous marker of its input (or the input
  start) and it, so unzip knows each marker's event index before decoding (a GPU-side token counter would make this
  record unnecessary; see report 01b Table 0b).
"""
from ilogs import _research  # research options only (ilogs/_research.py)
import glob
import hashlib
import os

import numpy as np

BASE, SPECIAL = 151936, 151643
PAIRS_DIR = os.environ.get("ILOGS_PAIRS_DIR", "/data20/chandan.singh/models/ilogs-pairs")
RULES = ("file", "a", "mean", "c1")  # rule byte = index (append only: the byte is in archive headers)
SEGS = ("tokens", "events")


def _varint(v):
    out = bytearray()
    while True:
        b, v = v & 0x7F, v >> 7
        out.append(b | (0x80 if v else 0))
        if not v:
            return bytes(out)


def _read_varint(data, pos):
    v = shift = 0
    while True:
        b = data[pos]; pos += 1
        v |= (b & 0x7F) << shift; shift += 7
        if not b & 0x80:
            return v, pos


def _varints(a):
    return b"".join(_varint(int(v)) for v in np.asarray(a, dtype=np.int64).tolist())


def _read_varints(raw):
    out, pos = [], 0
    while pos < len(raw):
        v, pos = _read_varint(raw, pos); out.append(v)
    return np.asarray(out, dtype=np.int64)


def sha8(pairs):
    return hashlib.sha256(np.ascontiguousarray(pairs, dtype="<i4").tobytes()).digest()[:8]


def load_shared(path, n=None):
    """a pairs.npy, or a dictionary dir holding one (research/compress/ilogs_research/finetune/pairs.PairDict's meta "path")"""
    if os.path.isdir(path):
        path = os.path.join(path, "pairs.npy")
    p = np.load(path).astype(np.int32)
    return p[:n] if n else p


def find_shared(sha, n):
    """The first n rows of a pairs.npy under PAIRS_DIR whose sha8 is sha (the archive names its shared dictionary so)."""
    for f in sorted(glob.glob(os.path.join(PAIRS_DIR, "*", "pairs.npy"))):
        p = np.load(f).astype(np.int32)
        if len(p) >= n and sha8(p[:n]) == sha:
            return p[:n]
    raise ValueError(f"shared pair dictionary {sha.hex()} (N={n}) not found under {PAIRS_DIR}")


def _keys(a, b):
    return (np.asarray(a, dtype=np.int64) << 20) | np.asarray(b, dtype=np.int64)


def packable(t, starts):
    """bool [n - 1]: (t[i], t[i + 1]) may be packed: both ids < SPECIAL and i + 1 does not start a region (starts: sorted
    positions where a region begins: inputs, markers, token-mode segment cuts)."""
    n = len(t)
    ok = (t[:-1] < SPECIAL) & (t[1:] < SPECIAL) if n > 1 else np.zeros(0, dtype=bool)
    s = np.asarray(starts, dtype=np.int64)
    s = s[(s >= 1) & (s < n)]
    ok[s - 1] = False
    return ok


def top_pairs(t, ok, n):
    """The archive's own dictionary: the n most frequent packable pairs (count desc, then key asc)."""
    k = _keys(t[:-1][ok], t[1:][ok])
    u, c = np.unique(k, return_counts=True)
    o = np.lexsort((u, -c))[:n]
    return np.stack([u[o] >> 20, u[o] & ((1 << 20) - 1)], 1).astype(np.int32)


PAR = int(os.environ.get("ILOGS_PAIRS_PAR", "8"))  # zip: pack in PAR threads (numpy drops the GIL), cut where no pair may pack


def pack(t, ok, pairs):
    """Greedy left-to-right packing of t (int array, all regions concatenated) under the packable mask ok, with pairs
    (int32 [N, 2], rank order). Returns (events int64, pick bool [n]: token i is the first of a packed pair).
    ILOGS_PAIRS_PAR = W: W pieces cut after a position whose pair is not packable (no packed run crosses it, so each piece
    packs exactly as in one pass), packed in threads."""
    n = len(t)
    if PAR > 1 and n >= 1 << 22 and len(pairs):
        cuts = [0]
        for k in range(1, PAR):
            c = max(n * k // PAR, cuts[-1])
            z = np.flatnonzero(~ok[c:c + (1 << 20)])
            if len(z):
                cuts.append(c + int(z[0]) + 1)
        cuts.append(n)
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(PAR) as ex:
            rs = list(ex.map(lambda ab: _pack1(t[ab[0]:ab[1]], ok[ab[0]:ab[1] - 1], pairs), zip(cuts[:-1], cuts[1:])))
        return np.concatenate([r[0] for r in rs]), np.concatenate([r[1] for r in rs])
    return _pack1(t, ok, pairs)


# Priced parse (zip only, default off; the decoder takes any parse): DP_PRICES = (bits per token id, bits per pair rank, lam
# bits per event) makes each run of packable dictionary positions take the parse of least sum(price + lam) instead of greedy
# left to right. Greedy already packs the most pairs (a run of L candidate positions is a path; greedy takes ceil(L / 2)), so
# only the bits can move. Set by data/benchmarks/pack_ab.py from a pass-1 score (report 01b, packing probe 2026-12-12).
DP_PRICES = None


def _dp_pick(c, rank, t, ptok, ppair, lam):
    from numba import njit
    global _dp_nb
    if "_dp_nb" not in globals():
        @njit(cache=False)
        def f(c, rank, t, ptok, ppair, lam):
            n1 = len(c)
            p = np.zeros(n1, dtype=np.bool_)
            i = 0
            while i < n1:
                if not c[i]:
                    i += 1; continue
                s = i
                while i < n1 and c[i]:
                    i += 1
                m = i - s + 1  # tokens s .. i, edges s .. i - 1
                best = np.zeros(m + 1); how = np.zeros(m + 1, dtype=np.int8)
                for k in range(1, m + 1):
                    best[k] = best[k - 1] + ptok[t[s + k - 1]] + lam; how[k] = 1
                    if k >= 2:
                        v = best[k - 2] + ppair[rank[s + k - 2]] + lam
                        if v < best[k]:
                            best[k] = v; how[k] = 2
                k = m
                while k > 0:
                    if how[k] == 2:
                        p[s + k - 2] = True; k -= 2
                    else:
                        k -= 1
            return p
        _dp_nb = f
    return _dp_nb(c, rank, t, ptok, ppair, lam)


NB = os.environ.get("ILOGS_PAIRS_NB", "1") == "1"  # default on since v19.7 # [prep speed] zip: pack_cp in one numba pass (same events, pick and prefix counts)
_pack_nb_f = None


def _pack_nb(t, ok, pairs):
    """(events, pick, cp) = pack(t, ok, pairs) and cp = [0] + cumsum(pick), with numba: greedy left to right takes token i
    with i + 1 when (t[i], t[i + 1]) is a packable dictionary pair and token i - 1 was not taken with i (the run rule of
    _pack1: even offsets inside each run of candidate positions); the rank of a key is its first index in pairs (as _pack1's
    stable argsort + searchsorted). PAR pieces cut after a non-packable position (as pack): a counting pass gives each
    piece's pick offset, then every piece writes its slice of the outputs, in threads (the kernels drop the GIL)."""
    global _pack_nb_f
    if _pack_nb_f is None:
        from numba import njit

        @njit(cache=True, nogil=True)
        def count(t, ok, hk, hv, mask, a, b):
            n, i, c = len(t), a, 0
            while i < b:
                hit = False
                if i + 1 < n and ok[i]:
                    k = (t[i] << 20) | t[i + 1]
                    s = ((k * np.int64(-7046029254386353131)) >> 40) & mask
                    while hk[s] != -1:
                        if hk[s] == k:
                            hit = True
                            break
                        s = (s + 1) & mask
                if hit:
                    c += 1; i += 2
                else:
                    i += 1
            return c

        @njit(cache=True, nogil=True)
        def write(t, ok, hk, hv, mask, base, a, b, c, ev, pick, cp):
            n, i = len(t), a
            while i < b:
                r = -1
                if i + 1 < n and ok[i]:
                    k = (t[i] << 20) | t[i + 1]
                    s = ((k * np.int64(-7046029254386353131)) >> 40) & mask
                    while hk[s] != -1:
                        if hk[s] == k:
                            r = hv[s]
                            break
                        s = (s + 1) & mask
                m = i - c
                if r >= 0:
                    ev[m] = base + r
                    pick[i] = True
                    cp[i + 1] = c + 1; cp[i + 2] = c + 1; c += 1
                    i += 2
                else:
                    ev[m] = t[i]
                    cp[i + 1] = c
                    i += 1
            return c
        _pack_nb_f = (count, write)
    count, write = _pack_nb_f
    t = np.ascontiguousarray(t, dtype=np.int64); ok = np.ascontiguousarray(ok, dtype=np.bool_)
    n = len(t)
    pk = _keys(pairs[:, 0], pairs[:, 1])
    size = 1
    while size < 4 * max(len(pk), 1):
        size <<= 1
    hk = np.full(size, -1, np.int64); hv = np.zeros(size, np.int64)
    mask = size - 1
    for r, k in enumerate(pk.tolist()):  # first index wins, as _pack1's stable sort
        s = ((k * -7046029254386353131) % (1 << 64) >> 40) & mask
        while hk[s] != -1 and hk[s] != k:
            s = (s + 1) & mask
        if hk[s] == -1:
            hk[s] = k; hv[s] = r
    cuts = [0]
    W = max(PAR, 1) if n >= 1 << 22 else 1
    for k in range(1, W):
        c = max(n * k // W, cuts[-1])
        z = np.flatnonzero(~ok[c:c + (1 << 20)])
        if len(z):
            cuts.append(c + int(z[0]) + 1)
    cuts.append(n)
    pieces = list(zip(cuts[:-1], cuts[1:]))
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(len(pieces)) as ex:
        cnt = list(ex.map(lambda ab: count(t, ok, hk, hv, mask, ab[0], ab[1]), pieces))
        c0 = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
        ev = np.empty(n - int(c0[-1]), np.int64); pick = np.zeros(n, np.bool_); cp = np.empty(n + 1, np.int64); cp[0] = 0
        list(ex.map(lambda q: write(t, ok, hk, hv, mask, BASE, pieces[q][0], pieces[q][1], int(c0[q]), ev, pick, cp), range(len(pieces))))
    return ev, pick, cp


def pack_cp(t, ok, pairs):
    """(events, pick, cp = [0] + cumsum(pick)): pack plus the prefix counts zip_side needs."""
    if NB and DP_PRICES is None and len(t) >= 2 and len(pairs):
        return _pack_nb(t, ok, pairs)
    ev, pick = pack(t, ok, pairs)
    return ev, pick, np.concatenate([[0], np.cumsum(pick)])


def _pack1(t, ok, pairs):
    n = len(t)
    pick = np.zeros(n, dtype=bool)
    if n < 2 or not len(pairs):
        return np.asarray(t, dtype=np.int64), pick
    pk = _keys(pairs[:, 0], pairs[:, 1])
    order = np.argsort(pk, kind="stable"); sk = pk[order]
    q = _keys(t[:-1], t[1:])
    j = np.searchsorted(sk, q).clip(max=len(sk) - 1)
    c = ok & (sk[j] == q)
    rank = order[j]
    idx = np.arange(n - 1)
    st = c & ~np.concatenate([[False], c[:-1]])  # run starts
    rs = np.maximum.accumulate(np.where(st, idx, 0))
    p = c & (((idx - rs) & 1) == 0)
    if DP_PRICES is not None:
        ptok, ppair, lam = DP_PRICES
        p = _dp_pick(c, rank.astype(np.int64), np.asarray(t, dtype=np.int64), ptok, ppair, float(lam))
    pick[:-1] = p
    drop = np.zeros(n, dtype=bool); drop[1:] = p
    ev = np.asarray(t, dtype=np.int64).copy()
    ev[:-1][p] = BASE + rank[p]
    return ev[~drop], pick


def expand(ev, pairs):
    """Inverse of pack: events -> tokens."""
    ev = np.asarray(ev, dtype=np.int64)
    isp = ev >= BASE
    if not isp.any():
        return ev.astype(np.int32)
    r = ev[isp] - BASE
    if r.max() >= len(pairs):
        raise ValueError("pair id outside the dictionary")
    w = 1 + isp.astype(np.int64)
    at = np.cumsum(w) - w
    out = np.empty(int(w.sum()), dtype=np.int32)
    out[at] = np.where(isp, 0, ev)
    out[at[isp]] = pairs[r, 0]; out[at[isp] + 1] = pairs[r, 1]
    return out


def to_events(pos, pick):
    """Token positions that start a region (never the second token of a pair) -> event positions."""
    cp = np.concatenate([[0], np.cumsum(pick)])
    return np.asarray(pos, dtype=np.int64) - cp[np.asarray(pos, dtype=np.int64)]


# ---------------------------------------------------------------- engine rows
def _rule_a(eng, pairs, emb, hw, hm):
    a = torch_long(pairs[:, 0], emb.device)
    return emb.index_select(0, a), hw.index_select(0, a), hm.index_select(0, a)


def _rule_mean(eng, pairs, emb, hw, hm):
    a, b = torch_long(pairs[:, 0], emb.device), torch_long(pairs[:, 1], emb.device)
    x = (emb.index_select(0, a).long() + emb.index_select(0, b).long()).div(2, rounding_mode="floor").to(emb.dtype)
    return x, hw.index_select(0, a), hm.index_select(0, a)


ROW_RULES = {"a": _rule_a, "mean": _rule_mean}


def torch_long(x, dev):
    import torch
    return torch.as_tensor(np.asarray(x, dtype=np.int64), device=dev)


def file_pairs(eng):
    """The dictionary of an int file with trained pair rows (ilogs/engine/intv3_ref.py 1b: meta "pairs" = {base, n,
    dict_path (a dir with pairs.npy), dict_sha256, ...}; tensors pair.in.w / pair.in.m (untied input rows) and pair.out.w /
    pair.out.m (head rows)), else None."""
    m = (getattr(eng, "meta", None) or {}).get("pairs")
    if not m:
        return None
    assert int(m.get("base", BASE)) == BASE, m
    path = m.get("dict_path") or m["path"]
    if not os.path.isabs(path) or not os.path.exists(path):  # a released model or bundle: the dictionary under PAIRS_DIR by its dir name
        path = os.path.join(PAIRS_DIR, os.path.basename(os.path.normpath(path)))
    return load_shared(path, int(m["n"]))


def _rows_file(eng, pairs, emb, hw, hm):
    """rule "file": the int file's trained rows (pair.in.* as embedding rows, x0 = requant(w m, -(FRES + E)) as every
    embedding row; pair.out.* as head rows; IntV3.embed / IntV3.logits of intv3_ref 1b)."""
    fp = file_pairs(eng)
    N = len(pairs)
    if fp is None or len(fp) < N or not np.array_equal(fp[:N], pairs):
        raise ValueError("the int file has no trained rows for this pair dictionary")
    from ilogs.engine.intv2_ref import FRES, I64, requant as rq_ref
    from ilogs.engine.intv2_fused import SATV
    import torch
    sh = torch.tensor(-(FRES + eng.E), device=emb.device)  # engine_intv3.IntV3Fast's emb32 rule
    x = rq_ref(eng.pin_w[:N].to(emb.device).to(I64) * eng.pin_m[:N].to(emb.device).to(I64)[:, None], sh).clamp(-SATV, SATV).to(emb.dtype)
    return x, eng.pout_w[:N].to(hw.device).to(hw.dtype), eng.pout_m[:N].to(hm.device).to(hm.dtype)


ROW_RULES["file"] = _rows_file


def _rows_c1(eng, pairs, emb, hw, hm):
    """rule "c1" (pairs B: per-archive dictionaries): exact integer composition of each pair's rows from its constituents'
    int8 head rows (research/compress/ilogs_research/finetune/pairs.py c1_rows; int file tensors pair.c1.{F1, F2, G1, G2}, meta pair_rule {s1, t1}).
    Input rows are in x0 units (the emb32 rule, saturated at SATV as every embedding row); head rows are int8 w with m."""
    import torch
    from safetensors import safe_open
    c1_rows = _research.load('finetune.pairs').c1_rows
    from ilogs.engine.intv2_ref import FRES
    from ilogs.engine.intv2_fused import SATV
    path = getattr(eng, "_pair_int_path", None)
    rule = ((getattr(eng, "meta", None) or {}).get("pair_rule") or {})
    if not path or "s1" not in rule:
        raise ValueError("rule c1 needs an int file with pair.c1.* tensors and meta pair_rule {s1, t1}")
    with safe_open(path, "pt", device=str(emb.device)) as f:
        cw = {k: f.get_tensor(f"pair.c1.{k}").to(torch.int64) for k in ("F1", "F2", "G1", "G2")}
    cw.update(s1=int(rule["s1"]), t1=int(rule["t1"]))
    a, b = torch_long(pairs[:, 0], hw.device), torch_long(pairs[:, 1], hw.device)
    u = lambda t: hw.index_select(0, t).to(torch.int64) * hm.index_select(0, t).to(torch.int64)[:, None]  # noqa: E731
    x, w, m = c1_rows(cw, u(a), u(b), FRES + eng.E)
    return x.clamp(-SATV, SATV).to(emb.dtype), w.to(hw.dtype), m.to(hm.dtype)


ROW_RULES["c1"] = _rows_c1


def set_engine(eng, pairs, rule, int_path=None):
    """Point the int-v3 engine at a pair dictionary (pairs int32 [N, 2]) or back to its own vocabulary (pairs None).
    Ids are then 0 .. BASE + N - 1 (eng.V = BASE + N): rows < the file's vocabulary are the file's, BASE + r is pair r, rows
    between are zero and never present. ROW_RULES[rule] gives the pair rows: "file" (trained, from the int file), "a" /
    "mean" (untrained, from the constituents). Coding always runs under a packed vocabulary (set_pack with the present ids),
    so the head and CDF cover exactly the archive's tokens and pairs; with every token id < V and every pair present, the
    packed CDF equals intv3_ref 1b's [V + n] columns (same logits, same 2 (V + n) floor; see full_pack).
    Call before set_pack / the vocabulary record (both depend on eng.V); captured graphs must be rebuilt after."""
    if hasattr(eng, "set_pairs"):  # non-CUDA backends (ilogs/mac): the int file's own pair rows, only V moves
        return eng.set_pairs(pairs, rule, int_path)
    import torch
    if int_path:
        eng._pair_int_path = int_path
    if not hasattr(eng, "_pair_base"):
        eng._pair_base = (eng.V, eng.emb32, eng.hw8, eng.hm32)
    V0, emb, hw, hm = eng._pair_base
    if pairs is None:
        eng.V, eng.emb32, eng.hw8, eng.hm32 = V0, emb, hw, hm
        return
    N = len(pairs)
    if V0 > BASE:
        raise ValueError("vocabulary overlaps the pair ids")
    V = BASE + N
    key = (sha8(pairs), rule)
    if getattr(eng, "_pair_key", None) != key:
        eng._pair_ext = None
        torch.cuda.empty_cache()
        e2 = torch.zeros(V, emb.shape[1], dtype=emb.dtype, device=emb.device); e2[:emb.shape[0]] = emb
        w2 = torch.zeros(V, hw.shape[1], dtype=hw.dtype, device=hw.device); w2[:hw.shape[0]] = hw
        m2 = torch.ones(V, dtype=hm.dtype, device=hm.device); m2[:hm.shape[0]] = hm
        x, w, m = ROW_RULES[rule](eng, pairs, emb, hw, hm)
        e2[BASE:] = x; w2[BASE:] = w; m2[BASE:] = m
        eng._pair_ext, eng._pair_key = (e2.contiguous(), w2.contiguous(), m2.contiguous()), key
    eng.V = V
    eng.emb32, eng.hw8, eng.hm32 = eng._pair_ext


def full_pack(eng, rule="file", n=None, int_path=None):
    """Engine check against intv3_ref 1b: the file's dictionary with every token id < V and every pair present, so logits
    [rows, V + n] and bounds equal IntV3.logits / IntV3.bounds (pair id BASE + r = column V + r)."""
    pairs = file_pairs(eng)[:n] if rule in ("file", "c1") else None
    set_engine(eng, pairs, rule, int_path)
    present = np.zeros(eng.V, dtype=bool); present[:eng._pair_base[0]] = True; present[BASE:] = True
    eng.set_pack(present)
    return pairs


# ---------------------------------------------------------------- archive side
def resolve(opt, eng, R, ok):
    """(pairs, mode byte) for the archive option opt (dict: dict="shared" path | "archive" | "model", n)."""
    d, n = opt.get("dict", "archive"), int(opt.get("n", 4096))
    if d == "archive":
        return top_pairs(R, ok, n), 2
    if d == "model":
        return file_pairs(eng)[:n], 1
    return load_shared(d, n), 1


def encode_record(mode, seg, rule, pairs, mk_pairs):
    out = bytearray([mode, SEGS.index(seg), RULES.index(rule)])
    if mode == 1:
        out += sha8(pairs) + _varint(len(pairs))
    else:
        from ilogs.archive.dedup import _lz
        b = _lz(_varints(pairs.reshape(-1)))
        out += _varint(len(pairs)) + _varint(len(b)) + b
    from ilogs.archive.dedup import _lz
    b = _lz(_varints(mk_pairs)) if mk_pairs is not None and len(mk_pairs) else b""
    out += _varint(len(b)) + b
    return bytes(out)


def decode_record(blob):
    from ilogs.archive.dedup import _unlz
    mode, seg, rule = blob[0], SEGS[blob[1]], RULES[blob[2]]
    pos = 3
    if mode == 1:
        sha = bytes(blob[pos:pos + 8]); pos += 8
        n, pos = _read_varint(blob, pos)
        pairs = find_shared(sha, n)
    elif mode == 2:
        n, pos = _read_varint(blob, pos)
        L, pos = _read_varint(blob, pos)
        pairs = _read_varints(_unlz(bytes(blob[pos:pos + L]))).reshape(n, 2).astype(np.int32); pos += L
    else:
        raise ValueError(f"unknown pair dictionary mode {mode}")
    L, pos = _read_varint(blob, pos)
    mkp = _read_varints(_unlz(bytes(blob[pos:pos + L]))) if L else np.zeros(0, dtype=np.int64)
    pos += L
    if pos != len(blob):
        raise ValueError("bad pair record")
    return pairs, seg, rule, mkp


def zip_side(coder, opt, res, mk, counts_res):
    """Pack the residual of every input. res: list of int32 arrays (residual tokens per input); mk: per input the residual
    indices that follow a hole (splice markers) or None. Returns (events per input as lists, event markers per input or None,
    event cuts per input or None (seg "tokens"), record bytes, stats)."""
    seg = opt.get("seg", "tokens")
    rule = opt.get("rule", "a")
    offs = np.concatenate([[0], np.cumsum(counts_res)]).astype(np.int64)
    R = np.concatenate(res).astype(np.int64) if len(res) else np.zeros(0, np.int64)
    starts = [offs[:-1]]
    tcuts = None
    if mk is not None:
        starts += [np.asarray(m, dtype=np.int64) + offs[k] for k, m in enumerate(mk)]
    if seg == "tokens":  # today's segment cuts over tokens + markers, then packed inside each segment
        tcuts = []
        for k in range(len(res)):
            n = int(counts_res[k])
            if mk is not None:
                cu = coder._mk_cuts(n, np.asarray(mk[k], dtype=np.int64))
            else:
                cu = list(range(0, n, coder.segment)) + [n]
            tcuts.append(np.asarray(cu, dtype=np.int64))
            starts.append(tcuts[-1][:-1] + offs[k])
    st = np.unique(np.concatenate(starts)) if starts else np.zeros(0, np.int64)
    ok = packable(R, st)
    pairs, mode = resolve(opt, coder.eng, R, ok)
    pairs = np.asarray(pairs, dtype=np.int32)
    ev, pick, cp = pack_cp(R, ok, pairs)
    thin = float(os.environ.get("ILOGS_PAIRS_MIN_PER_M") or opt.get("min_per_m", 0) or 0)  # zip-side only: pairs used fewer than thin per 1M residual tokens are not packed
    n_drop = 0
    if thin > 0 and len(pairs):  # (ranks kept, so the record, the rows and the decoder are unchanged; fewer head columns present)
        use = np.bincount(ev[ev >= BASE] - BASE, minlength=len(pairs))
        weak = (use > 0) & (use < thin * len(R) / 1e6)
        n_drop = int(weak.sum())
        if n_drop:
            sub = pairs.copy(); sub[weak] = -2  # never matches a token
            ev, pick, cp = pack_cp(R, ok, sub)
    eoffs = offs - cp[offs]
    evs = [ev[eoffs[k]:eoffs[k + 1]] for k in range(len(res))]
    emk, mkp = None, None
    if mk is not None:
        emk, mkp = [], []
        for k, m in enumerate(mk):
            g = np.asarray(m, dtype=np.int64) + offs[k]
            emk.append(g - cp[g] - eoffs[k])
            c = cp[g] - cp[offs[k]]
            mkp.append(np.diff(np.concatenate([[0], c])))
        mkp = np.concatenate(mkp) if mkp else np.zeros(0, np.int64)
    ecuts = None
    if tcuts is not None:
        ecuts = [(tc + offs[k] - cp[tc + offs[k]] - eoffs[k]).tolist() for k, tc in enumerate(tcuts)]
    rec = encode_record(mode, seg, rule, pairs, mkp)
    stats = dict(pair_n=len(pairs), pair_mode="shared" if mode == 1 else "archive", pair_seg=seg, pair_rule=rule,
                 events=int(len(ev)), pairs_packed=int(pick.sum()), events_saved_pct=round(100 * pick.sum() / max(len(R), 1), 2),
                 pairs_present=int(np.count_nonzero(np.bincount(ev[ev >= BASE] - BASE, minlength=1))), pairs_thinned=n_drop, pair_rec_bytes=len(rec), pair_mk_bytes=len(rec) - 3 - (9 if mode == 1 else 0))
    return evs, emk, ecuts, pairs, rule, rec, stats


def unzip_mk(mk_tok, mkp):
    """Event marker positions per input from the token positions and the record's per-marker pair counts."""
    out, q = [], 0
    for m in mk_tok:
        c = np.cumsum(mkp[q:q + len(m)]); q += len(m)
        out.append(np.asarray(m, dtype=np.int64) - c)
    if q != len(mkp):
        raise ValueError("marker record length mismatch")
    return out
