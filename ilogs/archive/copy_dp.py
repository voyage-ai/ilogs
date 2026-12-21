"""Zip-time copy hints (ILOGS_COPY_DP=1, report 01c Sec. 7): a measured-price dynamic program adds copy spans on top of the
archive's native far/near copies, and only the segments whose parse changed are scored again.

Pass 1 is the ordinary archive zip (same events, markers, cuts and bytes as EngineCoder.compress_tokens_many), but it keeps
every segment's coded bytes and each token's real integer interval bits. The DP (01c's `passdp_parse.plan`, with those
prices and a splice price) proposes extra copies in the literal gaps. Each pass-1 segment gets the DP's estimated bit gain;
the segments with the most gain per event are selected in chunks until their events reach FRAC of the archive's (the pass-2
scoring budget) or a chunk's real saving per scored event drops below RATE, the new copies are clipped to the selected segments, and pass 2 re-packs the residual with the same pair dictionary,
cuts it at the pass-1 segment starts (stored segment lengths: the decoder takes any cuts) and scores only the segments whose
events or markers differ. A selected segment is kept only if its real coded bytes plus an estimate of its copy-list cost
went down; the rest return to pass 1 (a last small round scores any segment that changed through a neighbour). If the
complete archive is not smaller than pass 1, pass 1 is written.

Everything that fixes the model's distribution comes from pass 1: gains, the vocabulary record (a pass-2 event outside it
reverts its segment) and the pair dictionary. Each segment's bounds depend only on its own events and markers (exact integer
engine), so a reused segment is the same bytes. The decoder is the stock GB archive reader: copies are ordinary rows of the
copy list (targets in order, sources earlier, overlap expanded forward), markers follow from the copy list, the pair record
carries the new per-marker pair counts.

Knobs (zip only; the decoder needs none): ILOGS_COPY_DP_FRAC (0.25: pass-2 events budget), ILOGS_COPY_DP_LAM (0: bits per
predicted speculative round, 01c Table 11's speed price), ILOGS_COPY_DP_OPEN (28: splice price in bits), ILOGS_COPY_DP_CB (3.8:
header bytes charged per new copy), ILOGS_COPY_DP_SPEED (0: bytes credited per removed event when keeping a segment),
ILOGS_COPY_DP_MIN (16: least estimated gain in bits for a segment to be selected), ILOGS_COPY_DP_DENS (0: least estimated
gain in bits per event of a selected segment), ILOGS_COPY_DP_CHUNK (0.04) / _RATE (15): pass 2 scores the selection in chunks
of 4% of the events, best estimated gain per event first, and stops after a chunk whose kept segments saved fewer than 15 bytes
per 1000 scored events (prose and syslog stop early; FRAC stays the cap).
ILOGS_COPY_DP_GATE (0.05; 0 = off): before the DP, a sampled parse (1/64 of the tokens, at least 4M, in runs of 16 blocks, each
after 192 blocks that only feed the source tables) estimates each covered segment's gain; the DP
runs only if at least GATE of the covered events sit in segments of estimated gain >= 0.2 bits per event (dp_gate_share;
dp_share_full is the same share from the full DP).
"""
from ilogs import _research  # research options only (ilogs/_research.py)
import json
import math
import os
import time

import numpy as np
from numba import njit

from ilogs.engine import vllm_coder as vc
from ilogs.engine.vllm_coder import MAGIC, _varint

ON = os.environ.get("ILOGS_COPY_DP", "0") == "1"
FRAC = float(os.environ.get("ILOGS_COPY_DP_FRAC", 0.25))
LAM = float(os.environ.get("ILOGS_COPY_DP_LAM", 0.0))
OPEN = float(os.environ.get("ILOGS_COPY_DP_OPEN", 28.0))
CB = float(os.environ.get("ILOGS_COPY_DP_CB", 3.8))
SPEED = float(os.environ.get("ILOGS_COPY_DP_SPEED", 0.0))
MIN_GAIN = float(os.environ.get("ILOGS_COPY_DP_MIN", 16.0))
DENS = float(os.environ.get("ILOGS_COPY_DP_DENS", 0.0))
CHUNK = float(os.environ.get("ILOGS_COPY_DP_CHUNK", 0.04))  # pass 2 scores the selection in chunks of this share of the events
RATE = float(os.environ.get("ILOGS_COPY_DP_RATE", 15.0))  # and stops after a chunk that saved fewer bytes per 1000 scored events
SCORE_PIPE = int(os.environ.get("ILOGS_DP_SCORE_PIPE", "0"))  # pass scoring in K segment groups, coding overlapped with the GPU
UNION = os.environ.get("ILOGS_DP_UNION", "0") == "1"  # final parse = the pass-2 chunks' own clipped copies (no pass-3 rescoring of
# segments whose copies were clipped against a neighbour that another chunk accepted); changes the bytes
SPEC_SEL = os.environ.get("ILOGS_DP_SPEC_SEL", "1") == "1"  # default on since v19.3 (A/B 2678069: same bytes, PairLogs zip -7.1% with SPLIT)  # pass 2: build the next chunk's parse in a thread while the GPU scores this one
SPLIT = os.environ.get("ILOGS_DP_SPLIT", "1") == "1"  # default on since v19.3  # plan's source search in a background thread during pass 1 (research/compress/ilogs_research/copy_dp_split.py)
GATE = float(os.environ.get("ILOGS_COPY_DP_GATE", 0.05))  # least share of sampled events in segments of estimated gain >= GATE_DENS
GATE_DENS = 0.2  # bits per event
# parsed share of the tokens (at least GATE_MIN tokens) in runs of GATE_RUN blocks, each after GATE_WARM remembered blocks (3M
# tokens: the 2M-slot source table is then mostly as full as after the whole history)
GATE_FRAC, GATE_MIN, GATE_RUN, GATE_WARM = 1 / 64, 4 << 20, 16, 192
BINS = (0.0, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0)  # density bins of the dp_hist stat

# ------------------------------------------------------------------ the DP (01c passdp_parse.plan, plus each copy's cost)
BLOCK = 16384
WINDOW = 2048
MAX_MATCH = 96
MENU = (6, 8, 12, 16, 24, 32, 48, 64)


@njit(cache=True)
def _seed(x, i, mask):
    h = np.uint64(1469598103934665603)
    for k in range(6):
        h = (h ^ np.uint64(x[i + k])) * np.uint64(1099511628211)
    return int((h ^ (h >> np.uint64(29))) & np.uint64(mask))


@njit(cache=True)
def _exact_length(x, i, j, end):
    if not 0 <= j < i:
        return 0
    n = 0
    cap = min(MAX_MATCH, end - i)
    while n < cap and x[i + n] == x[j + n]:
        n += 1
    return n


@njit(cache=True)
def _remember(x, i, table, singles):
    if i + 6 <= len(x):
        table[_seed(x, i, len(table) - 1)] = i
    singles[x[i]] = i


@njit(cache=True)
def _edge(length, distance, aligned, repeat):
    address = 10.0 if aligned else 8.0 + 0.80 * math.log2(1 + distance)
    if repeat:
        address -= 2.0
    return address + 0.8 * math.log2(1 + length)


@njit(cache=True)
def plan(x, anchors, prices, lam, opening, table_bits=21, active=None):
    """Copies over x (int32 tokens) around the fixed anchors (int64 [k, 3], target order): rows (i, j, n, new) and each new
    copy's estimated cost in bits (address, length and the splice price when it opens a hole); a literal costs prices[i]
    plus lam per predicted speculative round. active (uint8 per BLOCK of x, optional; the sampled gate): blocks marked 2 are
    parsed, 1 only remembered as sources, 0 skipped."""
    table = np.full(1 << table_bits, -1, np.int32)
    singles = np.full(int(x.max()) + 1 if len(x) else 1, -1, np.int32)
    last2 = np.full(1 << 17, -1, np.int32)
    sources = np.empty((BLOCK, 4), np.int32)
    lengths = np.empty((BLOCK, 4), np.int16)
    drafter = np.empty(BLOCK, np.int32)
    literal = np.empty(BLOCK, np.float64)
    cost = np.empty((2, BLOCK + 1), np.float64)
    take = np.empty((2, BLOCK), np.int16)
    origin = np.empty((2, BLOCK), np.int32)
    ecost = np.empty((2, BLOCK), np.float64)
    result = np.empty((max(128, 2 * len(anchors)), 4), np.int64)
    rcost = np.empty(len(result), np.float64)
    left = 0
    left_dist = 0
    num = 0
    for index in range(len(anchors) + 1):
        has_next = index < len(anchors)
        stop = anchors[index, 0] if has_next else len(x)
        right_dist = stop - anchors[index, 1] if has_next else 0
        for begin in range(left, stop, BLOCK):
            end = min(stop, begin + BLOCK)
            m = end - begin
            if active is not None and active[begin // BLOCK] < 2:
                if active[begin // BLOCK] == 1:
                    for i in range(begin, end):
                        _remember(x, i, table, singles)
                left_dist = 0
                continue
            tiny = stop - left <= 8 and left_dist > 0 and right_dist > 0
            for t in range(m):
                i = begin + t
                h = ((int(x[i - 2]) * 1000003 ^ int(x[i - 1])) & (len(last2) - 1)) if t >= 2 else 0
                p = last2[h] if t >= 2 else -1
                drafter[t] = p if (p >= begin + 2 and i - p <= WINDOW and x[p - 2] == x[i - 2] and x[p - 1] == x[i - 1]) else -1
                if t >= 2:
                    last2[h] = i
                sources[t, 0] = table[_seed(x, i, len(table) - 1)] if i + 6 <= end else -1
                sources[t, 1] = i - left_dist if left_dist and i - left <= 128 else -1
                sources[t, 2] = i - right_dist if right_dist and stop - i <= 128 else -1
                sources[t, 3] = singles[x[i]] if tiny else -1
                for c in range(4):
                    lengths[t, c] = _exact_length(x, i, sources[t, c], end)
                _remember(x, i, table, singles)
            # one predicted round is shared by a verified draft prefix (up to three) and its first miss
            t = 0
            while t < m:
                p = drafter[t]
                hits = 0
                while p >= 0 and hits < 3 and t + hits < m and x[begin + t + hits] == x[p + hits]:
                    hits += 1
                advance = min(m - t, hits + 1)
                for k in range(advance):
                    literal[t + k] = prices[begin + t + k] + lam / advance
                t += advance
            cost[0, m] = opening if has_next and end == stop else 0.0
            cost[1, m] = 0.0
            for t in range(m - 1, -1, -1):
                best = 1e30
                best_l = 0
                best_j = -1
                best_e = 0.0
                for c in range(4):
                    n = lengths[t, c]
                    j = sources[t, c]
                    aligned = c == 1 or c == 2
                    if n == 0 or (n < 6 and not tiny and not aligned):
                        continue
                    dist = begin + t - j
                    for k in MENU:
                        if k >= n:
                            break
                        e = _edge(k, dist, aligned, tiny)
                        if e + cost[1, t + k] < best:
                            best, best_l, best_j, best_e = e + cost[1, t + k], k, j, e
                    e = _edge(n, dist, aligned, tiny)
                    if e + cost[1, t + n] < best:
                        best, best_l, best_j, best_e = e + cost[1, t + n], n, j, e
                ordinary = literal[t] + cost[0, t + 1]
                for state in range(2):
                    copy = best + (opening if state == 0 else 0.0)
                    if copy < ordinary:
                        cost[state, t] = copy
                        take[state, t] = best_l
                        origin[state, t] = best_j
                        ecost[state, t] = best_e + (opening if state == 0 else 0.0)
                    else:
                        cost[state, t] = ordinary
                        take[state, t] = 0
                        origin[state, t] = -1
            t = 0
            state = int(begin == left and left_dist > 0)
            while t < m:
                n = take[state, t]
                if not n:
                    state = 0
                    t += 1
                    continue
                if num == len(result):
                    larger = np.empty((2 * num, 4), np.int64)
                    larger[:num] = result
                    result = larger
                    lc = np.empty(2 * num, np.float64)
                    lc[:num] = rcost
                    rcost = lc
                result[num, 0] = begin + t
                result[num, 1] = origin[state, t]
                result[num, 2] = n
                result[num, 3] = 1
                rcost[num] = ecost[state, t]
                num += 1
                t += n
                state = 1
        if has_next:
            i, j, n = anchors[index]
            if num == len(result):
                larger = np.empty((2 * num, 4), np.int64)
                larger[:num] = result
                result = larger
                lc = np.empty(2 * num, np.float64)
                lc[:num] = rcost
                rcost = lc
            result[num, 0] = i
            result[num, 1] = j
            result[num, 2] = n
            result[num, 3] = 0
            rcost[num] = 0.0
            num += 1
            if active is None or active[i // BLOCK] > 0:
                for k in range(i, i + n):
                    _remember(x, k, table, singles)
            left = i + n
            left_dist = i - j
    return result[:num], rcost[:num]


# ------------------------------------------------------------------ segments
def _key_eq(a, b):
    return len(a) == len(b) and np.array_equal(a, b)


def _seg_piece(lo, hi, n):
    enc = vc.Encoder()
    vc._native.encode_bounds(enc._state, np.ascontiguousarray(lo), np.ascontiguousarray(hi))
    data, padding = enc.finish()
    return _varint(n) + _varint(8 * len(data) + padding) + data


def _score(coder, segs, segm):
    """coded pieces of the segments (the engine's zip bounds with markers), and per-event bits."""
    if not segs:
        return [], [], 0.0
    def enc(lohi, ss):
        pc, bt = [], []
        for (lo, hi), s in zip(lohi, ss):
            pc.append(_seg_piece(lo, hi, len(s)))
            bt.append(30.0 - np.log2(np.maximum(np.asarray(hi, np.float64) - np.asarray(lo, np.float64), 1.0)))
        return pc, bt
    full = max(1, coder.zip_rows // max(1, getattr(coder, "ring_rows", 0) or coder.zip_rows))  # segments that fill one zip call
    if SCORE_PIPE > 1 and len(segs) >= 4 * SCORE_PIPE * full:  # (smaller groups would leave the calls part empty: pass 2 chunks)  # ILOGS_DP_SCORE_PIPE = K: K groups of segments; a thread codes group g
        # while the GPU scores group g + 1 (a segment's bounds depend only on its own events: same pieces)
        from concurrent.futures import ThreadPoolExecutor
        ln = np.cumsum([len(x) for x in segs])
        cuts = [0] + [int(np.searchsorted(ln, ln[-1] * q / SCORE_PIPE)) + 1 for q in range(1, SCORE_PIPE)] + [len(segs)]
        cuts = sorted(set(min(c, len(segs)) for c in cuts))
        gpu, futs = 0.0, []
        with ThreadPoolExecutor(1) as ex:
            for a, b in zip(cuts[:-1], cuts[1:]):
                t = time.time()
                lohi = coder._zip_bounds_mk(segs[a:b], segm[a:b])
                gpu += time.time() - t
                futs.append(ex.submit(enc, lohi, segs[a:b]))
            pieces, bits = [], []
            for f in futs:
                pc, bt = f.result(); pieces += pc; bits += bt
        return pieces, bits, gpu
    t = time.time()
    lohi = coder._zip_bounds_mk(segs, segm)
    gpu = time.time() - t
    pieces, bits = enc(lohi, segs)
    return pieces, bits, gpu


def _heads(coder, evs, flags):
    heads = [MAGIC + coder.fp + _varint(len(t)) for t in evs]
    if coder.hoist:
        fl = flags or [False] * len(evs)
        heads = [h + bytes([int(f)]) for h, f in zip(heads, fl)]
    if coder.frame2:
        heads = [h + b"\x00" for h in heads]  # stored segment lengths (cuts are never the uniform ones here)
    return heads


def _cap_cuts(coder, n, m, bounds):
    """bounds (event starts, ascending, 0 first) plus n; any piece holding more than `segment` positions is cut further."""
    cuts = []
    b = list(bounds) + [n]
    for a, z in zip(b[:-1], b[1:]):
        if z <= a:
            continue
        mm = m[(m >= a) & (m < z)] - a
        if (z - a) + len(mm) <= coder.segment:
            cuts.append(a)
        else:
            cuts += [a + c for c in coder._mk_cuts(z - a, mm)[:-1]]
    return cuts + [n]


# ------------------------------------------------------------------ the archive path
class Pass:
    """One parse of the archive: per input its events, event markers and segment cuts; per segment its events, markers and
    the pass-1 segment it came from."""

    def __init__(self, keep, evs, mk, cuts, prec, src):
        self.keep, self.evs, self.mk, self.cuts, self.prec, self.src = keep, evs, mk, cuts, prec, src
        self.segs, self.segm, self.owner = [], [], []
        for i, (e, m, cu) in enumerate(zip(evs, mk, cuts)):
            m = np.asarray(m, dtype=np.int64)
            for a, b in zip(cu[:-1], cu[1:]):
                self.segs.append(e[a:b]); self.segm.append(m[(m >= a) & (m < b)] - a); self.owner.append(i)


def _events(G, offs, keep, pr, starts_g, P, T):
    """events, event markers, record pair counts per marker and event segment starts of the inputs T under keep (pass 2): the
    residual of each input packed with the pass-1 pair dictionary; packing restarts at inputs, markers and the pass-1 segment
    starts (starts_g: per input, G positions), so a segment whose tokens did not change packs the same."""
    from ilogs.archive.gb import markers
    T = list(T)
    sub = np.concatenate([[offs[k], offs[k + 1]] for k in T]).reshape(-1, 2) if T else np.zeros((0, 2), np.int64)
    kps = [keep[a:b] for a, b in sub]
    mk_tok = [markers(kp, np.array([0, len(kp)]))[0] for kp in kps]
    cnt = np.array([int(kp.sum()) for kp in kps], dtype=np.int64)
    roffs = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
    R = np.concatenate([G[a:b][kp] for (a, b), kp in zip(sub, kps)]).astype(np.int64) if T else np.zeros(0, np.int64)
    sres = []
    for (a, b), kp, k in zip(sub, kps, T):
        ck = np.concatenate([[0], np.cumsum(kp)])
        sres.append(ck[np.asarray(starts_g[k], dtype=np.int64) - a])
    if pr is None:
        return [R[roffs[q]:roffs[q + 1]] for q in range(len(T))], mk_tok, [np.zeros(0, np.int64)] * len(T), sres
    starts = np.unique(np.concatenate([roffs[:-1]] + [m + roffs[q] for q, m in enumerate(mk_tok)] + [x + roffs[q] for q, x in enumerate(sres)]))
    ok = P.packable(R, starts)
    ev, pick = P.pack(R, ok, pr)
    cp = np.concatenate([[0], np.cumsum(pick)])
    eoffs = roffs - cp[roffs]
    evs = [ev[eoffs[q]:eoffs[q + 1]] for q in range(len(T))]
    emk, mkp = [], []
    for q, m in enumerate(mk_tok):
        g = np.asarray(m, dtype=np.int64) + roffs[q]
        emk.append(g - cp[g] - eoffs[q])
        mkp.append(np.diff(np.concatenate([[0], cp[g] - cp[roffs[q]]])))
    ecut = [x - (cp[x + roffs[q]] - cp[roffs[q]]) for q, x in enumerate(sres)]
    return evs, emk, mkp, ecut


@njit(cache=True)
def _varints(a):
    out = np.empty(10 * len(a), np.uint8)
    p = 0
    for v in a:
        while v >= 128:
            out[p] = (v & 127) | 128
            p += 1
            v >>= 7
        out[p] = v
        p += 1
    return out[:p]


def encode_cols(copies):
    """dedup.encode_copies_cols (same bytes), with the varints in numba and the three LZMA columns in threads."""
    from concurrent.futures import ThreadPoolExecutor
    from ilogs.archive.dedup import _lz
    c = np.asarray(copies, dtype=np.int64).reshape(-1, 3)
    if not len(c):
        return b""
    i, j, L = c[:, 0], c[:, 1], c[:, 2]
    gap = i - np.concatenate([[0], i[:-1] + L[:-1]])
    cols = [_varints(np.ascontiguousarray(x)).tobytes() for x in (gap, i - j, L)]
    with ThreadPoolExecutor(3) as ex:
        zs = list(ex.map(_lz, cols))
    return b"".join(_varint(len(z)) + z for z in zs)


def _rec_mkp(blob, P):
    """the per-marker pair counts of a pair record (pairs.decode_record without loading the dictionary)."""
    from ilogs.archive.dedup import _unlz
    pos = 3
    if blob[0] == 1:
        pos += 8
        _, pos = P._read_varint(blob, pos)
    else:
        _, pos = P._read_varint(blob, pos)
        L, pos = P._read_varint(blob, pos); pos += L
    L, pos = P._read_varint(blob, pos)
    return P._read_varints(_unlz(bytes(blob[pos:pos + L]))) if L else np.zeros(0, dtype=np.int64)


def _clip(new, sel, seg_g0, keep1):
    """new copies (rows i, j, n) clipped to the selected pass-1 segments (sel bool per segment, starting at G positions
    seg_g0); a clipped copy may not remove the token right before an unselected segment's first kept token (that token's
    marker would change)."""
    if not len(new):
        return new.reshape(-1, 3)
    N = len(keep1)
    i, j, n = new[:, 0], new[:, 1], new[:, 2]
    sa = np.searchsorted(seg_g0, i, side="right") - 1
    sb = np.searchsorted(seg_g0, i + n - 1, side="right") - 1
    one = sa == sb
    full = one & sel[sa]
    ii, jj, nn = i[full], j[full], n[full].copy()
    e = ii + nn
    ec = np.minimum(e, N - 1)
    se = np.searchsorted(seg_g0, ec, side="right") - 1
    nn -= ((e < N) & ~sel[se] & keep1[ec] & keep1[ec - 1]).astype(np.int64)
    out = [np.stack([ii, jj, nn], 1)[nn > 0]]
    part = []
    for i_, j_, n_ in new[~one & (sel[sa] | sel[sb] | (sb - sa > 1))].tolist():
        pos = np.arange(i_, i_ + n_)
        s = sel[np.searchsorted(seg_g0, pos, side="right") - 1]
        d = np.diff(np.concatenate([[0], s.astype(np.int8), [0]]))
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            e_ = i_ + b
            if e_ < N and not sel[np.searchsorted(seg_g0, e_, side="right") - 1] and keep1[e_] and keep1[e_ - 1]:
                b -= 1
            if b > a:
                part.append((i_ + a, j_ + a, b - a))
    out.append(np.asarray(part, dtype=np.int64).reshape(-1, 3))
    c = np.concatenate(out)
    return c[np.argsort(c[:, 0], kind="stable")]


def _drop(keep, copies):
    """keep with the copies' targets set False (in place)."""
    if len(copies):
        n = copies[:, 2]
        idx = np.repeat(copies[:, 0] - np.concatenate([[0], np.cumsum(n)[:-1]]), n) + np.arange(int(n.sum()))
        keep[idx] = False
    return keep


def _gate_act(n):
    """the gate's block mask (2 parse, 1 remember, 0 skip) for n tokens."""
    nb = (n + BLOCK - 1) // BLOCK
    frac = min(1.0, max(GATE_FRAC, GATE_MIN / max(1, n)))
    act = np.full(nb, 2, dtype=np.uint8)
    if frac < 1.0:
        period = max(GATE_RUN + 1, int(round(GATE_RUN / frac)))
        r = np.arange(nb) % period
        act = np.where(r >= period - GATE_RUN, 2, np.where(r >= period - GATE_RUN - GATE_WARM, 1, 0)).astype(np.uint8)
    return act


def run(coder, G, offs, keep1, copies1, res1, mk1, pr, prec1, present, flags, st, cb1=None):
    """Pass 1 + DP + pass 2. Returns dict(bodies, changed[, copies, keep, mk, prec, events]) of the smaller archive (changed
    False: pass 1); adds dp_* entries to st."""
    from ilogs.archive import pairs as P
    t_all = time.time()
    n_in = len(offs) - 1
    res1 = [np.asarray(r, dtype=np.int64) for r in res1]
    mk1 = [np.asarray(m, dtype=np.int64) for m in mk1]
    cuts1 = [coder._mk_cuts(len(e), m) for e, m in zip(res1, mk1)]
    p1 = Pass(keep1, res1, mk1, cuts1, prec1, None)
    p1.src = np.arange(len(p1.segs))
    bg = None
    if SPLIT and FRAC > 0 and len(G):  # ILOGS_DP_SPLIT: the plans' source search (tokens and anchors only) runs during pass 1
        copy_dp_split = _research.load('copy_dp_split')
        bg = copy_dp_split.Background(G.astype(np.int32), np.ascontiguousarray(copies1, dtype=np.int64), _gate_act(len(G)) if GATE > 0 else None)
    pieces1, bits1, gpu1 = _score(coder, p1.segs, p1.segm)
    heads1 = _heads(coder, res1, flags)
    t_p1 = time.time() - t_all
    st.update(dp_pass1_s=round(t_p1, 2), dp_pass1_gpu_s=round(gpu1, 2))

    def bodies_of(heads, pieces, owner):
        out = [bytearray(h) for h in heads]
        for i, pc in zip(owner, pieces):
            out[i] += pc
        return [bytes(b) for b in out]

    fallback = dict(bodies=bodies_of(heads1, pieces1, p1.owner), changed=False)
    coder.stats["zip_gpu_s"] = gpu1
    if not len(p1.segs) or FRAC <= 0:
        st.update(dp_skipped="empty or FRAC 0")
        return fallback
    # ---- prices (bits per G token; a pair's bits split over its two tokens) and pass-1 segments in G coordinates
    t = time.time()
    prices = np.zeros(len(G), dtype=np.float64)
    gpos_in = [offs[k] + np.flatnonzero(keep1[offs[k]:offs[k + 1]]) for k in range(n_in)]
    seg_g0 = np.empty(len(p1.segs), dtype=np.int64)  # G position where each pass-1 segment starts (its input's start for the first)
    starts_g = [[] for _ in range(n_in)]
    tok_pos = np.zeros(n_in, dtype=np.int64)
    for s, (e, b, i) in enumerate(zip(p1.segs, bits1, p1.owner)):
        w = 1 + (e >= P.BASE).astype(np.int64) if pr is not None else np.ones(len(e), np.int64)
        a = tok_pos[i]; nt = int(w.sum())
        gp = gpos_in[i][a:a + nt]
        prices[gp] = np.repeat(b / w, w)
        seg_g0[s] = offs[i] if a == 0 else gp[0]
        starts_g[i].append(seg_g0[s])
        tok_pos[i] += nt
    seg_g1 = np.empty_like(seg_g0)
    for s in range(len(seg_g0)):
        last = s + 1 == len(seg_g0) or p1.owner[s + 1] != p1.owner[s]
        seg_g1[s] = offs[p1.owner[s] + 1] if last else seg_g0[s + 1]
    st["dp_prices_s"] = round(time.time() - t, 2)
    seg_first = np.concatenate([[0], np.cumsum([len(c) - 1 for c in cuts1])])[:-1]
    if pr is not None:
        mkp_all = _rec_mkp(prec1, P)
        mkp1 = np.split(mkp_all, np.cumsum([len(m) for m in mk1])[:-1]) if len(mk1) else []
    else:
        mkp1 = [np.zeros(0, np.int64)] * n_in
    nev = np.array([len(e) for e in p1.segs], dtype=np.int64)
    x32 = G.astype(np.int32)
    anchors = np.ascontiguousarray(copies1, dtype=np.int64)
    # ---- gate: parse a sample of runs of blocks (the rest only feeds the source tables) and skip the DP when few events
    # sit in segments of estimated gain >= GATE_DENS bits per event
    if GATE > 0:
        t = time.time()
        act = _gate_act(len(G))
        cps, ecs = bg.plan("gate", prices, LAM, OPEN, act) if bg is not None else plan(x32, anchors, prices, LAM, OPEN, 21, act)
        nw = cps[:, 3] == 1
        ns, nc = cps[nw, :3], ecs[nw]
        cs0 = np.concatenate([[0.0], np.cumsum(prices)])
        g0 = cs0[ns[:, 0] + ns[:, 2]] - cs0[ns[:, 0]] - nc
        sg = np.bincount(np.searchsorted(seg_g0, ns[:, 0], side="right") - 1, weights=g0, minlength=len(seg_g0))
        ca = np.concatenate([[0], np.cumsum(act == 2)])
        b0, b1_ = seg_g0 // BLOCK, (seg_g1 - 1) // BLOCK
        cov = (ca[b1_ + 1] - ca[b0]) == (b1_ - b0 + 1)  # every block of the segment parsed
        dense = sg / np.maximum(nev, 1) >= GATE_DENS
        share = float(nev[cov & dense].sum()) / max(1, int(nev[cov].sum()))
        st.update(dp_gate_s=round(time.time() - t, 2), dp_gate_share=round(share, 4), dp_gate_segments=int(cov.sum()))
        if share < GATE:
            st.update(dp_skipped="gate", dp_total_s=round(time.time() - t_all, 2))
            return fallback
    # ---- DP
    t = time.time()
    cp, ecost = bg.plan("full", prices, LAM, OPEN) if bg is not None else plan(x32, anchors, prices, LAM, OPEN)
    if bg is not None:
        st["dp_split_wait_s"] = round(bg.wait_s, 2)
    isnew = cp[:, 3] == 1
    new, ncost = cp[isnew, :3], ecost[isnew]
    cs = np.concatenate([[0.0], np.cumsum(prices)])
    gain = cs[new[:, 0] + new[:, 2]] - cs[new[:, 0]] - ncost
    st.update(dp_s=round(time.time() - t, 2), dp_new_copies=int(len(new)), dp_new_tokens=int(new[:, 2].sum()), dp_est_gain_bits=float(gain.sum()))
    if not len(new):
        st.update(dp_skipped="no copies")
        return fallback
    # ---- select pass-1 segments by estimated gain per event, within the pass-2 budget
    t = time.time()
    sidx = np.searchsorted(seg_g0, new[:, 0], side="right") - 1
    seg_gain = np.bincount(sidx, weights=gain, minlength=len(seg_g0))
    st["dp_share_full"] = round(float(nev[seg_gain / np.maximum(nev, 1) >= GATE_DENS].sum()) / max(1, int(nev.sum())), 4)
    budget = FRAC * nev.sum()
    order = np.argsort(-seg_gain / np.maximum(nev, 1), kind="stable")
    dens = seg_gain / np.maximum(nev, 1)
    cand = order[(seg_gain[order] >= MIN_GAIN) & (dens[order] >= DENS)]  # by estimated gain per event, best first

    def build(sel, U=None):
        add = _clip(new[sel[sidx]] if U is None else U, sel, seg_g0, keep1)
        allc = np.concatenate([copies1, add]) if len(add) else copies1
        allc = allc[np.argsort(allc[:, 0], kind="stable")]
        keep = _drop(keep1.copy(), add)
        T = np.unique(np.asarray(p1.owner)[sel]) if sel.any() else np.zeros(0, np.int64)
        evs, emk, mkps, cuts = list(res1), list(mk1), list(mkp1), list(cuts1)
        tev, tmk, tmkp, tcut = _events(G, offs, keep, pr, starts_g, P, T)
        for q, k in enumerate(T.tolist()):
            evs[k], emk[k], mkps[k] = tev[q], tmk[q], tmkp[q]
            cuts[k] = _cap_cuts(coder, len(tev[q]), tmk[q], np.unique(tcut[q]))
        p = Pass(keep, evs, emk, cuts, None, None)
        # pass-1 segment of each pass-2 segment (by its first event's G position); untouched inputs keep pass 1's
        src = []
        touched = np.zeros(n_in, dtype=bool); touched[T] = True
        for i in range(n_in):
            if not touched[i]:
                src.append(seg_first[i] + np.arange(len(cuts1[i]) - 1)); continue
            e = evs[i]
            w = 1 + (e >= P.BASE).astype(np.int64) if pr is not None else np.ones(len(e), np.int64)
            tstart = np.concatenate([[0], np.cumsum(w)])
            gp = offs[i] + np.flatnonzero(keep[offs[i]:offs[i + 1]])
            src.append(np.searchsorted(seg_g0, gp[tstart[np.asarray(cuts[i][:-1], dtype=np.int64)]], side="right") - 1)
        p.src = np.concatenate(src).astype(np.int64) if src else np.zeros(0, np.int64)
        p.copies, p.add, p.mkp = allc, add, (np.concatenate(mkps) if pr is not None and mkps else None)
        p.touched = touched
        return p

    def lookup(p, cache):
        """pieces of p's segments from pass 1 or the cache (None where they must be scored)."""
        out = []
        for k, (e, m, s, i) in enumerate(zip(p.segs, p.segm, p.src, p.owner)):
            pc = None
            if not p.touched[i]:
                pc = pieces1[s]
            elif _key_eq(e, p1.segs[s]) and _key_eq(m, p1.segm[s]):
                pc = pieces1[s]
            else:
                pc = cache.get((e.tobytes(), m.tobytes()))
            out.append(pc)
        return out

    def complete(p, cache):
        pcs = lookup(p, cache)
        miss = [k for k, pc in enumerate(pcs) if pc is None]
        for k in miss:  # stat: rescored events before the first event that differs from the pass-1 segment (a prefix rescoring could skip)
            a, b = p.segs[k], p1.segs[p.src[k]]
            L = min(len(a), len(b))
            d = np.flatnonzero(a[:L] != b[:L])
            f = int(d[0]) if len(d) else L
            st["dp_same_prefix_events"] = st.get("dp_same_prefix_events", 0) + f
            st["dp_prefix_skip_2560"] = st.get("dp_prefix_skip_2560", 0) + max(0, f - 2560)
        sc, _, g = _score(coder, [p.segs[k] for k in miss], [p.segm[k] for k in miss])
        for k, pc in zip(miss, sc):
            pcs[k] = pc; cache[(p.segs[k].tobytes(), p.segm[k].tobytes())] = pc
        return pcs, len(miss), int(sum(len(p.segs[k]) for k in miss)), g

    def vocab_bad(p):
        bad = np.zeros(len(seg_g0), dtype=bool)
        if present is None:
            return bad
        for e, s, i in zip(p.segs, p.src, p.owner):
            if p.touched[i] and len(e) and ((e >= len(present)).any() or not present[np.minimum(e, len(present) - 1)].all()):
                bad[s] = True
        return bad

    def clean(csel, rv=None, U=None):
        """build csel; a segment whose events leave the vocabulary record goes back to pass 1 (with every selected segment of
        its input if the bad segment was not selected itself)."""
        for it in range(32):
            p = build(csel, U)
            bad = vocab_bad(p) if csel.any() else np.zeros(len(seg_g0), dtype=bool)
            if not bad.any():
                return p, csel
            if rv is None:
                st["dp_vocab_reverts"] = st.get("dp_vocab_reverts", 0) + int(bad.sum())
            else:  # a speculative build (ILOGS_DP_SPEC_SEL): counted only if it is used
                rv["n"] = rv.get("n", 0) + int(bad.sum())
            own = np.asarray(p1.owner)
            drop = bad.copy()
            drop |= np.isin(own, own[bad & ~csel]) & csel
            csel = csel & ~drop
        return None, csel

    def seg_delta(p, pcs):
        """per pass-1 segment: real byte change (pieces with that source, plus the copy-list estimate), new events."""
        b2 = np.zeros(len(seg_g0), dtype=np.int64); e2 = np.zeros(len(seg_g0), dtype=np.int64)
        np.add.at(b2, p.src, [len(x) for x in pcs]); np.add.at(e2, p.src, [len(x) for x in p.segs])
        nadd = np.bincount(np.searchsorted(seg_g0, p.add[:, 0], side="right") - 1, minlength=len(seg_g0)) if len(p.add) else 0
        return (b2 - b1) + CB * nadd - SPEED * (nev - e2)

    # ---- pass 2 in chunks of CHUNK of the events, best estimated density first; stop at FRAC or when a chunk's real saving
    # falls below RATE bytes per 1000 rescored events
    b1 = np.array([len(x) for x in pieces1], dtype=np.int64)
    cache, chunks = {}, []
    acc = np.zeros(len(seg_g0), dtype=bool)
    sel_all = np.zeros(len(seg_g0), dtype=bool)
    delta = np.zeros(len(seg_g0), dtype=np.float64)
    pos, used, gpu2, nmiss, t_sel, t_p2 = 0, 0, 0.0, 0, time.time() - t, 0.0
    cev = np.cumsum(nev[cand]) if len(cand) else np.zeros(0, np.int64)
    def chunk_end(pos):
        stop = int(np.searchsorted(cev, (cev[pos - 1] if pos else 0) + max(1.0, CHUNK * nev.sum()), side="left")) + 1
        return min(stop, len(cand), int(np.searchsorted(cev, budget, side="right")))

    nxt, ex, chunk_adds = None, None, []
    if SPEC_SEL:
        from concurrent.futures import ThreadPoolExecutor
        ex = ThreadPoolExecutor(1)

    def spec_clean(csel):
        rv = {}
        p, c = clean(csel, rv)
        return p, c, rv

    while pos < len(cand) and used < budget:
        t = time.time()
        stop = chunk_end(pos)
        if stop <= pos:
            break
        csel = np.zeros(len(seg_g0), dtype=bool); csel[cand[pos:stop]] = True
        if nxt is not None and nxt[0] == pos and nxt[1] == stop:
            p, csel, rv = nxt[2].result()
            if rv.get("n"):
                st["dp_vocab_reverts"] = st.get("dp_vocab_reverts", 0) + rv["n"]
        else:
            p, csel = clean(csel)
        nxt = None
        pos = stop
        if UNION and p is not None and len(p.add):
            chunk_adds.append(p.add)
        if ex is not None:  # ILOGS_DP_SPEC_SEL: the next chunk depends only on pos (results decide only whether it is used)
            s2 = chunk_end(pos)
            if s2 > pos and pos < len(cand):
                c2 = np.zeros(len(seg_g0), dtype=bool); c2[cand[pos:s2]] = True
                nxt = (pos, s2, ex.submit(spec_clean, c2))
        t_sel += time.time() - t
        if p is None or not csel.any():
            chunks.append(dict(events=0, saved=0)); continue
        t = time.time()
        pcs, nm, nm_ev, g = complete(p, cache)
        t_p2 += time.time() - t
        gpu2 += g; nmiss += nm; used += nm_ev
        d = seg_delta(p, pcs)
        ok = csel & (d < 0)
        if not nm_ev:  # nothing changed in this chunk's segments
            sel_all |= csel; continue
        acc |= ok; sel_all |= csel; delta[csel] = d[csel]
        rate = 1000.0 * float(-d[ok].sum()) / max(1, nm_ev)
        chunks.append(dict(events=int(nm_ev), saved=round(float(-d[ok].sum())), rate=round(rate, 2)))
        if rate < RATE:
            break
    if ex is not None:
        ex.shutdown(wait=False, cancel_futures=True)  # an unused speculative build may still finish in the background
    sel = sel_all
    st.update(dp_select_s=round(t_sel, 2), dp_pass2_s=round(t_p2, 2), dp_pass2_gpu_s=round(gpu2, 2), dp_selected=int(sel.sum()),
              dp_rescored_segments=nmiss, dp_rescored_events=int(used), dp_rescore_frac=round(used / max(1, nev.sum()), 4),
              dp_chunks=json.dumps(chunks))
    # ---- keep the segments whose real bytes went down; build them together (a neighbour's change is scored in pass 3)
    t = time.time()
    b = np.maximum(np.digitize(dens, BINS) - 1, 0)
    st["dp_hist"] = json.dumps(dict(bins=BINS, events=np.bincount(b, weights=nev, minlength=len(BINS)).astype(int).tolist(),
                                    est_bits=np.bincount(b, weights=np.maximum(seg_gain, 0), minlength=len(BINS)).round().tolist(),
                                    sel_events=np.bincount(b[sel], weights=nev[sel], minlength=len(BINS)).astype(int).tolist(),
                                    sel_saved_bytes=np.bincount(b[sel], weights=-np.minimum(delta[sel], 0), minlength=len(BINS)).round().tolist()))
    st.update(dp_accepted=int(acc.sum()), dp_est_saved_bytes=float(-delta[acc].sum()))
    if not acc.any():
        st.update(dp_skipped="no segment saved bytes")
        return fallback
    U = (np.concatenate(chunk_adds) if chunk_adds else np.zeros((0, 3), np.int64)) if UNION else None
    if U is not None:
        U = U[np.argsort(U[:, 0], kind="stable")]
    p3, acc2 = clean(acc, None, U)
    if p3 is None:
        st.update(dp_skipped="vocabulary (final)")
        return fallback
    pcs3, nmiss3, nmiss_ev3, gpu3 = complete(p3, cache)
    st.update(dp_pass3_s=round(time.time() - t, 2), dp_pass3_gpu_s=round(gpu3, 2), dp_pass3_events=nmiss_ev3)
    # ---- the exact comparison: copy list, pair record and bodies
    evs3 = p3.evs
    bodies3 = bodies_of(_heads(coder, evs3, flags), pcs3, p3.owner)
    prec3 = prec1
    if pr is not None:
        mode, seg, rule = prec1[0], P.SEGS[prec1[1]], P.RULES[prec1[2]]
        prec3 = P.encode_record(mode, seg, rule, pr, p3.mkp)
    cb3 = encode_cols(p3.copies)

    def size(cb, prec, bodies):
        hdr = len(_varint(len(cb))) + len(cb) + (len(_varint(len(prec))) + len(prec) if pr is not None else 0)
        return hdr + sum(len(_varint(n)) + len(_varint(len(b) - 12)) + len(b) - 12 for n, b in zip(np.diff(offs).tolist(), bodies))

    if cb1 is None:
        cb1 = encode_cols(copies1)
    s1, s3 = size(cb1, prec1, fallback["bodies"]), size(cb3, prec3, bodies3)
    st.update(dp_bytes_saved=int(s1 - s3), dp_events_removed=int(sum(map(len, res1)) - sum(map(len, evs3))),
              dp_final_copies=int(len(p3.copies)), dp_cmp_s=round(time.time() - t, 2), dp_total_s=round(time.time() - t_all, 2),
              dp_zip_gpu_s=round(gpu1 + gpu2 + gpu3, 2))
    coder.stats["zip_gpu_s"] = gpu1 + gpu2 + gpu3
    if s3 >= s1:
        st["dp_fallback"] = True
        return fallback
    st["dp_fallback"] = False
    return dict(bodies=bodies3, changed=True, copies=p3.copies, keep=p3.keep, mk=p3.mk, prec=prec3, cb=cb3, events=int(sum(map(len, evs3))), parse=p3)
