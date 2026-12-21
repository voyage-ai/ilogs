"""Exact n-gram draft mixture (main's ilogs/ngram_mix.py, ilogs-gpu-v20) for the Mac decoder: torch-free numba code.

Zip (xplat/mac_zip.py): the Metal teacher pass gives the plain int-v2 bounds (lo, hi) per row; zip_mixed() turns them into the
mixture's bounds with main's ngram_mix.zip_rows (drafts and L per row, markers skipped) and mixed_bounds_np (exact int64).
Unzip (xplat/iv2_unzip.py decode_spec): Tracker keeps, per cache slot, the draft table and prefix hashes of the slot's segment
over its committed coded events (markers are not events) and gives, per predicting row of a step, the packed draft column d
(-1: none) and weight L: row j of a stream predicts event p + j (p committed) from the table after the inserts < p plus the
pending inserts of the row's speculated tokens drafts[0 .. j - 1] at positions p .. p + j - 1, the sequential state (main's
_ngrows): equal to zip's draft for every row whose result is used. The CDF search takes (d, L) per row (iv2_metal head_cdf,
buffer 12 / prm[8]); L = 0 is the plain CDF bit for bit."""
import numpy as np
import numba as nb

ORDERS = np.array((32, 16, 8, 4, 2, 1), np.int64)
NO = 6
NDC = 3
HB = 1000003


def tbits(segment):
    return max(8, int(segment - 1).bit_length())


def pw_table():
    out = []
    for m in ORDERS:
        v = pow(HB, int(m), 1 << 64)
        out.append(v - (1 << 64) if v >= 1 << 63 else v)
    return np.array(out, np.int64)


@nb.njit(cache=True, inline="always")
def _slot(key, mask):
    x = key ^ ((key >> np.int64(33)) & np.int64(2147483647))
    x = x * np.int64(-49064778989728563)
    x = x ^ ((x >> np.int64(33)) & np.int64(2147483647))
    return x & mask


@nb.njit(cache=True, inline="always")
def _keyof(w, m):
    return w * np.int64(31) + np.int64(m)


@nb.njit(cache=True)
def _step(tab, H, Y, IP, slots, newseg, pcount, ctok, coff, spec, soff, nrow, roff, DR, LM, lam, inv, okv, ninv, tb, PW, ORD):
    """per stream k (slot slots[k]): reset if newseg[k]; insert committed events IP[slot] .. pcount[k] - 1 (tokens ctok[coff[k]:
    coff[k + 1]], the events from IP[slot] on); then rows j = 0 .. nrow[k] - 1 predicting event p + j with the speculated tokens
    spec[soff[k] .. soff[k] + j) -> DR / LM at roff[k] + j (packed column, -1 none; L, 0 none)."""
    mask = np.int64((1 << tb) - 1)
    TBS = 1 << tb
    for k in range(len(slots)):
        s = slots[k]
        if newseg[k]:
            for o in range(NO):
                for c in range(TBS):
                    tab[s, o, c] = 0
            H[s, 0] = 0
            IP[s] = 0
        ip = IP[s]
        p = pcount[k]
        for u in range(coff[k + 1] - coff[k]):              # commit events ip .. p - 1
            i = ip + u
            Hi = H[s, i]
            for o in range(NO):
                m = ORD[o]
                if m > i:
                    continue
                w = Hi - H[s, i - m] * PW[o]
                tab[s, o, _slot(_keyof(w, m), mask)] = np.int16(i + 1)
            tk = ctok[coff[k] + u]
            Y[s, i] = tk
            H[s, i + 1] = Hi * np.int64(HB) + tk + np.int64(1)
        IP[s] = p
        nr = nrow[k]
        sp0 = soff[k]
        hv = np.zeros(nr + 1, np.int64)                       # hv[u] = prefix hash H[p + u] (speculated tokens)
        hv[0] = H[s, p]
        for j in range(nr):
            if j > 0:
                hv[j] = hv[j - 1] * np.int64(HB) + spec[sp0 + j - 1] + np.int64(1)
        for j in range(nr):
            i = p + j
            DR[roff[k] + j] = -1
            LM[roff[k] + j] = 0
            for o in range(NO):
                m = ORD[o]
                if m > i:
                    continue
                Hc = hv[j]
                t0 = i - m
                Hm = H[s, t0] if t0 <= p else hv[t0 - p]
                w = Hc - Hm * PW[o]
                cell = _slot(_keyof(w, m), mask)
                q = np.int64(tab[s, o, cell]) - 1
                for u in range(j):                            # pending inserts p .. i - 1 (newer wins)
                    qq = p + u
                    if m > qq:
                        continue
                    t1 = qq - m
                    Hq1 = H[s, t1] if t1 <= p else hv[t1 - p]
                    Hq = H[s, qq] if qq <= p else hv[qq - p]
                    if _slot(_keyof(Hq - Hq1 * PW[o], m), mask) == cell:
                        q = qq
                if q >= 0 and q >= m:
                    Hv = H[s, q] if q <= p else hv[q - p]
                    t2 = q - m
                    Hv1 = H[s, t2] if t2 <= p else hv[t2 - p]
                    if Hv - Hv1 * PW[o] == w:
                        tk = Y[s, q] if q < p else spec[sp0 + q - p]
                        dist = i - q
                        bk = o * NDC + (1 if dist > 256 else 0) + (1 if dist > 2048 else 0)
                        L = lam[bk]
                        if tk >= 0 and tk < ninv and okv[tk] != 0 and L > 0:
                            DR[roff[k] + j] = inv[tk]
                            LM[roff[k] + j] = L
                        break


class Tracker:
    """per decode call: slots tables (int16 [slots, 6, 2^tb]), prefix hashes and committed tokens ([slots, T + 2])"""

    def __init__(self, slots, T, segment, lam16, inv, ok):
        self.tb = tbits(segment)
        self.tab = np.zeros((slots, NO, 1 << self.tb), np.int16)
        self.H = np.zeros((slots, T + 2), np.int64)
        self.Y = np.zeros((slots, T + 2), np.int64)
        self.IP = np.zeros(slots, np.int64)
        self.lam = np.asarray(lam16, np.int64)
        self.inv = np.ascontiguousarray(inv, np.int64)
        self.ok = np.ascontiguousarray(ok, np.int8)
        self.PW = pw_table()

    def step(self, slots, newseg, pcount, commits, specs, nrow):
        """slots, newseg, pcount: per stream; commits: per stream the events committed since its last step (list of int);
        specs: per stream the speculated tokens (>= nrow - 1); nrow: predicting rows -> (DR, LM) int64, flat by stream"""
        n = len(slots)
        coff = np.zeros(n + 1, np.int64); coff[1:] = np.cumsum([len(c) for c in commits])
        ctok = np.fromiter((t for c in commits for t in c), np.int64, int(coff[-1]))
        nrow = np.asarray(nrow, np.int64)
        soff = np.zeros(n + 1, np.int64); soff[1:] = np.cumsum(np.maximum(nrow - 1, 0))
        spec = np.fromiter((int(sp[j]) for sp, r in zip(specs, nrow) for j in range(max(int(r) - 1, 0))), np.int64, int(soff[-1]))
        roff = np.zeros(n + 1, np.int64); roff[1:] = np.cumsum(nrow)
        DR = np.empty(int(roff[-1]), np.int64); LM = np.empty(int(roff[-1]), np.int64)
        _step(self.tab, self.H, self.Y, self.IP, np.asarray(slots, np.int64), np.asarray(newseg, np.int8), np.asarray(pcount, np.int64),
              ctok, coff, spec, soff, nrow, roff, DR, LM, self.lam, self.inv, self.ok, len(self.inv), self.tb, self.PW, ORDERS)
        return DR, LM, roff


def zip_mixed(NM, segs, marker, segment, lam16, lohi, inv, ok, P):
    """zip side: per segment (lo, hi) plain int-v2 bounds of segs' rows (markers included) -> mixed bounds (main's
    ngram_mix.zip_rows + mixed_bounds_np); inv / ok: packed column per id; P: packed columns (Bq = 2^30 - 2 P)"""
    DR, LL = NM.zip_rows(segs, marker, segment, lam16)
    y = np.concatenate([np.asarray(s, np.int64) for s in segs]) if segs else np.zeros(0, np.int64)
    inv = np.asarray(inv, np.int64); ok = np.asarray(ok, bool)
    has = DR >= 0
    dc = np.clip(DR, 0, len(inv) - 1)
    good = has & ok[dc] & (LL > 0)
    d = np.where(good, inv[dc], -1); L = np.where(good, LL, 0)
    x = inv[np.clip(y, 0, len(inv) - 1)]
    lo = np.concatenate([np.asarray(a, np.int64) for a, _ in lohi]) if lohi else np.zeros(0, np.int64)
    hi = np.concatenate([np.asarray(b, np.int64) for _, b in lohi]) if lohi else np.zeros(0, np.int64)
    Bq = (1 << 30) - 2 * int(P)
    lo2, hi2 = NM.mixed_bounds_np(lo, hi, x, d, L, Bq)
    # absent target ids (never coded) keep their empty interval; L = 0 rows are unchanged by construction
    out, a = [], 0
    for s in segs:
        out.append((lo2[a:a + len(s)], hi2[a:a + len(s)])); a += len(s)
    return out, dict(rows=int(len(y)), drafts=int(good.sum()))
