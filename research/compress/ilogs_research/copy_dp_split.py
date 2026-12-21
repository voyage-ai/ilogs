"""copy_dp.plan split in two (ILOGS_DP_SPLIT, default off; same copies, same costs): the source search depends only on the
tokens and the anchors, so it can run in a background thread (numba, no GIL) while the GPU scores pass 1; the priced DP then
runs on the stored candidates once pass 1 has given the prices.

sources(x, anchors, table_bits, active) -> (src int32 [n, 4], ln int16 [n, 4], dr int32 [n]): per parsed position the four
candidate sources and their match lengths and the drafter position, exactly as plan computes them in its first loop.
priced(x, anchors, prices, lam, opening, src, ln, dr, active) == plan(x, anchors, prices, lam, opening, table_bits, active).
Both repeat plan's loop control (gaps between anchors, blocks of BLOCK, the active mask, left_dist / right_dist / tiny), so
they visit the same blocks in the same order.
"""
import os

import numpy as np
from numba import njit, prange

PAR = os.environ.get("ILOGS_DP_PAR", "0") == "1"  # the priced DP over blocks in parallel (priced_par; same rows and costs)

from ilogs.archive.copy_dp import BLOCK, WINDOW, MENU, _seed, _exact_length, _remember, _edge


@njit(cache=True, nogil=True)
def sources(x, anchors, table_bits, active, has_active):
    n_all = len(x)
    src = np.full((n_all, 4), -1, np.int32)
    ln = np.zeros((n_all, 4), np.int16)
    dr = np.full(n_all, -1, np.int32)
    table = np.full(1 << table_bits, -1, np.int32)
    singles = np.full(int(x.max()) + 1 if len(x) else 1, -1, np.int32)
    last2 = np.full(1 << 17, -1, np.int32)
    left = 0
    left_dist = 0
    for index in range(len(anchors) + 1):
        has_next = index < len(anchors)
        stop = anchors[index, 0] if has_next else len(x)
        right_dist = stop - anchors[index, 1] if has_next else 0
        for begin in range(left, stop, BLOCK):
            end = min(stop, begin + BLOCK)
            m = end - begin
            if has_active and active[begin // BLOCK] < 2:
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
                dr[i] = p if (p >= begin + 2 and i - p <= WINDOW and x[p - 2] == x[i - 2] and x[p - 1] == x[i - 1]) else -1
                if t >= 2:
                    last2[h] = i
                src[i, 0] = table[_seed(x, i, len(table) - 1)] if i + 6 <= end else -1
                src[i, 1] = i - left_dist if left_dist and i - left <= 128 else -1
                src[i, 2] = i - right_dist if right_dist and stop - i <= 128 else -1
                src[i, 3] = singles[x[i]] if tiny else -1
                for c in range(4):
                    ln[i, c] = _exact_length(x, i, src[i, c], end)
                _remember(x, i, table, singles)
        if has_next:
            i, j, n = anchors[index]
            if not has_active or active[i // BLOCK] > 0:
                for k in range(i, i + n):
                    _remember(x, k, table, singles)
            left = i + n
            left_dist = i - j
    return src, ln, dr


@njit(cache=True, nogil=True)
def priced(x, anchors, prices, lam, opening, src, ln, dr, active, has_active):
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
            if has_active and active[begin // BLOCK] < 2:
                left_dist = 0
                continue
            tiny = stop - left <= 8 and left_dist > 0 and right_dist > 0
            t = 0
            while t < m:
                p = dr[begin + t]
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
                    n = ln[begin + t, c]
                    j = src[begin + t, c]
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
            left = i + n
            left_dist = i - j
    return result[:num], rcost[:num]


class Background:
    """sources() for the gate's sampled parse and the full DP in one background thread, started before pass 1."""

    def __init__(self, x, anchors, act=None):
        import threading
        self.out = {}
        self.x, self.anchors, self.act = x, anchors, act

        def go():
            try:
                none = np.zeros(1, np.uint8)
                if act is not None:
                    self.out["gate"] = sources(x, anchors, 21, act, True)
                self.out["full"] = sources(x, anchors, 21, none, False)
            except BaseException as e:  # noqa: BLE001  re-raised by get
                self.out["err"] = e
        self.th = threading.Thread(target=go, daemon=True)
        self.th.start()

    def plan(self, which, prices, lam, opening, act=None):
        """== copy_dp.plan(x, anchors, prices, lam, opening, 21, act) (act given for "gate", None for "full")."""
        import time
        t = time.time()
        while which not in self.out and "err" not in self.out:
            self.th.join(0.01)
        self.wait_s = getattr(self, "wait_s", 0.0) + time.time() - t
        if "err" in self.out:
            raise self.out["err"]
        src, ln, dr = self.out.pop(which)
        a = act if act is not None else np.zeros(1, np.uint8)
        f = priced_par if PAR else priced
        return f(self.x, self.anchors, prices, lam, opening, src, ln, dr, a, act is not None)


# ---- ILOGS_DP_PAR: the priced DP block by block in parallel (numba prange); each block's DP reads only its own candidates and
# prices, and the blocks' copies are assembled in plan's order (blocks of a gap, then the gap's anchor): same rows, same costs
@njit(cache=True)
def _blocks(n, anchors, active, has_active):
    """plan's loop control: per parsed block (begin, end, tiny, opening at its end, start state, gap index)."""
    out = np.empty((n // BLOCK + 2 * len(anchors) + 2, 6), np.int64)
    k = 0
    left = 0
    left_dist = 0
    for index in range(len(anchors) + 1):
        has_next = index < len(anchors)
        stop = anchors[index, 0] if has_next else n
        right_dist = stop - anchors[index, 1] if has_next else 0
        for begin in range(left, stop, BLOCK):
            end = min(stop, begin + BLOCK)
            if has_active and active[begin // BLOCK] < 2:
                left_dist = 0
                continue
            tiny = stop - left <= 8 and left_dist > 0 and right_dist > 0
            if k == len(out):
                larger = np.empty((2 * k, 6), np.int64)
                larger[:k] = out
                out = larger
            out[k, 0] = begin
            out[k, 1] = end
            out[k, 2] = 1 if tiny else 0
            out[k, 3] = 1 if (has_next and end == stop) else 0
            out[k, 4] = 1 if (begin == left and left_dist > 0) else 0
            out[k, 5] = index
            k += 1
        if has_next:
            left = anchors[index, 0] + anchors[index, 2]
            left_dist = anchors[index, 0] - anchors[index, 1]
    return out[:k]


@njit(cache=True, nogil=True, parallel=True)
def _priced_blocks(x, prices, lam, opening, src, ln, dr, blocks, take_len, take_org, take_ec):
    for b in prange(len(blocks)):
        begin, end = blocks[b, 0], blocks[b, 1]
        tiny = blocks[b, 2] == 1
        m = end - begin
        literal = np.empty(m, np.float64)
        cost = np.empty((2, m + 1), np.float64)
        take = np.empty((2, m), np.int16)
        origin = np.empty((2, m), np.int32)
        ecost = np.empty((2, m), np.float64)
        t = 0
        while t < m:
            p = dr[begin + t]
            hits = 0
            while p >= 0 and hits < 3 and t + hits < m and x[begin + t + hits] == x[p + hits]:
                hits += 1
            advance = min(m - t, hits + 1)
            for k in range(advance):
                literal[t + k] = prices[begin + t + k] + lam / advance
            t += advance
        cost[0, m] = opening if blocks[b, 3] == 1 else 0.0
        cost[1, m] = 0.0
        for t in range(m - 1, -1, -1):
            best = 1e30
            best_l = 0
            best_j = -1
            best_e = 0.0
            for c in range(4):
                n = ln[begin + t, c]
                j = src[begin + t, c]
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
        state = blocks[b, 4]
        while t < m:
            n = take[state, t]
            if not n:
                state = 0
                t += 1
                continue
            take_len[begin + t] = n
            take_org[begin + t] = origin[state, t]
            take_ec[begin + t] = ecost[state, t]
            t += n
            state = 1


@njit(cache=True)
def _assemble(anchors, blocks, take_len, take_org, take_ec):
    num = 0
    for b in range(len(blocks)):
        for i in range(blocks[b, 0], blocks[b, 1]):
            if take_len[i]:
                num += 1
    result = np.empty((num + len(anchors), 4), np.int64)
    rcost = np.empty(num + len(anchors), np.float64)
    k = 0
    b = 0
    for index in range(len(anchors) + 1):
        while b < len(blocks) and blocks[b, 5] == index:
            for i in range(blocks[b, 0], blocks[b, 1]):
                if take_len[i]:
                    result[k, 0] = i
                    result[k, 1] = take_org[i]
                    result[k, 2] = take_len[i]
                    result[k, 3] = 1
                    rcost[k] = take_ec[i]
                    k += 1
            b += 1
        if index < len(anchors):
            result[k, 0] = anchors[index, 0]
            result[k, 1] = anchors[index, 1]
            result[k, 2] = anchors[index, 2]
            result[k, 3] = 0
            rcost[k] = 0.0
            k += 1
    return result[:k], rcost[:k]


def priced_par(x, anchors, prices, lam, opening, src, ln, dr, active, has_active):
    """== priced(...), the blocks in parallel."""
    blocks = _blocks(len(x), anchors, active, has_active)
    n = len(x)
    take_len = np.zeros(n, np.int16)
    take_org = np.empty(n, np.int32)
    take_ec = np.empty(n, np.float64)
    _priced_blocks(x, prices, float(lam), float(opening), src, ln, dr, blocks, take_len, take_org, take_ec)
    return _assemble(anchors, blocks, take_len, take_org, take_ec)
