"""Offline acceptance simulation of CPU draft trees for speculative unzip (specx task 2; numba, CPU only).

Stepping (as data/benchmarks/results/draft_ceiling/draft_ceiling.py and engine_coder._decode_spec): the GB residual stream
(specx.data) is cut into 8K segments; segments decode in slots (cap 776, longest first, a freed slot takes the next segment);
per step every live slot at coded index i verifies a draft tree of at most N = B - 1 - hole(i) nodes (B rows per slot: the
slot's current token + N drafts; a step right after a hole feeds the marker in one row), never a draft at or past the
next hole; accepted = depth of the deepest tree node on the true path; the slot advances accepted + 1 tokens.
Acceptance only needs the true tokens: a draft is accepted iff it equals the coded token, as in the engine.

Draft sources
  GPU chain   gpu_draft.GpuDrafter's rule, fresh every step (lag 0): orders ORDERS longest first, most recent occurrence of
              the window in any segment's decoded tokens, draft = the next Dg tokens (cut at that segment's decoded length).
              Tables: one direct-mapped 2^22-slot table per order (64-bit key check), as the GPU's 2^20.
  CPU trie    built per slot and step from up to NOCC occurrences of the current context: the most recent occurrences of
              the longest matching order first (chained through a prev-occurrence link per order), then lower orders,
              deduplicated by position; scope "all" (every segment's decoded tokens) or "own" (the slot's own segment).
              Their continuations (up to DEPTH tokens, cut at the source's decoded length) merge into a trie; node count
              = occurrences through it. Each node gets p = calibrated hit rate of its bucket (match order of its best
              occurrence, depth, count / parent count, count), learned online from proposals against the decoded truth;
              node score = product of p along its path (a SpecInfer / Sequoia style expected-acceptance weight). The
              proposal keeps its best P nodes by score (parents first).
  Lag k       the proposal used at step t was built at the start of step t - k (anchor a = the slot's index then; the
              CPU has not seen steps t-k .. t-1). The GPU walks it along the tokens decoded since a (y[a:i]); if the walk
              reaches a node, that node's subtree (score order) is the CPU draft, else there is none this step.
  Assembly    tree mode: the GPU chain (Dg nodes) + CPU subtree nodes in score order (a node equal to a chain prefix is
              merged, costs nothing) until N nodes; chain mode (today's engine): one path of N nodes: the CPU subtree's
              best path (highest-score child at each node), falling back to the GPU chain when the CPU has no draft.
Outputs per run: tokens per slot-step, steps, share of slot-steps with a CPU draft, accepted from CPU-only nodes, etc.
"""
import numpy as np
import numba as nb

MARKER = 151669
ORDERS = np.array([32, 16, 8, 6, 4, 3, 2, 1], np.int64)
TB = 22
NOB, DEPB, FRB, CNB = len(ORDERS), 6, 8, 6
M64 = np.uint64(0x9E3779B97F4A7C15)


def prep(y, seg):
    """Per segment: coded tokens (markers removed), hole flags (a marker precedes), next-hole index; concatenated."""
    toks, holes, nh, offs = [], [], [], [0]
    for s in range(int(seg.max()) + 1):
        ys = y[seg == s]
        code = ys != MARKER
        t = ys[code].astype(np.int32)
        h = np.concatenate([[False], ys[:-1] == MARKER])[code]
        idx = np.flatnonzero(h)
        j = np.searchsorted(idx, np.arange(len(t)), side="right")
        n = np.full(len(t), len(t) + 1, np.int64)
        has = j < len(idx); n[has] = idx[j[has]]
        toks.append(t); holes.append(h); nh.append(n); offs.append(offs[-1] + len(t))
    return (np.concatenate(toks), np.concatenate(holes).astype(np.uint8), np.concatenate(nh), np.array(offs, np.int64))


@nb.njit(cache=True)
def keys_all(tok, offs, orders):
    """keys[o, g] = 64-bit hash of the order-orders[o] window ending before coded position g of its segment (0: none)."""
    n = len(tok)
    K = np.zeros((len(orders), n), np.uint64)
    for s in range(len(offs) - 1):
        a, b = offs[s], offs[s + 1]
        for g in range(a, b):
            for o in range(len(orders)):
                m = orders[o]
                if g - a < m:
                    continue
                h = np.uint64(m) * np.uint64(0x9E3779B97F4A7C15)
                for q in range(g - m, g):
                    h = h * np.uint64(1000003) + np.uint64(tok[q] + 1)
                if h == 0:
                    h = np.uint64(1)
                K[o, g] = h
    return K


@nb.njit(cache=True, inline="always")
def _slot(key, tb):
    return np.int64((key * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(64 - tb))


@nb.njit(cache=True)
def _bucket(oi, depth, cnt, pcnt):
    db = depth - 1 if depth <= 4 else (4 if depth <= 8 else 5)
    fr = min(int(8.0 * cnt / pcnt), 7) if pcnt > 0 else 7
    cb = 0 if cnt <= 1 else (1 if cnt == 2 else (2 if cnt <= 4 else (3 if cnt <= 8 else (4 if cnt <= 16 else 5))))
    return ((oi * DEPB + db) * FRB + fr) * CNB + cb


@nb.njit(cache=True)
def run(tok, holes, nexth, offs, K, orders, B, lag, tree, Dg, NOCC, DEPTH, P, scope_own, slots_cap, use_cpu, use_gpu, maxsteps):
    nseg = len(offs) - 1
    n_ord = len(orders)
    TBS = 1 << TB
    tkey = np.zeros((n_ord, TBS), np.uint64)
    tpos = np.full((n_ord, TBS), -1, np.int64)
    prev = np.full((n_ord, len(tok)), -1, np.int64)
    segof = np.zeros(len(tok), np.int64)
    for s in range(nseg):
        segof[offs[s]:offs[s + 1]] = s
    dec = np.zeros(nseg, np.int64)  # decoded coded tokens per segment
    done = np.zeros(nseg, np.int64)  # windows inserted up to here
    hits = np.ones(NOB * DEPB * FRB * CNB, np.float64)
    trials = np.full(NOB * DEPB * FRB * CNB, 2.0)
    R = lag + 1
    # proposals: per slot, ring of R
    ptok = np.zeros((slots_cap, R, P), np.int32)
    ppar = np.zeros((slots_cap, R, P), np.int32)
    pfc = np.zeros((slots_cap, R, P + 1), np.int32)  # first child (index P: the anchor root), -1 none; children in score order
    pns = np.zeros((slots_cap, R, P), np.int32)  # next sibling
    pn = np.zeros((slots_cap, R), np.int64)
    panc = np.full((slots_cap, R), -1, np.int64)
    pseg = np.full((slots_cap, R), -1, np.int64)
    # trie scratch
    MX = NOCC * DEPTH + 1
    t_tok = np.zeros(MX, np.int32); t_par = np.zeros(MX, np.int64); t_cnt = np.zeros(MX, np.int64)
    t_oi = np.zeros(MX, np.int64); t_dep = np.zeros(MX, np.int64); t_fc = np.zeros(MX, np.int64); t_ns = np.zeros(MX, np.int64)
    t_sc = np.zeros(MX, np.float64); t_map = np.zeros(MX, np.int64)
    occ_q = np.zeros(NOCC, np.int64); occ_o = np.zeros(NOCC, np.int64)
    insub = np.zeros(P, np.uint8); ontrue = np.zeros(P, np.int64); onch = np.zeros(P, np.int64); selk = np.zeros(P, np.uint8)
    chain = np.zeros(max(Dg, 1), np.int32)
    lens = offs[1:] - offs[:-1]
    order = np.argsort(-lens, kind="mergesort")
    slot_seg = np.full(slots_cap, -1, np.int64)
    q = 0
    steps = 0; toks_total = 0; slot_steps = 0; acc_total = 0; cpu_has = 0; cpu_gain = 0; nodes_used = 0
    acc_hist = np.zeros(65, np.int64)
    t = 0
    while True:
        # admit
        for sl in range(slots_cap):
            if slot_seg[sl] < 0:
                while q < nseg and lens[order[q]] == 0:
                    q += 1
                if q < nseg:
                    slot_seg[sl] = order[q]; q += 1
                    for r in range(R):
                        pseg[sl, r] = -1
        live = 0
        for sl in range(slots_cap):
            if slot_seg[sl] >= 0:
                live += 1
        if live == 0 or t >= maxsteps:
            break
        ri = t % R
        for sl in range(slots_cap):
            s = slot_seg[sl]
            if s < 0:
                continue
            a0 = offs[s]
            i = dec[s]
            n = lens[s]
            g = a0 + i
            # ---------------- build this step's CPU proposal (anchor i) into ring slot ri
            if use_cpu:
                nocc = 0
                for o in range(n_ord):
                    if nocc >= NOCC:
                        break
                    m = orders[o]
                    if i < m:
                        continue
                    key = K[o, g]
                    h = _slot(key, TB)
                    if tkey[o, h] != key:
                        continue
                    qq = tpos[o, h]
                    while qq >= 0 and nocc < NOCC:
                        ss = segof[qq]
                        if (not scope_own) or ss == s:
                            dup = False
                            for k in range(nocc):
                                if occ_q[k] == qq:
                                    dup = True
                                    break
                            if not dup:
                                occ_q[nocc] = qq; occ_o[nocc] = o; nocc += 1
                        qq = prev[o, qq]
                # trie
                nt = 1
                t_par[0] = -1; t_cnt[0] = 0; t_fc[0] = -1; t_ns[0] = -1; t_dep[0] = 0; t_oi[0] = 0
                for k in range(nocc):
                    qq = occ_q[k]; ss = segof[qq]
                    lim_src = offs[ss] + dec[ss]
                    cur = 0
                    t_cnt[0] += 1
                    for d in range(DEPTH):
                        p = qq + d
                        if p >= lim_src:
                            break
                        tk = tok[p]
                        c = t_fc[cur]
                        while c >= 0 and t_tok[c] != tk:
                            c = t_ns[c]
                        if c < 0:
                            c = nt; nt += 1
                            t_tok[c] = tk; t_par[c] = cur; t_cnt[c] = 0; t_fc[c] = -1; t_dep[c] = d + 1; t_oi[c] = occ_o[k]
                            t_ns[c] = t_fc[cur]; t_fc[cur] = c
                        t_cnt[c] += 1
                        if occ_o[k] < t_oi[c]:
                            t_oi[c] = occ_o[k]
                        cur = c
                # scores (parents are created before children: index order is topological)
                t_sc[0] = 1.0
                for c in range(1, nt):
                    pa = t_par[c]
                    b = _bucket(t_oi[c], t_dep[c], t_cnt[c], t_cnt[pa])
                    t_sc[c] = t_sc[pa] * hits[b] / trials[b] - 1e-12 * t_dep[c]
                # calibration update: children of every node on the true path (truth known after decoding; a slight lead)
                cur = 0
                d = 0
                while True:
                    if i + d >= n:
                        break
                    tk = tok[a0 + i + d]
                    c = t_fc[cur]
                    nxt = -1
                    while c >= 0:
                        b = _bucket(t_oi[c], t_dep[c], t_cnt[c], t_cnt[cur])
                        trials[b] += 1.0
                        if t_tok[c] == tk:
                            hits[b] += 1.0; nxt = c
                        c = t_ns[c]
                    if nxt < 0:
                        break
                    cur = nxt; d += 1
                # keep best P nodes (score order; parents first since child score < parent score)
                if nt > 1:
                    idx = np.argsort(-t_sc[1:nt])[:P] + 1
                    np_ = len(idx)
                    for k in range(np_):
                        t_map[idx[k]] = k
                    for k in range(np_):
                        c = idx[k]
                        ptok[sl, ri, k] = t_tok[c]
                        ppar[sl, ri, k] = -1 if t_par[c] == 0 else t_map[t_par[c]]
                    for k in range(P + 1):
                        pfc[sl, ri, k] = -1
                    for k in range(np_ - 1, -1, -1):
                        pa = ppar[sl, ri, k]
                        pk = P if pa < 0 else pa
                        pns[sl, ri, k] = pfc[sl, ri, pk]; pfc[sl, ri, pk] = k
                    pn[sl, ri] = np_
                else:
                    pn[sl, ri] = 0
                panc[sl, ri] = i; pseg[sl, ri] = s
            # ---------------- GPU chain (fresh)
            nch = 0
            hole = holes[g]
            N = B - 1 - hole
            lim = min(nexth[g] - 1 - i, n - 1 - i)
            if lim < 0:
                lim = 0
            if use_gpu and Dg > 0:
                for o in range(n_ord):
                    m = orders[o]
                    if i < m:
                        continue
                    key = K[o, g]
                    h = _slot(key, TB)
                    if tkey[o, h] != key:
                        continue
                    qq = tpos[o, h]
                    ss = segof[qq]
                    L = min(offs[ss] + dec[ss] - qq, Dg)
                    if L > 0:
                        for d in range(L):
                            chain[d] = tok[qq + d]
                        nch = L
                        break
            if nch > N:
                nch = N
            acc_ch = 0
            while acc_ch < nch and acc_ch < lim and chain[acc_ch] == tok[g + acc_ch]:
                acc_ch += 1
            # ---------------- CPU subtree from the proposal built `lag` steps ago
            acc_cpu = 0
            used = nch
            has = False
            if use_cpu:
                rr = (t - lag) % R
                if t >= lag and pseg[sl, rr] == s and pn[sl, rr] > 0:
                    a = panc[sl, rr]
                    npn = pn[sl, rr]
                    # walk y[a:i] through the proposal (first-child / next-sibling lists)
                    cur = -1
                    okw = True
                    for d in range(i - a):
                        tk = tok[a0 + a + d]
                        k = pfc[sl, rr, P if cur < 0 else cur]
                        while k >= 0 and ptok[sl, rr, k] != tk:
                            k = pns[sl, rr, k]
                        if k < 0:
                            okw = False
                            break
                        cur = k
                    if okw:
                        # subtree of cur (score order; parents first), depth on the true path y[i..] below cur
                        for k in range(npn):
                            pa = ppar[sl, rr, k]
                            insub[k] = 1 if (pa == cur or (pa >= 0 and insub[pa] == 1)) else 0
                            ontrue[k] = 0
                            if insub[k] == 1:
                                pd = 0 if pa == cur else ontrue[pa]
                                if (pa == cur or pd > 0) and pd < n - i and ptok[sl, rr, k] == tok[g + pd]:
                                    ontrue[k] = pd + 1
                        if tree:
                            # chain-equal nodes: depth along chain
                            cnt = nch
                            for k in range(npn):
                                onch[k] = 0
                                selk[k] = 0
                                if insub[k] == 0:
                                    continue
                                pa = ppar[sl, rr, k]
                                if pa != cur and selk[pa] == 0:
                                    continue  # the parent was not taken
                                pd = 0 if pa == cur else onch[pa]
                                if (pa == cur or pd > 0) and pd < nch and ptok[sl, rr, k] == chain[pd]:
                                    onch[k] = pd + 1
                                    free = True
                                else:
                                    free = False
                                if not free:
                                    if cnt >= N:
                                        continue
                                    cnt += 1
                                selk[k] = 1
                                has = True
                                if ontrue[k] > 0 and ontrue[k] <= lim and ontrue[k] > acc_cpu:
                                    acc_cpu = ontrue[k]
                            used = cnt
                        else:
                            # best path: highest-score child at each level (first in score order)
                            c0 = cur
                            dd = 0
                            while dd < N:
                                nxt = pfc[sl, rr, P if c0 < 0 else c0]
                                if nxt < 0:
                                    break
                                has = True
                                dd += 1
                                if ontrue[nxt] == dd and dd <= lim and acc_cpu == dd - 1:
                                    acc_cpu = dd
                                c0 = nxt
                            if has:
                                used = dd
                                acc_ch = 0  # the CPU chain replaces the GPU chain
            if has:
                cpu_has += 1
            acc = max(acc_ch, acc_cpu)
            if acc > lim:
                acc = lim
            if acc_cpu > acc_ch and tree:
                cpu_gain += acc_cpu - acc_ch
            acc_hist[min(acc, 64)] += 1
            acc_total += acc
            nodes_used += used
            adv = acc + 1
            if i + adv > n:
                adv = n - i
            dec[s] = i + adv
            toks_total += adv
            slot_steps += 1
        # insert windows of newly decoded tokens (lockstep: after every slot's lookup)
        for sl in range(slots_cap):
            s = slot_seg[sl]
            if s < 0:
                continue
            a0 = offs[s]
            for qi in range(done[s], dec[s]):
                gq = a0 + qi
                for o in range(n_ord):
                    if qi < orders[o]:
                        continue
                    key = K[o, gq]
                    h = _slot(key, TB)
                    if tkey[o, h] == key:
                        prev[o, gq] = tpos[o, h]
                    tkey[o, h] = key; tpos[o, h] = gq
            done[s] = dec[s]
            if dec[s] >= lens[s]:
                slot_seg[sl] = -1
        steps += 1
        t += 1
    return steps, toks_total, slot_steps, acc_total, cpu_has, cpu_gain, nodes_used, acc_hist


def simulate(data, B, lag=0, tree=True, Dg=3, NOCC=16, DEPTH=None, P=None, scope="all", slots=776, cpu=True, gpu=True, maxsteps=1 << 40):
    tok, holes, nexth, offs, K = data
    DEPTH = DEPTH or min(64, max(8, B + 2 * lag + 4))
    P = P or min(NOCC * DEPTH, max(B, 8) * (1 + lag))
    st, tt, ss, at, ch, cg, nu, hist = run(tok, holes, nexth, offs, K, ORDERS, int(B), int(lag), bool(tree), int(Dg), int(NOCC), int(DEPTH), int(P),
                                         scope == "own", int(slots), bool(cpu), bool(gpu), int(maxsteps))
    return dict(B=B, lag=lag, tree=tree, Dg=Dg, NOCC=NOCC, DEPTH=DEPTH, P=P, scope=scope, cpu=cpu, gpu=gpu, steps=int(st),
                tokens=int(tt), slot_steps=int(ss), tokens_per_slot_step=round(tt / ss, 4), accepted_per_slot_step=round(at / ss, 4),
                cpu_draft_share=round(ch / ss, 4), cpu_extra_per_slot_step=round(cg / ss, 4), rows_used_per_slot_step=round(1 + nu / ss, 3),
                acc_hist=hist[:B].tolist())


def load(name):
    from ilogs_research.specx import data as D
    st = D.stream(name)
    tok, holes, nexth, offs = prep(st["y"], st["seg"])
    K = keys_all(tok, offs, ORDERS)
    return tok, holes, nexth, offs, K


@nb.njit(cache=True)
def run_keyed(tok, holes, nexth, offs, K, orders, Bmax, lag, tau, Dg, NOCC, DEPTH, scope_own, slots_cap, use_cpu, use_gpu, maxsteps, chain_only, log_g, log_acc):
    """Context-keyed CPU trees: the GPU looks its fresh context up in a table the CPU filled `lag` steps ago (every token
    decoded at step t - lag or later is unknown to the CPU trie), merges the fresh GPU chain, and verifies the nodes whose
    calibrated score is >= tau (tau <= 0: a fixed Bmax - 1 nodes per slot, the GPU chain first), at most Bmax - 1."""
    nseg = len(offs) - 1
    n_ord = len(orders)
    TBS = 1 << TB
    tkey = np.zeros((n_ord, TBS), np.uint64)
    tpos = np.full((n_ord, TBS), -1, np.int64)
    prev = np.full((n_ord, len(tok)), -1, np.int64)
    dstep = np.full(len(tok), 1 << 60, np.int64)
    segof = np.zeros(len(tok), np.int64)
    for s in range(nseg):
        segof[offs[s]:offs[s + 1]] = s
    dec = np.zeros(nseg, np.int64)
    done = np.zeros(nseg, np.int64)
    NBK = NOB * DEPB * FRB * CNB
    hits = np.ones(NBK, np.float64); trials = np.full(NBK, 2.0)
    chh = np.ones((n_ord, 16), np.float64); cht = np.full((n_ord, 16), 2.0)
    MX = NOCC * DEPTH + Dg + 2
    t_tok = np.zeros(MX, np.int32); t_par = np.zeros(MX, np.int64); t_cnt = np.zeros(MX, np.int64)
    t_oi = np.zeros(MX, np.int64); t_dep = np.zeros(MX, np.int64); t_fc = np.zeros(MX, np.int64); t_ns = np.zeros(MX, np.int64)
    t_sc = np.zeros(MX, np.float64); t_tr = np.zeros(MX, np.int64); t_sel = np.zeros(MX, np.uint8)
    occ_q = np.zeros(NOCC, np.int64); occ_o = np.zeros(NOCC, np.int64)
    chain = np.zeros(max(Dg, 1), np.int32)
    lens = offs[1:] - offs[:-1]
    order = np.argsort(-lens, kind="mergesort")
    slot_seg = np.full(slots_cap, -1, np.int64)
    q = 0
    steps = 0; toks_total = 0; slot_steps = 0; acc_total = 0; rows_total = 0; acc_cpu_only = 0; ch_rows = 0
    acc_hist = np.zeros(65, np.int64)
    t = 0
    while True:
        for sl in range(slots_cap):
            if slot_seg[sl] < 0:
                while q < nseg and lens[order[q]] == 0:
                    q += 1
                if q < nseg:
                    slot_seg[sl] = order[q]; q += 1
        live = 0
        for sl in range(slots_cap):
            if slot_seg[sl] >= 0:
                live += 1
        if live == 0 or t >= maxsteps:
            break
        avail = t - 1 - lag  # the CPU knows tokens decoded at steps <= avail
        for sl in range(slots_cap):
            s = slot_seg[sl]
            if s < 0:
                continue
            a0 = offs[s]; i = dec[s]; n = lens[s]; g = a0 + i
            hole = holes[g]
            cap = Bmax - 1 - hole
            lim = min(nexth[g] - 1 - i, n - 1 - i)
            if lim < 0:
                lim = 0
            nt = 1
            t_par[0] = -1; t_cnt[0] = 0; t_fc[0] = -1; t_ns[0] = -1; t_dep[0] = 0; t_oi[0] = 0; t_sc[0] = 1.0
            # CPU trie (as of step avail)
            if use_cpu:
                nocc = 0
                for o in range(n_ord):
                    if nocc >= NOCC:
                        break
                    m = orders[o]
                    if i < m:
                        continue
                    key = K[o, g]
                    h = _slot(key, TB)
                    if tkey[o, h] != key:
                        continue
                    qq = tpos[o, h]
                    while qq >= 0 and nocc < NOCC:
                        if dstep[qq] <= avail and ((not scope_own) or segof[qq] == s):
                            dup = False
                            for k in range(nocc):
                                if occ_q[k] == qq:
                                    dup = True
                                    break
                            if not dup:
                                occ_q[nocc] = qq; occ_o[nocc] = o; nocc += 1
                        qq = prev[o, qq]
                for k in range(nocc):
                    qq = occ_q[k]
                    cur = 0
                    t_cnt[0] += 1
                    for d in range(DEPTH):
                        p = qq + d
                        if p >= len(tok) or segof[p] != segof[qq] or dstep[p] > avail:
                            break
                        tk = tok[p]
                        c = t_fc[cur]
                        while c >= 0 and t_tok[c] != tk:
                            c = t_ns[c]
                        if c < 0:
                            c = nt; nt += 1
                            t_tok[c] = tk; t_par[c] = cur; t_cnt[c] = 0; t_fc[c] = -1; t_dep[c] = d + 1; t_oi[c] = occ_o[k]
                            t_ns[c] = t_fc[cur]; t_fc[cur] = c
                        t_cnt[c] += 1
                        if occ_o[k] < t_oi[c]:
                            t_oi[c] = occ_o[k]
                        cur = c
                for c in range(1, nt):
                    pa = t_par[c]
                    b = _bucket(t_oi[c], t_dep[c], t_cnt[c], t_cnt[pa])
                    t_sc[c] = t_sc[pa] * hits[b] / trials[b]
                # calibration from the truth along the path (CPU learns after decoding)
                cur = 0; d = 0
                while i + d < n:
                    tk = tok[g + d]
                    c = t_fc[cur]; nxt = -1
                    while c >= 0:
                        b = _bucket(t_oi[c], t_dep[c], t_cnt[c], t_cnt[cur])
                        trials[b] += 1.0
                        if t_tok[c] == tk:
                            hits[b] += 1.0; nxt = c
                        c = t_ns[c]
                    if nxt < 0:
                        break
                    cur = nxt; d += 1
            ntrie = nt
            # GPU chain (fresh), merged into the trie
            nch = 0; och = 0
            if use_gpu and Dg > 0:
                for o in range(n_ord):
                    m = orders[o]
                    if i < m:
                        continue
                    key = K[o, g]
                    h = _slot(key, TB)
                    if tkey[o, h] != key:
                        continue
                    qq = tpos[o, h]
                    ss = segof[qq]
                    L = min(offs[ss] + dec[ss] - qq, Dg)
                    if L > 0:
                        for d in range(L):
                            chain[d] = tok[qq + d]
                        nch = L; och = o
                        break
                cur = 0; ps = 1.0; okc = True
                for d in range(nch):
                    p_ = chh[och, min(d, 15)] / cht[och, min(d, 15)]
                    ps = ps * p_
                    if okc:
                        cht[och, min(d, 15)] += 1.0
                        if chain[d] == tok[g + d] and d < n - i:
                            chh[och, min(d, 15)] += 1.0
                        else:
                            okc = False
                    c = t_fc[cur]
                    while c >= 0 and t_tok[c] != chain[d]:
                        c = t_ns[c]
                    if c < 0:
                        c = nt; nt += 1
                        t_tok[c] = chain[d]; t_par[c] = cur; t_cnt[c] = 0; t_fc[c] = -1; t_dep[c] = d + 1; t_oi[c] = och
                        t_ns[c] = t_fc[cur]; t_fc[cur] = c; t_sc[c] = 0.0
                    sc_ = (10.0 - d) if tau <= 0 else ps
                    if sc_ > t_sc[c]:
                        t_sc[c] = sc_
                    cur = c
            # true-path depth of every node
            for c in range(nt):
                t_tr[c] = 0; t_sel[c] = 0
            cur = 0; d = 0
            while i + d < n:
                tk = tok[g + d]
                c = t_fc[cur]
                while c >= 0 and t_tok[c] != tk:
                    c = t_ns[c]
                if c < 0:
                    break
                d += 1; t_tr[c] = d; cur = c
            # selection: score order, parent taken, score >= tau, at most cap
            acc = 0; used = 0; acc_c = 0
            if nt > 1 and chain_only:  # today's engine: one path, the best-scored child at each level
                cur = 0
                while used < cap:
                    c = t_fc[cur]; best = -1; bs = 0.0
                    while c >= 0:
                        if t_sc[c] > bs:
                            bs = t_sc[c]; best = c
                        c = t_ns[c]
                    if best < 0 or (tau > 0 and bs < tau):
                        break
                    used += 1
                    if best >= ntrie:
                        ch_rows += 1
                    if t_tr[best] == used and used <= lim:
                        acc = used
                    cur = best
                for d in range(nch):
                    if d < lim and chain[d] == tok[g + d]:
                        acc_c = d + 1
                    else:
                        break
            elif nt > 1:
                idx = np.argsort(-t_sc[1:nt] + 1e-9 * t_dep[1:nt]) + 1
                t_sel[0] = 1
                for k in range(len(idx)):
                    if used >= cap:
                        break
                    c = idx[k]
                    if t_sc[c] <= 0.0 or (tau > 0 and t_sc[c] < tau) or t_sel[t_par[c]] == 0:
                        continue
                    t_sel[c] = 1; used += 1
                    if c >= ntrie:
                        ch_rows += 1
                    if t_tr[c] > acc and t_tr[c] <= lim:
                        acc = t_tr[c]
                # accepted with the GPU chain alone
                for d in range(nch):
                    if d < lim and chain[d] == tok[g + d]:
                        acc_c = d + 1
                    else:
                        break
            if acc > acc_c:
                acc_cpu_only += acc - acc_c
            if slot_steps < len(log_g):
                log_g[slot_steps] = g; log_acc[slot_steps] = acc
            acc_hist[min(acc, 64)] += 1
            acc_total += acc; rows_total += 1 + used
            adv = acc + 1
            if i + adv > n:
                adv = n - i
            for d in range(adv):
                dstep[g + d] = t
            dec[s] = i + adv
            toks_total += adv; slot_steps += 1
        for sl in range(slots_cap):
            s = slot_seg[sl]
            if s < 0:
                continue
            a0 = offs[s]
            for qi in range(done[s], dec[s]):
                gq = a0 + qi
                for o in range(n_ord):
                    if qi < orders[o]:
                        continue
                    key = K[o, gq]
                    h = _slot(key, TB)
                    if tkey[o, h] == key:
                        prev[o, gq] = tpos[o, h]
                    tkey[o, h] = key; tpos[o, h] = gq
            done[s] = dec[s]
            if dec[s] >= lens[s]:
                slot_seg[sl] = -1
        steps += 1; t += 1
    return steps, toks_total, slot_steps, acc_total, rows_total, acc_cpu_only, ch_rows, acc_hist, chh / cht


def simulate_keyed(data, Bmax, lag=0, tau=0.0, Dg=3, NOCC=16, DEPTH=None, scope="all", slots=776, cpu=True, gpu=True, maxsteps=1 << 40, chain=False, log=None):
    log = log if log is not None else (np.zeros(0, np.int64), np.zeros(0, np.int64))
    tok, holes, nexth, offs, K = data
    DEPTH = DEPTH or min(32, max(4, Bmax))
    st, tt, ss, at, rt, aco, chr_, hist, gp = run_keyed(tok, holes, nexth, offs, K, ORDERS, int(Bmax), int(lag), float(tau), int(Dg), int(NOCC),
                                                   int(DEPTH), scope == "own", int(slots), bool(cpu), bool(gpu), int(maxsteps), bool(chain), log[0], log[1])
    return dict(mode="keyed_chain" if chain else "keyed", Bmax=Bmax, lag=lag, tau=tau, Dg=Dg, NOCC=NOCC, DEPTH=DEPTH, scope=scope, cpu=cpu, gpu=gpu, steps=int(st),
                tokens=int(tt), slot_steps=int(ss), tokens_per_slot_step=round(tt / ss, 4), rows_per_slot_step=round(rt / ss, 4),
                cpu_extra_per_slot_step=round(aco / ss, 4), gpu_only_rows_per_slot_step=round(chr_ / ss, 4), acc_hist=hist[:Bmax].tolist(),
                gpu_chain_cal=np.cumprod(gp[:, :8], 1).round(4).tolist())


# ------------------------------------------------------------------ model-based ceilings (from the dump of data/benchmarks/specx/dump.py)
def coded_view(y, seg, arr):
    """Rows of a per-stream-position array at coded positions (markers dropped), in the order of prep()."""
    return arr[y != MARKER]


def rank_tree(pk, N):
    """Static tree of N nodes over model ranks (Sequoia-style greedy): node value = product of P(rank) along its path.
    -> child table [N + 1, K] (node 0 = root; -1 = no child)."""
    import heapq
    K = len(pk)
    child = -np.ones((N + 1, K), np.int64)
    heap = [(-pk[k], 0, k) for k in range(K)]
    heapq.heapify(heap)
    n = 0
    while heap and n < N:
        v, par, k = heapq.heappop(heap)
        n += 1
        child[par, k] = n
        for k2 in range(K):
            heapq.heappush(heap, (v * pk[k2], n, k2))
    return child


@nb.njit(cache=True)
def oracle_steps(rank, holes, nexth, offs, child, chain_only):
    """Per segment, independent: a step at coded i accepts the deepest tree path that equals the truth: at depth d the
    true token's model rank at i + d must have a child in the tree (static tree; chain_only: rank 0 only, len = rows)."""
    toks = 0; steps = 0
    N = child.shape[0] - 1
    for s in range(len(offs) - 1):
        a, b = offs[s], offs[s + 1]
        n = b - a
        i = 0
        while i < n:
            g = a + i
            cap_n = N - holes[g]
            lim = min(nexth[g] - 1 - i, n - 1 - i)
            acc = 0
            cur = 0
            while acc < lim:
                r = rank[g + acc]
                if r < 0 or r >= child.shape[1]:
                    break
                c = child[cur, r]
                if c < 0 or c > cap_n:
                    break
                cur = c; acc += 1
            i += acc + 1; toks += acc + 1; steps += 1
    return toks, steps


# ------------------------------------------------------------------ GPU chain only, global row budget (ilogs-main's in-graph gating)
GPU_ORDERS = np.array([32, 16, 8, 4, 2, 1], np.int64)
GDM = 7  # drafts per slot: one attention tile of 8 rows


@nb.njit(cache=True)
def run_budget(tok, holes, nexth, offs, K, orders, kf, fixed_d, table, learn, use_run, use_cnt, slots_cap, a_ms, b_ms, c_ms):
    """Today's GPU drafter (most recent occurrence, longest order of `orders`, fresh) with a global row budget per step:
    every live slot gets its row (+ the marker row after a hole), plus K = round(kf x live) extra rows given to the
    (slot, depth) drafts with the highest cumulative P(accept) = product over depths of table[order, run, cnt, depth]
    (P(draft j accepted | drafts < j accepted)). Features: matched order; run = the slot's previous step verified >= 1
    draft and accepted all; cnt = occurrences of the matched window before this one (1, 2, 3+; needs an occurrence
    count in the drafter). fixed_d >= 0: every slot verifies min(fixed_d, chain) drafts (today's spec D, no budget).
    learn: hits / trials of every reachable chain draft (offline truth) are counted into the returned tables.
    Model time: sum over steps of a + b * live slots + c * rows. Returns tokens, slot_steps, rows, steps, ms, hits, trials."""
    nseg = len(offs) - 1
    n_ord = len(orders)
    TBS = 1 << TB
    tkey = np.zeros((n_ord, TBS), np.uint64)
    tpos = np.full((n_ord, TBS), -1, np.int64)
    occ = np.zeros((n_ord, len(tok)), np.int32)
    segof = np.zeros(len(tok), np.int64)
    for s in range(nseg):
        segof[offs[s]:offs[s + 1]] = s
    dec = np.zeros(nseg, np.int64); done = np.zeros(nseg, np.int64)
    runf = np.zeros(nseg, np.int64)
    hits = np.zeros((n_ord, 2, 3, GDM)); trials = np.zeros((n_ord, 2, 3, GDM))
    lens = offs[1:] - offs[:-1]
    order = np.argsort(-lens, kind="mergesort")
    slot_seg = np.full(slots_cap, -1, np.int64)
    ch = np.zeros((slots_cap, GDM), np.int32); chn = np.zeros(slots_cap, np.int64); cp = np.zeros((slots_cap, GDM))
    capd = np.zeros(slots_cap, np.int64); tru = np.zeros(slots_cap, np.int64); dsel = np.zeros(slots_cap, np.int64)
    cand = np.zeros(slots_cap * GDM); cslot = np.zeros(slots_cap * GDM, np.int64)
    q = 0
    toks_total = 0; slot_steps = 0; rows_total = 0; steps = 0; ms = 0.0
    while True:
        for sl in range(slots_cap):
            if slot_seg[sl] < 0:
                while q < nseg and lens[order[q]] == 0:
                    q += 1
                if q < nseg:
                    slot_seg[sl] = order[q]; runf[order[q]] = 0; q += 1
        live = 0
        nc = 0
        mkrows = 0
        for sl in range(slots_cap):
            s = slot_seg[sl]
            if s < 0:
                continue
            live += 1
            a0 = offs[s]; i = dec[s]; n = lens[s]; g = a0 + i
            hole = holes[g]
            mkrows += hole
            lim = min(nexth[g] - 1 - i, n - 1 - i)
            if lim < 0:
                lim = 0
            capd[sl] = min(GDM - hole, lim)
            chn[sl] = 0
            oi = 0; cnt = 0
            for o in range(n_ord):
                m = orders[o]
                if i < m:
                    continue
                key = K[o, g]
                h = _slot(key, TB)
                if tkey[o, h] != key:
                    continue
                qq = tpos[o, h]
                ss = segof[qq]
                L = min(offs[ss] + dec[ss] - qq, GDM)
                if L > 0:
                    for d in range(L):
                        ch[sl, d] = tok[qq + d]
                    chn[sl] = L; oi = o; cnt = min(occ[o, qq], 2)
                    break
            r_ = runf[s] if use_run else 0
            c_ = cnt if use_cnt else 0
            # truth: matching prefix of the chain
            t_ = 0
            while t_ < chn[sl] and t_ < n - i and ch[sl, t_] == tok[g + t_]:
                t_ += 1
            tru[sl] = t_
            if learn:
                for d in range(min(chn[sl], n - i)):
                    trials[oi, runf[s], cnt, d] += 1.0
                    if d < t_:
                        hits[oi, runf[s], cnt, d] += 1.0
                    else:
                        break
            p = 1.0
            for d in range(min(chn[sl], capd[sl])):
                p *= table[oi, r_, c_, d]
                cp[sl, d] = p
                cand[nc] = -p + 1e-9 * d; cslot[nc] = sl; nc += 1
            dsel[sl] = 0
        if live == 0:
            break
        if fixed_d >= 0:
            for sl in range(slots_cap):
                if slot_seg[sl] >= 0:
                    dsel[sl] = min(fixed_d - holes[offs[slot_seg[sl]] + dec[slot_seg[sl]]], min(chn[sl], capd[sl]))
                    if dsel[sl] < 0:
                        dsel[sl] = 0
            rows = live * (fixed_d + 1)  # fixed shape: every slot runs fixed_d + 1 rows
        else:
            Kb = int(round(kf * live)) - mkrows
            if Kb > nc:
                take = nc
            else:
                take = max(Kb, 0)
            if take > 0:
                idx = np.argsort(cand[:nc])[:take]
                for k in range(take):
                    dsel[cslot[idx[k]]] += 1
            rows = live + int(round(kf * live))
        ms += a_ms + b_ms * live + c_ms * rows
        rows_total += rows
        for sl in range(slots_cap):
            s = slot_seg[sl]
            if s < 0:
                continue
            i = dec[s]; n = lens[s]
            acc = min(dsel[sl], tru[sl])
            runf[s] = 1 if (dsel[sl] > 0 and acc == dsel[sl]) else 0
            adv = acc + 1
            if i + adv > n:
                adv = n - i
            dec[s] = i + adv
            toks_total += adv; slot_steps += 1
        for sl in range(slots_cap):
            s = slot_seg[sl]
            if s < 0:
                continue
            a0 = offs[s]
            for qi in range(done[s], dec[s]):
                gq = a0 + qi
                for o in range(n_ord):
                    if qi < orders[o]:
                        continue
                    key = K[o, gq]
                    h = _slot(key, TB)
                    if tkey[o, h] == key:
                        occ[o, gq] = occ[o, tpos[o, h]] + 1
                    tkey[o, h] = key; tpos[o, h] = gq
            done[s] = dec[s]
            if dec[s] >= lens[s]:
                slot_seg[sl] = -1
        steps += 1
    return toks_total, slot_steps, rows_total, steps, ms, hits, trials
