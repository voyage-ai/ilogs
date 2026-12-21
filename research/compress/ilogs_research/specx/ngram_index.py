"""Corpus n-gram draft index for speculative unzip (decoder-side asset; never part of an archive).

Goal (report 01b, lever "corpus index"): drafts from a fixed corpus of TRAINING text, next to the in-archive GPU / CPU n-gram
drafts. Drafts never change decoded bytes (a draft is accepted only if the arithmetic decoder lands in its interval), so the
index needs no cross-machine exactness.

Design (infini-gram style queries, materialized): infini-gram mini answers "longest suffix of the context that occurs in the
corpus" and "next-token counts after it" from an FM-index. On the decoder these queries run for ~1,500 slots x ~4,000 steps
per minute inside a CUDA graph; an FM-index answers them in tens of microseconds per query on a CPU (17-level wavelet ranks
per extended token). Here the same answers are precomputed for the contexts worth storing: for orders m in ORDERS, every
m-token context of the corpus sample with at least MINC occurrences and a dominant continuation (top-1 share >= MINP) is
kept as (32-bit fingerprint, top-1 token, its count bucket) in one open-addressing table per order. A lookup is then the
longest order whose fingerprint is found, i.e. the longest suffix match among the stored orders, plus a confidence from the
counts; a chain of depth 7 is built greedily by appending the drafted token and looking up again.

Stages
  sample(tag, tokens, agent_share)   training units of the v18wd8k data cache (data_cache/db036cfd428eedd5.pkl; its train
                                     split only), a seeded random subset of whole units: agent_share of the tokens from
                                     agent / system log sources (ugen False), the rest from fineweb_edu (Wikipedia-audited,
                                     data.check_no_wikipedia). Concatenated int32 with -1 between units.
  oracle(corpus, ekeys)              per order and eval context (only the contexts the eval streams contain): Misra-Gries top
                                     continuations (4 candidates) and the total count. The unpruned answer an index over this
                                     sample would give; used for the offline acceptance study.
Hash: gpu_draft._hash (h = h * 1000003 + t + 1 over the window, int64 wrap, 0 -> 1), so GPU kernels can share it.
"""
import json, os, pickle, time
from pathlib import Path

import numpy as np
import numba as nb

CACHE = "/data20/chandan.singh/runs/lp03_ft/data_cache/db036cfd428eedd5.pkl"
WORK = Path("/data20/chandan.singh/runs/ngram_index")
OUT = Path("/data20/chandan.singh/models/ilogs-ngram-index")
ORACLE_ORDERS = np.array([32, 24, 16, 12, 10, 8, 6, 5, 4, 3, 2], np.int64)
MG = 4  # Misra-Gries candidates per context


def sample(tag, tokens, agent_share=0.75, seed=0):
    """Training units -> WORK/corpus_<tag>.npy (int32, -1 between units) + .json (sources, tokens)."""
    f = WORK / f"corpus_{tag}.npy"
    if f.exists():
        return np.load(f, mmap_mode="r")
    c = pickle.load(open(CACHE, "rb"))
    files, units, ugen = c["files"], c["units"], c["ugen"]
    src = np.array([s for s, _ in files])[units[:, 0]]
    rng = np.random.default_rng(seed)
    groups = {"agent": np.flatnonzero(~ugen), "fineweb_edu": np.flatnonzero(src == "fineweb_edu")}
    want = {"agent": int(tokens * agent_share), "fineweb_edu": tokens - int(tokens * agent_share)}
    pick = []
    for g, idx in groups.items():
        idx = idx[rng.permutation(len(idx))]
        cs = np.cumsum(units[idx, 2])
        pick.append(idx[: int(np.searchsorted(cs, want[g])) + 1])
    pick = np.sort(np.concatenate(pick))
    n = int(units[pick, 2].sum() + len(pick))
    out = np.empty(n, np.int32)
    mm, p = {}, 0
    for u in pick:
        fid, off, k = (int(x) for x in units[u])
        if fid not in mm:
            mm[fid] = np.memmap(files[fid][1] + ".bin", dtype=np.uint32, mode="r")
        out[p:p + k] = mm[fid][off:off + k]; p += k
        out[p] = -1; p += 1
    WORK.mkdir(parents=True, exist_ok=True)
    np.save(f, out)
    per = {}
    for s, k in zip(src[pick], units[pick, 2]):
        per[s] = per.get(s, 0) + int(k)
    json.dump(dict(tag=tag, tokens=int(units[pick, 2].sum()), units=int(len(pick)), agent_share=agent_share, seed=seed, cache=CACHE,
                   split="train (cache units; vals excluded)", per_source=per), open(WORK / f"corpus_{tag}.json", "w"), indent=1)
    return np.load(f, mmap_mode="r")


@nb.njit(cache=True, inline="always")
def whash(tok, a, m):
    h = np.int64(0)
    for j in range(m):
        h = h * np.int64(1000003) + np.int64(tok[a + j]) + np.int64(1)
    return np.int64(1) if h == 0 else h


@nb.njit(cache=True, inline="always")
def mix(key):
    x = key ^ ((key >> np.int64(33)) & np.int64(2147483647))
    x = x * np.int64(-49064778989728563)
    x = x ^ ((x >> np.int64(33)) & np.int64(2147483647))
    return x


@nb.njit(cache=True)
def eval_keys(tok, offs, orders):
    """K[o, g]: key of the order-o window ending before coded position g of its segment (0: none)."""
    K = np.zeros((len(orders), len(tok)), np.int64)
    for s in range(len(offs) - 1):
        a, b = offs[s], offs[s + 1]
        for g in range(a, b):
            for o in range(len(orders)):
                m = orders[o]
                if g - a >= m:
                    K[o, g] = whash(tok, g - m, m)
    return K


@nb.njit(cache=True)
def _tab_build(keys, bits):
    T = 1 << bits
    tk = np.zeros(T, np.int64)
    mask = T - 1
    for k in keys:
        if k == 0:
            continue
        sl = mix(k) & mask
        while tk[sl] != 0 and tk[sl] != k:
            sl = (sl + 1) & mask
        tk[sl] = k
    return tk


@nb.njit(cache=True, inline="always")
def _tab_find(tk, k, mask):
    sl = mix(k) & mask
    while True:
        v = tk[sl]
        if v == k:
            return sl
        if v == 0:
            return -1
        sl = (sl + 1) & mask


@nb.njit(cache=True, parallel=True)
def oracle_scan(corp, orders, TK, CT, CC, TOT):
    """For each order (one thread each): every corpus window whose key is in TK[o] adds its next token to that context's
    Misra-Gries candidates CT/CC[o, slot, :MG] and to TOT[o, slot]."""
    for o in nb.prange(len(orders)):
        m = orders[o]
        tk = TK[o]
        mask = len(tk) - 1
        run = 0
        for p in range(len(corp)):
            t = corp[p]
            if t < 0:
                run = 0
                continue
            if run >= m:
                sl = _tab_find(tk, whash(corp, p - m, m), mask)
                if sl >= 0:
                    TOT[o, sl] += 1
                    done = False
                    for c in range(MG):
                        if CC[o, sl, c] > 0 and CT[o, sl, c] == t:
                            CC[o, sl, c] += 1; done = True
                            break
                    if not done:
                        for c in range(MG):
                            if CC[o, sl, c] == 0:
                                CT[o, sl, c] = t; CC[o, sl, c] = 1; done = True
                                break
                    if not done:
                        for c in range(MG):
                            CC[o, sl, c] -= 1
            run += 1


@nb.njit(cache=True, parallel=True)
def oracle_read(K, TK, CT, CC, TOT):
    """Per order and eval position: (top token, its MG count, total) of the window's context (-1, 0, 0: unseen)."""
    O, n = K.shape
    top = np.full((O, n), -1, np.int32); cnt = np.zeros((O, n), np.int32); tot = np.zeros((O, n), np.int32)
    for o in nb.prange(O):
        tk = TK[o]; mask = len(tk) - 1
        for g in range(n):
            k = K[o, g]
            if k == 0:
                continue
            sl = _tab_find(tk, k, mask)
            if sl < 0 or TOT[o, sl] == 0:
                continue
            b = 0
            for c in range(1, MG):
                if CC[o, sl, c] > CC[o, sl, b]:
                    b = c
            top[o, g] = CT[o, sl, b]; cnt[o, g] = CC[o, sl, b]; tot[o, g] = TOT[o, sl]
    return top, cnt, tot


def oracle(corp, Ks, orders=ORACLE_ORDERS):
    """Ks: list of eval key arrays [O, n_i] (one per eval set). Returns [(top, cnt, tot)] per set."""
    t0 = time.time()
    O = len(orders)
    allk = [np.unique(np.concatenate([K[o][K[o] != 0] for K in Ks])) for o in range(O)]
    bits = int(np.ceil(np.log2(max(len(k) for k in allk) * 2.5)))
    TK = np.stack([_tab_build(k, bits) for k in allk])
    CT = np.zeros((O, 1 << bits, MG), np.int32); CC = np.zeros((O, 1 << bits, MG), np.int32); TOT = np.zeros((O, 1 << bits), np.int32)
    print(f"oracle: {sum(map(len, allk)):,} eval contexts, table 2^{bits}, {time.time() - t0:.0f} s", flush=True)
    oracle_scan(np.asarray(corp), orders, TK, CT, CC, TOT)
    print(f"oracle: scanned {len(corp):,} tokens, {time.time() - t0:.0f} s", flush=True)
    return [oracle_read(K, TK, CT, CC, TOT) for K in Ks]


# ------------------------------------------------------------------ build: per-order context counts, then the table
# Context identity: h = mix(whash(window)) (int64); ident = h >> 18 (46 bits, logical); a context's next token sits in the
# low 18 bits of one sortable uint64 (ident << 18 | token), so one np.sort per order gives the (context, token) runs.
IX_ORDERS = np.array([32, 24, 16, 12, 10, 8, 6, 5, 4, 3, 2], np.int64)
TOKB = 18


@nb.njit(cache=True, parallel=True)
def _pairs(corp, m, starts):
    """uint64 (ident << 18 | next token) for every corpus window of order m (0 where none), in parallel chunks."""
    n = len(corp)
    out = np.zeros(n, np.uint64)
    for c in nb.prange(len(starts) - 1):
        a, b = starts[c], starts[c + 1]
        run = 0
        p = a
        while p > 0 and corp[p - 1] >= 0 and run < m:  # tokens before the chunk start in the same unit
            p -= 1; run += 1
        for p in range(a, b):
            t = corp[p]
            if t < 0:
                run = 0
                continue
            if run >= m:
                h = mix(whash(corp, p - m, m))
                out[p] = ((np.uint64(h) >> np.uint64(18)) << np.uint64(18)) | np.uint64(t)
            run += 1
    return out


@nb.njit(cache=True)
def _runs(s, minc):
    """Sorted pairs -> per context with total >= minc: ident (uint64), top token, top count, total; and the singleton count."""
    n = len(s)
    k = 0
    cap = n // max(minc, 1) + 1
    idt = np.zeros(cap, np.uint64); top = np.zeros(cap, np.int32); tc = np.zeros(cap, np.int32); tot = np.zeros(cap, np.int32)
    i = 0
    while i < n and s[i] == 0:
        i += 1
    single = 0
    msk = np.uint64((1 << 18) - 1)
    while i < n:
        ident = s[i] >> np.uint64(18)
        j = i; best = 0; bt = 0; T = 0
        while j < n and (s[j] >> np.uint64(18)) == ident:
            r = j
            while r < n and s[r] == s[j]:
                r += 1
            c = r - j; T += c
            if c > best:
                best = c; bt = np.int32(s[j] & msk)
            j = r
        if T >= minc:
            idt[k] = ident; top[k] = bt; tc[k] = best; tot[k] = T; k += 1
        elif T == 1:
            single += 1
        i = j
    return idt[:k], top[:k], tc[:k], tot[:k], single


def count_order(tag, m, minc=2):
    """WORK/counts_<tag>_m<m>.npz: contexts of order m with >= minc occurrences (ident, top, topcnt, total)."""
    f = WORK / f"counts_{tag}_m{m}.npz"
    if f.exists():
        return dict(np.load(f))
    corp = np.load(WORK / f"corpus_{tag}.npy", mmap_mode="r")
    t0 = time.time()
    starts = np.linspace(0, len(corp), 257).astype(np.int64)
    s = _pairs(np.asarray(corp), m, starts)
    s.sort()
    idt, top, tc, tot, single = _runs(s, minc)
    del s
    d = dict(ident=idt, top=top, topcnt=tc, tot=tot, single=np.int64(single), build_s=np.float64(time.time() - t0))
    np.savez(f, **d)
    print(f"count m={m}: {len(idt):,} contexts >= {minc}, {single:,} singletons, {time.time() - t0:.0f} s", flush=True)
    return d


# ------------------------------------------------------------------ the shipped table
# Per order o: NB[o] buckets of BW int64 slots (one 32-byte sector). Slot = check (38 bits) << 26 | feature code (8 bits) << 18
# | token (18 bits); 0 = empty. ident (46 bits, above) -> bucket = ident % NB[o], check = (ident >> 8) & (2^38 - 1).
# Feature code = share bucket (cnt/tot: <.3, .3-.5, .5-.7, .7-.9, >=.9) * NCB + count bucket (tot: <2, 2-3, 4-15, 16+); the
# engine's feature id is (order index * NSB + share) * NCB + count + 1 (0: no answer), as data/benchmarks/specx/ngram_accept.py.
BW = 4
NSB, NCB = 5, 4
CHK = (1 << 38) - 1


@nb.njit(cache=True)
def _fill(tab, NB, ident, code, tok, BW):
    """Insert entries in the given (priority) order; a full bucket drops the entry. Returns entries kept."""
    kept = 0
    for i in range(len(ident)):
        b = np.int64(ident[i] % np.uint64(NB))
        v = (np.int64((ident[i] >> np.uint64(8)) & np.uint64(CHK)) << np.int64(26)) | (np.int64(code[i]) << np.int64(18)) | np.int64(tok[i])
        for j in range(BW):
            if tab[b * BW + j] == 0:
                tab[b * BW + j] = v; kept += 1
                break
    return kept


def build(tag, orders=IX_ORDERS, minc=2, minp=0.0, budget_mb=500.0, load=0.9, name=None, bw=BW):
    """Counts -> OUT/<name>/table.npy (int64, concatenated per order) + meta.json. Entries above the budget are dropped by
    lowest total count first (globally); returns the meta dict."""
    name = name or f"ix_{tag}_c{minc}"
    D = {}
    for m in orders:
        d = count_order(tag, int(m), minc=min(minc, 2))
        keep = (d["tot"] >= minc) & (d["topcnt"] >= minp * d["tot"])
        D[int(m)] = {k: d[k][keep] for k in ("ident", "top", "topcnt", "tot")}
    n_all = sum(len(d["tot"]) for d in D.values())
    cap = int(budget_mb * 1e6 / 8 * load)
    thr = 0
    if n_all > cap:  # keep the cap entries of highest total count (ties: shorter order first, as concatenated below)
        allt = np.concatenate([d["tot"] for d in D.values()])
        keep_all = np.zeros(n_all, bool)
        keep_all[np.argsort(-allt, kind="stable")[:cap]] = True
        thr = int(allt[keep_all].min())
        p = 0
        for m in D:
            k = len(D[m]["tot"]); sel = keep_all[p:p + k]; p += k
            D[m] = {kk: v[sel] for kk, v in D[m].items()}
    parts, nbs, kept, offs = [], [], {}, [0]
    for m, d in D.items():
        o = np.argsort(-d["tot"], kind="stable")
        idt, top, tc, tot = (d[k][o] for k in ("ident", "top", "topcnt", "tot"))
        sb = np.digitize(tc / tot, [0.3, 0.5, 0.7, 0.9]); cb = np.digitize(tot, [2, 4, 16])
        code = (sb * NCB + cb).astype(np.int64)
        NB = max(1, int(np.ceil(len(idt) / bw / load)))
        tab = np.zeros(NB * bw, np.int64)
        kept[m] = int(_fill(tab, NB, idt, code, top.astype(np.int64), bw))
        parts.append(tab); nbs.append(NB); offs.append(offs[-1] + NB * bw)
    table = np.concatenate(parts)
    od = OUT / name
    od.mkdir(parents=True, exist_ok=True)
    np.save(od / "table.npy", table)
    corpus = json.load(open(WORK / f"corpus_{tag}.json"))
    meta = dict(name=name, format="ilogs-ngram-index-1", orders=[int(m) for m in D], nb=nbs, off=offs[:-1], bw=bw, nsb=NSB, ncb=NCB,
                minc=minc, minp=minp, min_total_kept=thr, entries=kept, entries_total=int(sum(kept.values())), candidates=int(n_all),
                bytes=int(table.nbytes), corpus=dict(tag=tag, tokens=corpus["tokens"], units=corpus["units"], agent_share=corpus["agent_share"],
                                                       cache=corpus["cache"], split=corpus["split"]),
                hash="gpu_draft._hash over the window, then draft.c mix(); ident = h >> 18 (46 bits)")
    json.dump(meta, open(od / "meta.json", "w"), indent=1)
    size = sum(f.stat().st_size for f in od.iterdir())
    assert size <= 500e6, f"index {size / 1e6:.1f} MB > 500 MB"
    meta["disk_mb"] = round(size / 1e6, 1)
    json.dump(meta, open(od / "meta.json", "w"), indent=1)
    print(f"build {name}: {meta['entries_total']:,} entries of {n_all:,} (min total {thr}), {size / 1e6:.1f} MB", flush=True)
    return meta


def load_table(path):
    meta = json.load(open(Path(path) / "meta.json"))
    return np.load(Path(path) / "table.npy"), meta


@nb.njit(cache=True)
def lookup_ctx(table, orders, nb_, off_, ctx, n, BW=BW):
    """Reference lookup (CPU): the longest stored order whose context ctx[n - m:n] is found -> (token, order index, code); (-1, -1, 0)."""
    for o in range(len(orders)):
        m = orders[o]
        if m > n:
            continue
        h = mix(whash(ctx, n - m, m))
        ident = np.uint64(h) >> np.uint64(18)
        b = np.int64(ident % np.uint64(nb_[o]))
        chk = np.int64((ident >> np.uint64(8)) & np.uint64(CHK))
        for j in range(BW):
            v = table[off_[o] + b * BW + j]
            if v == 0:
                break
            if (v >> np.int64(26)) == chk:
                return np.int64(v & np.int64((1 << 18) - 1)), o, np.int64((v >> np.int64(18)) & np.int64(255))
    return np.int64(-1), np.int64(-1), np.int64(0)


# ------------------------------------------------------------------ eval-overlap filter
EVAL_W = 32  # window of the overlap fingerprints (tokens)


def eval_docs():
    """Every eval text, minified as the benches feed them: all PairLogs sessions, enwik8 (10^8 bytes, 1 MB inputs), AgentTrove64."""
    import sys
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "data" / "benchmarks"))
    import gb_header_probe as G
    out = []
    for gset in ("rate_pairlogs", "rate_enwik8"):
        out += [(gset, d.decode("utf-8", "replace")) for d in G.docs(gset, 1 << 40)]
    for f in sorted(Path("/data20/chandan.singh/data/agenttrove64").glob("*.txt")):
        out.append(("agenttrove64", f.read_text(errors="replace")))
    return out


@nb.njit(cache=True)
def _doc_keys(tok, offs, W):
    n = 0
    for d in range(len(offs) - 1):
        n += max(0, offs[d + 1] - offs[d] - W + 1)
    K = np.zeros(n, np.int64); D = np.zeros(n, np.int32)
    k = 0
    for d in range(len(offs) - 1):
        for p in range(offs[d], offs[d + 1] - W + 1):
            K[k] = whash(tok, p, W); D[k] = d; k += 1
    return K, D


@nb.njit(cache=True, parallel=True)
def _unit_hits(corp, ustart, uend, tk, W):
    hits = np.zeros(len(ustart), np.int64)
    mask = len(tk) - 1
    for u in nb.prange(len(ustart)):
        h = 0
        for p in range(ustart[u] + W, uend[u] + 1):
            if _tab_find(tk, whash(corp, p - W, W), mask) >= 0:
                h += 1
        hits[u] = h
    return hits


def filter_eval(tag, max_share=0.01, max_docs=20, suffix="f"):
    """corpus_<tag> -> corpus_<tag>f: drop every unit with more than max_share of its 32-token windows among the eval
    fingerprints (windows that occur in at most max_docs eval documents: shared boilerplate such as tool schemas stays; 20 as
    data/agent_logs/eval_overlap.json's boilerplate_sessions)."""
    from transformers import AutoTokenizer
    f = WORK / f"corpus_{tag}{suffix}.npy"
    if f.exists():
        return json.load(open(WORK / f"corpus_{tag}{suffix}.json"))
    t0 = time.time()
    tk_ = AutoTokenizer.from_pretrained("/data20/chandan.singh/runs/lp03_ft/v20l14_heal/merged")
    docs = eval_docs()
    ids = tk_([t for _, t in docs], add_special_tokens=False)["input_ids"]
    offs = np.concatenate([[0], np.cumsum([len(x) for x in ids])]).astype(np.int64)
    tok = np.concatenate([np.asarray(x, np.int32) for x in ids])
    K, D = _doc_keys(tok, offs, EVAL_W)
    # documents per key: unique (key, doc) pairs, then keys in <= max_docs documents
    kd = np.unique(np.stack([K, D.astype(np.int64)], 1), axis=0)
    uk, cnt = np.unique(kd[:, 0], return_counts=True)
    rare = uk[cnt <= max_docs]
    bits = int(np.ceil(np.log2(len(rare) * 2.5)))
    tab = _tab_build(rare, bits)
    corp = np.load(WORK / f"corpus_{tag}.npy")
    sep = np.flatnonzero(corp < 0)
    ustart = np.concatenate([[0], sep[:-1] + 1]).astype(np.int64); uend = sep.astype(np.int64)
    hits = _unit_hits(corp, ustart, uend, tab, EVAL_W)
    win = np.maximum(uend - ustart - EVAL_W + 1, 1)
    drop = hits > max_share * win
    keep = np.ones(len(corp), bool)
    for a, b in zip(ustart[drop], uend[drop]):
        keep[a:b + 1] = False
    np.save(f, corp[keep])
    meta = json.load(open(WORK / f"corpus_{tag}.json"))
    meta.update(tag=tag + suffix, tokens=int(meta["tokens"] - (uend - ustart)[drop].sum()), units=int(meta["units"] - drop.sum()),
                eval_filter=dict(window=EVAL_W, max_docs=max_docs, max_share=max_share, eval_docs=len(docs),
                                 eval_tokens=int(len(tok)), eval_windows=int(len(K)), fingerprints=int(len(rare)),
                                 units_with_hits=int((hits > 0).sum()), units_dropped=int(drop.sum()),
                                 tokens_dropped=int((uend - ustart)[drop].sum()), window_hits_total=int(hits.sum()),
                                 window_hits_kept=int(hits[~drop].sum()), seconds=round(time.time() - t0)))
    json.dump(meta, open(WORK / f"corpus_{tag}{suffix}.json", "w"), indent=1)
    print("filter", meta["eval_filter"], flush=True)
    return meta


def subsample(tag, new, tokens, seed=0):
    """corpus_<tag> -> corpus_<new>: a seeded random subset of whole units (keeps the eval filter of <tag>)."""
    f = WORK / f"corpus_{new}.npy"
    if f.exists():
        return np.load(f, mmap_mode="r")
    corp = np.load(WORK / f"corpus_{tag}.npy")
    sep = np.flatnonzero(corp < 0)
    st = np.concatenate([[0], sep[:-1] + 1]); ln = sep + 1 - st
    o = np.random.default_rng(seed).permutation(len(st))
    k = int(np.searchsorted(np.cumsum(ln[o]), tokens)) + 1
    pick = np.sort(o[:k])
    out = np.concatenate([corp[st[u]:st[u] + ln[u]] for u in pick])
    np.save(f, out)
    meta = json.load(open(WORK / f"corpus_{tag}.json"))
    meta.update(tag=new, parent=tag, tokens=int((out >= 0).sum()), units=int(len(pick)), subsample_seed=seed)
    meta.pop("per_source", None)
    json.dump(meta, open(WORK / f"corpus_{new}.json", "w"), indent=1)
    return np.load(f, mmap_mode="r")

def pack_corpus(tag, dict_dir, new=None, chunk=50_000_000):
    """corpus_<tag> -> corpus_<new> (default <tag>p<N>): the token-pair event stream of the same units (ilogs/archive/pairs.py
    canonical rule with the shared dict at dict_dir/pairs.npy; a pair never spans a unit separator -1). Event ids >= 151936
    fit the table's 18-bit token field. Chunks end at separators, so the result equals packing each unit alone."""
    from ilogs.archive import pairs as P
    pr = np.load(Path(dict_dir) / "pairs.npy").astype(np.int32)
    new = new or f"{tag}p{len(pr)}"
    f = WORK / f"corpus_{new}.npy"
    if f.exists():
        return np.load(f, mmap_mode="r")
    corp = np.load(WORK / f"corpus_{tag}.npy", mmap_mode="r")
    out, a, n = [], 0, len(corp)
    while a < n:
        b = min(n, a + chunk)
        if b < n:
            b = a + int(np.flatnonzero(np.asarray(corp[a:b]) < 0)[-1]) + 1  # end after the last separator in the window
        t = np.asarray(corp[a:b]).astype(np.int64)
        ok = P.packable(t, []) & (t[:-1] >= 0) & (t[1:] >= 0)
        ev, _ = P.pack(t, ok, pr)
        out.append(ev.astype(np.int32)); a = b
    ev = np.concatenate(out)
    np.save(f, ev)
    meta = json.load(open(WORK / f"corpus_{tag}.json"))
    nt, ne = int((np.asarray(corp) >= 0).sum()), int((ev >= 0).sum())
    meta.update(tag=new, parent=tag, pairs=dict(dict_dir=str(dict_dir), n=int(len(pr)), sha8=P.sha8(pr).hex()), tokens=ne, orig_tokens=nt,
                events_per_token=round(ne / nt, 4))
    meta.pop("per_source", None)
    json.dump(meta, open(WORK / f"corpus_{new}.json", "w"), indent=1)
    print(f"pack {tag} -> {new}: {nt:,} tokens -> {ne:,} events ({ne / nt:.3f})", flush=True)
    return ev


def build_pairs(tag, dict_dir, mb=480.0):
    """Index over the pair-event stream (decoder-side asset for pair archives): pack -> counts -> ix_<tag>p<N>, built as
    __main__ builds ix_a1bg (minc 2, load 0.8)."""
    ev = pack_corpus(tag, dict_dir)
    new = f"{tag}p{int(len(np.load(Path(dict_dir) / 'pairs.npy')))}"
    del ev
    for m in IX_ORDERS:
        count_order(new, int(m))
    return build(new, minc=2, budget_mb=mb, load=0.8, name=f"ix_{new}")


if __name__ == "__main__":
    # .venv/bin/python -m ilogs_research.specx.ngram_index pairs <tag> <dict_dir>: index over the pair events of corpus_<tag>
    # .venv/bin/python -m ilogs_research.specx.ngram_index <tag> <tokens> [budget_mb]: sample -> eval filter -> counts -> table
    import sys
    if sys.argv[1] == "pairs":
        meta = build_pairs(sys.argv[2], sys.argv[3])
        print(json.dumps({k: meta[k] for k in ("name", "entries_total", "candidates", "min_total_kept", "disk_mb")}))
        sys.exit(0)
    tag, ntok = sys.argv[1], int(float(sys.argv[2]))
    mb = float(sys.argv[3]) if len(sys.argv) > 3 else 480.0
    sfx = sys.argv[4] if len(sys.argv) > 4 else "g"  # g: fingerprints in <= 20 eval docs (f: <= 3, the first build)
    sample(tag, ntok, seed=1)
    filter_eval(tag, max_docs=20 if sfx == "g" else 3, suffix=sfx)
    for m in IX_ORDERS:
        count_order(tag + sfx, int(m))
    meta = build(tag + sfx, minc=2, budget_mb=mb, load=0.8, name=f"ix_{tag}{sfx}")
    print(json.dumps({k: meta[k] for k in ("name", "entries_total", "candidates", "min_total_kept", "disk_mb")}))
