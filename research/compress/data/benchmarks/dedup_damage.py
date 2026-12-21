"""How much does chunk-wide dedup hurt the LLM's predictions of the tokens it leaves? (v16a, report 01b Sec. 10.5)

One zip-speed scoring pass per variant with the v13 integer model (EngineCoder._zip_bounds gives each token's CDF
interval; bits = 30 - log2(hi - lo)). The documents of one set (in file order, minified as the coder does, up to MB
megabytes) are tokenized and concatenated into one chunk. Variants, all cut into 32,768-token segments:
  orig      : no dedup (every token scored)
  doc       : today's dedup, per document (m_far 32, m_near 128)
  gb<m>     : one dedup parse over the whole chunk (m_far = m, m_near 128): copies may come from any earlier document
  gb<m>_t<k>: gb<m> with the last k tokens of every copy left in the stream (local context before the next residual token)
  gb<m>_nl  : gb<m> with copies trimmed to start after a newline and end on one (splices at line boundaries)
For each variant: residual tokens, LLM bits, copy-list bytes (LZMA columns, as the coder stores them), net ratio
(input bytes / (LLM bits / 8 + copy bytes)); and, for the residual tokens, the change in their bits against the same tokens
in orig, by distance after the last hole (1, 2-4, 5-16, 17-64, 65-256, > 256 or no hole).
Writes data/benchmarks/results/v16_gb/damage_<set>.json. Run: .venv/bin/python data/benchmarks/dedup_damage.py SET [MB]
"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data/benchmarks"))
import gb_header_probe as G  # noqa: E402
from ilogs.archive import dedup as DD  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402

name = sys.argv[1]
MB = float(sys.argv[2]) if len(sys.argv) > 2 else 64
SCOPE = float(sys.argv[3]) if len(sys.argv) > 3 else 0  # GB: parse copies over this much text and score its last MB only
S = 32768
D = list(G.docs(name, int(max(MB / 1024, SCOPE) * (1 << 30))))
# the scored region: the last documents holding at least MB megabytes (all of D without SCOPE)
acc, r_doc = 0, len(D)
while r_doc > 0 and acc < MB * (1 << 20):
    r_doc -= 1; acc += len(D[r_doc])
nbytes = acc
v = versions.VERSIONS["ilogs-gpu-v13"]
c = EngineCoder(v["model"], **dict(v["coder"], segment=S))
t0 = time.time()
txt = [d.decode("utf-8", "replace") for d in D]
try:
    T = c.encode_texts(txt)
    dropped = 0
except ValueError:  # a document that does not survive tokenization exactly: drop it (counted)
    T, keepd = [], []
    for k, t_ in enumerate(txt):
        try:
            T.append(c.encode_texts([t_])[0]); keepd.append(k)
        except ValueError:
            pass
    dropped = len(D) - len(keepd)
    D = [D[k] for k in keepd]
    acc, r_doc = 0, len(D)
    while r_doc > 0 and acc < MB * (1 << 20):
        r_doc -= 1; acc += len(D[r_doc])
    nbytes = acc
ALL = np.concatenate([np.asarray(t, np.int32) for t in T])
doc_start_all = np.cumsum([0] + [len(t) for t in T])[:-1]
R0 = int(doc_start_all[r_doc])  # first scored token
ids = ALL[R0:]
doc_start = doc_start_all[r_doc:] - R0
T = T[r_doc:]
N = len(ids)
res = dict(set=name, dropped_docs=dropped, scope_gb=SCOPE, scope_tokens=int(len(ALL)), bytes=nbytes, docs=len(D), tokens=N, segment=S, model="ilogs-gpu-v13", tokenize_s=round(time.time() - t0, 1), variants={})
print(name, {k: res[k] for k in ("bytes", "docs", "tokens")}, flush=True)
NL = np.array([("\n" in c.tok.decode([i])) for i in range(len(c.tok))], bool)


def score(stream):
    """bits per token of one token stream cut into S-token segments (every segment starts at [start])."""
    segs = [stream[a:a + S].tolist() for a in range(0, len(stream), S)]
    lohi = c._zip_bounds(segs)
    w = np.concatenate([hi - lo for lo, hi in lohi]).astype(np.float64)
    return 30 - np.log2(w)


def keep_of(copies):
    k = np.ones(N, bool)
    for i, j, L in copies:
        k[max(i, 0):i + L] = False
    return k


def trim_tail(copies, k):
    out = [(i, j, L - k) for i, j, L in copies if L - k >= 1]
    return np.array(out, np.int64).reshape(-1, 3)


def snap_nl(copies, m):
    """copies trimmed to start right after a newline token and to end on one; dropped if shorter than m."""
    nlpos = np.flatnonzero(NL[ids])
    out = []
    for i, j, L in copies:
        a = np.searchsorted(nlpos, i - 1)  # first newline at or after i - 1: start after it
        if a >= len(nlpos):
            continue
        s = nlpos[a] + 1
        b = np.searchsorted(nlpos, i + L - 1, side="right") - 1  # last newline inside the copy
        if b < 0 or nlpos[b] + 1 - s < m:
            continue
        e = nlpos[b] + 1
        out.append((s, j + (s - i), e - s))
    return np.array(out, np.int64).reshape(-1, 3)


bits0 = score(ids)
BINS = [(1, 1), (2, 4), (5, 16), (17, 64), (65, 256), (257, 1 << 60)]


def gb_copies(m):
    """one parse over the whole scope; copies of the scored region in its coordinates (sources earlier than the region
    count as far: their tokens are known to the decoder before it starts, j = -1 - distance into the past)."""
    _, cp = DD.dedup(ALL, S, m, 128)
    cp = cp[cp[:, 0] + cp[:, 2] > R0].copy()
    cut = cp[:, 0] < R0  # copy starting before the region: keep its part inside
    cp[cut, 2] -= R0 - cp[cut, 0]; cp[cut, 1] += R0 - cp[cut, 0]; cp[cut, 0] = R0
    cp[:, 0] -= R0; cp[:, 1] -= R0
    return cp


def report(tag, copies, t_s, ctx_k=0):
    """ctx_k > 0: the last ctx_k tokens of every copy (copies already trimmed by ctx_k) stay in the stream as context
    the decoder prefills without coding: their bits are not counted (an upper bound: a far source must be decoded first)."""
    keep = keep_of(copies) if len(copies) else np.ones(N, bool)
    stream = ids[keep]
    b = score(stream) if tag != "orig" else bits0
    if ctx_k:
        ctx = np.zeros(N, bool)
        for i, j, L in copies:
            ctx[i + L:i + L + ctx_k] = True
        ctxk = ctx[keep]
        res.setdefault("ctx", {})[tag] = dict(coded_bytes=int(b[~ctxk].sum() / 8), ctx_tokens=int(ctxk.sum()))
        b = np.where(ctxk, 0.0, b)
    blob = len(DD.encode_copies_cols(copies)) if len(copies) else 0
    total = b.sum() / 8 + blob
    pos = np.flatnonzero(keep)
    # distance after the last hole: 1 for the first residual token after a removed run
    first = np.zeros(N, bool); first[1:] = keep[1:] & ~keep[:-1]
    last = np.maximum.accumulate(np.where(first, np.arange(N), -1))[pos]
    dist = np.where(last >= 0, pos - last + 1, 1 << 61)
    d = b - bits0[pos]
    by = {}
    for lo_, hi_ in BINS:
        m_ = (dist >= lo_) & (dist <= hi_)
        by[f"{lo_}-{hi_ if hi_ < 1 << 59 else 'inf'}"] = dict(tokens=int(m_.sum()), extra_bits=round(float(d[m_].sum()), 1),
                                                         extra_per_token=round(float(d[m_].mean()), 4) if m_.any() else 0)
    r = dict(residual=round(len(stream) / N, 4), llm_bytes=int(b.sum() / 8), copy_bytes=blob, ratio=round(nbytes / total, 3),
             bits_removed_tokens=round(float(bits0[~keep].sum() / 8)), extra_bits_on_kept=round(float(d.sum() / 8)),
             by_distance=by, seconds=round(t_s, 1))
    res["variants"][tag] = r
    print(tag, {k: r[k] for k in ("residual", "llm_bytes", "copy_bytes", "ratio", "bits_removed_tokens", "extra_bits_on_kept")}, flush=True)


report("orig", np.zeros((0, 3), np.int64), 0)
cps = []
for a, t in zip(doc_start, T):
    _, cp = DD.dedup(np.asarray(t, np.int32), S, 32, 128)
    cp = cp.copy(); cp[:, 0] += a; cp[:, 1] += a; cps.append(cp)
report("doc", np.concatenate(cps), 0)
for m in (16, 32, 64):
    t1 = time.time()
    cp = gb_copies(m)
    report(f"gb{m}", cp, time.time() - t1)
    if m in (16, 32):
        for k in (8, 32):
            report(f"gb{m}_t{k}", trim_tail(cp, k), 0)
            report(f"gb{m}_ctx{k}", trim_tail(cp, k), 0, ctx_k=k)
        report(f"gb{m}_nl", snap_nl(cp, m), 0)
out = ROOT / "data/benchmarks/results/v16_gb"; out.mkdir(parents=True, exist_ok=True)
json.dump(res, open(out / f"damage_{name}{'_gb' if SCOPE else ''}.json", "w"), indent=1)
