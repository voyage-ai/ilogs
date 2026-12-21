"""Packing probe for ilogs-gpu-v19 (2026-12-12; event packing and zip call packing), CPU only.

For SET (first MB MB, data/benchmarks/gb_header_probe.docs) it rebuilds v19's residual token stream exactly as
gb_archive.compress_archive does before pair packing (hoist 64, fields ("auto", "lnum2"), tokenizer, global copy parse 48/128,
splice markers; the zip-time copy hints of copy_dp are not applied: they remove another ~3% of residual tokens on PairLogs), then counts:
  A. event packing: residual tokens, events with the shipped 4,096 pairs (greedy, ilogs/archive/pairs.py), the maximum number of
     non-overlapping pairs (a path matching per run of packable positions: greedy left to right is already optimal), the share
     of packed tokens in even-length runs (the only place another parse with the same event count exists), events with larger
     prefixes of the same corpus ranking (8K .. 65K pairs) and with a second merge level (top event pairs of the 4,096-packed
     corpus sample: 3- and 4-token units), events per input byte for each;
  B. zip call packing at segment SEG: segments (_mk_cuts, <= SEG positions incl. markers), forward calls (_zip_calls, ZIP_ROWS
     rows; "zip" without a ring cache, "zip_ring" as v19 runs: ring_rows 256, groups of 64 segments in order or, with
     ILOGS_ZIP_SORT, by length), pieces, rows padded to the engine's zip tile (qzip 64 queries), marker-target rows (computed, bounds dropped) and
     the last call's fill.
Writes data/benchmarks/results/pack/<SET>.json and the stream to /data20/chandan.singh/runs/pack/streams/<SET>.npz.
Run: .venv/bin/python data/benchmarks/pack_probe.py SET [MB=64] [SEG=16384]"""
import json, os, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as GH  # noqa: E402
from ilogs.archive import gb as gb_archive
from ilogs.archive import hoist as hoist_mod
from ilogs.archive import fields as gb_fields
from ilogs.archive import pairs as P  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402

gset = sys.argv[1]
MB = float(sys.argv[2]) if len(sys.argv) > 2 else 64
SEG = int(sys.argv[3]) if len(sys.argv) > 3 else 16384
V = versions.VERSIONS["ilogs-gpu-v19"]
CO, AR = V["coder"], V["archive"]
PD = "/data20/chandan.singh/models/ilogs-pairs"
OUT = ROOT / "data/benchmarks/results/pack" / f"{gset}.json"
STREAM = Path("/data20/chandan.singh/runs/pack/streams") / f"{gset}.npz"
L2 = Path("/data20/chandan.singh/runs/pack/l2_events.npy")  # second-level dictionary (event pairs over the 4,096-packed corpus)
CORPUS = "/data20/chandan.singh/runs/ngram_index/corpus_a1bg.npy"
MARKER = 151669


def stub():
    from transformers import AutoTokenizer
    c = object.__new__(EngineCoder)
    c.tok = AutoTokenizer.from_pretrained(V["model"])
    c.tok._tokenizer.normalizer = None  # as EngineCoder (v17: no NFC normalizer)
    c.hoist, c.segment, c.zip_rows, c.ring_rows = CO["hoist"], SEG, CO["zip_rows"], 0
    return c


def residual(c, texts):
    t = time.time()
    texts = [hoist_mod.hoist(x, c.hoist)[0] for x in texts]
    texts, _side = gb_fields.extract(texts, tuple(AR["fields"]))
    ids = gb_archive.encode_np(c, texts)
    counts = np.array([len(x) for x in ids], dtype=np.int64)
    offs = np.concatenate([[0], np.cumsum(counts)])
    G = np.concatenate(ids).astype(np.int32)
    keep, copies = gb_archive.parse(G, SEG, AR["m_far"], AR["m_near"])
    mk = gb_archive.markers(keep, offs)
    res = [G[offs[k]:offs[k + 1]][keep[offs[k]:offs[k + 1]]] for k in range(len(counts))]
    return G, res, mk, time.time() - t


def regions(res, mk):
    """concatenated residual R, region starts (inputs, markers), packable mask"""
    cr = np.array([len(r) for r in res], dtype=np.int64)
    offs = np.concatenate([[0], np.cumsum(cr)])
    R = np.concatenate(res).astype(np.int64)
    st = np.unique(np.concatenate([offs[:-1]] + [np.asarray(m, np.int64) + offs[k] for k, m in enumerate(mk)]))
    return R, offs, st, P.packable(R, st)


def runs_stats(R, ok, pairs):
    """candidate runs of consecutive packable dictionary positions: max matching = sum ceil(L / 2) (greedy's count)."""
    pk = P._keys(pairs[:, 0], pairs[:, 1]); sk = np.sort(pk)
    q = P._keys(R[:-1], R[1:])
    j = np.searchsorted(sk, q).clip(max=len(sk) - 1)
    c = ok & (sk[j] == q)
    d = np.diff(np.concatenate([[0], c.astype(np.int8), [0]]))
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    L = e - s
    return dict(cand_positions=int(c.sum()), runs=int(len(L)), max_pairs=int(((L + 1) // 2).sum()),
                runs_even=int((L % 2 == 0).sum()), tokens_in_even_runs=int((L[L % 2 == 0] + 1).sum()),
                pairs_in_even_runs=int((L[L % 2 == 0] // 2).sum()), run_len_hist={int(k): int(v) for k, v in zip(*np.unique(np.minimum(L, 9), return_counts=True))})


def level2(pairs4k):
    """top 65,536 event pairs of a 50M-token corpus sample packed with the 4,096 pairs (ids >= SPECIAL never packed), ranked
    by count: a merge on the event stream (unit = 3 or 4 tokens)."""
    if L2.exists():
        return np.load(L2)
    c = np.load(CORPUS, mmap_mode="r")
    ch = 1_000_000
    keys = []
    for s in np.linspace(0, len(c) - ch, 50).astype(np.int64):
        x = np.asarray(c[s:s + ch], dtype=np.int64)
        ok = P.packable(x, [])
        ev, _ = P.pack(x, ok, pairs4k)
        okev = ~((ev >= P.SPECIAL) & (ev < P.BASE))
        o2 = okev[:-1] & okev[1:]
        keys.append(((ev[:-1] << 20) | ev[1:])[o2 & ((ev[:-1] >= P.BASE) | (ev[1:] >= P.BASE))])  # at least one side a pair
    u, cnt = np.unique(np.concatenate(keys), return_counts=True)
    o = np.argsort(-cnt, kind="stable")[:65536]
    l2 = np.stack([u[o] >> 20, u[o] & ((1 << 20) - 1)], 1).astype(np.int64)
    L2.parent.mkdir(parents=True, exist_ok=True)
    np.save(L2, l2)
    return l2


def pack_l2(ev, epick_starts, l2):
    """second greedy pass over events with event-pair dictionary l2 (event ids up to BASE + 4095 < 2^20)."""
    n = len(ev)
    ok = ~((ev >= P.SPECIAL) & (ev < P.BASE))
    ok2 = ok[:-1] & ok[1:]
    s = epick_starts[(epick_starts >= 1) & (epick_starts < n)]
    ok2[s - 1] = False
    sk = np.sort((l2[:, 0] << 20) | l2[:, 1])
    q = (ev[:-1] << 20) | ev[1:]
    j = np.searchsorted(sk, q).clip(max=len(sk) - 1)
    cnd = ok2 & (sk[j] == q)
    idx = np.arange(n - 1)
    st = cnd & ~np.concatenate([[False], cnd[:-1]])
    rs = np.maximum.accumulate(np.where(st, idx, 0))
    p = cnd & (((idx - rs) & 1) == 0)
    return n - int(p.sum())


def zip_calls(c, evs, emk):
    """B: segments, calls, pieces, tile padding at qzip 64, marker-target rows."""
    QT = 64
    lens, nmk = [], 0
    for e, m in zip(evs, emk):
        cu = EngineCoder._mk_cuts(c, len(e), np.asarray(m, dtype=np.int64))
        m = np.asarray(m, dtype=np.int64)
        for a, b in zip(cu[:-1], cu[1:]):
            k = int(np.count_nonzero((m >= a) & (m < b)))
            lens.append(b - a + k); nmk += k
    ring = {}
    from ilogs.engine import coder as EC
    for name, srt in (("grouped", False), ("sorted", True)):  # v19: windowed layers, ring_rows 256 (64 segments per call group)
        c.ring_rows, EC.ZIP_SORT = 256, srt
        cl = EngineCoder._zip_calls(c, lens, 2449)
        rw = np.array([sum(t for _, _, t in x) for x in cl])
        ring[name] = dict(calls=len(cl), fill_pct=round(100 * rw.sum() / (len(cl) * c.zip_rows), 2), calls_lt_8k=int((rw < 8192).sum()))
    c.ring_rows, EC.ZIP_SORT = 0, False
    calls = EngineCoder._zip_calls(c, lens, 1 << 30)
    rows = int(sum(lens))
    pieces = [t for cl in calls for _, _, t in cl]
    padded = int(sum(-(-t // QT) * QT for t in pieces))
    full = c.zip_rows * len(calls)
    ln = np.array(lens)
    return dict(segments=len(lens), seg_len_mean=round(float(ln.mean()), 1), seg_len_p10=int(np.percentile(ln, 10)), segs_lt_1k=int((ln < 1024).sum()),
                segs_full=int((ln >= SEG - 1).sum()), calls=len(calls), pieces=len(pieces), rows=rows, marker_rows=nmk,
                tile_rows_padded=padded, tile_pad_pct=round(100 * (padded - rows) / rows, 3), marker_row_pct=round(100 * nmk / rows, 3),
                last_call_rows=int(sum(t for _, _, t in calls[-1])), call_fill_pct=round(100 * rows / full, 3)), ring


def main():
    t0 = time.time()
    c = stub()
    texts = [d.decode("utf-8", "replace") for d in GH.docs(gset, int(MB * (1 << 20)))]
    nb = sum(len(t.encode()) for t in texts)
    G, res, mk, prep_s = residual(c, texts)
    R, offs, st, ok = regions(res, mk)
    p65 = P.load_shared(f"{PD}/p65536_a1bg")
    r = dict(set=gset, mb=MB, segment=SEG, bytes=nb, inputs=len(texts), tokens=int(len(G)), residual=int(len(R)),
             markers=int(sum(map(len, mk))), prep_s=round(prep_s, 1))
    dicts = {}
    for n in (4096, 8192, 16384, 32768, 65536):
        ev, pick = P.pack(R, ok, p65[:n].astype(np.int32))
        dicts[n] = dict(events=int(len(ev)), packed_tokens_pct=round(200 * pick.sum() / len(R), 3),
                        events_per_kb=round(1024 * len(ev) / nb, 3), events_per_residual=round(len(ev) / len(R), 5),
                        pairs_used=int(len(np.unique(ev[ev >= P.BASE]))))
        if n == 4096:
            ev4, pick4 = ev, pick
    r["dict"] = dicts
    r["runs_4096"] = runs_stats(R, ok, p65[:4096])
    r["runs_4096"]["greedy_pairs"] = int(pick4.sum())
    # archive's own top pairs (reference: what an archive-specific dictionary of the same size would pack)
    evA, pickA = P.pack(R, ok, P.top_pairs(R, ok, 4096))
    r["archive_top4096"] = dict(events=int(len(evA)), events_per_kb=round(1024 * len(evA) / nb, 3))
    # second merge level over the 4,096-packed events (units of 3-4 tokens), region starts moved to event coordinates
    l2 = level2(p65[:4096].astype(np.int32))
    est = P.to_events(st, pick4)
    r["level2"] = {n: dict(events=(e2 := pack_l2(ev4, est, l2[:n])), events_per_kb=round(1024 * e2 / nb, 3))
                   for n in (4096, 16384, 65536)}
    # B: zip calls at SEG over the 4,096-packed events
    cp = np.concatenate([[0], np.cumsum(pick4)])
    eoffs = offs - cp[offs]
    evs = [ev4[eoffs[k]:eoffs[k + 1]] for k in range(len(res))]
    emk = [np.asarray(m, np.int64) + offs[k] - cp[np.asarray(m, np.int64) + offs[k]] - eoffs[k] for k, m in enumerate(mk)]
    r["zip"], r["zip_ring"] = zip_calls(c, evs, emk)
    r["seconds"] = round(time.time() - t0, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(r, indent=1) + "\n")
    STREAM.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(STREAM, R=R.astype(np.int32), offs=offs, starts=st)
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
