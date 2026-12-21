"""Prototype of the sampled k-gram table (report 00, Table 7 item 3) on a slice of FineWeb-Edu text: an entry for the K bytes
at every K-th position (aligned blocks, keyed by a 64-bit hash). A pattern of m >= 2K-1 bytes probes the K blocks it must
contain (one per phase); every occurrence is found through exactly one phase, so an exact count verifies the candidates of
all K probes. Reports, for queries of 50-1000 bytes, the candidates checked per query (sum of the K bucket sizes) and the
share of queries over a cap (fallback to the FM-index).
  python scripts/proto_kgram.py --gb 1 --k 16 --out results/dev/kgram_proto.json
"""
import argparse, json, os, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = "/data20/chandan.singh/fast-search/data/fwe_jsonl/chunks/chunk_00_00.jsonl"


def keys(b, k):  # 64-bit hash of each k-byte block
    w = b.reshape(-1, k).view(np.uint64)  # k/8 words per block
    h = np.zeros(len(w), np.uint64)
    for j in range(w.shape[1]):
        h = (h ^ w[:, j]) * np.uint64(0x9E3779B97F4A7C15)
        h ^= h >> np.uint64(29)
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gb", type=float, default=1.0)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--cap", type=int, default=64)
    ap.add_argument("--queries", default=os.path.join(HERE, "..", "results", "queries_fwe.json"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    txt = bytearray()
    with open(SRC, encoding="utf-8") as f:
        for line in f:
            txt += json.loads(line)["text"].encode() + b"\xff"
            if len(txt) >= a.gb * 1e9:
                break
    n = len(txt) // a.k * a.k
    T = np.frombuffer(bytes(txt[:n]), np.uint8)
    print(f"text {n / 1e9:.2f} GB read {time.time() - t0:.0f} s", flush=True)
    h = keys(T, a.k)
    u, cnt = np.unique(h, return_counts=True)
    print(f"blocks {len(h):,} distinct {len(u):,} build {time.time() - t0:.0f} s; largest buckets {np.sort(cnt)[-5:].tolist()}", flush=True)
    qs = json.load(open(a.queries))
    tb = bytes(T)
    res = {"gb": n / 1e9, "k": a.k, "blocks": int(len(h)), "distinct": int(len(u)), "per_len": {}}
    for L in ["20", "50", "100", "200", "500", "1000"]:
        cands, over, exact = [], 0, 0
        for q in qs[L]:
            qb = q.encode()
            m = len(qb)
            if m < 2 * a.k - 1 or tb.find(qb) < 0:  # (queries are cut from the whole chunk; skip those outside the slice)
                continue
            pk = keys(np.frombuffer(b"".join(qb[o:o + a.k] for o in range(a.k)), np.uint8), a.k)
            i = np.searchsorted(u, pk)
            c = np.where((i < len(u)) & (u[np.minimum(i, len(u) - 1)] == pk), cnt[np.minimum(i, len(u) - 1)], 0)
            cands.append(int(c.sum()))
            over += c.sum() > a.cap
        if not cands:
            continue
        cands = np.array(cands)
        res["per_len"][L] = {"n": int(len(cands)), "median": float(np.median(cands)), "p90": float(np.percentile(cands, 90)),
                             "max": int(cands.max()), **{f"over_{c}": float((cands > c).mean()) for c in (64, 256, 1024)}}
        print(L, res["per_len"][L], flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
