"""Speculative unzip, free estimates (no model): n-gram copy drafts from the segment's own prefix. At each round a
segment with decoded prefix x[:i] drafts k tokens: find the latest earlier occurrence of its last n tokens (n = 4..1
backoff) and copy what followed. The verify forward scores i .. i + k; the decoder accepts the matching draft prefix
plus one more token (the true token where the draft first fails). Lockstep batch: rounds = max over the batch's
segments. Prints, per set and S: plain steps (T), rounds at k = 2, 4, 8, mean accepted tokens per round.
    python xplat/probes/spec_sim.py [SETS...]"""
import sys
sys.path.insert(0, "xplat"); sys.path.insert(0, "data/benchmarks")
import xzip, datasets as D

def draft(x, i, k, nmax=4):
    for n in range(min(nmax, i), 0, -1):
        key = tuple(x[i - n:i])
        for j in range(i - n - 1, -1, -1):              # latest earlier occurrence ending before i - 1
            if tuple(x[j:j + n]) == key:
                return x[j + n:j + n + k]
    return []

def rounds(x, k):
    i = r = 0
    while i < len(x):
        d = draft(x, i, k)
        a = 0
        while a < len(d) and i + a < len(x) and d[a] == x[i + a]:
            a += 1
        i += a + 1; r += 1
    return r

tk = xzip.tokenizer()
sets = sys.argv[1:] or ["loghub-10k", "swe_chat-10k", "pairlogs-10k", "enwik8-10k"]
for s in sets:
    texts = D.texts(s)
    for S in (256, 1024):
        segs = []
        for t in texts.values():
            ids = tk.encode(t if isinstance(t, str) else t.decode(), add_special_tokens=False).ids
            segs += xzip.segments(ids, S)
        T = max(len(x) for x in segs)
        out = [f"{s} S={S}: {len(segs)} segs, plain {T} steps"]
        for k in (2, 4, 8):
            rs = [rounds(x, k) for x in segs]
            out.append(f"k={k}: rounds {max(rs)} (x{T / max(rs):.2f}), mean tok/round {sum(map(len, segs)) / sum(rs):.2f}")
        print("; ".join(out), flush=True)
