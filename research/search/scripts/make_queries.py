"""Fixed query set for every engine and dataset: random substrings of FineWeb documents, sampled from the first chunk
(chunk_00_00, which is in every subset fw-1g, fw-10g, fw-46g), so every query occurs at least once in every set.

For each byte length L in LENS, N queries: pick a random document, a random start at a word boundary (after a space), take
L bytes and back off to a UTF-8 character boundary (so a query may be up to 3 bytes shorter than L). Spans with a
byte < 0x20 (newline, tab) are skipped: infini-gram mini's index stores newlines as byte 0, so it returns 0 for them. Writes results/queries.json (--src / --out for another corpus, e.g. results/queries_fwe.json).
"""
import json, os, random

LENS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
N = 100
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "data_root", "data", "fw10bt_jsonl", "chunks", "chunk_00_00.jsonl")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC, help="jsonl file the queries are cut from (its first 200k documents)")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "queries.json"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    docs = []
    with open(a.src, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 200000:
                break
            docs.append(json.loads(line)["text"].encode("utf-8"))
    out = {}
    for L in LENS:
        qs = []
        while len(qs) < N:
            d = rng.choice(docs)
            if len(d) < L + 2:
                continue
            spaces = [j + 1 for j in range(len(d) - L) if d[j] == 32] if L > 1 else list(range(len(d) - L))
            if not spaces:
                continue
            s = rng.choice(spaces)
            q = d[s:s + L]
            if any(c < 32 for c in q):  # no newlines/tabs: infini-gram mini's index stores newline as byte 0 (see report)
                continue
            while q:
                try:
                    q.decode("utf-8"); break
                except UnicodeDecodeError:
                    q = q[:-1]
            if q:
                qs.append(q.decode("utf-8"))
        out[str(L)] = qs
    json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=0)
    print({L: sum(len(q.encode()) for q in out[str(L)]) / N for L in LENS})


if __name__ == "__main__":
    main()
