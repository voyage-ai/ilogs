"""Queries for the agent-log benchmark, cut at random byte positions of the whole corpus (so repeated text is drawn as often
as it occurs). Classes: span (LENS bytes, any start), path / error / ident (strings of the kind people search logs for, natural
length), miss (a span with one letter changed; most do not occur). No control bytes. The file quotes logs: keep it out of git.
  python scripts/agent_queries.py --chunks DIR --out FILE [--n 500] [--seed 0]
"""

import argparse, glob, json, os, random, re
import orjson

LENS = [5, 10, 20, 50, 100, 200, 500, 1000]
PAT = {
    "path": re.compile(r"(?:/[\w.\-]+){2,}"),
    "error": re.compile(r"[\w ]*(?:Error|Exception|error|failed)\b[:\w \-'.,()]{5,150}"),
    "ident": re.compile(r"\b(?:[0-9a-f]{8,40}|[a-zA-Z]+_[a-zA-Z_]{4,40}|[a-z]+[A-Z]\w{4,40})\b"),
}
CTRL = re.compile(rb"[\x00-\x1f]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    fs = sorted(glob.glob(a.chunks + "/*.jsonl"))
    sz = [os.path.getsize(f) for f in fs]
    hs = [open(f, "rb") for f in fs]

    def text():  # the event holding a random byte of the corpus, and a random position in it
        while True:
            i = rng.choices(range(len(fs)), sz)[0]
            p = rng.randrange(sz[i])
            s = p
            while s > 0:  # back to the start of the line
                b = max(0, s - 65536)
                hs[i].seek(b)
                k = hs[i].read(s - b).rfind(b"\n")
                if k >= 0:
                    s = b + k + 1
                    break
                s = b
            hs[i].seek(s)
            t = orjson.loads(hs[i].readline())["text"].encode()
            if len(t) >= 5:
                return t, rng.randrange(len(t))

    def span(L):
        while True:
            t, p = text()
            q = t[p : p + L]
            if len(q) < L or CTRL.search(q):
                continue
            q = q.decode("utf-8", "ignore")  # whole characters only
            if len(q.encode()) >= L - 3:
                return q

    out = [{"cls": "span", "len": L, "q": span(L)} for L in LENS for _ in range(a.n)]
    for c, rx in PAT.items():
        k = 0
        while k < a.n:
            t, p = text()
            w = t[max(0, p - 2000) : p + 2000].decode("utf-8", "ignore")
            m = [x for x in rx.findall(w) if len(x) >= 8 and not CTRL.search(x.encode())]
            if m:
                q = rng.choice(m)
                out.append({"cls": c, "len": len(q.encode()), "q": q})
                k += 1
    for _ in range(a.n):
        L = rng.choice([20, 50, 100, 200])
        q = span(L)
        i = len(q) // 2
        out.append(
            {
                "cls": "miss",
                "len": L,
                "q": q[:i] + rng.choice([x for x in "abcdefghijklmnopqrstuvwxyz" if x != q[i]]) + q[i + 1 :],
            }
        )
    rng.shuffle(out)  # classes and lengths interleaved: no query type runs on caches warmed by its own kind
    json.dump(out, open(a.out, "w"))
    print(len(out), "queries")


if __name__ == "__main__":
    main()
