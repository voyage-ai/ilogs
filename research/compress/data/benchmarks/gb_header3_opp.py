"""Header levers round 3 (generic transforms): upper bounds from a gb_header2_score.py base run (CPU).
  counter: numbers that continue an arithmetic progression of the same field (k-th number of the line) over the previous
           two lines (any delimiter, any position); split into line-start ones (lnum covers those) and the rest.
  dict   : recurring strings (maximal runs of [^\\s"'`<>()[\\]{},;=|], >= MINLEN bytes, >= MINCNT occurrences): bytes, and the
           events/steps they take in the residual (not GB-copied) stream, and how many of their occurrences sit in copies.
Per family: events %, steps % (hit = 1/8 step), bits %; written to results/gb_header3/opp_<SET>.json.
Run: .venv/bin/python data/benchmarks/gb_header3_opp.py SET [MB]
"""
import collections, json, pickle, re, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
from gb_header2_profile import tok_bytes_len, BASE  # noqa: E402

D = Path("/data20/chandan.singh/runs/gbhdr2")
NUM = re.compile(rb"\d+")
WORD = re.compile(rb"[^\s\"'`<>()\[\]{},;=|]+")


def counter_labels(b):
    lab = np.zeros(len(b), np.uint8)  # 1 = counter at line start, 2 = counter elsewhere
    prev = []  # per previous line: list of ints
    pos = 0
    hist = [None, None]
    for line in b.split(b"\n"):
        nums = [(m.start(), m.end(), int(m.group())) for m in NUM.finditer(line) if m.end() - m.start() <= 18]
        a, c = hist
        if a is not None and c is not None:
            for k, (s, e, v) in enumerate(nums):
                if k < len(a) and k < len(c) and v - c[k] == c[k] - a[k]:
                    lab[pos + s:pos + e] = 1 if line[:s].strip(b" ") == b"" else 2
        hist = [c, [v for _, _, v in nums]]
        pos += len(line) + 1
    return lab


def dict_labels(bufs, minlen, mincnt):
    cnt = collections.Counter(m.group() for b in bufs for m in WORD.finditer(b) if len(m.group()) >= minlen)
    labs = []
    for b in bufs:
        lab = np.zeros(len(b), np.uint8)  # 1 = first byte of an occurrence, 2 = rest
        for m in WORD.finditer(b):
            w = m.group()
            if len(w) >= minlen and cnt[w] >= mincnt:
                lab[m.start()] = 1; lab[m.start() + 1:m.end()] = 2
        labs.append(lab)
    sel = {w: c for w, c in cnt.items() if c >= mincnt}
    return labs, len(sel), sum(len(w) for w in sel)


def run(gset, mb=64):
    z = np.load(D / f"{gset}_{mb}_base.npz")
    texts = pickle.load(open(D / f"{gset}_{mb}_base_texts.pkl", "rb"))
    G, n = z["G"], int(z["n"])
    keep = np.unpackbits(z["keep"])[:n].astype(bool)
    ev, bits = z["ev"].astype(np.int64), z["bits"].astype(np.float64)
    w = 1 + (ev >= BASE)
    R = np.flatnonzero(keep)
    first_tok = R[np.cumsum(w) - w]
    bl = tok_bytes_len(int(max(G.max(), BASE)) + 1)[G]
    bufs = [t.encode("utf-8", "surrogateescape") for t in texts]
    cum = np.concatenate([[0], np.cumsum(bl)])
    tokstart = cum[:-1]
    hit = bits < 1
    cost = np.where(hit, 1 / 8, 1.0)
    tot = dict(ev=len(ev), steps=cost.sum(), bits=bits.sum())

    def fam(lab_all, k):
        tl = lab_all[np.minimum(tokstart, len(lab_all) - 1)]
        m = tl[first_tok] == k if not isinstance(k, tuple) else np.isin(tl[first_tok], k)
        tk = tl == k if not isinstance(k, tuple) else np.isin(tl, k)
        return dict(ev_pct=round(100 * m.sum() / tot["ev"], 3), steps_pct=round(100 * cost[m].sum() / tot["steps"], 3),
                    bits_pct=round(100 * bits[m].sum() / tot["bits"], 3), tok_pct=round(100 * tk.mean(), 3),
                    copied_tok_pct_of_fam=round(100 * (tk & ~keep).sum() / max(tk.sum(), 1), 1))
    out = dict(set=gset, events=int(tot["ev"]), steps=float(tot["steps"]))
    lab = np.concatenate([counter_labels(b) for b in bufs])
    out["counter_linestart"] = fam(lab, 1); out["counter_other"] = fam(lab, 2)
    for minlen, mincnt in ((8, 4), (12, 4), (16, 8), (24, 8)):
        labs, nw, nb = dict_labels(bufs, minlen, mincnt)
        lab = np.concatenate(labs)
        r = fam(lab, (1, 2)); r.update(first=fam(lab, 1), words=nw, dict_bytes=nb)
        out[f"dict_{minlen}_{mincnt}"] = r
    return out


if __name__ == "__main__":
    r = run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 64)
    json.dump(r, open(ROOT / f"data/benchmarks/results/gb_header3/opp_{r['set']}.json", "w"), indent=1)
    print(json.dumps(r, indent=1))
