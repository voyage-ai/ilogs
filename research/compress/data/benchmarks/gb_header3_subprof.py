"""Header levers round 3: per-event step profile of regex sub-families (CPU) on a gb_header2_score.py run.
Each event is labelled by the family of the byte its first token starts at (regex group spans; later families in FAMS win).
Run: .venv/bin/python data/benchmarks/gb_header3_subprof.py SET FAMSET [MB] [VARIANT] [NPZDIR]
"""
import json, pickle, re, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
from gb_header2_profile import tok_bytes_len, BASE  # noqa: E402

# (name, regex, group): bytes of group `group` of every match get the label
FAMSETS = {
    "paths": [
        ("path", rb"(?:[A-Za-z]:)?(?:/[\w.@+-]+){2,}/?", 0),
    ],
}


def run(gset, famset, mb=64, var="base", d="/data20/chandan.singh/runs/gbhdr2"):
    D = Path(d)
    z = np.load(D / f"{gset}_{mb}_{var}.npz")
    texts = pickle.load(open(D / f"{gset}_{mb}_{var}_texts.pkl", "rb"))
    G, n = z["G"], int(z["n"])
    keep = np.unpackbits(z["keep"])[:n].astype(bool)
    ev, bits = z["ev"].astype(np.int64), z["bits"].astype(np.float64)
    w = 1 + (ev >= BASE)
    R = np.flatnonzero(keep)
    first_tok = R[np.cumsum(w) - w]
    bl = tok_bytes_len(int(max(G.max(), BASE)) + 1)[G]
    bufs = [t.encode("utf-8", "surrogateescape") for t in texts]
    cum = np.concatenate([[0], np.cumsum(bl)])
    F = FAMSETS[famset]
    labs = []
    for b in bufs:
        lab = np.zeros(len(b), np.uint8)
        for k, (nm, rx, g) in enumerate(F):
            for m in re.finditer(rx, b):
                lab[m.start(g):m.end(g)] = k + 1
        labs.append(lab)
    lab = np.concatenate(labs)
    elab = lab[np.minimum(cum[:-1], len(lab) - 1)][first_tok]
    hit = bits < 1
    cost = np.where(hit, 1 / 8, 1.0)
    out = dict(set=gset, famset=famset, variant=var, events=int(len(ev)), steps=float(cost.sum()), bits=float(bits.sum()), fam={})
    for k, nm in enumerate(["other"] + [f[0] for f in F]):
        m = elab == k
        out["fam"][nm] = dict(ev_pct=round(100 * m.mean(), 3), bits_pct=round(100 * bits[m].sum() / bits.sum(), 3),
                              steps_pct=round(100 * cost[m].sum() / cost.sum(), 3), hit=round(float(hit[m].mean()), 3) if m.any() else None)
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    r = run(a[0], a[1], int(a[2]) if len(a) > 2 else 64, a[3] if len(a) > 3 else "base", a[4] if len(a) > 4 else "/data20/chandan.singh/runs/gbhdr2")
    json.dump(r, open(ROOT / f"data/benchmarks/results/gb_header3/subprof_{r['set']}_{r['famset']}_{r['variant']}.json", "w"), indent=1)
    for nm, f in r["fam"].items():
        print(f"{nm:12s} ev {f['ev_pct']:6.3f}% bits {f['bits_pct']:6.3f}% steps {f['steps_pct']:6.3f}% hit {f['hit']}")
