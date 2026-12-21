"""Preprocessing round 4 (2026-12-12): profile a pre_score.py capture by token class (CPU). Every coded event (token or
token pair) is labelled by the class of the last byte of its first token in the transformed text (after hoist + fields +
lnum2); per class: share of all tokens, residual tokens (after GB copies), events, model bits and simulated steps (depth-7
speculation, an event is a hit when the model gave it p > 0.5, i.e. bits < 1; a hit costs 1/8 step, a miss 1 step), hit
rate and bits per event. Classes are regexes over bytes, earlier wins (CLASSES), plus line-level dup_line / indent.
Also writes per-number-span records for the numeric-column estimate (pre_numcol_est.py).
Run: .venv/bin/python data/benchmarks/pre_profile.py SET [MB] [VARIANT] [DIR]  -> data/benchmarks/results/pre/profile_<SET>.json
"""
import json, pickle, re, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import gb_header2_profile as H2  # noqa: E402

H2.TOKJ = "/data20/chandan.singh/runs/lp03_ft/kvw16_B/merged/tokenizer.json"
BASE = 151936
D = Path("/data20/chandan.singh/runs/pre/score")

CLASSES = [  # (name, bytes regex); earlier wins
    ("placeholder", rb'[\x0f-\x17\x1c\x1d\x1f]|"\x1e"|\n\x1e|\x1e\x1e'),
    ("uuid_hex", rb"(?<![0-9A-Za-z])(?:[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}|(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{8,})(?![0-9A-Za-z])"),
    ("b64_id", rb"(?<![A-Za-z0-9+/_-])(?=[A-Za-z0-9+/_-]*[a-z])(?=[A-Za-z0-9+/_-]*[A-Z])(?=[A-Za-z0-9+/_-]*\d)[A-Za-z0-9+/_-]{12,}={0,2}"),
    ("ts_text", rb"\d{1,4}[-/:]\d\d[-/:]\d\d(?:[ T:]\d\d:\d\d(?::\d\d)?)?(?:[.,]\d+)?|\b\d\d:\d\d:\d\d(?:[.,]\d+)?"),
    ("epoch", rb"(?<![\d.])1[0-9]{9}(?:\d{3}|\.\d{1,9})?(?![\d])"),
    ("ipv4", rb"(?<![\d.])\d{1,3}(?:\.\d{1,3}){3}(?![\d])"),
    ("float", rb"(?<![\d.])-?\d+\.\d+(?:[eE][-+]?\d+)?"),
    ("int_long", rb"\d{4,}"),
    ("int_short", rb"\d{1,3}"),
    ("path", rb"(?:[A-Za-z]:)?(?:[/\\][\w.@+-]+){2,}[/\\]?"),
    ("json_key", rb'"[A-Za-z_@$][\w.@$-]*":'),
    ("json_punct", rb'[{}\[\]":,]+'),
    ("indent", rb"(?m)^[ \t]+"),
    ("newline", rb"\n"),
    ("space", rb"[ \t]+"),
    ("word", rb"[A-Za-z]+(?:'[a-z]+)?"),
    ("wiki_markup", rb"\[\[|\]\]|\{\{|\}\}|'''|''|==+|&[a-z]+;|<[^>\n]{0,40}>"),
]
NAMES = [n for n, _ in CLASSES] + ["dup_line", "other"]


def label(buf):
    lab = np.full(len(buf), NAMES.index("other"), dtype=np.uint8)
    for k in range(len(CLASSES) - 1, -1, -1):
        for m in re.finditer(CLASSES[k][1], buf):
            lab[m.start():m.end()] = k
    seen, pos, dk = set(), 0, NAMES.index("dup_line")
    for line in buf.split(b"\n"):
        n = len(line)
        if n >= 24:
            if line in seen:
                lab[pos:pos + n] = dk
            else:
                seen.add(line)
        pos += n + 1
    return lab


def load(gset, mb, var, d):
    z = np.load(d / f"{gset}_{mb}_{var}.npz")
    texts = pickle.load(open(d / f"{gset}_{mb}_{var}_texts.pkl", "rb"))
    G, n = z["G"], int(z["n"])
    keep = np.unpackbits(z["keep"])[:n].astype(bool)
    ev, bits = z["ev"].astype(np.int64), z["bits"].astype(np.float64)
    w = 1 + (ev >= BASE)
    R = np.flatnonzero(keep)
    assert w.sum() == len(R), (w.sum(), len(R))
    first_tok = R[np.cumsum(w) - w]
    Lt = H2.tok_bytes_len(int(max(G.max(), BASE)) + 1)
    bl = Lt[G]
    bufs = [t.encode("utf-8", "surrogateescape") for t in texts]
    cum = np.concatenate([[0], np.cumsum(bl)])
    tb = sum(len(b) for b in bufs)
    assert cum[-1] == tb, (cum[-1], tb)
    return dict(G=G, keep=keep, ev=ev, bits=bits, first_tok=first_tok, cum=cum, bufs=bufs, seglens=z["seglens"])


def profile(gset, mb=64, var="base", d=D):
    x = load(gset, mb, var, d)
    lab = np.concatenate([label(b) for b in x["bufs"]])
    cum, keep, bits, ft = x["cum"], x["keep"], x["bits"], x["first_tok"]
    tok_lab = lab[np.clip(cum[1:] - 1, 0, len(lab) - 1)]  # class of the token's last byte (" the" is a word, not a space)
    elab = tok_lab[ft]
    hit = bits < 1
    cost = np.where(hit, 1 / 8, 1.0)
    nbytes = len(lab)
    out = dict(set=gset, mb=mb, variant=var, bytes=nbytes, tokens=int(len(x["G"])), residual=int(keep.sum()), events=int(len(bits)),
               bits=float(bits.sum()), steps=float(cost.sum()), hit=float(hit.mean()),
               ev_per_kb=round(1000 * len(bits) / nbytes, 2), fam={})
    rt = tok_lab[keep]
    for k, nm in enumerate(NAMES):
        m = elab == k
        out["fam"][nm] = dict(byte_pct=round(100 * float((lab == k).mean()), 2), tok_pct=round(100 * float((tok_lab == k).mean()), 2),
                              res_pct=round(100 * float((rt == k).mean()), 2), ev_pct=round(100 * float(m.mean()), 2),
                              bits_pct=round(100 * float(bits[m].sum() / bits.sum()), 2), steps_pct=round(100 * float(cost[m].sum() / cost.sum()), 2),
                              hit=round(float(hit[m].mean()), 3) if m.any() else None, bits_per_ev=round(float(bits[m].mean()), 3) if m.any() else None,
                              bits_per_byte=round(float(bits[m].sum() / max((lab == k).sum(), 1)), 3))
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    gset = a[0]; mb = int(a[1]) if len(a) > 1 else 64; var = a[2] if len(a) > 2 else "base"; d = Path(a[3]) if len(a) > 3 else D
    r = profile(gset, mb, var, d)
    od = ROOT / "data/benchmarks/results/pre"; od.mkdir(parents=True, exist_ok=True)
    tag = "" if d == D else "_" + d.name
    json.dump(r, open(od / f"profile_{gset}{'' if var == 'base' else '_' + var}{tag}.json", "w"), indent=1)
    print(f"{gset} events {r['events']} ev/KB {r['ev_per_kb']} steps {r['steps']:.0f} bits {r['bits']:.0f} hit {r['hit']:.3f}")
    print(f"{'class':12s} {'byte%':>6s} {'tok%':>6s} {'res%':>6s} {'ev%':>6s} {'bits%':>6s} {'steps%':>7s} {'hit':>5s} {'b/ev':>5s} {'b/B':>5s}")
    for nm, f in sorted(r["fam"].items(), key=lambda x: -x[1]["steps_pct"]):
        print(f"{nm:12s} {f['byte_pct']:6.2f} {f['tok_pct']:6.2f} {f['res_pct']:6.2f} {f['ev_pct']:6.2f} {f['bits_pct']:6.2f} {f['steps_pct']:7.2f} {f['hit'] or 0:5.2f} {f['bits_per_ev'] or 0:5.2f} {f['bits_per_byte']:5.2f}")
