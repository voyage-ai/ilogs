"""Profile a gb_header2_score.py run by content family (CPU): every coded event (token or token pair) is labelled by the
family of the byte its first token starts at in the transformed text (after hoist + fields), then per family: share of
residual tokens, events, model bits and simulated steps (depth-7 speculation, an event is a hit when the model gave it
p > 0.5, i.e. bits < 1; a miss costs one step, a hit 1/8 of a step, which sums to within a few % of gb_fields_probe.rounds).
Run: .venv/bin/python data/benchmarks/gb_header2_profile.py SET [MB] [VARIANT]  -> data/benchmarks/results/gb_header2/profile_<SET>.json
"""
import json, pickle, re, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
D = Path("/data20/chandan.singh/runs/gbhdr2")
TOKJ = "/data20/chandan.singh/runs/lp03_ft/pair_v26p4096/merged/tokenizer.json"
BASE = 151936


def tok_bytes_len(V):
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(TOKJ)
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    dec = {chr(c): b for b, c in zip(bs, cs)}
    L = np.zeros(V, dtype=np.int64)
    added = {a.content for a in tk.get_added_tokens_decoder().values()} if hasattr(tk, "get_added_tokens_decoder") else set()
    import json as _j
    extra = {a["id"]: a["content"] for a in _j.load(open(TOKJ))["added_tokens"]}
    extra.update({int(k): v["content"] for k, v in _j.load(open(TOKJ.replace("tokenizer.json", "tokenizer_config.json"))).get("added_tokens_decoder", {}).items()})
    for i in range(V):
        s = tk.id_to_token(i)
        if i in extra:
            L[i] = len(extra[i].encode()); continue
        if s is None:
            continue
        L[i] = len(s.encode()) if s in added or any(ch not in dec for ch in s) else len(s)
    return L


# families: (name, bytes regex); earlier wins. Line-level rules (indent_same, dup_line) are computed separately below.
LNUM = rb"(?m)^ *\d+(?:\xe2\x86\x92|\t)"
FAM = [
    ("lnum", LNUM),
    ("hoist_mark", rb'"\x1e"|\n\x1e|\x1e\x1e'),
    ("field_ph", rb"[\x0f-\x17\x1c\x1d\x1f]"),
    ("json_key", rb'"[A-Za-z_][\w-]*":'),
    ("num", rb"\d+(?:\.\d+)?"),
    ("path", rb"(?:[A-Za-z]:)?(?:/[\w.@+-]+){2,}/?"),
    ("ws_nl", rb"\n"),
]
NAMES = ["lnum", "hoist_mark", "field_ph", "json_key", "num", "path", "indent_same", "indent_new", "dup_line", "ws_nl",
         "skel_other", "body_other"]


def label(buf):
    """uint8 label per byte of one text."""
    lab = np.full(len(buf), NAMES.index("body_other"), dtype=np.uint8)
    sep = buf.find(b"\x1e\x1e")
    if sep >= 0:
        lab[:sep] = NAMES.index("skel_other")
    # duplicate lines (seen earlier in the same text, >= 12 bytes) and indentation
    seen, prev_ind = set(), b""
    pos = 0
    for line in buf.split(b"\n"):
        n = len(line)
        st = line[:n - len(line.lstrip(b" \t"))]
        if n >= 12 and line in seen:
            lab[pos:pos + n] = NAMES.index("dup_line")
        else:
            seen.add(line)
            if st:
                lab[pos:pos + len(st)] = NAMES.index("indent_same" if st == prev_ind else "indent_new")
        prev_ind = st if line.strip() else prev_ind
        pos += n + 1
    for name, rx in reversed(FAM):
        k = NAMES.index(name)
        for m in re.finditer(rx, buf):
            if name in ("num", "path", "json_key", "ws_nl"):  # do not overwrite duplicate lines
                sl = lab[m.start():m.end()]
                sl[sl != NAMES.index("dup_line")] = k
            else:
                lab[m.start():m.end()] = k
    return lab


def profile(gset, mb=64, var="base"):
    z = np.load(D / f"{gset}_{mb}_{var}.npz")
    texts = pickle.load(open(D / f"{gset}_{mb}_{var}_texts.pkl", "rb"))
    G, n = z["G"], int(z["n"])
    keep = np.unpackbits(z["keep"])[:n].astype(bool)
    ev, bits, pr = z["ev"].astype(np.int64), z["bits"].astype(np.float64), z["pairs"]
    w = 1 + (ev >= BASE)
    R = np.flatnonzero(keep)
    assert w.sum() == len(R), (w.sum(), len(R))
    first_tok = R[np.cumsum(w) - w]  # G index of each event's first token
    Lt = tok_bytes_len(int(max(G.max(), 151936)) + 1)
    bl = Lt[G]
    bufs = [t.encode("utf-8", "surrogateescape") for t in texts]
    tb = np.concatenate([[0], np.cumsum([len(b) for b in bufs])])
    cum = np.concatenate([[0], np.cumsum(bl)])
    assert cum[-1] == tb[-1], (cum[-1], tb[-1])
    lab = np.concatenate([label(b) for b in bufs])
    tok_lab = lab[np.minimum(cum[:-1], len(lab) - 1)]
    elab = tok_lab[first_tok]
    hit = bits < 1
    cost = np.where(hit, 1 / 8, 1.0)
    out = dict(set=gset, mb=mb, variant=var, events=int(len(ev)), residual=int(len(R)), tokens=n, bits=float(bits.sum()),
               steps=float(cost.sum()), hit=float(hit.mean()), fam={})
    rt = tok_lab[R]
    allt = tok_lab
    for k, nm in enumerate(NAMES):
        m = elab == k
        out["fam"][nm] = dict(tok_pct=round(100 * (allt == k).mean(), 2), res_pct=round(100 * (rt == k).mean(), 2),
                              ev_pct=round(100 * m.mean(), 2), bits_pct=round(100 * bits[m].sum() / bits.sum(), 2),
                              steps_pct=round(100 * cost[m].sum() / cost.sum(), 2), hit=round(float(hit[m].mean()), 3) if m.any() else None,
                              bits_per_ev=round(float(bits[m].mean()), 3) if m.any() else None)
    return out


if __name__ == "__main__":
    gset = sys.argv[1]; mb = int(sys.argv[2]) if len(sys.argv) > 2 else 64; var = sys.argv[3] if len(sys.argv) > 3 else "base"
    r = profile(gset, mb, var)
    od = ROOT / "data/benchmarks/results/gb_header2"; od.mkdir(parents=True, exist_ok=True)
    json.dump(r, open(od / f"profile_{gset}{'' if var == 'base' else '_' + var}.json", "w"), indent=1)
    print(f"{gset} events {r['events']} steps {r['steps']:.0f} bits {r['bits']:.0f}")
    print(f"{'family':12s} {'tok%':>6s} {'res%':>6s} {'ev%':>6s} {'bits%':>6s} {'steps%':>7s} {'hit':>5s} {'b/ev':>5s}")
    for nm, f in sorted(r["fam"].items(), key=lambda x: -x[1]["steps_pct"]):
        print(f"{nm:12s} {f['tok_pct']:6.2f} {f['res_pct']:6.2f} {f['ev_pct']:6.2f} {f['bits_pct']:6.2f} {f['steps_pct']:7.2f} {f['hit'] or 0:5.2f} {f['bits_per_ev'] or 0:5.2f}")
