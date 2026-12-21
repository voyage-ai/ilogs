"""match-mix simulation from per-token LLM bits: a token match model (pointer following, re-lookup by the last N tokens)
predicts the next token from an allowed history; mixed cost = -log2((1-l) p + l [hit]) with l per match-length bucket chosen
to minimise the total (as zip could, storing the table in the header).
History modes: own (the segment's earlier tokens), groups G (own + every segment of earlier groups of the batch; group =
floor(segment index in its input * G / segments of the input)), G = 1 is own only.
Fable's simulation (report 01b), run on bits dumps written with ILOGS_DUMP_BITS (v3, or v4 with dedup: residual tokens).
usage: matchmix_sim.py dump <dir> <part> <S> [tag] [-v]; writes results/matchmix/<dir name>__<part>__<S>[_tag].json"""
import sys, glob, json, os, numpy as np

EDGES = [0, 12, 16, 24, 32, 48, 64, 128, 256]  # match-length buckets (>= N): index = searchsorted
LAMS = np.concatenate([[0], 1 - np.exp(np.linspace(np.log(0.5), np.log(0.0005), 40))])

def simulate(tok, bits, inp, seg, G, N=8, own=True):
    """-> (pred [n] predicted token or -1, mlen [n], src [n] 0 own / 1 earlier group)."""
    n = len(tok); tok = tok.tolist()
    pred = np.full(n, -1, dtype=np.int64); mlen = np.zeros(n, dtype=np.int32); src = np.zeros(n, dtype=np.int8)
    # segments: (start, end) and group
    b = np.flatnonzero((np.diff(inp) != 0) | (np.diff(seg) != 0)) + 1
    starts = np.concatenate([[0], b]); ends = np.concatenate([b, [n]])
    nseg_in = {}; k_in = []
    for s in starts:
        k_in.append(nseg_in.get(inp[s], 0)); nseg_in[inp[s]] = k_in[-1] + 1
    grp = [k * G // nseg_in[inp[s]] for k, s in zip(k_in, starts)]
    prev = {}
    for g in range(G):
        segs = [(s, e) for s, e, gg in zip(starts, ends, grp) if gg == g]
        for s, e in segs:
            D = {}; ptr = -1; ml = 0
            for i in range(s, e):
                if ptr < 0 and i - s >= N:
                    key = tuple(tok[i - N:i])
                    p = D.get(key, -1) if own else -1
                    if p >= 0:
                        ptr, ml, sr = p, N, 0
                    else:
                        p = prev.get(key, -1)
                        if p >= 0:
                            ptr, ml, sr = p, N, 1
                if ptr >= 0:
                    pred[i] = tok[ptr]; mlen[i] = ml; src[i] = sr
                    if tok[ptr] == tok[i] and ((sr == 0 and ptr + 1 <= i) or (sr == 1 and ptr + 1 < n and not segend[ptr])):
                        ptr += 1; ml += 1
                    else:
                        ptr = -1
                if i - s >= N and own:
                    D[tuple(tok[i - N:i])] = i  # after the lookup at i: the window before i now has a known successor
        for s, e in segs:  # barrier: the group's segments join the history
            for i in range(s + N, e):
                prev[tuple(tok[i - N:i])] = i
    return pred, mlen, src

def mixed_bits(tok, bits, pred, mlen, src):
    """Total bits with the best lambda per (bucket, source); returns (total, table rows)."""
    has = pred >= 0; hit = has & (pred == tok); p = np.exp2(-bits.astype(np.float64))
    bk = np.searchsorted(EDGES, mlen, "right") - 1 + len(EDGES) * src
    total = bits[~has].sum(dtype=np.float64); rows = []
    for k in np.unique(bk[has]):
        m = has & (bk == k); h = hit[m]; pp = p[m]
        best = min(((-(np.log2((1 - l) * pp + l * h)).sum()), l) for l in LAMS)
        total += best[0]; rows.append((int(k), int(m.sum()), float(h.mean()), float(best[1]), float(bits[m].sum()), float(best[0])))
    return total, rows

def report(name, tok, bits, inp, seg, configs, out=None):
    base = bits.sum(dtype=np.float64)
    global segend
    segend = np.zeros(len(tok), dtype=bool); segend[np.flatnonzero((np.diff(inp) != 0) | (np.diff(seg) != 0))] = True; segend[-1] = True
    res = dict(name=name, tokens=len(tok), llm_bits=float(base), configs=[])
    print(f"\n== {name}: {len(tok)} tokens, LLM {base / 8e3:.1f} KB")
    for G, N, own in configs:
        pred, mlen, src = simulate(tok, bits, inp, seg, G, N, own)
        tot, rows = mixed_bits(tok, bits, pred, mlen, src)
        has = pred >= 0
        print(f"G={G} N={N} own={int(own)}: predicted {has.mean():.1%} of tokens, hit rate {(pred[has] == tok[has]).mean():.3f}, "
              f"mixed {tot / 8e3:.1f} KB = {tot / base - 1:+.2%} bytes (ratio x{base / tot:.3f})", flush=True)
        res["configs"].append(dict(G=G, N=N, own=own, predicted=float(has.mean()), hit=float((pred[has] == tok[has]).mean()) if has.any() else 0.0, mixed_bits=float(tot)))
        if "-v" in sys.argv:
            for k, cnt, hr, lam, b0, b1 in rows:
                print(f"    bucket len>={EDGES[k % len(EDGES)]:3d} src={'own' if k < len(EDGES) else 'grp'} n={cnt:7d} hit={hr:.3f} lam={lam:.4f} bits {b0 / 8e3:7.1f} -> {b1 / 8e3:7.1f} KB")

    if out:
        os.makedirs(os.path.dirname(out), exist_ok=True); json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "-v"]
    d_, part, S = args[1], args[2], int(args[3]); tag = args[4] if len(args) > 4 else ""
    f = sorted(glob.glob(f"{d_}/{part}__seg{S}_min_*{tag}*.npz"))[0]
    d = np.load(f)
    out = os.path.join(os.path.dirname(__file__), "results/matchmix", f"{os.path.basename(d_.rstrip('/'))}__{part}__{S}{'_' + tag if tag else ''}.json")
    report(f"{part} seg {S} ({os.path.basename(f)})", d["tok"].astype(np.int64), d["bits"], d["input"], d["seg"],
           [(1, 8, True), (2, 8, True), (4, 8, True), (8, 8, True)], out)
