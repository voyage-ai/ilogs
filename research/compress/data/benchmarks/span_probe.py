"""n-gram span probe (CPU, read-only): on the v19.9 per-event dumps of ngram_mix_dump.py, simulate the deterministic
own-history n-gram chains (ngram_mix_sim.run, mode own) and measure maximal hit runs (draft == true event at every position)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/data/chandan.singh/misc/ilogs/research/compress/data/benchmarks")
import ngram_mix_sim as M

def runs_of(hit, brk):
    """maximal runs of hit inside segments: (start, length) arrays. brk[i] True = position i starts a new segment."""
    h = hit.astype(np.int8)
    st = np.flatnonzero(hit & (np.r_[True, ~hit[:-1]] | brk))
    en = np.flatnonzero(hit & (np.r_[~hit[1:], True] | np.r_[brk[1:], True]))
    return st, en - st + 1

def main(tag, pol):
    z = np.load(M.RUN / f"{tag}.npz")
    info = json.loads(str(z["info"]))
    y, f, seg = z["y"].astype(np.int64), z["f"].astype(np.float64), z["seg"].astype(np.int64)
    T = float(info["total"]); n = len(y)
    starts = np.flatnonzero(np.r_[True, seg[1:] != seg[:-1]])
    s0 = np.repeat(starts, np.diff(np.r_[starts, n]))
    brk = np.zeros(n, bool); brk[starts] = True
    coded = y != M.MARKER
    bits = np.where(coded, np.log2(T / np.maximum(f, 1)), 0.0)
    order = np.arange(n, dtype=np.int64); grp = np.arange(n, dtype=np.int64)
    mode = dict(own=0, seq=1)[pol]
    dG, oG, nG, dC, oC, cC, mC, nC = M.run(y.astype(np.int32), seg, s0.astype(np.int64), order, grp, mode, M.TB)
    nc = int(coded.sum()); tb = bits.sum()
    out = dict(tag=tag, pol=pol, events=nc, bits_per_event=tb / nc, ratio=info.get("ratio"), tokens=info.get("tokens"), residual=info.get("residual_tokens"))
    lowbit = coded & (bits < 1)
    out["lm_hit_share(bits<1)"] = float(lowbit.sum() / nc)
    seglens = np.diff(np.r_[starts, n])
    def rounds(hitmask, keepmask):  # slot-steps: a step commits up to 7 hits + 1 more event (gb_fields_probe.rounds), on kept events
        steps = 0
        for a, L in zip(starts.tolist(), seglens.tolist()):
            k = keepmask[a:a + L]; m = ~hitmask[a:a + L][k]
            idx = np.flatnonzero(m); LL = int(k.sum())
            prev = np.r_[0, idx + 1]; r = np.r_[idx, LL] - prev
            steps += int((r[:-1] // 8).sum() + len(idx) + (r[-1] // 8) + (1 if r[-1] % 8 else 0))
        return steps
    for name, d, o in (("G", dG, oG), ("C", dC, oC)):
        hit = coded & (d == y)
        st, ln = runs_of(hit, brk)
        cb = np.r_[0, np.cumsum(bits)]
        rb = cb[st + ln] - cb[st]
        base_steps = rounds(hit, coded)  # speculation proxy: the same chain's drafts are the accepted ones
        res = {}
        for L in (4, 8, 16, 24, 32, 48, 64, 128):
            m = ln >= L
            ne = int(ln[m].sum()); ns = int(m.sum())
            row = dict(spans=ns, cover=ne / nc, mean_len=ne / max(ns, 1), lm_bits_share=float(rb[m].sum() / tb),
                       lm_bits_per_span=float(rb[m].sum() / max(ns, 1)), lm_bits_per_event=float(rb[m].sum() / max(ne, 1)))
            for c in (12, 40):  # bits per span: 12 = gap+length record only; 40 = record + 28-bit splice price (copy_dp OPEN)
                row[f"bits_change_pct_c{c}"] = float(100 * (ns * c - rb[m].sum()) / tb)
            # ratio-neutral subset at c=40: only spans whose LM bits exceed 40
            m2 = m & (rb > 40)
            row["neutral_cover_c40"] = float(ln[m2].sum() / nc)
            keep = coded.copy()
            for s, l in zip(st[m].tolist(), ln[m].tolist()):
                keep[s:s + l] = False
            row["sim_steps_saved_pct"] = 100 * (1 - rounds(hit, keep) / base_steps)
            res[L] = row
        out[name] = dict(hit_frac=float(hit.sum() / nc), base_steps_per_event=base_steps / nc, by_minlen=res)
    return out

if __name__ == "__main__":
    R = [main(t, p) for t in sys.argv[2:] for p in sys.argv[1].split(",")]
    json.dump(R, open("/data/chandan.singh/misc/ilogs/research/compress/data/benchmarks/results/span_e1/span_probe.json", "w"), indent=1)
    for r in R:
        print(r["tag"], r["pol"], "events", r["events"], "bits/ev %.3f" % r["bits_per_event"], "ratio", r["ratio"], "lm<1bit %.3f" % r["lm_hit_share(bits<1)"])
        for ch in ("G", "C"):
            print(" ", ch, "hit %.3f steps/ev %.3f" % (r[ch]["hit_frac"], r[ch]["base_steps_per_event"]))
            for L, w in r[ch]["by_minlen"].items():
                print("   L>=%3d cover %5.2f%% meanlen %6.1f LMbits share %5.2f%% (%.3f b/ev, %5.1f b/span) dBits c12 %+6.2f%% c40 %+6.2f%% neutral40 cover %5.2f%% simsteps -%.2f%%" % (
                    L, 100 * w["cover"], w["mean_len"], 100 * w["lm_bits_share"], w["lm_bits_per_event"], w["lm_bits_per_span"], w["bits_change_pct_c12"], w["bits_change_pct_c40"], 100 * w["neutral_cover_c40"], w["sim_steps_saved_pct"]))
