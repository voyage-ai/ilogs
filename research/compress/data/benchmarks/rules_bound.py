"""Deterministic-successor rules, step 1 upper bound (CPU). For a coded event stream (gb_header2/3 dumps: ev, bits, seglens),
find events a (count >= MINC) whose in-segment successor is always the same b (a at a segment end breaks the rule, so no cycles);
positions following such an a are rule-implied (zero bits, forced rows). Reports share of implied events, their current bits,
hit/miss, simulated steps with implied positions removed, chain lengths, LZMA header bytes of the rules, vocab ids pruned.
Run: .venv/bin/python data/benchmarks/rules_bound.py NPZ [NPZ ...]"""
import json, lzma, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gb_fields_probe import rounds

def bound(path, arch_bytes=None, minc=(2, 8, 64)):
    d = np.load(path)
    ev, bits, sl = d["ev"].astype(np.int64), d["bits"].astype(np.float64), d["seglens"]
    n = len(ev)
    ends = np.cumsum(sl) - 1
    nxt = np.empty(n, np.int64); nxt[:-1] = ev[1:]; nxt[ends] = -1  # -1 = segment end
    V = int(ev.max()) + 2
    hit = bits < 1
    base_steps = rounds(hit, sl)
    cnt = np.bincount(ev, minlength=V)
    # successor determinism: min and max successor per a equal and no -1
    mn = np.full(V, np.iinfo(np.int64).max); mx = np.full(V, -2)
    sel = nxt >= 0 if os.environ.get("LENIENT") == "1" else slice(None)  # LENIENT=1: a at a segment end does not break its rule
    np.minimum.at(mn, ev[sel], nxt[sel]); np.maximum.at(mx, ev[sel], nxt[sel])
    out = dict(file=Path(path).name, events=n, bits=float(bits.sum()), hit=float(hit.mean()), steps=int(base_steps))
    for mc in minc:
        rule = (mn == mx) & (mn >= 0) & (cnt >= mc)
        imp = np.zeros(n, bool); imp[1:] = rule[ev[:-1]]; imp[0] = False
        starts = np.concatenate([[0], np.cumsum(sl)[:-1]]); imp[starts] = False
        keep = ~imp
        # segments after removal
        seg_id = np.repeat(np.arange(len(sl)), sl)
        sl2 = np.bincount(seg_id[keep], minlength=len(sl)).astype(np.int64)
        st = rounds(hit[keep], sl2)
        a_ids = np.flatnonzero(rule); b_ids = mn[a_ids]
        rec = np.stack([a_ids, b_ids], 1).astype(np.int32)
        dif = np.diff(np.concatenate([[0], a_ids])).astype(np.int32)
        hdr = len(lzma.compress(np.stack([dif, b_ids.astype(np.int32)], 1).tobytes(), preset=9 | lzma.PRESET_EXTREME)) if len(a_ids) else 0
        # chains: run lengths of consecutive implied positions
        r = np.diff(np.flatnonzero(np.diff(np.concatenate([[0], imp.astype(np.int8), [0]]))))[::2]
        # vocab pruned: b ids that never occur unimplied
        occ_all = np.bincount(ev, minlength=V); occ_imp = np.bincount(ev[imp], minlength=V)
        pruned = int(((occ_all > 0) & (occ_all == occ_imp)).sum())
        sb = float(bits[imp].sum())
        o = dict(rules=int(len(a_ids)), implied=int(imp.sum()), share=float(imp.mean()), implied_bits=sb,
                 bits_share=sb / float(bits.sum()), implied_hit=float(hit[imp].mean()) if imp.any() else 0.0,
                 steps=int(st), step_saving=1 - st / base_steps, hdr_bytes=hdr, vocab_pruned=pruned,
                 vocab_used=int((occ_all > 0).sum()),
                 chain_mean=float(r.mean()) if len(r) else 0, chain_max=int(r.max()) if len(r) else 0,
                 chain_hist={int(k): int(v) for k, v in zip(*np.unique(np.minimum(r, 8), return_counts=True))})
        if arch_bytes:
            new = arch_bytes - sb / 8 + hdr
            o["ratio_gain"] = arch_bytes / new - 1
        out[f"c{mc}"] = o
    return out

if __name__ == "__main__":
    for p in sys.argv[1:]:
        ab = None
        if ":" in p:
            p, ab = p.split(":"); ab = int(ab)
        print(json.dumps(bound(p, ab)), flush=True)
