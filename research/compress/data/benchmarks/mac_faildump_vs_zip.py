"""ilogs-mac's decode-failure dump (per live stream: segment index, n, decoded tokens, markers, slot, slot reuse) against the
H100 ZIP's coded segments (gb_zip_vs_spec.py --segs-out: every segment's ids, markers included): the first divergent
(segment, position) per stream, whether the stream sat in a reused slot, and where that position falls relative to the window
rings. Counts and positions only. (mac_faildump_diff.py, by another agent, diffs against the H100 DECODE instead.)

    python data/benchmarks/mac_faildump_vs_zip.py --dump <faildump.json> --segs <h100_segs.npz> [--marker 151669] --out <json>
"""
import argparse, json
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--segs", required=True)
    ap.add_argument("--marker", type=int, default=151669)
    ap.add_argument("--windows", default="256,1024")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = json.load(open(a.dump))
    z = np.load(a.segs)
    segs = [z[f"arr_{k}"] for k in range(len(z.files))]
    W = [int(w) for w in a.windows.split(",")]
    rows = []
    for s in d["streams"]:
        k, toks = int(s["seg"]), np.asarray(s["toks"], dtype=np.int64)
        q = segs[k]
        plain = q[q != a.marker]

        def first_diff(ref):
            n = min(len(ref), len(toks))
            dd = np.nonzero(ref[:n] != toks[:n])[0]
            return int(dd[0]) if dd.size else None
        f_mk, f_pl = first_diff(q), first_diff(plain)
        use_mk = f_mk is None or (f_pl is not None and f_mk >= f_pl)
        f = f_mk if use_mk else f_pl
        r = dict(seg=k, n=int(s["n"]), seg_len=int(len(q)), markers_in_seg=int((q == a.marker).sum()), decoded=int(s["decoded"]),
                 pos=int(s["pos"]), slot=int(s["slot"]), slot_use=int(s["slot_use"]), compare="with_markers" if use_mk else "no_markers",
                 first_diff=f)
        if f is not None:
            r["pos_mod_W"] = {str(w): f % w for w in W}
            r["wraps"] = {str(w): f // w for w in W}
        rows.append(r)
    bad = sorted([r for r in rows if r["first_diff"] is not None], key=lambda r: r["first_diff"])
    res = dict(dump=a.dump, step=d.get("step"), B=d.get("B"), spec=d.get("spec"), streams=len(rows), streams_divergent=len(bad),
               reused_slots=sum(r["slot_use"] > 1 for r in rows), divergent_in_reused=sum(r["slot_use"] > 1 for r in bad),
               seg_len_matches_n=sum(r["seg_len"] == r["n"] for r in rows), divergent=bad[:40])
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "divergent"}))
    for r in bad[:20]:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
