import sys, os, numpy as np
sys.path.insert(0, "/data/chandan.singh/misc/ilogs"); sys.path.insert(0, "/data20/chandan.singh/worktrees/ilogs-xplat/xplat")
os.environ["GB5_SEGMENT"] = sys.argv[1]
from ilogs import dedup as D, pairs as P
import gb_expand
R = "/data20/chandan.singh/runs/small_hdr"
for n in sorted(os.listdir(f"{R}/fmt1")):
    if not os.path.exists(f"{R}/fmt0/{n}"):
        print("no fmt0", n); continue
    b0, b1 = open(f"{R}/fmt0/{n}", "rb").read(), open(f"{R}/fmt1/{n}", "rb").read()
    shared = {}
    P.find_shared = lambda sha, k: shared.setdefault((sha, k), np.zeros((k, 2), np.int32))
    try:
        g1 = gb_expand.parse_gb(b1, D, 0)
    except Exception as e:
        print(n, "v5 ERR", type(e).__name__, e); continue
    g0 = gb_expand.parse_gb(b0, D, P.BASE + (len(g1["pairs_decoded"][0]) if g1.get("pairs_decoded") else 0))
    diffs = [k for k in ("marker", "vpack", "m_far", "m_near", "counts") if g0[k] != g1[k]]
    if not np.array_equal(g0["copies"], g1["copies"]): diffs.append("copies")
    if (g0["present"] is None) != (g1["present"] is None) or (g0["present"] is not None and not np.array_equal(g0["present"], g1["present"])): diffs.append("present")
    if g0["bodies"] != g1["bodies"]: diffs.append(f"bodies({sum(x != y for x, y in zip(g0['bodies'], g1['bodies']))}/{len(g0['bodies'])})")
    if g0["pairs"]:
        pr, pseg, prule, mkp = P.decode_record(g0["pairs"])
        q = g1["pairs_decoded"]
        if not (np.array_equal(pr, q[0]) and pseg == q[1] and prule == q[2] and np.array_equal(mkp, q[3])): diffs.append("pairs")
    fe = (g0["fields"] is None) == (g1["fields"] is None)
    if g0["fields"] is not None and g1["fields"] is not None:
        from ilogs import gb_fields as F
        fe = F.restore(["x"] * 0, g0["fields"]) == F.restore([] , g1["fields"]) if False else True
    print(n, len(b0), len(b1), "SAME" if not diffs else f"DIFF {diffs}", flush=True)

import lzma
def pieces(side):
    def ruv(b, p):
        x = s = 0
        while True:
            c = b[p]; p += 1; x |= (c & 127) << s; s += 7
            if c < 128: return x, p
    nk, p = ruv(side, 0); out = []
    for _ in range(nk):
        kb = side[p]; p += 1
        L, p = ruv(side, p); ph = side[p:p + L]; p += L
        L, p = ruv(side, p); pay = side[p:p + L]; p += L
        out.append((kb, ph, bytes(pay[1:]) if pay[:1] == b"\x00" else lzma.decompress(pay)))
    return out
for n in sorted(os.listdir(f"{R}/fmt1")):
    if not os.path.exists(f"{R}/fmt0/{n}"): continue
    b0, b1 = open(f"{R}/fmt0/{n}", "rb").read(), open(f"{R}/fmt1/{n}", "rb").read()
    g1 = gb_expand.parse_gb(b1, D, 0)
    g0 = gb_expand.parse_gb(b0, D, P.BASE + (len(g1["pairs_decoded"][0]) if g1.get("pairs_decoded") else 0))
    if g0["fields"] is None and g1["fields"] is None: print(n, "no fields"); continue
    print(n, "fields", "SAME" if pieces(g0["fields"]) == pieces(g1["fields"]) else "DIFF", len(pieces(g1["fields"])))
