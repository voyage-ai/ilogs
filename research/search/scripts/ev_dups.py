"""How many of the records of ev.bin (events, sessions, newest 10 events per common string) are copies of another, and how far apart the numbers in one are: ev_dups.py ev.bin"""
import sys, numpy as np, time
h = np.fromfile(sys.argv[1], np.uint64, 3); ns, nn = int(h[1]), int(h[2]); off = 64 + (ns + 1) // 2 * 2 * 4; H = np.empty(nn, np.uint64); D = np.zeros(33, np.int64); M = np.random.default_rng(1).integers(1, 1 << 63, 6, np.uint64) | np.uint64(1); C = 4_000_000; dc = np.zeros(5, np.int64)
for a in range(0, nn, C):
    m = min(C, nn - a); r = np.fromfile(sys.argv[1], np.uint32, m * 12, offset=off + a * 48).reshape(m, 12); w = r.view(np.uint64).reshape(m, 6); x = np.zeros(m, np.uint64)
    for j in range(6): x = (x ^ w[:, j]) * M[j]; x ^= x >> np.uint64(29)
    H[a:a + m] = x
    if a % (10 * C) == 0:
        t = r[:, 2:].astype(np.int64); ok = t[:, 1:] != 0xFFFFFFFF; d = (t[:, :-1] - t[:, 1:])[ok]; D += np.bincount(np.ceil(np.log2(np.maximum(d, 1) + 1)).astype(int), minlength=33)
u, c = np.unique(H, return_counts=True); print("records", nn, "different", len(u), "%.3f" % (len(u) / nn), "bits of a difference: mean %.1f" % ((D * np.arange(33)).sum() / D.sum()), D.tolist())
print("copies of the most frequent", np.sort(c)[-5:])
