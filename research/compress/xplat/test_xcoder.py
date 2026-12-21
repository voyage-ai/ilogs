"""Round-trip and cross-platform check of xplat/xcoder.py: random integer CDFs (2-count floor, total 2^30); prints a
sha256 of the encoded bytes that must match on every platform."""
import hashlib
import numpy as np
from xcoder import Encoder, Decoder, TOTAL

rng = np.random.default_rng(1)
cdfs, syms = [], []
for t in range(3000):  # integer-only CDFs, so the inputs are identical on every platform
    V = int(rng.integers(2, 400))
    w = rng.integers(1, 2 ** int(rng.integers(1, 40)), size=V, dtype=np.int64) >> rng.integers(0, 30, size=V)
    w = np.maximum(w, 0)
    tot = int(w.sum()) or 1
    c = np.zeros(V + 1, dtype=np.int64)
    c[1:] = np.array([(int(p) * (TOTAL - 2 * V)) // tot for p in np.cumsum(w)], dtype=np.int64) + 2 * np.arange(1, V + 1)
    c[-1] = TOTAL
    cdfs.append(c); syms.append(int(rng.integers(0, V)))
e = Encoder()
for c, s in zip(cdfs, syms):
    e.encode(int(c[s]), int(c[s + 1]))
data = e.finish()
d = Decoder(data)
out = [d.decode(c) for c in cdfs]
assert out == syms, "round trip failed"
print("round trip ok", len(data), "bytes; sha256", hashlib.sha256(data).hexdigest()[:16])
