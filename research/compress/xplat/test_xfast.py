"""Checks of xplat/xfast.py against the reference coder and search (same states, same symbols, same tokens).

    python xplat/test_xfast.py [--device cpu|cuda|mps] [--model]   # --model: also an end-to-end unzip with the model
"""
import argparse, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import intcdf, xfast  # noqa: E402
from xcoder import Encoder, Decoder, TOTAL  # noqa: E402

I64 = torch.int64


def int_cdf(rng, V):
    """Integer-only random CDF with every symbol >= 1 count (some very skewed)."""
    c = [1 + (rng.randrange(1 << rng.randrange(1, 20))) for _ in range(V)]
    if rng.random() < 0.5:
        c[rng.randrange(V)] += 1 << 29
    tot = sum(c)
    cdf, a = [0], 0
    for x in c:
        a += x
        cdf.append(a * (TOTAL - V) // tot + len(cdf))
    cdf[-1] = TOTAL
    return cdf


def test_take(device, n_streams=24, seed=0):
    import random
    rng = random.Random(seed)
    lens = [rng.randrange(1, 400) for _ in range(n_streams)]
    syms, cdfs, streams = [], [], []
    for L in lens:
        cd = [int_cdf(rng, rng.choice([2, 3, 50, 1000])) for _ in range(L)]
        sy = [rng.randrange(len(c) - 1) if rng.random() < 0.7 else max(range(len(c) - 1), key=lambda i: c[i + 1] - c[i])
              for c in cd]
        e = Encoder()
        for c, s in zip(cd, sy):
            e.encode(c[s], c[s + 1])
        streams.append(e.finish()); syms.append(sy); cdfs.append(cd)
    ref = [Decoder(x) for x in streams]
    vec = xfast.VecDecoder(streams, device)
    for t in range(max(lens)):
        act = [t < L for L in lens]
        w, off = vec.window()
        lo, hi = [], []
        for i, d in enumerate(ref):
            if act[i]:
                assert d.window() == (int(w[i]), int(off[i])), (t, i)
                s = d.decode(cdfs[i][t])
                assert s == syms[i][t]
                lo.append(cdfs[i][t][s]); hi.append(cdfs[i][t][s + 1])
            else:
                lo.append(0); hi.append(TOTAL)
        vec.take(torch.tensor(lo, device=device), torch.tensor(hi, device=device), torch.tensor(act, device=device))
        for i, d in enumerate(ref):
            if act[i]:
                assert (d.low, d.high, d.code, d.pos) == (int(vec.low[i]), int(vec.high[i]), int(vec.code[i]), int(vec.pos[i])), (t, i)
    assert not bool(vec.bad.any())
    print(f"ok take: {n_streams} streams, {sum(lens)} symbols, states equal after every symbol")


def test_search(device, rows=64, V=151669, seed=0):
    g = torch.Generator().manual_seed(seed)
    tab = torch.tensor([int((1 << 24) * 2.718281828459045 ** (-d / 1024)) for d in range(17408)], dtype=I64)
    lg = torch.randint(-20000, 20000, (rows, V), generator=g, dtype=torch.int32)
    lg[: rows // 2, torch.randint(0, V, (rows // 2,), generator=g)] = 40000   # peaked rows
    w = torch.randint((1 << 30) + 1, 1 << 32, (rows,), generator=g, dtype=I64)
    off = (torch.rand(rows, generator=g, dtype=torch.float64) * w.double()).floor().to(I64).clamp(max=w - 1)
    off[:4] = torch.tensor([0, 1, -1, -2]) % w[:4]  # edges: off = 0, 1, w - 1, w - 2
    off[2], off[3] = w[2] - 1, w[3] - 2
    lg, tab, w, off = lg.to(device), tab.to(device), w.to(device), off.to(device)
    cdf = intcdf.cdf_rows(lg, tab)
    s_ref = (((cdf * w[:, None]) >> 30) <= off[:, None]).sum(1) - 1
    lo_ref = cdf.gather(1, s_ref[:, None])[:, 0]; hi_ref = cdf.gather(1, (s_ref + 1)[:, None])[:, 0]
    s, lo, hi = xfast.search(lg, tab, w, off, None)
    assert torch.equal(s, s_ref) and torch.equal(lo, lo_ref) and torch.equal(hi, hi_ref)
    print(f"ok search: {rows} rows x {V} tokens, symbols and intervals equal")


def test_model(device, nbytes=1500, S=128):
    import xzip
    from intmodel import IntModel
    m = IntModel(device, path=os.path.join(xzip.model_dir(), "model.safetensors"))
    text = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "t8k.txt"), "rb").read()[:nbytes]
    text = text.decode("utf-8", "ignore").encode()
    blob = xzip.compress(text, m, S)
    _, lens, streams, _ = xzip._parse(blob)
    t0 = time.time(); a = xzip.unzip_tokens_ref(m, streams, lens, S); t1 = time.time()
    b = xfast.unzip_tokens(m, streams, lens, S); t2 = time.time()
    assert a == b, "tokens differ"
    print(f"ok model: {sum(lens)} tokens, S={S}, {len(lens)} segments; reference unzip {t1 - t0:.1f}s, xfast {t2 - t1:.1f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--model", action="store_true")
    a = ap.parse_args()
    test_take(a.device)
    test_search(a.device)
    if a.model:
        test_model(a.device)
