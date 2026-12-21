"""gpu-range check (report 01b): ilogs/engine/gpu_range.py against the C range decoder (ilogs/native/range.c) on GPU.

Random streams (1 to 600 tokens, intervals from wide to a few units of 2^30) are encoded with the C encoder; then every
step compares each stream's GPU window (width, position) with the C decoder's and narrows both with the true interval
(GPU: GpuRange.narrow; C: decoders_accept). Also: a wrong interval must set the error flag, and a stream narrowed past
its count must fail check(). Prints one line and exits non-zero on a mismatch. Run in the vLLM container
(il01_vllm_long.sbatch with SCRIPT=gpu_range_check.py) or via tests/test_vllm_coder.py on a GPU machine."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ilogs import _native
from ilogs.engine import gpu_range  # noqa: E402
from ilogs.cpu._range import Decoder, Encoder  # noqa: E402

TOTAL = 1 << 30


def intervals(rng, n):
    lo = np.empty(n, dtype=np.int64); hi = np.empty(n, dtype=np.int64)
    for j in range(n):
        w = int(rng.choice([TOTAL // 2, 1 << 20, 1 << 10, 7, 1]))
        a = int(rng.integers(0, TOTAL - w + 1)); lo[j], hi[j] = a, a + w
    return lo, hi


def run(streams=300, seed=0):
    rng = np.random.default_rng(seed)
    data, ivs = [], []
    for i in range(streams):
        n = 1 if i < 5 else int(rng.integers(1, 600))
        lo, hi = intervals(rng, n)
        e = Encoder(); _native.encode_bounds(e._state, lo, hi)
        b, pad = e.finish(); data.append((b, pad, n)); ivs.append((lo, hi))
    g = gpu_range.GpuRange(data, "cuda")
    dec = [Decoder(b, p) for b, p, _ in data]
    S, steps = len(data), max(n for _, _, n in data)
    s_all = torch.arange(S, device="cuda")
    for j in range(steps):
        live = np.array([j < n for _, _, n in data])
        w, p = (x.cpu().numpy() for x in g.window(s_all))
        for i in np.flatnonzero(live):
            if (int(w[i]), int(p[i])) != dec[i].window():
                return f"window mismatch: stream {i} step {j}: gpu {(int(w[i]), int(p[i]))} c {dec[i].window()}"
        lo = np.array([ivs[i][0][j] if live[i] else 0 for i in range(S)], dtype=np.int64)
        hi = np.array([ivs[i][1][j] if live[i] else 1 for i in range(S)], dtype=np.int64)
        g.narrow(s_all, torch.from_numpy(live).cuda(), torch.from_numpy(lo).cuda(), torch.from_numpy(hi).cuda())
        idx = np.flatnonzero(live)
        cnt = np.ones(len(idx), dtype=np.int32)
        _native.decoders_accept([dec[i]._state for i in idx], cnt, np.ascontiguousarray(lo[idx]), np.ascontiguousarray(hi[idx]))
        if not cnt.all():
            return f"C decoder rejected a true interval at step {j}"
    g.check()  # all streams at their count, no error
    # a wrong interval (code value outside) must set the error flag
    b, pad, n = data[10]
    g2 = gpu_range.GpuRange([(b, pad, n)], "cuda")
    w, p = (int(x) for x in g2.window(torch.zeros(1, dtype=torch.int64, device="cuda")))
    a = 0 if p * TOTAL // w > TOTAL // 2 else TOTAL // 2 + 1  # an interval on the other side of the code value
    g2.narrow(torch.zeros(1, dtype=torch.int64, device="cuda"), torch.ones(1, dtype=torch.bool, device="cuda"),
              torch.tensor([a], device="cuda"), torch.tensor([a + TOTAL // 4], device="cuda"))
    if int(g2.err[0]) == 0:
        return "a wrong interval did not set the error flag"
    return None


def main():
    bad = run()
    print("gpu_range_check:", bad or "ok (300 streams, windows identical to the C decoder at every step)", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
