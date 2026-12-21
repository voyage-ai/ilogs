"""fused-cdf check (report 01b): bit-equality and timing of ilogs/engine/fused_cdf.py against the torch block-cdf path of
ilogs/engine/vllm_coder.py on GPU. Logits are random (rows x Qwen3 vocabulary, normal * scale) in bf16 and float32, plus a
peaked case; tokens and decode positions are drawn at random. Prints mismatch counts and median ms per call.

Run in the vLLM container (il01_vllm_long.sbatch with SCRIPT=fused_cdf_check.py)."""
import argparse, json, os, sys, time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ilogs.engine import vllm_coder as vc  # noqa: E402


def timed(f, n=20):
    f(); torch.cuda.synchronize(); ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return 1000 * sorted(ts)[n // 2]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rows", type=int, default=512); ap.add_argument("--vocab", type=int, default=151936)
    ap.add_argument("--out", default=None); a, _ = ap.parse_known_args()
    g = torch.Generator(device="cuda").manual_seed(0); res = []
    for dtype in (torch.bfloat16, torch.float32):
        for scale in (3.0, 12.0):
            L = (torch.randn(a.rows, a.vocab, device="cuda", generator=g) * scale).to(dtype)
            tok = torch.randint(0, a.vocab, (a.rows,), device="cuda", generator=g)
            tok[: a.rows // 2] = L[: a.rows // 2].float().argmax(-1)  # half the rows code the likeliest token
            width = torch.randint(1 << 24, 1 << 32, (a.rows,), device="cuda", generator=g, dtype=torch.int64)
            pos = (torch.rand(a.rows, device="cuda", generator=g, dtype=torch.float64) * width).to(torch.int64)
            out = {}
            for fused in (False, True):
                vc._OPT["fused_cdf"] = fused
                out[fused] = (vc._bounds_rows_block(L, tok), vc._decode_rows_block(L, width, pos),
                              timed(lambda: vc._bounds_rows_block(L, tok)), timed(lambda: vc._decode_rows_block(L, width, pos)))
            (b0, d0, tb0, td0), (b1, d1, tb1, td1) = out[False], out[True]
            mis_b = sum(int((x != y).sum()) for x, y in zip(b0, b1)); mis_d = sum(int((x != y).sum()) for x, y in zip(d0, d1))
            r = dict(dtype=str(dtype), scale=scale, rows=a.rows, bounds_mismatch=mis_b, decode_mismatch=mis_d,
                     bounds_ms_torch=tb0, bounds_ms_fused=tb1, decode_ms_torch=td0, decode_ms_fused=td1)
            print(r, flush=True); res.append(r)
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / f"fused_cdf_rows{a.rows}.json").write_text(json.dumps(dict(runs=res, slurm_job=os.environ.get("SLURM_JOB_ID")), indent=1))


if __name__ == "__main__":
    main()
