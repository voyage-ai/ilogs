"""Lookup-table CDF weights (v11 candidate for bytes that are the same on every device; report 01b Sec. 10.2).

The coder weights token t by c_t = floor(exp(l_t - max l) * 2^24) (ilogs/engine/vllm_coder.py, ilogs/engine/fused_cdf.py): exp comes from
each device's math library, so CUDA and Metal may disagree in the last bit and break the round trip. With a table, the
weight becomes c_t = TABLE[min(round((max l - l_t) * K), N - 1)], with TABLE[i] = floor(exp(-i / K) * 2^24) shipped in the
format: logits are bf16, so max l - l_t is exact in float32, times K (a power of two) is exact, and round-to-nearest is
IEEE, so every device gets the same integers. Cost: the weights move by up to 1 / (2K) nats in log space.

Teacher-forced bits per token of ilogs-lm-0.03 (the engine's zip forward, FP8 KV cache, 8,192-token segments) on the
first 4 inputs of the enwik8, PairLogsLong and held-out code parts (1 MB sizes): today's weights against tables with
K = 16, 64, 256, each coded with the coder's quantization (_q: total 2^30, floor 2 per token). Writes
data/benchmarks/results/v11_lut/lut_cdf_probe.json.
"""
import json, math, sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data/benchmarks"))
from long_bench import inputs  # noqa: E402
from ilogs.engine.qwen3 import Qwen3Engine, tiles_for  # noqa: E402
from ilogs_research.minify import minify_exact  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

MODEL = "/data20/chandan.singh/models/ilogs-lm-0.03"
TOTAL = 1 << 30
SEG = 8192


def bits(c, tok):
    """Code length in bits of tok under integer weights c [rows, V] (int64), as the coder's _q: each token gets
    floor(P * B / C) + 2 per token slot, B = TOTAL - 2V."""
    V = c.shape[1]
    B = TOTAL - 2 * V
    C = c.sum(-1, dtype=torch.float64)
    ct = c.gather(1, tok[:, None])[:, 0].double()
    cum = torch.cumsum(c, -1, dtype=torch.float64)
    lo = torch.floor((cum.gather(1, tok[:, None])[:, 0] - ct) * B / C) + 2 * tok.double()
    hi = torch.floor(cum.gather(1, tok[:, None])[:, 0] * B / C) + 2 * (tok.double() + 1)
    return (math.log2(TOTAL) - torch.log2(hi - lo)).sum().item()


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    eng = Qwen3Engine(MODEL, slots=4, max_len=SEG + 16, kv_dtype=torch.float8_e4m3fn, fuse=True, split_gemm=True)
    Ks = [16, 64, 256]
    tables = {K: torch.floor(torch.exp(-torch.arange(0, 18 * K, dtype=torch.float64) / K) * (1 << 24)).to(torch.int64).cuda() for K in Ks}
    out = {}
    for part, label in (("enwik8", "enwik8"), ("pairlogs", "PairLogsLong"), ("code", "code (held out)")):
        size = "ho1m" if part == "code" else "1m"
        tot = {"exp": 0.0, **{f"lut{K}": 0.0 for K in Ks}}
        ntok, nbytes = 0, 0
        for name, raw in list(inputs(part, size).items())[:4]:
            text = minify_exact(raw)[0].decode("utf-8")
            ids = tok(text, add_special_tokens=False)["input_ids"]
            nbytes += len(raw)
            for a in range(0, len(ids), SEG - 1):
                seg = [151643] + ids[a:a + SEG - 1]
                n = len(seg)
                t = torch.tensor(seg, device="cuda")
                with torch.no_grad():
                    lg = torch.empty(n, eng.V, dtype=torch.bfloat16, device="cuda")
                    for b in range(0, n, 2048):  # chunks of 2048 positions of one slot, in order
                        m = min(2048, n - b)
                        rs, rp, tl_ = tiles_for([0], [b], [m], qt=eng.qzip)
                        eng.logits(eng.forward(t[b:b + m], rs, rp, tl_, qt=eng.qzip), out=lg[b:b + m])
                    x, y = lg[:-1], t[1:]
                    for c0 in range(0, x.shape[0], 512):
                        xl = x[c0:c0 + 512].float()
                        d = xl.amax(-1, keepdim=True) - xl  # exact: bf16 differences fit float32
                        yy = y[c0:c0 + 512]
                        tot["exp"] += bits(torch.floor(torch.exp(-d) * (1 << 24)).to(torch.int64), yy)
                        for K in Ks:
                            idx = torch.round(d * K).clamp_(max=18 * K - 1).to(torch.int64)
                            tot[f"lut{K}"] += bits(tables[K][idx], yy)
                ntok += n - 1
        out[label] = dict(tokens=ntok, bytes=nbytes, **{k: dict(bits_per_token=v / ntok, ratio=8 * nbytes / v,
                                                                   vs_exp_pct=100 * (v / tot["exp"] - 1)) for k, v in tot.items()})
        print(label, json.dumps(out[label]), flush=True)
    o = ROOT / "data/benchmarks/results/v11_lut"; o.mkdir(parents=True, exist_ok=True)
    (o / "lut_cdf_probe.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
