"""Why v9 -> v10 -> v11 moved little end to end: unzip-step time of ilogs-lm-0.03 (v9, 18 global layers), ilogs-lm-0.03h
(v10, 4 global + 14 windowed) and ilogs-lm-0.04h (v11, 4 global + 16 windowed) on the same FP8 engine, 130 slots, one row per
slot at position P, split by kernel group (attention, GEMMs, LM head + CDF, other). Writes
data/benchmarks/results/v13_reflect/step_probe.json."""
import json, sys
from pathlib import Path
import torch
from torch.profiler import profile, ProfilerActivity
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs.engine import qwen3 as E
from ilogs.engine import vllm_coder as vc  # noqa: E402

MODELS = {"v9": "/data20/chandan.singh/models/ilogs-lm-0.03", "v10": "/data20/chandan.singh/models/ilogs-lm-0.03h", "v11": "/data20/chandan.singh/models/ilogs-lm-0.04h"}
U = 130


def group(name):
    if "attn" in name:
        return "attention"
    if "gemm" in name or "gemv" in name or "cutlass" in name or "sm90" in name:
        return "gemm"
    return "other"


res = {}
for tag, path in MODELS.items():
    cfg = json.load(open(path + "/config.json"))
    win, ns = E.layer_windows(cfg, None, 4)
    for P in (1024, 4096, 8192, 16384, 32768):
        if tag == "v9" and P > 16384:  # 130 full-length slots of 18 global layers do not fit at 32k
            continue
        eng = E.Qwen3Engine(path, U + 1, P + 128, kv_dtype=torch.float8_e4m3fn, fuse=True, split_gemm=True, windows=win, ring_rows=256 if any(win) else 0)
        tok = torch.randint(0, 150000, (U,), device="cuda")
        rs, rp, tl_ = E.tiles_for(list(range(U)), [P] * U, [1] * U, "cuda", qt=eng.qdec)
        w = torch.full((U,), 2.0 ** 31, dtype=torch.float64, device="cuda"); z = torch.zeros_like(w)

        def body():
            return eng.forward(tok, rs, rp, tl_, qt=eng.qdec)

        def step():
            return vc.decode_rows_block(eng.logits(body()), w, z)
        for _ in range(3): step()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as pr:
            for _ in range(10): step()
            torch.cuda.synchronize()
        g = {}
        for e in pr.key_averages():
            g[group(e.key)] = g.get(group(e.key), 0) + e.self_device_time_total / 10 / 1000
        # head + CDF: time logits + decode alone
        h = body()
        with profile(activities=[ProfilerActivity.CUDA]) as pr2:
            for _ in range(10): vc.decode_rows_block(eng.logits(h), w, z)
            torch.cuda.synchronize()
        hc = sum(e.self_device_time_total for e in pr2.key_averages()) / 10 / 1000
        tot = sum(g.values())
        r = dict(step_ms=tot, attention_ms=g.get("attention", 0), gemm_body_ms=g.get("gemm", 0) - 0, head_cdf_ms=hc, layers=cfg["num_hidden_layers"],
                 windowed=sum(1 for x in win if x))
        r["other_ms"] = tot - r["attention_ms"] - hc - (g.get("gemm", 0))
        res[f"{tag}@{P}"] = r
        print(tag, P, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
        del eng; torch.cuda.empty_cache()
out = ROOT / "data/benchmarks/results/v13_reflect"; out.mkdir(parents=True, exist_ok=True)
json.dump(res, open(out / "step_probe.json", "w"), indent=1)
