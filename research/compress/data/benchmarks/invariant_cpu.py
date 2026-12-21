"""CPU timing of the shape-invariant forward (ilogs/cpu/invariant) against stock torch, per model.

For each model: the first N tokens of data/sample_texts/Apache_2k.log (N = --tokens, capped at the model's context),
a stock and a patched (make_shape_invariant) copy of the model in the same process, measured alternately so both
see the same load (CPU jobs share nodes with GPU jobs):
  * prefill: one forward over the N tokens (median of --repeats, stock and patched alternating), i.e. "parallel zip";
  * decode: N one-token steps with a KV cache from an empty cache, stock and patched alternating step by step (total
    and per-token), i.e. unzip; the stock N-step decode is also what zip costs today.
Also checks bitwise patched prefill == patched decode over all N rows. Model load and weight packing are excluded
(packing time is recorded separately). Writes --out (data/benchmarks/results/invariant_cpu.json).
Usage: .venv/bin/python data/benchmarks/invariant_cpu.py --threads 8 [--models gpt2 ...] [--tokens 2048]
"""
import argparse, json, platform, statistics, subprocess, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ilogs.cpu.invariant import make_shape_invariant
from ilogs.cpu.invariant import ops

ROOT = Path(__file__).resolve().parents[2]
MODELS = ["openai-community/gpt2", "HuggingFaceTB/SmolLM2-135M", "Qwen/Qwen3-0.6B", "Qwen/Qwen3.5-0.8B"]


def prefill(model, ids):
    t = time.perf_counter()
    logits = model(input_ids=torch.tensor([ids]), use_cache=True).logits[0]
    return logits, time.perf_counter() - t


def decode_interleaved(models, ids):
    """One-token decode of ids with every model, alternating models at each step so that both see the same machine
    load (the node is shared). Returns per model: stacked logits and per-step seconds."""
    caches = {k: None for k in models}
    rows = {k: [] for k in models}
    steps = {k: [] for k in models}
    for tok in ids:
        for k, m in models.items():
            t = time.perf_counter()
            out = m(input_ids=torch.tensor([[tok]]), cache=caches[k], use_cache=True)
            caches[k] = out.past_key_values
            rows[k].append(out.logits[0, -1])
            steps[k].append(time.perf_counter() - t)
    return {k: torch.stack(v) for k, v in rows.items()}, steps


def op_breakdown(model, ids, n_decode=64):
    """Seconds spent in each ilogs.cpu.invariant kernel during one prefill and during the last n_decode decode steps."""
    names = ["gemm", "attention", "conv1d", "gdn", "act", "norm"]  # gemm: the patched nn.Linear / Conv1D modules
    orig = {n: getattr(ops, n) for n in names}
    acc = {}

    def timed(n):
        def f(*a, **k):
            t = time.perf_counter()
            r = orig[n](*a, **k)
            acc[n] = acc.get(n, 0.0) + time.perf_counter() - t
            return r
        return f

    out = {}
    linears = [m for m in model.modules() if hasattr(m, "_inv_fn")]
    fns = [m._inv_fn for m in linears]
    orig["gemm"] = None

    def timed_linear(fn):
        def f(x):
            t = time.perf_counter()
            r = fn(x)
            acc["gemm"] = acc.get("gemm", 0.0) + time.perf_counter() - t
            return r
        return f

    try:
        for m, fn in zip(linears, fns):
            m._inv_fn = timed_linear(fn)
        for n in names:
            if n != "gemm":
                setattr(ops, n, timed(n))
        t = time.perf_counter()
        prefill(model, ids)
        out["prefill"] = {**acc, "total": time.perf_counter() - t}
        cache = model(input_ids=torch.tensor([ids[:-n_decode]]), use_cache=True).past_key_values
        acc.clear()
        t = time.perf_counter()
        for tok in ids[-n_decode:]:
            cache = model(input_ids=torch.tensor([[tok]]), cache=cache, use_cache=True).past_key_values
        out[f"decode_last{n_decode}_per_step"] = {k: v / n_decode for k, v in
                                                  {**acc, "total": time.perf_counter() - t}.items()}
    finally:
        for m, fn in zip(linears, fns):
            m._inv_fn = fn
        for n in names:
            if n != "gemm":
                setattr(ops, n, orig[n])
    return out


def run(repo, n_tokens, repeats):
    tok = AutoTokenizer.from_pretrained(repo)
    models = {v: AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).eval() for v in ("stock", "patched")}
    cfg = models["stock"].config
    ctx = getattr(cfg, "n_positions", None) or getattr(cfg.get_text_config(), "max_position_embeddings")
    ids = tok(open(ROOT / "data/sample_texts/Apache_2k.log").read())["input_ids"][: min(n_tokens, ctx)]
    res = {"tokens": len(ids)}
    t = time.perf_counter()
    res["patched_modules"] = make_shape_invariant(models["patched"])
    res["pack_s"] = time.perf_counter() - t
    with torch.inference_mode():
        times, full = {k: [] for k in models}, {}
        for m in models.values():
            prefill(m, ids[:64])  # warm-up
        for _ in range(repeats):  # alternate so both variants see the same load
            for k, m in models.items():
                full[k], dt = prefill(m, ids)
                times[k].append(dt)
        load_before = list(__import__("os").getloadavg())
        inc, steps = decode_interleaved(models, ids)
        res["loadavg_before_decode"], res["loadavg_after_decode"] = load_before, list(__import__("os").getloadavg())
        for k in models:
            st = steps[k]
            res[k] = {"prefill_s": statistics.median(times[k]), "prefill_all_s": times[k], "decode_total_s": sum(st),
                      "decode_ms_per_token": 1e3 * sum(st) / len(ids),
                      "decode_step_ms_median": 1e3 * statistics.median(st),
                      "decode_step_ms_first64": 1e3 * statistics.median(st[:64]),
                      "decode_step_ms_last64": 1e3 * statistics.median(st[-64:]),
                      "rows_bitwise_equal": int((full[k] == inc[k]).all(-1).sum()),
                      "max_abs_diff": (full[k] - inc[k]).abs().max().item()}
            print(repo, k, json.dumps({x: y for x, y in res[k].items() if x != "prefill_all_s"}), flush=True)
        del inc
        res["patched_vs_stock_prefill_max_abs"] = (full["patched"] - full["stock"]).abs().max().item()
        tgt = torch.tensor(ids[1:])
        ce = torch.nn.functional.cross_entropy
        res["nll_stock"] = ce(full["stock"][:-1], tgt).item()
        res["nll_patched"] = ce(full["patched"][:-1], tgt).item()
        del full
        res["patched_op_seconds"] = op_breakdown(models["patched"], ids)
    s, p = res["stock"], res["patched"]
    res["zip_speedup_vs_stock_decode"] = s["decode_total_s"] / p["prefill_s"]
    res["patched_prefill_vs_stock_prefill"] = p["prefill_s"] / s["prefill_s"]
    res["unzip_slowdown"] = p["decode_total_s"] / s["decode_total_s"]
    res["unzip_slowdown_median_step"] = p["decode_step_ms_median"] / s["decode_step_ms_median"]
    del models
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "data/benchmarks/results/invariant_cpu.json"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cpu = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
    cpu = next((l.split(":", 1)[1].strip() for l in cpu.splitlines() if l.startswith("Model name")), platform.processor())
    out = {"script": "data/benchmarks/invariant_cpu.py", "cpu": cpu, "host": platform.node(), "threads": a.threads,
           "torch": torch.__version__, "repeats": a.repeats,
           "notes": "times exclude model load and weight packing; decode is one pass from an empty cache; "
                    "stock decode total is also today's zip cost (one step per token)",
           "models": {}}
    for repo in a.models:
        out["models"][repo] = run(repo, a.tokens, a.repeats)
        Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: {x: v[x] for x in ("zip_speedup_vs_stock_decode", "unzip_slowdown",
                                            "patched_prefill_vs_stock_prefill")} for k, v in out["models"].items()}))


if __name__ == "__main__":
    main()
