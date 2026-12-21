"""Premise check for fast zip (ilogs/cpu/parallel.py) across Hugging Face architectures, CPU fp32.

For each architecture: a small random-weight model built from its config (no downloads), a cached prefix of P tokens,
then one forward over C tokens. The premise holds if rows 0..r are bitwise equal when every input after r is replaced
by random tokens (same shapes, same cache prefix). Also checks that an identical call repeats bitwise (the premise
plain coding already relies on). Writes the --out JSON (data/benchmarks/results/row_invariance_{eager,tiled}.json in slurm_scripts/il00_fastzip.sbatch).
Usage: .venv/bin/python data/benchmarks/row_invariance.py [--types llama qwen3_moe ...] [--trials 8] [--experts batched_mm]
"""
import argparse, json, random, time, traceback
from pathlib import Path
import torch
from transformers import AutoConfig, AutoModelForCausalLM

TYPES = ["gpt2", "gpt_neox", "llama", "mistral", "qwen2", "qwen3", "smollm3", "phi3", "gemma2", "gemma3_text",
         "mixtral", "qwen3_moe", "olmoe", "deepseek_v3", "gpt_oss", "glm4_moe", "ernie4_5_moe",
         "qwen3_next", "qwen3_5", "qwen3_5_moe", "mamba", "mamba2", "falcon_h1", "bamba", "jamba", "lfm2", "granitemoehybrid"]
SMALL = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
             head_dim=16, vocab_size=512, max_position_embeddings=4096, n_positions=4096, n_embd=64, n_layer=4, n_head=4,
             num_experts=8, num_local_experts=8, n_routed_experts=8, num_experts_per_tok=2, moe_intermediate_size=32,
             sliding_window=24, kv_lora_rank=32, q_lora_rank=48, qk_rope_head_dim=8, qk_nope_head_dim=16, v_head_dim=16,
             first_k_dense_replace=1, n_group=1, topk_group=1, linear_num_key_heads=2, linear_num_value_heads=4,
             linear_key_head_dim=16, linear_value_head_dim=16, full_attention_interval=2, state_size=16, expand=2,
             mamba_d_state=16, mamba_n_heads=8, mamba_d_head=16, mamba_n_groups=1, attn_layer_period=2, attn_layer_offset=1,
             expert_layer_period=2, expert_layer_offset=1, n_heads=8, head_dim_mamba=16, tie_word_embeddings=False,
             pad_token_id=0, bos_token_id=1, eos_token_id=2)
PER_TYPE = {"deepseek_v3": dict(head_dim=8, num_key_value_heads=4),  # its head_dim is the rope part
            "mamba2": dict(num_heads=8, head_dim=16), "falcon_h1": dict(mamba_d_ssm=128, mamba_expand=2),
            "bamba": dict(attn_layer_indices=[1, 3]),
            "granitemoehybrid": dict(layer_types=["mamba", "attention", "mamba", "attention"])}


def build(t, experts=None):
    cfg = AutoConfig.for_model(t, **{**SMALL, **PER_TYPE.get(t, {})})
    cfg = getattr(cfg, "text_config", None) or cfg
    if hasattr(cfg, "layer_types") and cfg.layer_types is not None and len(cfg.layer_types) != cfg.num_hidden_layers:
        cfg.layer_types = (cfg.layer_types * cfg.num_hidden_layers)[:cfg.num_hidden_layers]
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32).eval()
    if experts == "ilogs_tiled":
        from ilogs.cpu._experts import make_row_invariant
        make_row_invariant(model)
    elif experts:  # e.g. batched_mm: one fixed-shape product per (token, expert) pair
        try:
            model.set_experts_implementation(experts)
        except (ValueError, AttributeError):
            pass  # no experts in this model
    return model


def probe(model, chunk, prefixes, trials, rng):
    V = model.config.vocab_size
    ids = [rng.randrange(V) for _ in range(max(prefixes) + chunk)]
    bad = total = 0; worst = 0.0
    with torch.inference_mode():
        for p in prefixes:
            def run(inputs):
                cache = None
                if p:
                    cache = model(input_ids=torch.tensor([ids[:p]]), use_cache=True).past_key_values
                return model(input_ids=torch.tensor([inputs]), past_key_values=cache, use_cache=True).logits[0]
            base = ids[p:p + chunk]
            ref = run(base)
            repeat = torch.equal(run(base), ref)
            for _ in range(trials):
                r = rng.randrange(chunk - 1)
                out = run(base[:r + 1] + [rng.randrange(V) for _ in range(chunk - r - 1)])
                total += 1
                if not torch.equal(out[:r + 1], ref[:r + 1]):
                    bad += 1; worst = max(worst, (out[:r + 1] - ref[:r + 1]).abs().max().item())
    return dict(chunk=chunk, mismatches=bad, trials=total, max_abs_diff=worst, repeat_identical=repeat)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--types", nargs="*", default=TYPES); ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--experts"); ap.add_argument("--out", default="data/benchmarks/results/row_invariance.json")
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    res = {}
    for t in a.types:
        t0 = time.time()
        try:
            model = build(t, a.experts)
            rng = random.Random(0)
            res[t] = dict(arch=type(model).__name__, attn=model.config._attn_implementation,
                          experts=getattr(model.config, "_experts_implementation", None),
                          runs=[probe(model, c, (0, 37, 130), a.trials, rng) for c in (16, 64)])
        except Exception as e:
            res[t] = dict(error=f"{type(e).__name__}: {str(e)[:200]}", tb=traceback.format_exc()[-600:])
        r = res[t]
        print(t, r.get("arch"), r.get("error") or [(x["chunk"], x["mismatches"], x["trials"], x["repeat_identical"]) for x in r["runs"]],
              f"{time.time() - t0:.1f}s", flush=True)
    Path(a.out).write_text(json.dumps(dict(torch=torch.__version__, threads=a.threads, experts=a.experts, results=res), indent=1))


if __name__ == "__main__":
    main()
