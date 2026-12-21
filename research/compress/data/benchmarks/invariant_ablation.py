"""Which ops break prefill == decode: patch everything with ilogs.cpu.invariant except one group, then count the rows of
an N-token prefill that are bitwise equal to the one-token decode logits (and the max |diff|). Also stock (nothing
patched) and all patched. Writes --out (data/benchmarks/results/invariant_ablation.json).
Usage: .venv/bin/python data/benchmarks/invariant_ablation.py --threads 4 --tokens 256
"""
import argparse, json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ilogs.cpu.invariant import PATCHES, make_shape_invariant

ROOT = Path(__file__).resolve().parents[2]
MODELS = ["openai-community/gpt2", "HuggingFaceTB/SmolLM2-135M", "Qwen/Qwen3-0.6B", "Qwen/Qwen3.5-0.8B"]


def check(repo, ids, skip):
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).eval()
    counts = make_shape_invariant(model, skip=skip) if skip is not None else {}
    with torch.inference_mode():
        full = model(input_ids=torch.tensor([ids]), use_cache=True).logits[0]
        cache, rows = None, []
        for t in ids:
            out = model(input_ids=torch.tensor([[t]]), cache=cache, use_cache=True)
            cache, _ = out.past_key_values, rows.append(out.logits[0, -1])
    inc = torch.stack(rows)
    return {"patched": counts, "rows_equal": int((full == inc).all(-1).sum()), "rows": len(ids),
            "max_abs_diff": (full - inc).abs().max().item()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "data/benchmarks/results/invariant_ablation.json"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = {"script": "data/benchmarks/invariant_ablation.py", "threads": a.threads, "tokens": a.tokens, "models": {}}
    for repo in a.models:
        ids = AutoTokenizer.from_pretrained(repo)(open(ROOT / "data/sample_texts/Apache_2k.log").read())["input_ids"]
        ids = ids[: a.tokens]
        res = {"stock": check(repo, ids, None), "all_patched": check(repo, ids, ())}
        for group in PATCHES:
            if group != "attention" and not res["all_patched"]["patched"].get(group):
                continue  # the model has no module of this kind
            r = res[f"all_but_{group}"] = check(repo, ids, (group,))
            print(repo, group, r, flush=True)
        out["models"][repo] = res
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
