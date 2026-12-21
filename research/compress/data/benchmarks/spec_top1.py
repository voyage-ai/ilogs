"""Per-token top-1 agreement of the GPU model with the true text, for the speculative unzip simulation (spec_sim.py).

With teacher forcing, a draft model's accepted run is the number of consecutive positions where its top-1 equals the true
token (while it is right, its context is the true text). So the target model's own top-1 agreement bounds what a
model-based draft (EAGLE-style heads, which approach the target's top-1) can accept, and mixes with the n-gram drafts.
Segments as in ilogs/engine/vllm_coder.py: prompt [start] + segment, one prefill each (prompt_logprobs=1), all in one batch.
Writes, per set, /data20/chandan.singh/cache/ilogs_spec/top1__<set>__<model>.npz (per segment: correct bits and top-1
probabilities) and data/benchmarks/results/spec_sim/top1__<set>__<model>.json (agreement rate, mean run length).
Run in the vLLM 0.31 container (slurm_scripts/il01_vllm_long.sbatch with SCRIPT=spec_top1.py):
  python data/benchmarks/spec_top1.py --model PATH --segment 8192 [--quantization fp8] [--set pairlogs_long-1m] [--inputs 2]
"""
import argparse, json, math, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data/benchmarks"))
OUT = ROOT / "data/benchmarks/results/spec_sim"
CACHE = Path("/data20/chandan.singh/cache/ilogs_spec")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--segment", type=int, default=8192)
    ap.add_argument("--quantization", default=None); ap.add_argument("--set", default="pairlogs_long-1m")
    ap.add_argument("--inputs", type=int, default=2)
    a, _ = ap.parse_known_args()
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from spec_sim import load_texts
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    llm = LLM(model=a.model, enable_prefix_caching=False, max_model_len=a.segment + 2, max_num_batched_tokens=16384,
              gpu_memory_utilization=0.7, seed=0, **({"quantization": a.quantization} if a.quantization else {}))
    tok = llm.get_tokenizer()
    start = tok.convert_tokens_to_ids("<|endoftext|>")
    T_all = load_texts(a.set); T = dict(list(T_all.items())[:a.inputs or None])
    tag = a.set + (f"_first{a.inputs}" if a.inputs and a.inputs < len(T_all) else "")
    segs = []
    for v in T.values():
        ids = tok.encode(v, add_special_tokens=False)
        segs += [ids[s:s + a.segment] for s in range(0, len(ids), a.segment)]
    t0 = time.time()
    outs = llm.generate([TokensPrompt(prompt_token_ids=[start] + s) for s in segs],
                        SamplingParams(max_tokens=1, prompt_logprobs=1, temperature=0))
    secs = time.time() - t0
    correct, probs = [], []
    for s, o in zip(segs, outs):
        c, pr = np.zeros(len(s), bool), np.zeros(len(s), np.float32)
        for j, d in enumerate(o.prompt_logprobs[1:]):  # entry p predicts prompt token p (entry 0 is None)
            top = min(d.items(), key=lambda kv: kv[1].rank)  # rank-1 entry (the true token's entry is also present)
            c[j] = top[0] == s[j]; pr[j] = math.exp(top[1].logprob)
        correct.append(c); probs.append(pr)
    name = Path(a.model).parents[1].name.split("--", 2)[-1] if "snapshots" in a.model else Path(a.model).name
    name += f"@{a.quantization}" if a.quantization else ""
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE / f"top1__{tag}__{name}.npz", **{f"c{i}": c for i, c in enumerate(correct)},
                        **{f"p{i}": p for i, p in enumerate(probs)})
    allc = np.concatenate(correct)
    runs = np.diff(np.flatnonzero(np.concatenate([[True], ~allc, [True]]))) - 1  # lengths of correct runs between misses
    res = dict(set=tag, model=name, segment=a.segment, segments=len(segs), tokens=int(allc.size), top1=float(allc.mean()),
               mean_run=float(runs.mean()), prefill_s=secs, slurm_job=os.environ.get("SLURM_JOB_ID"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"top1__{tag}__{name}.json").write_text(json.dumps(res, indent=1))
    print("wrote", res, flush=True)


if __name__ == "__main__":
    main()
