"""Diagnostic for report 01 Table 1: what one vLLM decode step of Qwen3-0.6B costs with and without batch-invariant mode,
with no ilogs coder attached. Greedy decoding of --seqs sequences of --tokens tokens each from the start token (the unzip
workload of 512-token segments: 414 segments for enwik8), ignore_eos, same engine settings as vllm_long_bench.py.
Also used (report 01b Sec. 1) to test whether a step's cost grows with the context attended: same --seqs at several --tokens,
optionally with --kv-dtype fp8. Writes data/benchmarks/results/vllm_step_cost/bi<0|1>_seqs<N>_tok<T>[_kv<dtype>].json. Run in the vLLM container with
VLLM_BATCH_INVARIANT=0 or 1 (slurm_scripts/il01_vllm_long.sbatch with SCRIPT=vllm_step_cost.py BI=0|1).
"""
import argparse, json, os, sys, time

import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/benchmarks/results/vllm_step_cost"


def _processor(mode):
    """A logits processor shaped like ilogs' unzip processor (ilogs/engine/vllm_coder.py _force_processor) without the coder."""
    import torch
    from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsProcessor

    class Probe(LogitsProcessor):
        def __init__(self, vllm_config, req_states):
            self.slots = set()
            self.pin = torch.empty(4096, dtype=torch.int64, pin_memory=True)
            self.out = [torch.empty(4096, dtype=torch.int64, pin_memory=True) for _ in range(2)]
            self.ev, self.k, self.got = None, 0, 0

        def add_request(self, req_idx, sampling_params):
            if (sampling_params.extra_args or {}).get("probe"):
                self.slots.add(req_idx); return True
            self.slots.discard(req_idx); return False

        def apply(self, logits, ctx):
            rows = [r for r, s in enumerate(ctx.idx_mapping_np) if int(s) in self.slots]
            if not rows or mode == "noop":
                return logits
            if mode in ("gpuonly", "gpuval"):  # no host-built index: every row is a probe row here
                idx = torch.arange(len(rows), device=logits.device)
            elif mode in ("pinned", "deferred"):
                n = len(rows)
                self.pin[:n] = torch.from_numpy(np.asarray(rows, dtype=np.int64))
                idx = self.pin[:n].to(logits.device, non_blocking=True)
            else:
                idx = torch.tensor(rows, device=logits.device)
            tok = logits[idx].argmax(-1)
            if mode == "deferred":
                if self.ev is not None:  # the previous step's tokens, long since copied
                    self.ev.synchronize(); self.got += int(self.out[1 - self.k][0])
                self.out[self.k][:len(rows)].copy_(tok, non_blocking=True)
                self.ev = torch.cuda.Event(); self.ev.record(); self.k = 1 - self.k
            if mode == "sync":
                tok.cpu()  # the host waits for this step's logits, as the range decoder does
            if mode == "gpuval":  # the value as a GPU tensor: a Python scalar makes index_put_ copy it with a blocking H2D
                logits[idx, tok] = torch.full_like(tok, 0, dtype=logits.dtype).fill_(torch.finfo(logits.dtype).max)
            else:
                logits[idx, tok] = torch.finfo(logits.dtype).max
            return logits
    return Probe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--seqs", type=int, default=414)
    ap.add_argument("--tokens", type=int, default=512); ap.add_argument("--budget", type=int, default=16384)
    ap.add_argument("--max-seqs", type=int, default=1024); ap.add_argument("--gpu-mem", type=float, default=0.7)
    ap.add_argument("--quantization", default=None)
    ap.add_argument("--kv-dtype", default="auto", help="vLLM kv_cache_dtype (auto: bf16; fp8: half the KV bytes)")
    ap.add_argument("--proc", default="none", choices=["none", "noop", "gpuonly", "gpuval", "write", "sync", "pinned", "deferred"],
                    help="logits processor on every row: none; noop (registered, returns the logits untouched); gpuonly (write, with an on-device index); gpuval (gpuonly, with the written value a GPU tensor); write (set one logit per row on GPU); sync (write, plus copy "
                         "the row maxima to the host each step, as the coder's range decoder must); pinned (write, with the row "
                         "index sent from pinned memory without blocking); deferred (pinned, plus a non-blocking copy of the "
                         "tokens to pinned host memory that the host reads one step later)")
    ap.add_argument("--async-sched", type=int, default=-1, help="vLLM async_scheduling (-1: vLLM default)")
    a, _ = ap.parse_known_args()
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    extra = {}
    if a.proc != "none":
        extra["logits_processors"] = [_processor(a.proc)]
    if a.async_sched >= 0:
        extra["async_scheduling"] = bool(a.async_sched)
    llm = LLM(**extra, model=a.model, enable_prefix_caching=False, max_model_len=a.tokens + 2, max_num_batched_tokens=a.budget,
              gpu_memory_utilization=a.gpu_mem, seed=0, max_num_seqs=a.max_seqs,
              kv_cache_dtype=a.kv_dtype, quantization=a.quantization)
    start = llm.get_tokenizer().convert_tokens_to_ids("<|endoftext|>")
    sp = SamplingParams(max_tokens=a.tokens, temperature=0.0, ignore_eos=True, detokenize=False, extra_args={"probe": 1})
    llm.generate([TokensPrompt(prompt_token_ids=[start])] * 8, SamplingParams(max_tokens=16, ignore_eos=True), use_tqdm=False)
    t = time.time()
    outs = llm.generate([TokensPrompt(prompt_token_ids=[start, i % 1000 + 100]) for i in range(a.seqs)], sp, use_tqdm=False)
    s = time.time() - t
    n = sum(len(o.outputs[0].token_ids) for o in outs)
    bi = os.environ.get("VLLM_BATCH_INVARIANT", "0")
    res = dict(proc=a.proc, async_sched=a.async_sched, batch_invariant=bi, kv_dtype=a.kv_dtype, quantization=a.quantization, gpu_mem=a.gpu_mem, seqs=a.seqs, tokens=a.tokens, generated=n, seconds=s, tok_per_s=n / s,
               ms_per_step=1000 * s / a.tokens, slurm_job=os.environ.get("SLURM_JOB_ID"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"bi{bi}_seqs{a.seqs}_tok{a.tokens}{'' if a.kv_dtype == 'auto' else '_kv' + a.kv_dtype}"
     f"{'' if a.proc == 'none' else '_proc' + a.proc}{'' if a.async_sched < 0 else '_async' + str(a.async_sched)}.json").write_text(json.dumps(res, indent=1))
    print("wrote", res, flush=True)


if __name__ == "__main__":
    main()
