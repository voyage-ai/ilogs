"""Long-context benchmark on GPU (report 01 Sec. 1, Table 1): Qwen3-0.6B with the vLLM coder (ilogs/engine/vllm_coder.py) on the two
parts of data/benchmarks/long_bench.py (enwik8 slices, PairLogsLong cut to whole lines), sweeping the segment length.

Each input is cut into independent segments of at most --segment tokens, and every segment of every input of a part is zipped in
one vLLM batch and unzipped in one batch, so shorter segments give more parallel sequences (a fuller GPU) at the cost of more cold
starts (each segment is coded with only its own earlier tokens as context). Engine: batch-invariant mode, prefix caching off,
--budget tokens per step, --max-seqs sequences at once; the config is part of the format (fingerprint in the header).
Per part: ratio per input (original bytes / compressed bytes), zip and unzip wall time of the whole batch (tokenization, vLLM calls
and arithmetic coding; model load excluded; one run after a warm-up), tokens/s, MFU (2 x 0.6e9 FLOPs per token against 989
TFLOP/s bf16) and the round trip of every input.
--minify: code ilogs_research.minify.minify_exact(input) (lossless JSONL minification, part of ilogs-*-v1).
--spec k: speculative unzip with n-gram drafts (ilogs/engine/vllm_coder.py _NgramDrafter); --inputs N: first N inputs.
--prime K: each input's first K tokens are coded first and are the uncoded context of all its other segments (unzip in two
batches: primers, then the rest).
One result file per part, segment length, primer and model: data/benchmarks/results/vllm_long/<part>__seg<segment>[_prime<K>][__<model>].json
(no model suffix for Qwen3-0.6B; --quantization fp8 adds @fp8 to the model)
(--force reruns); --size 1m: the 1 MB inputs, in results/vllm_long_1m/.
Run inside the vLLM 0.31 container (slurm_scripts/il01_vllm_long.sbatch):
  python data/benchmarks/vllm_long_bench.py --model PATH --segment 2048 [--budget 16384] [--max-seqs 1024]
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
from long_bench import PARTS, SIZES, inputs  # noqa: E402
from ilogs_research.minify import minify_exact, unminify  # noqa: E402
# engine_bench.py: vllm_long_bench.py with ilogs/engine_coder.EngineCoder (no vLLM; v8 work). Same inputs, timing and
# result format; file names end in @eng. --slots: KV slots (concurrent segments), --kv-gb: KV cache budget.

OUT = ROOT / "data/benchmarks/results/vllm_long"
OUTS = {"100k": OUT, "1m": ROOT / "data/benchmarks/results/vllm_long_1m"}  # --size: input length (long_bench.SIZES)
FLOPS_PER_TOKEN, PEAK = 2 * 0.6e9, 989e12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--segment", type=int, required=True)
    ap.add_argument("--budget", type=int, default=16384); ap.add_argument("--max-seqs", type=int, default=1024)
    ap.add_argument("--parts", nargs="+", default=list(PARTS)); ap.add_argument("--force", action="store_true")
    ap.add_argument("--prime", type=int, default=0, help="primer tokens per input (VllmCoder prime=K)")
    ap.add_argument("--out", default=None, help="results directory (default by --size; profiling runs: results/vllm_long_profile)")
    ap.add_argument("--size", choices=SIZES, default="100k", help="input length: 100k (default) or 1m (10x)")
    ap.add_argument("--spec", type=int, default=0, help="speculative unzip: n-gram drafts of up to k tokens (VllmCoder spec=k)")
    ap.add_argument("--spec-scope", default="batch", choices=["batch", "local"])
    ap.add_argument("--inputs", type=int, default=0, help="first N inputs of each part (0: all); file names get _first<N>")
    ap.add_argument("--gpu-mem", type=float, default=0.7, help="vLLM gpu_memory_utilization (KV headroom; not in the format)")
    ap.add_argument("--opts", default="{}", help="extra VllmCoder options as JSON (v2 experiments, e.g. '{\"zip_bounds\": \"twosum\"}')")
    ap.add_argument("--tag", default="", help="suffix of the result file name (variants of one experiment)")
    ap.add_argument("--no-unzip", action="store_true", help="zip only, write no result file (ILOGS_DUMP_BITS runs)")
    ap.add_argument("--minify", action="store_true", help="code ilogs_research.minify.minify_exact(input) (ilogs-*-v1); file tag _min")
    ap.add_argument("--quantization", default=None, help="unused (bf16 weights)")
    ap.add_argument("--slots", type=int, default=4096); ap.add_argument("--kv-gb", type=float, default=40.0)
    a = ap.parse_args()
    a.out = str(ROOT / a.out) if a.out else str(OUTS[a.size])  # a relative --out is under the repo root, not the cwd
    import torch
    from ilogs.engine import vllm_coder
    from ilogs.engine.coder import EngineCoder
    t = time.time()
    coder = EngineCoder(a.model, segment=a.segment, slots=a.slots, kv_gb=a.kv_gb, spec=a.spec, **json.loads(a.opts))
    load_s = time.time() - t
    warm = ["", "a", "Dec 10 06:55:46 LabSZ sshd[24200]: Invalid user webmaster from 173.234.31.186\n" * 20]
    assert coder.decompress_many(coder.compress_many(warm)) == warm
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for part in a.parts:
        name = os.path.basename(os.path.normpath(a.model))  # model directory name; snapshot paths: the repo dir two levels up
        name = Path(a.model).parents[1].name.split("--", 2)[-1] if name and len(name) == 40 and "snapshots" in a.model else name
        name += "@eng"
        tag = "" if name in ("Qwen3-0.6B", "") else f"__{name}"  # Qwen3-0.6B (the default) keeps the plain file names
        stag = (f"_spec{a.spec}{a.spec_scope}" if a.spec else "") + ("_min" if a.minify else "") + (f"_{a.tag}" if a.tag else "")
        ptag = f"{part}_{a.size}_first{a.inputs}" if a.inputs else part  # subsets: the size in the name
        fn = out / f"{ptag}__seg{a.segment}{f'_prime{a.prime}' if a.prime else ''}{stag}{tag}.json"
        if fn.exists() and not a.force:
            print("skip", fn.name, flush=True); continue
        raw = dict(list(inputs(part, a.size).items())[:a.inputs or None])
        coded = {k: minify_exact(v) if a.minify else (v, False) for k, v in raw.items()}
        x = {k: c.decode("utf-8") for k, (c, _) in coded.items()}
        names = list(x)
        ids = [coder.encode_text(x[k]) for k in names]
        toks = [len(t) for t in ids]
        os.environ["ILOGS_TRACE_TAG"] = fn.stem.split("__Qwen")[0]  # ilogs/engine/step_trace.py output names (ILOGS_TRACE runs)
        vllm_coder.PROF.clear()
        torch.cuda.synchronize(); t = time.time(); blobs = coder.compress_many([x[k] for k in names]); zs = time.time() - t
        if a.no_unzip:  # zip only (ratio sweeps, ILOGS_DUMP_BITS runs): unzip fields and round trip are None
            backs, us = [None] * len(names), None
        else:
            torch.cuda.synchronize(); t = time.time(); backs = coder.decompress_many(blobs); us = time.time() - t
        n = sum(toks)
        files = {k: dict(bytes=len(raw[k]), coded_bytes=len(x[k].encode()), minified=coded[k][1], tokens=nt,
                         sha256=hashlib.sha256(b).hexdigest(),
                         segments=coder.seg_counts[names.index(k)] if getattr(coder, "seg_counts", None) else len(coder._segments(t)), zipped=len(b), ratio=len(raw[k]) / len(b),
                         roundtrip=None if bk is None else bk == x[k] and (unminify(bk.encode()) if coded[k][1] else bk.encode()) == raw[k])
                 for k, nt, t, b, bk in zip(names, toks, ids, blobs, backs)}
        prof = dict(vllm_coder.PROF) if vllm_coder.PROFILE else None
        res = dict(profile=prof, minify=a.minify, gpu_mem=a.gpu_mem, opts=json.loads(a.opts), tag=a.tag, spec=a.spec, spec_scope=a.spec_scope if a.spec else None,
                   spec_stats=getattr(coder, "spec_stats", None), dedup_stats=getattr(coder, "dedup_stats", None), hoist_stats=getattr(coder, "hoist_stats", None), n3_stats=getattr(coder, "n3_stats", None), inputs_used=list(x), part=part, set=SIZES[a.size][part], size=a.size, model=a.model, segment=a.segment, prime=a.prime, config=coder.config, load_s=load_s,
                   slurm_job=os.environ.get("SLURM_JOB_ID"), files=files,
                   batch=dict(inputs=len(names), tokens=n, segments=sum(f["segments"] for f in files.values()), zip_s=zs, unzip_s=us,
                              zip_tok_per_s=n / zs, unzip_tok_per_s=n / us if us else None, zip_mfu=n / zs * FLOPS_PER_TOKEN / PEAK,
                              unzip_mfu=n / us * FLOPS_PER_TOKEN / PEAK if us else None, roundtrip=None if us is None else all(f["roundtrip"] for f in files.values())))
        res["engine_stats"] = dict(coder.stats)
        fn.write_text(json.dumps(res, indent=1))
        print("wrote", fn.name, res["batch"], flush=True)


if __name__ == "__main__":
    main()
