"""Which small LMs work with the GPU coder (ilogs/engine/vllm_coder.py: vLLM 0.31, VLLM_BATCH_INVARIANT=1, one H100)?

For each model, in a fresh process (one engine per process): start the engine, run a warm-up round trip, then for each dataset
set of data/benchmarks/datasets.py (default: the three 10k sets of report 01 Table 5) zip all its files in one batch, unzip them,
and record whether every file round-trips, the zipped size and the zip / unzip wall time (model load excluded). A model "works"
on a set when every file round-trips; otherwise the error (engine refusal, missing weights, tokenizer that does not round-trip,
decode mismatch) is recorded.

Results: one file per model, data/benchmarks/results/vllm_models/<org>--<name>.json, with model-level fields (engine, warm-up)
and one entry per set under "sets". Sets already in the file are skipped (--force reruns them), and a model whose engine or
warm-up failed is skipped, so adding a dataset runs only that dataset.

Run inside the vLLM 0.31 container (slurm_scripts/il01_vllm_models.sbatch):
  python data/benchmarks/vllm_models.py [--sets loghub-10k ...] [--force] Qwen/Qwen3-0.6B HuggingFaceTB/SmolLM2-135M ...
A model "repo@fp8" loads the bf16 weights quantized by vLLM (quantization="fp8"; the result file keeps the suffix).
"""
import argparse, json, os, subprocess, sys, time, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data/benchmarks"))
from datasets import SETS_10K, texts  # noqa: E402

OUT = ROOT / "data/benchmarks/results/vllm_models"
TIMEOUT = 1800


def path(repo):
    return OUT / (repo.replace("/", "--") + ".json")  # repo@fp8 (online quantization) -> Qwen--Qwen3-0.6B-Base@fp8.json


def err(e):
    return f"{type(e).__name__}: {str(e).strip().splitlines()[-1][:300] if str(e).strip() else ''}"


def one(repo, sets):
    """Run one model on the given sets; print one JSON line prefixed with RESULT."""
    job = os.environ.get("SLURM_JOB_ID")
    res = dict(model=repo, slurm_job=job, sets={})
    repo, _, quant = repo.partition("@")  # "repo@fp8": vLLM quantizes the bf16 weights when loading (quantization="fp8")
    kw = dict(quantization=quant) if quant else {}
    try:
        import torch
        from transformers import AutoConfig
        from ilogs.engine.vllm_coder import VllmCoder
        cfg = AutoConfig.from_pretrained(repo)
        ctx = getattr(cfg, "max_position_embeddings", None) or getattr(cfg, "n_positions", None) or 8194
        res.update(arch=(cfg.architectures or ["?"])[0], model_type=cfg.model_type)
        segment = min(8192, ctx - 2)
        t = time.time()
        res["stage"] = "engine"
        coder = VllmCoder(repo, segment=segment, budget=8192, **kw)
        res.update(segment=segment, load_s=time.time() - t, config=coder.config, stage="warm-up round trip")
        warm = ["", "a", "Dec 10 06:55:46 LabSZ sshd[24200]: Invalid user webmaster from 173.234.31.186\n" * 20]
        if coder.decompress_many(coder.compress_many(warm)) != warm:
            raise RuntimeError("warm-up round trip mismatch")
        res["stage"] = "ready"
    except BaseException as e:  # model-level failure: recorded, not raised
        res.update(works=False, error=err(e), trace=traceback.format_exc()[-3000:])
        print("RESULT " + json.dumps(res), flush=True)
        return
    for s in sets:
        r = dict(slurm_job=job, stage="tokenize")
        try:
            tx = {f: b.decode("utf-8", "ignore") for f, b in texts(s).items()}
            toks = {f: len(coder.encode_text(x)) for f, x in tx.items()}
            names = list(tx)
            r["stage"] = "zip"
            torch.cuda.synchronize(); t = time.time(); blobs = coder.compress_many([tx[f] for f in names]); zs = time.time() - t
            r["stage"] = "unzip"
            t = time.time(); backs = coder.decompress_many(blobs); us = time.time() - t
            files = {f: dict(bytes=len(tx[f].encode()), tokens=toks[f], zipped=len(b), roundtrip=x == tx[f])
                     for f, b, x in zip(names, blobs, backs)}
            ok = all(v["roundtrip"] for v in files.values())
            r.update(stage="done", works=ok, files=files, zipped=sum(map(len, blobs)), bytes=sum(v["bytes"] for v in files.values()),
                     tokens=sum(toks.values()), zip_s=zs, unzip_s=us)
            if not ok:
                r["error"] = "round trip mismatch on " + ", ".join(f for f, v in files.items() if not v["roundtrip"])
        except BaseException as e:
            r.update(works=False, error=err(e), trace=traceback.format_exc()[-3000:])
        res["sets"][s] = r
        print(s, {k: v for k, v in r.items() if k not in ("trace", "files")}, flush=True)
    res["works"] = all(r["works"] for r in res["sets"].values())
    print("RESULT " + json.dumps(res), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+"); ap.add_argument("--sets", nargs="+", default=SETS_10K)
    ap.add_argument("--force", action="store_true", help="rerun sets (and failed models) already recorded")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for repo in a.models:
        old = json.loads(path(repo).read_text()) if path(repo).exists() else {}
        if old.get("error") and not a.force:  # engine or warm-up failed: model-level, independent of the data
            print(f"== {repo}: skip (failed earlier: {old['error'][:80]})", flush=True); continue
        todo = [s for s in a.sets if a.force or s not in old.get("sets", {})]
        if not todo:
            print(f"== {repo}: all sets done", flush=True); continue
        print(f"== {repo} {todo} {time.strftime('%H:%M:%S')}", flush=True)
        try:
            p = subprocess.run([sys.executable, __file__, "--one", repo, *todo], capture_output=True, text=True, timeout=TIMEOUT)
            print(p.stdout[-4000:], flush=True)
            line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
            r = json.loads(line[-1][7:]) if line else dict(model=repo, works=False, sets={},
                                                            error="process died: " + (p.stderr.strip().splitlines() or ["?"])[-1][:300],
                                                            trace=p.stderr[-3000:])
        except subprocess.TimeoutExpired:
            r = dict(model=repo, works=False, sets={}, error=f"timeout after {TIMEOUT} s")
        merged = {**{k: v for k, v in old.items() if k != "sets"}, **{k: v for k, v in r.items() if k != "sets"},
                  "sets": {**old.get("sets", {}), **r.get("sets", {})}}
        if not r.get("error"):
            merged.pop("error", None); merged.pop("trace", None)
        merged["works"] = not merged.get("error") and all(x["works"] for x in merged["sets"].values())
        path(repo).write_text(json.dumps(merged, indent=1))
        print("wrote", path(repo), "works:", merged["works"], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--one":
        one(sys.argv[2], sys.argv[3:])
    else:
        main()
