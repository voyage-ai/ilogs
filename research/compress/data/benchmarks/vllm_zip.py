"""Parallel-forward zip on GPU (ilogs/engine/vllm_coder.py): size, zip and unzip wall time and round trip with vLLM.

Run inside the vLLM 0.31 container (slurm_scripts/il01_vllm_zip.sbatch):
  python data/benchmarks/vllm_zip.py --model PATH --name qwen3-0.6b [--segment 8192] [--sets loghub-10k swe_chat-sessions ...] [--force]
Sets are the per-dataset set ids of data/benchmarks/datasets.py (default: the three 10k sets and loghub-full; also swe_chat-sessions,
pairlogs-sessions). Each set is written to its own file, data/benchmarks/results/vllm_zip/{name}_seg{segment}/<set>.json, and a set
whose file exists is skipped (--force reruns it), so adding or dropping a dataset never reruns the others.
For each set: every file alone (zip, then unzip), then all files of that set (one dataset) in one batch. Wall times exclude model
load and include tokenization, the vLLM calls and the arithmetic coding. One repeat (the runs take seconds) after a warm-up.
"""
import argparse, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
from datasets import SETS_10K, texts  # noqa: E402

DEFAULT = SETS_10K + ["loghub-full"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--segment", type=int, default=8192); ap.add_argument("--budget", type=int, default=8192)
    ap.add_argument("--sets", nargs="+", default=DEFAULT); ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "data/benchmarks/results/vllm_zip"))
    a = ap.parse_args()
    import torch
    from ilogs.engine.vllm_coder import VllmCoder
    t = time.time()
    coder = VllmCoder(a.model, segment=a.segment, budget=a.budget)
    load_s = time.time() - t

    # warm-up and a tiny round trip (also covers an empty text and a one-token text)
    warm = ["", "a", "Dec 10 06:55:46 LabSZ sshd[24200]: Invalid user webmaster from 173.234.31.186\n" * 20]
    assert coder.decompress_many(coder.compress_many(warm)) == warm

    outdir = Path(a.out) / f"{a.name}_seg{a.segment}"; outdir.mkdir(parents=True, exist_ok=True)
    for sname in a.sets:
        fn = outdir / f"{sname}.json"
        if fn.exists() and not a.force:
            print("skip", sname, "(", fn, "exists; --force reruns it)", flush=True); continue
        texts_ = {f: b.decode("utf-8", "ignore") for f, b in texts(sname).items()}
        res = dict(model=a.model, name=a.name, data=sname, config=coder.config, load_s=load_s, slurm_job=os.environ.get("SLURM_JOB_ID"))
        rows = []
        for f, text in texts_.items():
            try:
                ntok = len(coder.encode_text(text))
            except ValueError as e:  # text that does not survive tokenization: recorded, not coded
                rows.append(dict(file=f, bytes=len(text.encode()), error=str(e), roundtrip=False)); print(sname, rows[-1], flush=True)
                continue
            torch.cuda.synchronize(); t = time.time(); blob = coder.compress_many([text])[0]; zs = time.time() - t
            t = time.time(); back = coder.decompress_many([blob])[0]; us = time.time() - t
            rows.append(dict(file=f, bytes=len(text.encode()), tokens=ntok, zipped=len(blob), zip_s=zs, unzip_s=us,
                             roundtrip=back == text, bits_per_byte=8 * len(blob) / max(1, len(text.encode()))))
            print(sname, rows[-1], flush=True)
        names = [r["file"] for r in rows if "error" not in r]
        t = time.time(); blobs = coder.compress_many([texts_[f] for f in names]); zs = time.time() - t
        t = time.time(); backs = coder.decompress_many(blobs); us = time.time() - t
        ok = [r for r in rows if "error" not in r]
        batch = dict(files=len(names), bytes=sum(r["bytes"] for r in ok), tokens=sum(r["tokens"] for r in ok),
                     zipped=sum(map(len, blobs)), zip_s=zs, unzip_s=us,
                     roundtrip=all(b == texts_[f] for b, f in zip(backs, names)))
        batch.update(zip_tok_per_s=batch["tokens"] / zs, unzip_tok_per_s=batch["tokens"] / us)
        print(sname, "batch", batch, flush=True)
        res.update(files=rows, batch=batch)
        fn.write_text(json.dumps(res, indent=1))
        print("wrote", fn, flush=True)


if __name__ == "__main__":
    main()
