"""Attention-sink ablation (StreamingLLM, arXiv 2309.17453) for the ilogs codec on long inputs.

When the context window fills, the codec rebuilds it from the last keep - 1 tokens (ilogs/cpu/prefill.py). With sink=S it keeps
the first S fed tokens (start token and the beginning of the session) plus the last keep - 1 - S. This script compresses
PairLogsLong (data/benchmarks/datasets.py: the two longest PairLogs sessions of each of OpenCode, Claude Code and Codex) cut to
the first 100 KB and 1 MB, with SmolLM2-135M on CPU (fp32, parallel_zip: one forward per context window), for one
(window, sink) config per run. Zip is timed for every file; unzip (the ordinary sequential decode, about 36 tokens / s on 8
threads) is run on the --unzip files of the 100k cut only, as the round-trip check and timing; a 1 MB unzip would take about
3 h per file and is not run.

One result file per set and config: data/benchmarks/results/sink/<set>__w<window>_s<sink>.json, saved after each file, so a
requeued job resumes and finished configs are skipped (--force reruns).
Run: .venv/bin/python data/benchmarks/sink_ablation.py --window 2048 --sink 4 [--sets pairlogs_long-100k pairlogs_long-1m]
"""
import argparse, json, os, platform, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data/benchmarks"))
from datasets import texts  # noqa: E402

REPO = "HuggingFaceTB/SmolLM2-135M"
OUT = ROOT / "data/benchmarks/results/sink"
SETS = ["pairlogs_long-100k", "pairlogs_long-1m"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=8192); ap.add_argument("--keep", type=int, default=None)
    ap.add_argument("--sink", type=int, default=0); ap.add_argument("--sets", nargs="+", default=SETS)
    ap.add_argument("--unzip", type=int, default=1, help="unzip the first N files of each 100k set")
    ap.add_argument("--threads", type=int, default=8); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    keep = a.keep or 3 * a.window // 4
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from ilogs import ArithmeticCoder
    torch.set_num_threads(a.threads)
    t = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.float32).eval()
    tok = AutoTokenizer.from_pretrained(REPO)
    coder = ArithmeticCoder(model, tok, window=a.window, keep=keep, sink=a.sink, parallel_zip=True)
    load_s = time.perf_counter() - t
    coder.compress("warm-up " * 50)
    OUT.mkdir(parents=True, exist_ok=True)
    for s in a.sets:
        out = OUT / f"{s}__w{a.window}_s{a.sink}.json"
        res = json.loads(out.read_text()) if out.exists() and not a.force else {}
        if res.get("done"):
            print("skip", out.name, flush=True); continue
        res.update(model=REPO, set=s, window=a.window, keep=keep, sink=a.sink, threads=a.threads, load_s=load_s,
                   cpu=platform.processor() or platform.machine(), host=platform.node(),
                   slurm_jobs=sorted(set(res.get("slurm_jobs", [])) | {os.environ.get("SLURM_JOB_ID", "local")}))
        res.setdefault("files", {})
        for i, (name, raw) in enumerate(texts(s).items()):
            if name in res["files"]:
                continue
            text = raw.decode("utf-8")
            n_tok = len(tok(text, add_special_tokens=False)["input_ids"])
            t = time.perf_counter(); blob = coder.compress(text); zs = time.perf_counter() - t
            r = dict(bytes=len(raw), tokens=n_tok, zipped=len(blob), ratio=len(raw) / len(blob), zip_s=zs)
            if s.endswith("-100k") and i < a.unzip:
                t = time.perf_counter(); back = coder.decompress(blob); r["unzip_s"] = time.perf_counter() - t
                r["roundtrip"] = back == text
            res["files"][name] = r
            out.write_text(json.dumps(res, indent=1))
            print(time.strftime("%H:%M:%S"), out.name, name, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
        f = res["files"].values()
        res.update(done=True, bytes=sum(x["bytes"] for x in f), zipped=sum(x["zipped"] for x in f))
        res["ratio"] = res["bytes"] / res["zipped"]
        out.write_text(json.dumps(res, indent=1))
        print("wrote", out.name, "ratio", round(res["ratio"], 3), flush=True)


if __name__ == "__main__":
    main()
