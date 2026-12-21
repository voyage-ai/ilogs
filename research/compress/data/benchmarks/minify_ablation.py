"""JSON minify ablation: does removing the JSON formatting of the stored chat logs before compression help?

The stored chat JSONL (data/{swe_chat,pairlogs}/convert.py) is written with the json.dumps defaults (", " and ": "
separators). datasets.minify() rewrites every line with compact separators and datasets.unminify() restores the stored bytes
exactly, so "minify, then compress" is a lossless pipeline. Nested JSON inside string fields (tool arguments) was checked too and
is under 0.1% of the bytes, so only the outer lines are minified.

For each chat session set (swe_chat-sessions, pairlogs-sessions) and its minified twin (*_min-sessions), per file: the input
size, the classical compressors' sizes and zip / unzip times (in process, median of 5; zstd -19 through the python binding),
the minify / unminify times, and the byte-exact restore check unminify(minify(x)) == x. ilogs (Qwen3-0.6B on one H100) comes
from the vLLM coder run of the same sets, data/benchmarks/results/vllm_zip/qwen3-0.6b_seg8192/<set>.json.
One result file per set: data/benchmarks/results/minify/<set>.json (existing ones are skipped; --force reruns).
Run: .venv/bin/python data/benchmarks/minify_ablation.py
"""
import argparse, gzip, json, lzma, os, platform, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from datasets import MINIFIED, minify, split, texts, unminify  # noqa: E402

OUT = Path(__file__).resolve().parent / "results/minify"
SETS = ["swe_chat-sessions", "swe_chat_min-sessions", "pairlogs-sessions", "pairlogs_min-sessions"]


def timed(fn, reps=5):
    ts, out = [], None
    for _ in range(reps):
        t = time.perf_counter(); out = fn(); ts.append(time.perf_counter() - t)
    return out, statistics.median(ts)


def methods():
    import brotli, pyppmd, zstandard
    zc, zd = zstandard.ZstdCompressor(level=19, write_checksum=False), zstandard.ZstdDecompressor()
    return {"gzip -9": (lambda x: gzip.compress(x, 9, mtime=0), gzip.decompress),
            "xz -9e": (lambda x: lzma.compress(x, preset=9 | lzma.PRESET_EXTREME), lzma.decompress),
            "brotli -q11": (lambda x: brotli.compress(x, quality=11, lgwin=24), brotli.decompress),
            "zstd -19": (zc.compress, zd.decompress),
            "PPMd o32": (lambda x: pyppmd.compress(x, max_order=32, mem_size=192 << 20),
                         lambda x: pyppmd.decompress(x, max_order=32, mem_size=192 << 20))}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sets", nargs="+", default=SETS); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    M = methods()
    for s in a.sets:
        out = OUT / f"{s}.json"
        if out.exists() and not a.force:
            print("skip", s); continue
        minified = split(s)[0] in MINIFIED
        rows = []
        for name, raw in texts(s).items():
            r = {"file": name, "bytes": len(raw)}
            if minified:  # raw is already minify(stored); time both directions and check the exact restore
                stored = texts(s.replace("_min-", "-"))[name]
                _, r["minify_s"] = timed(lambda: minify(stored))
                back, r["unminify_s"] = timed(lambda: unminify(raw))
                r["restored"] = back == stored
            for m, (c, d) in M.items():
                z, tz = timed(lambda: c(raw)); b, tu = timed(lambda: d(z))
                r[m] = {"bytes": len(z), "zip_s": tz, "unzip_s": tu, "roundtrip": b == raw}
            rows.append(r)
        res = {"data": s, "minified": minified, "host": platform.node(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
               "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rows": rows}
        out.write_text(json.dumps(res, indent=1))
        bad = [r["file"] for r in rows if not r.get("restored", True) or not all(r[m]["roundtrip"] for m in M)]
        print("wrote", out.name, "bytes", sum(r["bytes"] for r in rows),
              {m: sum(r[m]["bytes"] for r in rows) for m in M}, "failures:", bad, flush=True)


if __name__ == "__main__":
    main()
