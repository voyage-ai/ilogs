"""Command-line neural / context-mixing baselines for report 01 Table 1 and the Loghub set: cmix, NNCP and ts_zip.

Tools (built or unpacked under /data20/chandan.singh/tools/<tool>/, each in its own directory; see results/<tool>/README.md):
  cmix    v21 (github.com/byronknoll/cmix, GPL-3.0), g++ 11 -Ofast -march=native, run with its English dictionary
          (cmix -c dictionary/english.dic in out). CPU, single-threaded; --workers inputs at once, one process each (as the
          paq8px rows of long_bench.py run_classical), so per-GB times divide the per-byte cost by the worker count.
  nncp    NNCP 2024-06-05 (bellard.org/nncp, "v3.3", MIT + binary LibNC), the readme's enwik8 setting:
          nncp --cuda --profile enwik8 --preprocess 4096,512 c in out; nncp --cuda d out back. One H100, one stream.
  ts_zip  ts_zip 2024-03-02 (bellard.org/ts_zip, RWKV 169M v4 q8, binary): ts_zip --cuda c in out; ts_zip --cuda d out back.
          One H100, one stream.
Variants (2026-12-13 audit, results/<tool>/README.md): cmix_nodict (cmix -c in out, no dictionary), nncp_opts (NNCP_OPTS env,
  e.g. "--profile lstm"), ts_zip_cpu with TSZ_THREADS=1 and --copies to fill the cores; --copies K runs every input K times at
  once (identical copies) so that per-GB times are measured with workers = inputs x K processes sharing the machine.
Sets: enwik8 / pairlogs: Table 1's 1 MB files (long_bench.inputs(part, "1m"): enwik8_long-1m, pairlogs_long-1m);
      loghub: t1_loghub, the 14 Loghub 2.0 systems at 384 KiB each (/data20/chandan.singh/data/loghub/t1, data/loghub/make_sets.py).
Per input: zip and unzip are each one process run, timed by wall clock (process start, model / dictionary load included);
the round trip is checked byte for byte. load_s is the same commands on a one-line input (the first line of the first file),
so per byte = (sum of times - inputs x load_s) / bytes, and per GB = load_s + per byte x 1e9 / workers (one load per GB).
Ratio = input bytes / archive bytes; ratio_gm is the geometric mean over inputs, ratio_pooled = all bytes / all archive bytes.
Archives are kept under /data20/chandan.singh/runs/bellard/<tool>/<set>/ (for the cross-machine decode check, --decode-only).
Run: .venv/bin/python data/benchmarks/bellard_bench.py --tool cmix --set enwik8 --workers 8
     [--files N] [--max-bytes N] [--tag smoke]  (--decode-only: decode another job's archives on this machine, writes <set>_xdec.json)
Writes data/benchmarks/results/<tool>/<set>[_<tag>].json, saved after each input (a requeued job resumes)."""
import argparse, hashlib, json, math, os, platform, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data/benchmarks"))
T = Path("/data20/chandan.singh/tools")
RUNS = Path("/data20/chandan.singh/runs/bellard")
LOGHUB_T1 = Path("/data20/chandan.singh/data/loghub/t1")
CMIX = T / "cmix/src"
NNCP = T / "nncp/dl/nncp-2024-06-05"
TSZ = T / "ts_zip/dl/ts_zip-2024-03-02"
PRECHECK_S = 300  # NNCP word preprocessor time limit (normal 1 MB inputs: see results/nncp/README.md)

TOOLS = {
    "cmix": dict(method="cmix v21 (English dictionary)", code="github.com/byronknoll/cmix", licence="GPL-3.0", device="cpu",
                 zip=lambda i, o: [str(CMIX / "cmix"), "-c", str(CMIX / "dictionary/english.dic"), i, o],
                 unzip=lambda o, b: [str(CMIX / "cmix"), "-d", str(CMIX / "dictionary/english.dic"), o, b],
                 config="cmix -c dictionary/english.dic (default mode: WRT dictionary preprocessing when the input is text), "
                        "built with g++ 11 -Ofast -march=native -DP1_MODE=2 -DP3_BATCH -DP2_FASTMATH -DLSTM_QUANT=8 (the makefile's flags)"),
    "nncp": dict(method="NNCP v3.3 (2024-06-05), enwik8 profile", code="bellard.org/nncp (nncp-2024-06-05.tar.gz)", licence="MIT (nncp.c); LibNC binary, freely redistributable",
                 device="cuda",
                 zip=lambda i, o: [str(NNCP / "nncp"), "-q", "--cuda", "--profile", "enwik8", "--preprocess", "4096,512", "c", i, o],
                 unzip=lambda o, b: [str(NNCP / "nncp"), "-q", "--cuda", "d", o, b],
                 config="readme 'current best model for enwik8': --cuda --profile enwik8 --preprocess 4096,512 (Transformer, online training)",
                 # the word preprocessor never ends on some inputs: its merge loop stops only when the word count reaches
                 # n_words or repeats the previous iteration's, and on e.g. Loghub OpenSSH it cycles with period 6
                 # (282, 280, 283, 279, 283, 280, ...). Such inputs are found with a 'pc' run under PRECHECK_S (not timed)
                 # and coded with the same profile without --preprocess (marked preprocess=false in the file record)
                 precheck=lambda i, d: [str(NNCP / "nncp"), "--preprocess", "4096,512", "--dict", d, "pc", i, i + ".pp"],
                 fallback=lambda i, o: [str(NNCP / "nncp"), "-q", "--cuda", "--profile", "enwik8", "c", i, o]),
    # cmix without a dictionary: cmix's README / usage offers "cmix -c [input] [output]" next to the dictionary form; the
    # English dictionary (WRT word replacement + pretraining on the word list) is meant for English text
    "cmix_nodict": dict(method="cmix v21 (no dictionary)", code="github.com/byronknoll/cmix", licence="GPL-3.0", device="cpu",
                        zip=lambda i, o: [str(CMIX / "cmix"), "-c", i, o],
                        unzip=lambda o, b: [str(CMIX / "cmix"), "-d", o, b],
                        config="cmix -c in out (no dictionary: no WRT preprocessing, no pretraining), same build as cmix"),
    # NNCP with explicit options (NNCP_OPTS, e.g. "--profile lstm"): small-input settings from NNCP's own profiles / flags
    "nncp_opts": dict(method="NNCP v3.3 (2024-06-05), options: " + os.environ.get("NNCP_OPTS", ""), code="bellard.org/nncp (nncp-2024-06-05.tar.gz)",
                      licence="MIT (nncp.c); LibNC binary, freely redistributable", device="cuda",
                      zip=lambda i, o: [str(NNCP / "nncp"), "-q", "--cuda", *os.environ.get("NNCP_OPTS", "").split(), "c", i, o],
                      unzip=lambda o, b: [str(NNCP / "nncp"), "-q", "--cuda", "d", o, b],
                      config="nncp -q --cuda " + os.environ.get("NNCP_OPTS", "") + " c in out; nncp -q --cuda d out back"),
    # NNCP's default profile without the text preprocessor (smaller Transformer, faster learning rate schedule): the enwik8
    # profile is tuned for 100 MB and learns little in 1 MB
    "nncp_default": dict(method="NNCP v3.3 (2024-06-05), default profile", code="bellard.org/nncp (nncp-2024-06-05.tar.gz)",
                         licence="MIT (nncp.c); LibNC binary, freely redistributable", device="cuda",
                         zip=lambda i, o: [str(NNCP / "nncp"), "-q", "--cuda", "c", i, o],
                         unzip=lambda o, b: [str(NNCP / "nncp"), "-q", "--cuda", "d", o, b],
                         config="nncp --cuda c (default profile, no --preprocess)"),
    "ts_zip": dict(method="ts_zip 2024-03-02 (RWKV 169M v4, 8-bit weights, bf16)", code="bellard.org/ts_zip (ts_zip-2024-03-02.tar.gz)",
                   licence="binary (ts_zip / LibNC), freely downloadable; readme: MIT-style permission notice", device="cuda",
                   zip=lambda i, o: [str(TSZ / "ts_zip"), "-q", "--cuda", "c", i, o],
                   unzip=lambda o, b: [str(TSZ / "ts_zip"), "-q", "--cuda", "d", o, b],
                   config="defaults: ts_zip --cuda c / d (context length and batch size chosen by the program)"),
    # the --cuda path stores every block raw on our H100s (driver 580; results/ts_zip/status.json), so the measured
    # ts_zip numbers come from its CPU path: TSZ_THREADS threads per process (default 16), --workers processes at once
    "ts_zip_cpu": dict(method="ts_zip 2024-03-02 (RWKV 169M v4, 8-bit weights, bf16), CPU path", code="bellard.org/ts_zip (ts_zip-2024-03-02.tar.gz)",
                       licence="binary (ts_zip / LibNC), freely downloadable; readme: MIT-style permission notice", device="cpu",
                       zip=lambda i, o: [str(TSZ / "ts_zip"), "-q", "-T", os.environ.get("TSZ_THREADS", "16"), "c", i, o],
                       unzip=lambda o, b: [str(TSZ / "ts_zip"), "-q", "-T", os.environ.get("TSZ_THREADS", "16"), "d", o, b],
                       config="ts_zip -T 16 c / d on the CPU (defaults otherwise)"),
}


def inputs(set_id):
    if set_id == "loghub":
        return {f.name: f.read_bytes() for f in sorted(LOGHUB_T1.glob("*.log"))}
    from long_bench import inputs as lb
    return lb(set_id, "1m")


def hw(device):
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor())
    if device == "cuda":
        g = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", "0"], capture_output=True, text=True).stdout.strip()
        return f"{g} (host CPU {cpu}, {len(os.sched_getaffinity(0))} cores)", g
    th = os.environ.get("TSZ_THREADS", "16") if os.environ.get("BENCH_TOOL") == "ts_zip_cpu" else "1"
    return f"{cpu}, {th} thread(s) per process, {len(os.sched_getaffinity(0))} cores in the job", None


def run(cmd, cwd, stats=None):
    """Wall seconds of one process; stats (dict) gets its peak RSS (MB) and CPU seconds (os.wait4)."""
    with tempfile.TemporaryFile() as log:
        t = time.perf_counter()
        p = subprocess.Popen(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
        _, status, ru = os.wait4(p.pid, 0)
        s = time.perf_counter() - t
        p.returncode = os.waitstatus_to_exitcode(status)
        if p.returncode:
            log.seek(0)
            raise RuntimeError(f"{cmd} failed ({p.returncode}): {log.read()[-3000:].decode(errors='replace')}")
    if stats is not None:
        stats["rss_MB"] = max(stats.get("rss_MB", 0), ru.ru_maxrss / 1024)
        stats["cpu_s"] = stats.get("cpu_s", 0) + ru.ru_utime + ru.ru_stime
    return s


def one(tool, name, data, arcdir, scratch, arcname=None):
    """Zip and unzip one input with fresh processes: dict(bytes, size, ratio, zip_s, unzip_s, roundtrip, sha)."""
    tl = TOOLS[tool]
    with tempfile.TemporaryDirectory(dir=scratch) as d:
        i, o, b = Path(d) / name, arcdir / ((arcname or name) + ".bin"), Path(d) / (name + ".back")
        i.write_bytes(data)
        extra = {}
        if "precheck" in tl:
            try:
                subprocess.run(tl["precheck"](str(i), str(Path(d) / "dict")), cwd=d, capture_output=True, timeout=PRECHECK_S, check=True)
                zcmd = tl["zip"]
            except subprocess.TimeoutExpired:
                zcmd, extra = tl["fallback"], dict(preprocess=False, note=f"word preprocessor did not finish in {PRECHECK_S} s (cycles); coded without --preprocess")
        else:
            zcmd = tl["zip"]
        zst, ust = {}, {}
        zs = run(zcmd(str(i), str(o)), d, zst)
        us = run(tl["unzip"](str(o), str(b)), d, ust)
        back = b.read_bytes()
        arc = o.read_bytes()
    return dict(bytes=len(data), size=len(arc), ratio=len(data) / len(arc), zip_s=zs, unzip_s=us, roundtrip=back == data,
                sha=hashlib.sha256(arc).hexdigest()[:16], zip_rss_MB=zst["rss_MB"], unzip_rss_MB=ust["rss_MB"],
                zip_cpu_s=zst["cpu_s"], unzip_cpu_s=ust["cpu_s"], **extra)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", choices=TOOLS, required=True)
    ap.add_argument("--set", choices=["enwik8", "pairlogs", "loghub"], required=True)
    ap.add_argument("--workers", type=int, default=1, help="inputs at once, one process each (CPU tools)")
    ap.add_argument("--files", type=int, default=0)
    ap.add_argument("--max-bytes", type=int, default=0, help="cut each input to its first N bytes, at a newline (smoke test)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--copies", type=int, default=1, help="run each input this many times at once (identical copies) so that "
                    "workers = inputs x copies processes share the machine; ratio from copy 0, times averaged over copies")
    ap.add_argument("--tweak", default="", help="what differs from the plotted setting (stored in the result file)")
    ap.add_argument("--note", default="")
    ap.add_argument("--decode-only", action="store_true", help="decode the archives of an earlier job here and compare bytes")
    a = ap.parse_args()
    tl = TOOLS[a.tool]
    os.environ["BENCH_TOOL"] = a.tool
    rdir = {"ts_zip_cpu": "ts_zip", "nncp_default": "nncp", "nncp_opts": "nncp", "cmix_nodict": "cmix"}.get(a.tool, a.tool)
    out = ROOT / "data/benchmarks/results" / rdir / (f"{a.set}_{a.tag}.json" if a.tag else f"{a.set}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    arcdir = RUNS / a.tool / (f"{a.set}_{a.tag}" if a.tag else a.set)
    arcdir.mkdir(parents=True, exist_ok=True)
    scratch = Path(os.environ.get("CLAUDE_JOB_DIR", "/tmp")) / "tmp" if os.environ.get("CLAUDE_JOB_DIR") else Path(f"/scratch/{os.environ['USER']}")
    scratch.mkdir(parents=True, exist_ok=True)
    job = os.environ.get("SLURM_JOB_ID", "local")
    hardware, gpu = hw(tl["device"])
    files = inputs(a.set)
    names = sorted(files)[:a.files or None]
    if a.max_bytes:
        files = {k: v[:v.rindex(b"\n", 0, a.max_bytes) + 1] for k, v in files.items()}
    if a.decode_only:  # cross-machine check: decode the stored archives with this machine's GPU / CPU
        xo = out.with_name(out.stem + "_xdec.json")
        res = json.loads(xo.read_text()) if xo.exists() else dict(tool=a.tool, set=a.set, runs=[])
        src = json.loads(out.read_text())
        r = dict(slurm_job=job, host=platform.node(), hardware=hardware, files={})
        for name in names:
            with tempfile.TemporaryDirectory(dir=scratch) as d:
                b = Path(d) / "back"
                try:
                    us = run(tl["unzip"](str(arcdir / (name + ".bin")), str(b)), d); ok = b.read_bytes() == files[name]
                except RuntimeError as e:
                    us, ok = None, False; print(e, flush=True)
            r["files"][name] = dict(unzip_s=us, roundtrip=ok, zip_host=src.get("host"), zip_job=src["files"][name].get("slurm_job"))
            print(name, r["files"][name], flush=True)
        r["roundtrip"] = all(x["roundtrip"] for x in r["files"].values())
        res["runs"].append(r)
        xo.write_text(json.dumps(res, indent=1))
        return
    git = lambda d: subprocess.run(["git", "-C", str(d), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    res = dict(method=tl["method"], code=tl["code"] + (f"@{git(CMIX)}" if a.tool == "cmix" else ""), licence=tl["licence"], config=tl["config"],
               commit=git(ROOT), set=a.set, workers=a.workers, hardware=hardware, host=platform.node(), slurm_job=[job],
               timing="wall clock of each zip / unzip process (process start and model / dictionary load included); load_s: the same on a one-line input",
               files={})
    if a.tweak or a.note:
        res.update(tweak=a.tweak, note=a.note)
    if a.copies > 1:
        res["copies"] = a.copies
    if out.exists():
        old = json.loads(out.read_text())
        res["files"], res["load_jobs"] = old["files"], old.get("load_jobs", {})
        res["slurm_job"] = sorted(set(old.get("slurm_job", [])) | {job})
    # fixed cost: zip + unzip of a one-line input (process start, model or dictionary load, pretraining)
    first = files[names[0]]
    tiny = first[:first.index(b"\n") + 1]
    lr = one(a.tool, "load_probe", tiny, arcdir, scratch)
    res.setdefault("load_jobs", {})[job] = dict(zip_s=lr["zip_s"], unzip_s=lr["unzip_s"], bytes=len(tiny), roundtrip=lr["roundtrip"])
    print("load", res["load_jobs"][job], flush=True)
    todo = [n for n in names if n not in res["files"]]

    def work(nk):
        n, k = nk
        r = one(a.tool, n, files[n], arcdir, scratch, arcname=n if k == 0 else f"{n}.copy{k}")
        r.update(slurm_job=job, **({"gpu": gpu} if gpu else {}))
        return n, k, r
    pend = {}
    with ThreadPoolExecutor(max_workers=a.workers) as ex:  # copy k of every input before copy k+1, so all copies overlap
        for n, k, r in ex.map(work, [(n, k) for k in range(a.copies) for n in todo]):
            pend.setdefault(n, {})[k] = r
            print(time.strftime("%H:%M:%S"), n, k, {k2: round(v, 3) if isinstance(v, float) else v for k2, v in r.items()}, flush=True)
            if len(pend[n]) == a.copies:
                cs = [pend[n][j] for j in range(a.copies)]
                r = dict(cs[0])
                if a.copies > 1:
                    r.update(zip_s=sum(c["zip_s"] for c in cs) / a.copies, unzip_s=sum(c["unzip_s"] for c in cs) / a.copies,
                             roundtrip=all(c["roundtrip"] for c in cs), same_archive=len({c["sha"] for c in cs}) == 1,
                             copies=[{x: c[x] for x in ("zip_s", "unzip_s", "roundtrip", "sha", "zip_rss_MB", "zip_cpu_s")} for c in cs])
                res["files"][n] = r
                out.write_text(json.dumps(res, indent=1))
    f = [res["files"][n] for n in names if n in res["files"]]
    L = res["load_jobs"]
    lz = sorted(v["zip_s"] for v in L.values())[len(L) // 2]; lu = sorted(v["unzip_s"] for v in L.values())[len(L) // 2]
    nb, n = sum(x["bytes"] for x in f), len(f)
    pz = max(sum(x["zip_s"] for x in f) - n * lz, 0) / nb; pu = max(sum(x["unzip_s"] for x in f) - n * lu, 0) / nb
    w = a.workers
    res.update(load_zip_s=lz, load_unzip_s=lu, load_s=lz, n_files=n, bytes=nb, size=sum(x["size"] for x in f),
               ratio_gm=math.exp(sum(math.log(x["ratio"]) for x in f) / n), ratio_pooled=nb / sum(x["size"] for x in f),
               zip_s_per_MB=pz * 1e6, unzip_s_per_MB=pu * 1e6,
               zip_s_per_GB=lz + pz * 1e9 / w, unzip_s_per_GB=lu + pu * 1e9 / w,
               zip_s_per_GB_1stream=lz + pz * 1e9, unzip_s_per_GB_1stream=lu + pu * 1e9,
               per_GB_formula=f"load + (sum of times - inputs x load) / bytes x 1e9 / workers ({w})",
               roundtrip=all(x["roundtrip"] for x in f), done=n == len(sorted(inputs(a.set))) and not a.files and not a.max_bytes)
    res[f"{'gpu' if gpu else 'cpu'}_s"] = sum(x["zip_s"] + x["unzip_s"] for x in f)
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out, {k: res[k] for k in ("ratio_gm", "zip_s_per_GB", "unzip_s_per_GB", "roundtrip", "done")}, flush=True)


if __name__ == "__main__":
    main()
