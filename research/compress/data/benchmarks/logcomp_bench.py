"""Log-specific compressors as baselines for report 01 Table 1 and the Loghub set: Logzip, LogReducer, LogShrink, Denum, LogLite.

Each tool is its official code, cloned under /data20/chandan.singh/tools/<tool>/src (commits and licences in
data/benchmarks/results/<tool>/README.md), built or run there with the logcomp venv (/data20/chandan.singh/venvs/logcomp,
Python 3.10, pandas 1.4.2) and 7-Zip 24.09 built from source (/data20/chandan.singh/tools/bin/7za). For every input a fresh
copy of the tool tree goes into a scratch directory (the tools write next to their code and their inputs); the copy is not timed.

Tools (settings: data/benchmarks/results/<tool>/README.md):
  logreducer  training.py -L <header length> then LogReducer.py (defaults: -TL 0 -P L -D D -E Z, 7z LZMA); unzip LogRestore.py
  logshrink   run.py -E E -C -K lzma -V -P -wh 50 -th 10 -NC 16 -S -TN 8 -L <header length> (README demo); unzip decompress_run.py
  denum       denum_compress <system> 100000 1 (C++, README); unzip: untar + Denum_python_package/decompress.py (Loghub names only)
  logzip      Drain templates (logparser benchmark settings) + Ziplog level 3, bz2 (data/benchmarks/logcomp/logzip_run.py); no unzip
  loglite     LogLite-B then LZMA level 6 (LogLite-BL, the paper's best ratio; xz --format=lzma -6); --variant b: LogLite-b alone
Header lengths for Loghub systems: LogShrink's exp_shell_scripts (HEADER below); generic text uses each tool's default.
Archive size counts everything the decoder needs: LogReducer's and LogShrink's template directories (made at zip time from the
input) are packed with 7z LZMA and added (size_archive is the archive without them).
Sets: enwik8 / pairlogs: Table 1's 1 MB files (long_bench.inputs(part, "1m")); loghub: t1_loghub (14 systems x 384 KiB).
Per input: zip and unzip each timed by wall clock over the tool's commands (process start included), one input at a time;
round trip checked byte for byte (roundtrip) and also with all whitespace removed (roundtrip_nows, the check Denum's
lossy_check.py makes). Per GB: --rate runs the tool on inputs of another size (RATE_DOC; <set>_rate.json) and fit() draws a
line through both sizes: per byte = slope, start-up = intercept, per GB = start-up + per byte x 1e9 (one stream).
Tweaks (--tweak, TWEAKS below; written to <set>_<tweak>[_rate].json with "tweak" and "note"): fixes for bugs that stop the
official decoders from restoring Loghub byte for byte (patches in data/benchmarks/logcomp/*.patch, trees built by setup.sh
under /data20/chandan.singh/tools/<tool>/fix) and settings the authors' paper / README imply.
Run: .venv/bin/python data/benchmarks/logcomp_bench.py --tool logreducer --set loghub [--tweak fix] [--rate] [--files N] [--max-bytes N] [--tag smoke]
Writes data/benchmarks/results/<tool>/<set>[_<tweak>][_<tag>].json, saved after each input; status in results/<tool>/status.json.
"""
import argparse, hashlib, json, math, os, platform, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data/benchmarks"))
T = Path("/data20/chandan.singh/tools")
VENV = Path("/data20/chandan.singh/venvs/logcomp/bin")
LOGHUB_T1 = Path("/data20/chandan.singh/data/loghub/t1")
ENV = dict(os.environ, PATH=f"{VENV}:{T / 'bin'}:{os.environ['PATH']}")
HEADER = {'Android': 6, 'Apache': 6, 'BGL': 9, 'Hadoop': 5, 'HDFS': 5, 'HealthApp': 3, 'HPC': 6, 'Linux': 5, 'Mac': 5,
          'OpenSSH': 5, 'OpenStack': 7, 'Proxifier': 4, 'Spark': 4, 'Thunderbird': 9, 'Windows': 4, 'Zookeeper': 6}
SRC = {k: T / k / "src" for k in ("logreducer", "logshrink", "denum", "logzip", "loglite", "logparser")}
META = {
    "logreducer": dict(method="LogReducer (FAST '21)", code="github.com/THUBear-wjy/LogReducer", licence="Apache-2.0"),
    "logshrink": dict(method="LogShrink (ICSE '24)", code="github.com/IntelligentDDS/LogShrink", licence="MIT"),
    "denum": dict(method="Denum (ASE '24)", code="github.com/gaiusyu/Denum", licence="Apache-2.0"),
    "logzip": dict(method="Logzip (ASE '19), level 3, bz2", code="github.com/logpai/logzip", licence="MIT"),
    "loglite": dict(method="LogLite-BL (VLDB '25): LogLite-B + LZMA 6", code="github.com/benzhaotang/LogLite", licence="none stated in the repository"),
    "loglite_b": dict(method="LogLite-b (VLDB '25)", code="github.com/benzhaotang/LogLite", licence="none stated in the repository"),
}


TWEAKS = {
    ("logreducer", "fix"): "lossless fixes (data/benchmarks/logcomp/logreducer_lossless.patch): the segmenter wrote every line "
    "with str.strip() and re-encoded it (ISO-8859-1 in, UTF-8 out) and the decoder strip()ed the raw failed lines (lost "
    "leading / trailing whitespace); THULR dropped extra delimiters after header fields (head.format keeps one delimiter per "
    "field), parsed header numbers with leading zeros or over int range, and atoi()ed template number columns with leading "
    "zeros / non-digits / over 8 digits; the last line of a block without a template lost its header; an input ending with an "
    "empty line got an extra one; the decoder strip()ed string variables (a variable can be whitespace). Lines the decoder "
    "cannot restore now go to the code's own raw failed-line logs; the restore reads template.col as written (UTF-8). "
    "Algorithm and settings unchanged",
    ("logshrink", "fix"): "lossless fixes (data/benchmarks/logcomp/logshrink_lossless.patch, includes "
    "logshrink_restore_empty.patch): the same segmenter / failed-line / THULR header fixes as LogReducer's (LogShrink "
    "reuses that code), plus: header columns sorted as strings on both sides (Head10 before Head2: scrambled headers with "
    ">= 10 header columns), number columns chosen with numpy astype(int) (lost leading zeros; values over int32 broke the "
    "Elastic coder), sub-variable patterns (v_pat / h_pat) kept only the delimiter grouping of the last value (now a split is "
    "kept only if the decoder rebuilds every value), variables holding '|' broke var.var's '||' separator (now raw), and "
    "the decoder strip()ed dictionary / string values. "
    "Inputs under 1,000 lines (PairLogs): the input is pre-written as its own training sample (input.log.sample), as "
    "LogReducer's training.py -m Sam does, since run.py's sampler needs >= 1,000 lines and then reads that file. "
    "Algorithm and settings unchanged",
    ("logzip", "lzma"): "kernel lzma, the paper's best (Table II: logzip (lzma) beats logzip (bzip2) on all five datasets): "
    "the code's lzma branch writes the streams but never packs them (files_to_tar is dead code), so the same files the "
    "bz2 kernel would tar are packed into a tar.xz with Python's tarfile (xz preset 6), as the code does for gz / bz2",
}


def inputs(set_id):
    if set_id == "loghub":
        return {f.name: f.read_bytes() for f in sorted(LOGHUB_T1.glob("*.log"))}
    from long_bench import inputs as lb
    return lb(set_id, "1m")


RATE_DOC = ("timing inputs: loghub, the first 4 MiB (cut at a line end) of each system's rate text (data/loghub/make_sets.py, "
            "text before its t1 slice); enwik8 / pairlogs, the first half of each input (cut at a line end)")


def rate_inputs(set_id):
    """Inputs of another size for the per-GB fit (RATE_DOC), named as the main inputs."""
    if set_id == "loghub":
        out = {}
        for f in sorted(LOGHUB_T1.glob("*.log")):
            raw = b"".join(p.read_bytes() for p in sorted(LOGHUB_T1.parent.glob(f"rate/{f.stem}_*.log")))[:4 << 20]
            out[f.name] = raw[:raw.rindex(b"\n") + 1]
        return out
    return {k: v[:v.rindex(b"\n", 0, len(v) // 2) + 1] for k, v in inputs(set_id).items()}


def fit(main_f, rate_f):
    """Per-GB times from two sizes of each input: per byte = sum(t_a - t_b) / sum(bytes_a - bytes_b) over inputs that ran at
    both sizes, start-up = mean(t - bytes x per byte) over all those runs (floored at 0); per GB = start-up + per byte x 1e9."""
    m, r = json.loads(main_f.read_text()), json.loads(rate_f.read_text())
    pairs = [(m["files"][k], r["files"][k]) for k in m["files"] if k in r["files"] and "error" not in m["files"][k] and "error" not in r["files"][k]]
    if not pairs:
        return
    out = dict(fit_inputs=len(pairs), fit_doc=RATE_DOC + "; " + (fit.__doc__ or "").split("Per-GB times from ")[1].replace("\n    ", " "))
    for k in ("zip", "unzip"):
        pp = [(x, y) for x, y in pairs if x.get(k + "_s") is not None and y.get(k + "_s") is not None]
        if not pp:
            out.update({f"{k}_s_per_MB": None, f"{k}_s_per_GB": None, f"{k}_startup_s": None}); continue
        db = sum(x["bytes"] - y["bytes"] for x, y in pp)
        pb = max(sum(x[k + "_s"] - y[k + "_s"] for x, y in pp) / db, 0)
        su = max(sum(z[k + "_s"] - z["bytes"] * pb for x, y in pp for z in (x, y)) / (2 * len(pp)), 0)
        out.update({f"{k}_s_per_MB": pb * 1e6, f"{k}_startup_s": su, f"{k}_s_per_GB": su + pb * 1e9})
    out["per_GB_formula"] = "start-up + per byte x 1e9 (one stream)"
    out["rate_slurm_job"] = r.get("slurm_job")
    m.update(out)
    for k in ("load_jobs", "load_zip_s", "load_unzip_s"):
        m.pop(k, None)
    main_f.write_text(json.dumps(m, indent=1))


TIMEOUT = 1800  # seconds per command (1 MB inputs); a tool that takes longer is recorded as timed out


def run(cmd, cwd, env=None):
    """Run a shell-free command list; returns (seconds, stdout+stderr tail)."""
    t = time.perf_counter()
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env=env or ENV, errors="replace", timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{cmd} timed out after {TIMEOUT} s")
    s = time.perf_counter() - t
    if p.returncode:
        raise RuntimeError(f"{cmd} failed ({p.returncode}): {p.stderr[-1500:]} {p.stdout[-1500:]}")
    return s, (p.stdout + p.stderr)[-3000:]


def dsize(d, pat="*"):
    return sum(f.stat().st_size for f in Path(d).rglob(pat) if f.is_file())


def pack(d, out, cwd):
    """7z LZMA archive of a directory (side information the decoder needs); returns seconds."""
    return run([str(T / "bin/7za"), "a", str(out), str(d) + "/*", "-m0=LZMA"], cwd)[0]


def tool_copy(name, w):
    dst = w / "tool"
    shutil.copytree(SRC[name], dst, ignore=shutil.ignore_patterns(".git", "__pycache__", "scripts", "baselines", "appendix", "Logs",
                                                                    "decompress_output", "*.png", "figures"))
    return dst


def system_of(name, set_id):
    return name.rsplit(".", 1)[0] if set_id == "loghub" else None


# ---- per-tool zip / unzip: each returns dict(zip_s, unzip_s or None, size, size_archive, back bytes or None, notes)
def do_logreducer(data, name, sysname, w):
    tool = tool_copy("logreducer", w)
    inp = w / "in" / "input.log"; inp.parent.mkdir(); inp.write_bytes(data)
    L = HEADER[sysname] if sysname else 4  # training.py default -L 4
    # training.py samples 20-line runs from at least 50 x 20 lines (sampler.py); a shorter input (PairLogs sessions: 54 to 980
    # lines) makes it fail, so there the whole input is its own sample (training.py -m Sam reads <input>.sample)
    mode = ["-m", "Sam"] if data.count(b"\n") < 1000 else []
    if mode:
        shutil.copy(inp, str(inp) + ".sample")
    z1, _ = run(["python3", "training.py", "-I", str(inp), "-T", str(w / "tpl") + "/", "-L", str(L)] + mode, tool)
    z2, _ = run(["python3", "LogReducer.py", "-I", str(inp), "-T", str(w / "tpl") + "/", "-O", str(w / "out") + "/"], tool)
    z3 = pack(w / "tpl", w / "tpl.7z", tool)
    arch = dsize(w / "out", "*.7z")
    shutil.rmtree(w / "tpl"); shutil.rmtree(w / "in")
    u1, _ = run([str(T / "bin/7za"), "x", str(w / "tpl.7z"), f"-o{w / 'tpl'}"], tool)
    (w / "back").mkdir()
    u2, _ = run(["python3", "LogRestore.py", "-I", str(w / "out") + "/", "-T", str(w / "tpl") + "/", "-O", str(w / "back" / "input.log")], tool)
    return dict(zip_s=z1 + z2 + z3, unzip_s=u1 + u2, size=arch + (w / "tpl.7z").stat().st_size, size_archive=arch,
                back=(w / "back" / "input.log").read_bytes(), header_length=L, train_mode="Sam (whole input)" if mode else "Nor (sampled)")


def do_logshrink(data, name, sysname, w):
    tool = tool_copy("logshrink", w)
    ds = "input"
    (w / "in" / ds).mkdir(parents=True); (w / "in" / ds / f"{ds}.log").write_bytes(data)
    L = HEADER[sysname] if sysname else 5  # run.py default -L 5
    env = dict(ENV, PYTHONPATH=str(tool))
    pc = tool / "python_compression"
    if TWEAK == "fix" and data.count(b"\n") < 1000:  # run.py's sampler needs >= 1,000 lines, then training reads <input>.sample
        (w / "in" / ds / f"{ds}.log.sample").write_bytes(data)
    z1, _ = run(["python3", "run.py", "-I", str(w / "in") + "/", "-ds", ds, "-E", "E", "-C", "-K", "lzma", "-V", "-P", "-wh", "50",
                 "-th", "10", "-NC", "16", "-S", "-outdir", str(w / "out"), "-TN", "8", "-L", str(L)], pc, env)
    tpl = pc / "template" / ds
    z2 = pack(tpl, w / "tpl.7z", pc)
    arch = dsize(w / "out" / ds, "*.7z")
    if arch == 0:
        raise RuntimeError("LogShrink wrote no archive")
    shutil.rmtree(tpl); shutil.rmtree(w / "in")
    u1, _ = run([str(T / "bin/7za"), "x", str(w / "tpl.7z"), f"-o{tpl}"], pc)
    u2, log = run(["python3", "decompress_run.py", "-E", "E", "-K", "lzma", "-I", str(w / "out" / ds) + "/", "-T", "../template/",
                   "-O", str(w / "restore")], pc / "decompression", env)
    m = re.search(r"error num: (\d+)", log)
    cols = sorted((w / "restore" / ds).glob("*.col"), key=lambda p: int(p.stem))
    back = b"".join(p.read_bytes() for p in cols) if cols and not (m and int(m.group(1))) else None
    return dict(zip_s=z1 + z2, unzip_s=u1 + u2, size=arch + (w / "tpl.7z").stat().st_size, size_archive=arch, back=back,
                header_length=L, **({"unzip_error": log[-600:]} if back is None else {}),
                **({"train_mode": "whole input as sample"} if TWEAK == "fix" and data.count(b"\n") < 1000 else {}))


DENUM_NAMES = set(HEADER)  # names in Denum_python_package's settings (and denum_compress's regex_map)


def do_denum(data, name, sysname, w):
    logname = sysname or "Generic"  # an unknown name gets no tag rules in denum_compress (regex_map default)
    (w / "Logs" / logname).mkdir(parents=True); (w / "Logs" / logname / f"{logname}.log").write_bytes(data)
    (w / "output").mkdir()
    z, log = run([str(T / "denum/build/denum_compress"), logname, "100000", "1"], w)
    xz = sorted((w / "output" / logname).glob("compressed*.xz"))
    arch = sum(p.stat().st_size for p in xz)
    out = dict(zip_s=z, size=arch, size_archive=arch, unzip_s=None, back=None)
    if logname not in DENUM_NAMES:
        out["unzip_note"] = "Denum_python_package/decompress.py only knows the Loghub system names"
        return out
    # decoder: Denum_python_package/decompress.py reads ../decompress_output/<name>/<block+1>/ (the files of each compressed
    # block) from inside the package directory and writes Decompressed<name>.log there
    pkg = w / "pkg"; shutil.copytree(SRC["denum"] / "Denum_python_package", pkg, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.rmtree(w / "Logs"); [shutil.rmtree(p) for p in (w / "output" / logname).iterdir() if p.is_dir()]
    t0 = time.perf_counter()
    for i, p in enumerate(xz):
        x = w / "x" / str(i); x.mkdir(parents=True)
        run(["tar", "-xJf", str(p), "-C", str(x)], w)
        d = w / "decompress_output" / logname / str(i + 1); d.mkdir(parents=True)
        (w / "Output" / logname / str(i + 1)).mkdir(parents=True)
        for f in (x / "output" / logname / str(int(re.search(r"(\d+)", p.stem).group(1)))).iterdir():
            shutil.move(str(f), d)
    u1 = time.perf_counter() - t0
    try:
        u2, _ = run(["python3", "decompress.py", logname], pkg)
        back = b"".join((w / "decompress_output" / logname / str(i + 1) / f"Decompressed{logname}.log").read_bytes() for i in range(len(xz)))
        out.update(unzip_s=u1 + u2, back=back)
    except RuntimeError as e:
        out.update(unzip_error=str(e)[-600:])
    return out


def do_logzip(data, name, sysname, w):
    inp = w / "input.log"; inp.write_bytes(data)
    z, _ = run([str(VENV / "python"), "-I", str(ROOT / "data/benchmarks/logcomp/logzip_run.py"), "--logzip", str(SRC["logzip"]),
                "--logparser", str(SRC["logparser"]), "--system", sysname or "generic", "--input", str(inp), "--work", str(w),
                "--out", str(w / "archive.bin")] + (["--kernel", "lzma"] if TWEAK == "lzma" else []), w)
    a = (w / "archive.bin").stat().st_size
    return dict(zip_s=z, size=a, size_archive=a, unzip_s=None, back=None, unzip_note="the official code has no decompressor")


def do_loglite(data, name, sysname, w, variant="BL"):
    """Default constants first; if the coder crashes, the build with constants.h's commented "for large dataset" values
    (LogLite-b: STREAM_ENCODER_COUNT / ORIGINAL_LENGTH_COUNT + 8; LogLite-B: HEAD_BIT_LEN / ORIGINAL_LENGTH_COUNT + 8)."""
    try:
        return dict(_loglite(data, w, variant, ""), build="default constants")
    except RuntimeError as e:
        for f in w.iterdir():
            f.unlink()
        r = _loglite(data, w, variant, "-large")
        return dict(r, build="large-dataset constants (default build crashed)", default_error=str(e)[-300:])


def _loglite(data, w, variant, build):
    inp = w / "input.log"; inp.write_bytes(data)
    v = "b" if variant == "b" else "B"
    cli = str(T / f"loglite/build/xorc-cli-{v}{build}")
    z1, _ = run([cli, "--compress", "--file-path", str(inp), "--com-output-path", str(w / "a.lite")], w)
    if variant == "b":
        arc, z2 = w / "a.lite", 0.0
    else:
        z2, _ = run(["xz", "--format=lzma", "-6", "-k", str(w / "a.lite")], w); arc = w / "a.lite.lzma"
        (w / "a.lite").unlink()
    a = arc.stat().st_size
    inp.unlink()
    u1 = 0.0
    if variant != "b":
        u1, _ = run(["xz", "-d", "-k", str(arc)], w)
    u2, _ = run([cli, "--decompress", "--file-path", str(w / "a.lite"), "--decom-output-path", str(w / "back.log")], w)
    return dict(zip_s=z1 + z2, unzip_s=u1 + u2, size=a, size_archive=a, back=(w / "back.log").read_bytes())


DO = dict(logreducer=do_logreducer, logshrink=do_logshrink, denum=do_denum, logzip=do_logzip, loglite=do_loglite,
          loglite_b=lambda *a: do_loglite(*a, variant="b"))


TWEAK = ""


def one(tool, name, data, set_id, scratch):
    with tempfile.TemporaryDirectory(dir=scratch) as d:
        try:
            r = DO[tool](data, name, system_of(name, set_id), Path(d))
        except RuntimeError as e:
            return dict(bytes=len(data), error=str(e)[-1500:])
    back = r.pop("back")
    r.update(bytes=len(data), ratio=len(data) / r["size"], ratio_archive=len(data) / r["size_archive"],
             roundtrip=None if back is None else back == data,
             roundtrip_nows=None if back is None else re.sub(rb"\s", b"", back) == re.sub(rb"\s", b"", data))
    if back is not None and back != data:
        a, b = back.split(b"\n"), data.split(b"\n")
        r["lines_equal"] = f"{sum(x == y for x, y in zip(a, b))}/{len(b)}"
        r["back_bytes"] = len(back)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", choices=DO, required=True)
    ap.add_argument("--set", choices=["enwik8", "pairlogs", "loghub"], required=True)
    ap.add_argument("--files", type=int, default=0)
    ap.add_argument("--max-bytes", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--rate", action="store_true", help="the timing inputs (RATE_DOC): writes <set>[_<tag>]_rate.json")
    ap.add_argument("--tweak", default="", help="a TWEAKS id for this tool (e.g. fix): writes <set>_<tweak>[_rate].json")
    a = ap.parse_args()
    global TWEAK
    TWEAK = a.tweak
    if a.tweak:
        assert (a.tool, a.tweak) in TWEAKS, f"unknown tweak {a.tweak} for {a.tool}: {[k for k in TWEAKS if k[0] == a.tool]}"
        if a.tweak == "fix":
            SRC[a.tool] = T / a.tool / "fix"
    rdir = "loglite" if a.tool.startswith("loglite") else a.tool
    tag = "_".join(x for x in (a.tweak, a.tag, "b" if a.tool == "loglite_b" else "", "rate" if a.rate else "") if x)
    out = ROOT / "data/benchmarks/results" / rdir / (f"{a.set}_{tag}.json" if tag else f"{a.set}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    scratch = Path(os.environ["CLAUDE_JOB_DIR"]) / "tmp" if os.environ.get("CLAUDE_JOB_DIR") else Path(f"/scratch/{os.environ['USER']}")
    scratch.mkdir(parents=True, exist_ok=True)
    job = os.environ.get("SLURM_JOB_ID", "local")
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor())
    files = rate_inputs(a.set) if a.rate else inputs(a.set)
    names = sorted(files)[:a.files or None]
    if a.max_bytes:
        files = {k: v[:v.rindex(b"\n", 0, a.max_bytes) + 1] for k, v in files.items()}
    git = lambda d: subprocess.run(["git", "-C", str(d), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    src = SRC["loglite" if a.tool.startswith("loglite") else a.tool]
    res = dict(META[a.tool], code=META[a.tool]["code"] + "@" + git(src), commit=git(ROOT), set=a.set, workers=1,
               hardware=f"{cpu}, {len(os.sched_getaffinity(0))} cores allotted, one input at a time", host=platform.node(), slurm_job=[job],
               timing="wall clock of the tool's zip / unzip commands per input (process start included)",
               files={})
    if a.tweak:
        res.update(tweak=a.tweak, note=TWEAKS[(a.tool, a.tweak)])
        if a.tweak == "fix":
            res["code"] += f" + data/benchmarks/logcomp/{a.tool}_lossless.patch (tree {SRC[a.tool]})"
        if a.tool == "logzip" and a.tweak == "lzma":
            res["method"] = "Logzip (ASE '19), level 3, lzma"
    if a.tool == "logzip":
        res["timing"] += "; zip includes Drain template extraction"
    if out.exists():
        old = json.loads(out.read_text())
        res["files"] = old["files"]
        res["slurm_job"] = sorted(set(old.get("slurm_job", [])) | {job})
    for n in [n for n in names if n not in res["files"] or "error" in res["files"][n]]:
        r = one(a.tool, n, files[n], a.set, scratch)
        r["slurm_job"] = job
        res["files"][n] = r
        print(time.strftime("%H:%M:%S"), n, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items() if k != "unzip_error"}, flush=True)
        out.write_text(json.dumps(res, indent=1))
    f = [res["files"][n] for n in names if n in res["files"] and "error" not in res["files"][n]]
    if f and not a.rate:
        nb, n = sum(x["bytes"] for x in f), len(f)
        rt = [x["roundtrip"] for x in f]
        res.update(n_files=n, n_errors=len(names) - n, bytes=nb, size=sum(x["size"] for x in f),
                   ratio_gm=math.exp(sum(math.log(x["ratio"]) for x in f) / n), ratio_pooled=nb / sum(x["size"] for x in f),
                   ratio_archive_pooled=nb / sum(x["size_archive"] for x in f),
                   roundtrip=None if any(x is None for x in rt) else all(rt),
                   roundtrip_nows=None if any(x.get("roundtrip_nows") is None for x in f) else all(x["roundtrip_nows"] for x in f))
    if f:
        res["cpu_s"] = sum(x["zip_s"] + (x.get("unzip_s") or 0) for x in f)
    res["done"] = len(f) == len(files) and not a.files and not a.max_bytes
    out.write_text(json.dumps(res, indent=1))
    main_f = out.with_name(out.name.replace("_rate", "")) if a.rate else out
    if main_f.exists() and main_f.with_name(main_f.stem + "_rate.json").exists():
        fit(main_f, main_f.with_name(main_f.stem + "_rate.json"))
        res = json.loads(main_f.read_text())
    print("wrote", out, {k: res.get(k) for k in ("ratio_gm", "ratio_pooled", "zip_s_per_GB", "unzip_s_per_GB", "roundtrip", "n_errors", "done")}, flush=True)


if __name__ == "__main__":
    main()
