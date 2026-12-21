"""Mac (Apple M-series, macOS arm64) runs of the CPU command-line baselines of Fig. 1, in the Linux result schema
(data/benchmarks/cli_neural_bench.py + llm_baselines.merge, field for field), for the Mac panel.

Tools (sources under ~/ilogs-xplat/baselines/<tool>, built on the Mac with Apple clang; see README in the result dir):
  lstmcompress   lstm-compress v3 @ bbbbff0, `-c|-d dictionary/english.dic in out`, one thread
  statesmix      StateSMix @ 1661773 with its AVX2 intrinsics mapped to NEON by SIMDe (header-only; no algorithm change),
                 OMP_NUM_THREADS=1 (as on Linux: multi-threaded runs are not deterministic)
  paq8px8 / paq8px8L / paq8px8LT   paq8px -8 / -8L / -8LT, one thread
  cmix           cmix v21 @ e290217 with english.dic (as Linux), one thread; ~18 GB RSS per process, so <=2 at once on 48 GB
Inputs: Table 1's 1 MB files (long_bench.inputs(part, "1m")), copied under their Linux names to ~/ilogs-xplat/macinputs/lb1m/<part>.
Timing: wall clock per process; zip_s / unzip_s have the one-line-input load subtracted (load_zip_s / load_unzip_s), as on Linux;
*_per_GB = load + per byte x 1e9 (one stream), *_per_GB_workers divides the per-byte part by --workers (cmix convention).
Round trip: decoded bytes compared with the input.
Run (on the Mac): python mac_cli_bench.py --tool lstmcompress --part enwik8 --workers 6
Writes results/mac_baselines/<method dir>/<part>[_<tag>].json, per-file records in results/mac_baselines/_records/."""
import argparse, json, os, platform, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HOME = Path.home() / "ilogs-xplat"
BL = HOME / "baselines"
INP = HOME / "macinputs" / "lb1m"
HERE = Path(__file__).resolve().parent
RES = HERE / "results" / "mac_baselines"
LSTM, SSM, PAQ, CMIX = BL / "lstmcompress", BL / "statesmix", BL / "paq8px" / "paq8px", BL / "cmix"


def paq(level):
    return dict(dir="paq8px", tag=level.lstrip("-"), method=f"paq8px {level}",
                code="paq8px (the Linux build's source tree), CMakeLists flags by hand (-O3 -funroll-loops -fno-fast-math -ffp-contract=off -DNDEBUG, bundled zlib), Apple clang, generic arm64", model="none pretrained",
                config=f"paq8px {level} in out / -d; one thread", cwd=BL, env={},
                zip=lambda i, o, lv=level: [str(PAQ), lv, i, o], unzip=lambda o, b: [str(PAQ), "-d", o, b],
                arc=lambda o: o + ".paq8px")


TOOLS = {
    "lstmcompress": dict(dir="lstmcompress", tag="", method="lstm-compress v3 (cmix's LSTM, online, byte-level, English dictionary preprocessing; CPU, one thread)",
                         code="github.com/byronknoll/lstm-compress@bbbbff0 (GPL-3.0), Apple clang -Ofast -mcpu=native", model="none pretrained: cmix LSTM trained online",
                         config="lstm-compress -c|-d dictionary/english.dic in out", cwd=LSTM, env={},
                         zip=lambda i, o: [str(LSTM / "lstm-compress"), "-c", str(LSTM / "dictionary/english.dic"), i, o],
                         unzip=lambda o, b: [str(LSTM / "lstm-compress"), "-d", str(LSTM / "dictionary/english.dic"), o, b]),
    "statesmix": dict(dir="statesmix", tag="", method="StateSMix (online Mamba SSM + sparse n-gram bias + arithmetic coding; authors' C code, CPU, one thread)",
                      code="github.com/robtacconelli/StateSMix@1661773 (Apache-2.0); AVX2 intrinsics mapped to NEON with SIMDe@938298a (header-only), Apple clang -O3 -ffast-math",
                      model="none pretrained: Mamba-style SSM (DM 32, DS 16, DI 64, 2 layers, ~120K params) trained online with Adam; GPT-NeoX BPE",
                      config="ssm_best_version2 c|d (default --pp), OMP_NUM_THREADS=1", cwd=SSM, env={"OMP_NUM_THREADS": "1"},
                      zip=lambda i, o: [str(SSM / "ssm_best_version2"), "c", i, o], unzip=lambda o, b: [str(SSM / "ssm_best_version2"), "d", o, b]),
    "paq8px8": paq("-8"), "paq8px8L": paq("-8L"), "paq8px8LT": paq("-8LT"),
    "cmix": dict(dir="cmix", tag="", method="cmix (default settings; CPU, one thread)", code="github.com/byronknoll/cmix@e290217 (v21, GPL-3.0), the makefile's `all` flags (-Ofast -DP1_MODE=2 -DP3_BATCH -DP2_FASTMATH -DLSTM_QUANT=8) with Apple clang -mcpu=native",
                 model="none pretrained", config="cmix -c|-d dictionary/english.dic in out (as Linux)", cwd=CMIX, env={},
                 zip=lambda i, o: [str(CMIX / "cmix"), "-c", str(CMIX / "dictionary/english.dic"), i, o],
                 unzip=lambda o, b: [str(CMIX / "cmix"), "-d", str(CMIX / "dictionary/english.dic"), o, b]),
}


def run(tl, cmd):
    t = time.perf_counter()
    r = subprocess.run(cmd, cwd=tl["cwd"], env={**os.environ, **tl["env"]}, capture_output=True)
    if r.returncode:
        raise RuntimeError(f"{cmd} failed ({r.returncode}): {r.stderr.decode()[-500:]} {r.stdout.decode()[-500:]}")
    return time.perf_counter() - t


def zip_unzip(tl, data, d, stem):
    i, o, b = d / f"{stem}.in", d / f"{stem}.arc", d / f"{stem}.out"
    i.write_bytes(data)
    zs = run(tl, tl["zip"](str(i), str(o)))
    arc = Path(tl["arc"](str(o))) if "arc" in tl else o
    if not arc.exists() and o.exists():
        arc = o
    us = run(tl, tl["unzip"](str(arc), str(b)))
    size, ok = arc.stat().st_size, b.exists() and b.read_bytes() == data
    for p in (i, o, arc, b):
        if p.exists():
            p.unlink()
    return zs, us, size, ok


def main():
    import numpy as np
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", choices=TOOLS, required=True)
    ap.add_argument("--part", choices=("enwik8", "pairlogs"), required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    tl = TOOLS[a.tool]
    files = {p.name: p.read_bytes() for p in sorted((INP / a.part).iterdir()) if not p.name.startswith(".")}
    cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip() or platform.processor()
    pcores = subprocess.run(["sysctl", "-n", "hw.perflevel0.physicalcpu"], capture_output=True, text=True).stdout.strip()
    ecores = subprocess.run(["sysctl", "-n", "hw.perflevel1.physicalcpu"], capture_output=True, text=True).stdout.strip()
    tag = tl["tag"]
    rec = RES / "_records" / tl["dir"] / (f"{a.part}_{tag}" if tag else a.part)
    rec.mkdir(parents=True, exist_ok=True)
    scratch = Path(os.environ.get("TMPDIR", "/tmp")) / f"macbl_{a.tool}_{a.part}"
    scratch.mkdir(parents=True, exist_ok=True)
    first = next(iter(files.values()))
    line = first[:first.index(b"\n") + 1]
    lz, lu, _, ok = zip_unzip(tl, line, scratch, "load")
    assert ok, "one-line round trip failed"

    def work(n):
        f = rec / f"{n}.json"
        if f.exists():
            return
        data = files[n]
        zs, us, size, ok = zip_unzip(tl, data, scratch, n)
        f.write_text(json.dumps(dict(mode="exact", bytes=len(data), size=size, ratio=len(data) / size, zip_s=zs - lz, unzip_s=us - lu,
                                     zip_wall_s=zs, unzip_wall_s=us, roundtrip=ok, cpu=cpu, host=platform.node())))
        print(n, round(len(data) / size, 4), round(zs, 1), round(us, 1), ok, flush=True)

    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, list(files)))
    recs = {n: json.loads((rec / f"{n}.json").read_text()) for n in files if (rec / f"{n}.json").exists()}
    fs = list(recs.values())
    ex = [f for f in fs if f.get("mode", "exact") == "exact" and f["roundtrip"]]
    res = dict(method=tl["method"], code=tl["code"], model=tl["model"],
               config=tl["config"] + f"; {a.workers} inputs at once, one process each",
               hardware=f"{cpu} ({pcores} performance + {ecores} efficiency cores; one thread per input, {a.workers} at once), macOS {platform.mac_ver()[0]}",
               platform="mac", load_zip_s=lz, load_unzip_s=lu, workers=a.workers, set=a.part, files=recs, load_s=lz,
               wall_s=time.time() - t0, decode_path_only=False)
    nb = sum(f["bytes"] for f in ex)
    res.update(ratio_gm=float(np.exp(np.mean([np.log(f["ratio"]) for f in fs]))), ratio_pooled=sum(f["bytes"] for f in fs) / sum(f["size"] for f in fs),
               n_files=len(fs), n_files_set=len(files), n_exact=len(ex),
               ratio_from="all files" if len(fs) == len(files) else f"subset: {len(fs)} of {len(files)} files")
    res["ratio"] = res["ratio_gm"]
    if ex:
        res["ratio_gm_exact"] = float(np.exp(np.mean([np.log(f["ratio"]) for f in ex])))
        res["zip_s_per_MB"] = sum(f["zip_s"] for f in ex) / nb * 1e6
        res["unzip_s_per_MB"] = sum(f["unzip_s"] for f in ex) / nb * 1e6
        res["zip_s_per_GB"] = lz + res["zip_s_per_MB"] * 1e3
        res["unzip_s_per_GB"] = lu + res["unzip_s_per_MB"] * 1e3
        res["zip_s_per_GB_workers"] = lz + res["zip_s_per_MB"] * 1e3 / a.workers
        res["unzip_s_per_GB_workers"] = lu + res["unzip_s_per_MB"] * 1e3 / a.workers
    res["roundtrip"] = len(ex) == len(fs) and len(fs) > 0
    res["times_from"] = "all files, each zipped and unzipped" if len(ex) == len(files) else f"{len(ex)} of {len(files)} files exact"
    res["done"] = len(fs) == len(files)
    out = RES / tl["dir"] / (f"{a.part}_{tag}.json" if tag else f"{a.part}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print("MAC_BL_DONE", a.tool, a.part, json.dumps({k: v for k, v in res.items() if k != "files"})[:600], flush=True)


if __name__ == "__main__":
    main()
