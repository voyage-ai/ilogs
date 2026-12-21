"""Classical compressors at their strongest settings on the same 8 KB samples.

zstd-dict trains a dictionary on held-out data from the SAME log file (bytes
after the benchmarked prefix), the intended use of zstd on homogeneous logs.
The dictionary is not counted in the size (it must be shared out of band).
"""
import bz2, gzip, json, lzma, os, shutil, subprocess, sys, tempfile

import pyppmd
from pathlib import Path

N = 8000
PAQ = os.environ.get("PAQ8PX", "paq8px")  # path to a paq8px (v217) binary


def archive(raw, compress, decompress, suffix):
    """Run an archiver in a temp dir; return archive size after verifying round trip."""
    with tempfile.TemporaryDirectory() as d:
        src = Path(d, "in.txt"); src.write_bytes(raw)
        out = Path(d, "out" + suffix)
        subprocess.run(compress(src, out), cwd=d, check=True, capture_output=True)
        size = out.stat().st_size
        back = Path(d, "back"); back.mkdir()
        subprocess.run(decompress(out, back), cwd=d, check=True, capture_output=True)
        restored = next(p for p in back.rglob("*") if p.is_file()).read_bytes()
        assert restored == raw, f"{suffix} round trip failed"
        return size


def ppmd(raw):
    data = pyppmd.compress(raw, max_order=32, mem_size=192 << 20)
    assert pyppmd.decompress(data, max_order=32, mem_size=192 << 20) == raw
    return len(data)
def cli(cmd, raw):
    return len(subprocess.run(cmd, input=raw, capture_output=True, check=True).stdout)

rows = []
files = sorted(Path("data/sample_texts").glob("*.log"))
for f in files:
    raw = f.read_bytes()[:N].decode("utf-8", "ignore").encode()
    r = {"file": f.name, "bytes": len(raw),
         "gzip -9": len(gzip.compress(raw, 9, mtime=0)),
         "bzip2 -9": len(bz2.compress(raw, 9)),
         "xz -9e": len(lzma.compress(raw, preset=9 | lzma.PRESET_EXTREME)),
         "zstd --ultra -22 --long": cli(["zstd", "-q", "-c", "--ultra", "-22", "--long=27", "--no-check"], raw),
         "brotli -q 11 -w 24": cli(["brotli", "-c", "-q", "11", "-w", "24"], raw),
         "PPMd o32 (raw stream)": ppmd(raw),
         "7z PPMd -mx9 (archive)": archive(raw, lambda i, o: ["7zz", "a", "-t7z", "-m0=PPMd", "-mx=9", "-mhc=on", str(o), str(i)],
                                            lambda o, b: ["7zz", "x", str(o), f"-o{b}"], ".7z"),
         "zpaq -m5 (archive)": archive(raw, lambda i, o: ["zpaq", "a", str(o), i.name, "-m5"],
                                       lambda o, b: ["zpaq", "x", str(o), "-to", str(b)], ".zpaq")}
    for flags in ("-8L", "-8LT"):
        r[f"paq8px {flags}"] = archive(raw, lambda i, o, f=flags: [PAQ, f, str(i), str(o)],
                                       lambda o, b: [PAQ, "-d", str(o), str(b / "in.txt")], ".paq8px217")
    held = f.read_bytes()[N:]
    if f.suffix == ".log" and len(held) > 20000:
        with tempfile.TemporaryDirectory() as d:
            lines = held.splitlines(keepends=True)
            chunks = ["".join(l.decode("utf-8", "ignore") for l in lines[i:i + 20]) for i in range(0, len(lines), 20)]
            paths = []
            for i, c in enumerate(chunks):
                p = Path(d, f"s{i}"); p.write_text(c); paths.append(str(p))
            dic = Path(d, "dict")
            subprocess.run(["zstd", "-q", "--train", *paths, "-o", str(dic), "--maxdict=16384"], check=True, capture_output=True)
            r["zstd -19 + 16KB dict (held-out)"] = cli(["zstd", "-q", "-c", "-19", "--no-check", "-D", str(dic)], raw)
    rows.append(r)
    print(json.dumps(r))
Path("data/benchmarks/results/classical.json").write_text(json.dumps(rows, indent=1))
