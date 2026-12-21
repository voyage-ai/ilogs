"""Stress inputs for the xz pick (2026-12-13): inputs where xz -9e can beat the model, built from DEV and Loghub files.

    python data/benchmarks/type_panel/xz_pick_stress.py   # writes /data20/chandan.singh/data/xz_pick_stress/ + manifest.json

  loghub_<sys>_4m.log: the first 4 MiB of Loghub <sys> (data/loghub/make_sets.py raw prefixes), cut after the last newline
  utf16_<name>: a DEV docs / logs file re-encoded as UTF-16 (Python "utf-16": little endian with a BOM)
manifest.json has the fin_bench.py manifest layout (root, files: file, type, bytes, sha256), so fin_bench.py runs it with
FIN_MANIFEST. (The Table 1 inputs are DEV's ref type: ref/enwik8_8m.txt, ref/pairlogs.txt are t1_enwik8 / t1_pairlogs concatenated.)
"""
import hashlib, json
from pathlib import Path

OUT = Path("/data20/chandan.singh/data/xz_pick_stress")
LOGHUB = Path("/data20/chandan.singh/data/loghub/raw")
DEV = Path("/data20/chandan.singh/data/type_panel_dev")
MB4 = 4 << 20


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    out = {}
    for s in ("Mac", "Linux", "HDFS", "OpenSSH", "Thunderbird"):
        b = (LOGHUB / f"{s}.txt").read_bytes()[:MB4]
        out[f"loghub/{s.lower()}_4m.log"] = ("syslog", b[:b.rfind(b"\n") + 1])
    for f in ("docs/rust_book.md", "logs/deepresearchgym_logs.log"):
        out[f"utf16/{Path(f).name}"] = ("utf16", (DEV / f).read_bytes().decode("utf-8").encode("utf-16"))
    files = []
    for name, (typ, b) in out.items():
        p = OUT / name
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(b)
        files.append(dict(file=name, type=typ, bytes=len(b), sha256=hashlib.sha256(b).hexdigest(), source=name))
    (OUT / "manifest.json").write_text(json.dumps(dict(root=str(OUT), files=files), indent=1) + "\n")
    for f in files:
        print(f["type"], f["file"], f["bytes"])


if __name__ == "__main__":
    main()
