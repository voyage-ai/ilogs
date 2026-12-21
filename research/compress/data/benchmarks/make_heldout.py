"""Held-out inputs for v9 decisions (report 01b Sec. 10): data types the fine-tuning mix of ilogs-lm-0.0x does not contain.

- code: Python source of four packages in this repo's .venv (numpy, sympy, pandas, networkx), each package's .py files
  in sorted path order, test files left out, each file preceded by a "# file: <relative path>" line; first 8 MB kept.
- mongo: the MongoDB sample collections in /data20/chandan.singh/data/mongodb_sample/collections (JSONL documents), used
  as they are (set mongo_long in datasets.py), not written here.
Writes /data20/chandan.singh/data/heldout/code_<package>.py.txt (the /data volume is full).
    .venv/bin/python data/benchmarks/make_heldout.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT.parents[1] / ".venv/lib/python3.12/site-packages"
OUT = Path("/data20/chandan.singh/data/heldout")
PKGS = ["numpy", "sympy", "pandas", "networkx"]
LIMIT = 8_000_000


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for pkg in PKGS:
        parts, n = [], 0
        for f in sorted((SITE / pkg).rglob("*.py")):
            rel = f.relative_to(SITE).as_posix()
            if "/tests/" in rel or "/test_" in rel or rel.split("/")[-1].startswith("test_"):
                continue
            b = f"# file: {rel}\n".encode() + f.read_bytes()
            if not b.endswith(b"\n"):
                b += b"\n"
            parts.append(b); n += len(b)
            if n >= LIMIT:
                break
        data = b"".join(parts)[:LIMIT]
        data = data[:data.rindex(b"\n") + 1].decode("utf-8", "ignore").encode()
        (OUT / f"code_{pkg}.py.txt").write_bytes(data)
        print(pkg, len(data))


if __name__ == "__main__":
    main()
