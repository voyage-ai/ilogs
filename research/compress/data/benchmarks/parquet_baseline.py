"""Parquet baseline for structured logs: parse each line into columns, store as a Parquet table, rebuild the exact bytes.

Loghub lines are split by a per-format regex into fields (time, level, component, pid, ...) and a free-text content
column; a line whose fields do not rebuild it exactly is kept whole in a `raw` column (null fields). Integer-looking
columns are stored as int64 when every value round-trips through int. Variants: the parsed table and a one-column
`line` table, each with zstd (level 22), brotli (11), gzip (9) and snappy compression and dictionary encoding on.
Classical whole-file compressors (gzip -9, xz -9e, zstd --ultra -22 --long) are measured on the same inputs.
Zip / unzip times: CPU, in memory, single thread, median of 5, process start excluded. Unzip rebuilds the text.
Sets (data/benchmarks/datasets.py), one result file each, data/benchmarks/results/parquet/<set>.json (existing sets are skipped
unless --force): <dataset>-10k = first 10,000 bytes of each sample file (report 01 Table 5; chat prefixes get the classical
compressors only), loghub-full = whole 2k-line files; swe_chat-sessions and pairlogs-sessions = the 20-session chat samples, each
session as its own table with typed columns (data/chat_jsonl.py to_table / rebuild), plus all 20 sessions in one table against
the classical compressors on the concatenated files.
Usage: python data/benchmarks/parquet_baseline.py [--sets ...] [--force]
"""
import argparse, gzip, io, json, lzma, re, statistics, subprocess, sys, time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from datasets import SETS_10K, split, texts  # noqa: E402

OUT = Path("data/benchmarks/results/parquet")
SETS = SETS_10K + ["loghub-full", "swe_chat-sessions", "pairlogs-sessions"]
SYSLOG = (r"^(?P<month>\w{3}) (?P<day>[ \d]\d) (?P<time>\d\d:\d\d:\d\d) (?P<host>\S+) (?P<component>[^\[:]+)"
          r"(?:\[(?P<pid>\d+)\])?: (?P<content>.*)$", "{month} {day} {time} {host} {component}{pidpart}: {content}")
FORMATS = {
    "Apache_2k.log": (r"^\[(?P<time>[^\]]*)\] \[(?P<level>[^\]]*)\] (?P<content>.*)$", "[{time}] [{level}] {content}"),
    "HDFS_2k.log": (r"^(?P<date>\d{6}) (?P<time>\d{6}) (?P<pid>\d+) (?P<level>\w+) (?P<component>[^:]+): (?P<content>.*)$",
                    "{date} {time} {pid} {level} {component}: {content}"),
    "Linux_2k.log": SYSLOG,
    "OpenSSH_2k.log": SYSLOG,
}
CODECS = [("zstd", 22), ("brotli", 11), ("gzip", 9), ("snappy", None)]


def _fill(fmt, g):
    g = dict(g)
    g["pidpart"] = f"[{g['pid']}]" if g.get("pid") is not None else ""
    return fmt.format(**{k: ("" if v is None else v) for k, v in g.items()})


def parse(name, text):
    """-> (columns dict, fields list). Lines are split on '\\n'; the last element is '' when the text ends with one."""
    rx, fmt = FORMATS[name]
    rx = re.compile(rx)
    fields = list(rx.groupindex)
    cols = {f: [] for f in fields + ["raw"]}
    for line in text.split("\n"):
        m = rx.match(line)
        ok = m is not None and _fill(fmt, m.groupdict()) == line
        for f in fields:
            cols[f].append(m.group(f) if ok else None)
        cols["raw"].append(None if ok else line)
    return cols, fields


def to_table(cols):
    arrays = {}
    for k, v in cols.items():
        vals = [x for x in v if x is not None]
        if k != "raw" and vals and all(x.isdigit() and str(int(x)) == x for x in vals):
            arrays[k] = pa.array([None if x is None else int(x) for x in v], pa.int64())
        else:
            arrays[k] = pa.array(v, pa.string())
    return pa.table(arrays)


def rebuild(name, table):
    rx, fmt = FORMATS[name]
    d = table.to_pydict()
    fields = [c for c in d if c != "raw"]
    lines = []
    for i, raw in enumerate(d["raw"]):
        if raw is not None:
            lines.append(raw)
        else:
            lines.append(_fill(fmt, {f: (None if d[f][i] is None else str(d[f][i])) for f in fields}))
    return "\n".join(lines)


def pq_bytes(table, codec, level):
    buf = io.BytesIO()
    pq.write_table(table, buf, compression=codec, compression_level=level, use_dictionary=True)
    return buf.getvalue()


def median_time(fn, reps=5):
    ts, out = [], None
    for _ in range(reps):
        t = time.perf_counter(); out = fn(); ts.append(time.perf_counter() - t)
    return statistics.median(ts), out


def cli(cmd, data):
    return subprocess.run(cmd, input=data, capture_output=True, check=True).stdout


def classical(raw):
    methods = {
        "gzip -9": (lambda: gzip.compress(raw, 9, mtime=0), gzip.decompress),
        "xz -9e": (lambda: lzma.compress(raw, preset=9 | lzma.PRESET_EXTREME), lzma.decompress),
        "zstd --ultra -22 --long": (lambda: cli(["zstd", "-q", "-c", "--ultra", "-22", "--long", "-T1"], raw),
                                    lambda b: cli(["zstd", "-q", "-d", "-c", "--long"], b)),
    }
    out = {}
    for m, (z, u) in methods.items():
        zs, blob = median_time(z)
        us, back = median_time(lambda: u(blob))
        out[m] = dict(bytes=len(blob), zip_s=zs, unzip_s=us, roundtrip=back == raw)
    return out


def run_file(name, text):
    raw = text.encode()
    res = dict(file=name, bytes=len(raw), lines=text.count("\n"), classical=classical(raw), parquet={})
    if name not in FORMATS:  # chat prefixes: the cut last line is not valid JSON, so no table; classical only
        return res
    cols, _ = parse(name, text)
    res["unparsed_lines"] = sum(x is not None for x in cols["raw"]) - (1 if text.endswith("\n") else 0)
    for variant in ("parsed", "lines"):
        for codec, level in CODECS:
            if variant == "parsed":
                z = lambda: pq_bytes(to_table(parse(name, text)[0]), codec, level)
                u = lambda b: rebuild(name, pq.read_table(io.BytesIO(b)))
            else:
                z = lambda: pq_bytes(pa.table({"line": text.split("\n")}), codec, level)
                u = lambda b: "\n".join(pq.read_table(io.BytesIO(b)).column("line").to_pylist())
            zs, blob = median_time(z)
            us, back = median_time(lambda: u(blob))
            res["parquet"][f"{variant} {codec}"] = dict(bytes=len(blob), zip_s=zs, unzip_s=us, roundtrip=back == text)
    return res


def run_chat(ds):
    import sys
    sys.path.insert(0, "data")
    from chat_jsonl import rebuild as chat_rebuild, to_table as chat_table
    files = {f.name: f.read_bytes().decode() for f in sorted(Path(f"data/{ds}/sample").glob("*.jsonl"))}
    rows = []
    groups = [(name, {name: text}) for name, text in files.items()] + [("all 20 sessions", files)]
    for name, texts in groups:
        raw = "".join(texts[k] for k in sorted(texts)).encode()
        res = dict(file=name, bytes=len(raw), lines=raw.count(b"\n"), classical=classical(raw), parquet={})
        for codec, level in CODECS:
            z = lambda: pq_bytes(chat_table(texts), codec, level)
            u = lambda b: chat_rebuild(pq.read_table(io.BytesIO(b)))
            zs, blob = median_time(z)
            us, back = median_time(lambda: u(blob))
            res["parquet"][f"columns {codec}"] = dict(bytes=len(blob), zip_s=zs, unzip_s=us, roundtrip=back == texts)
        rows.append(res)
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sets", nargs="+", default=SETS); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cpu = subprocess.run("lscpu | grep 'Model name'", shell=True, capture_output=True, text=True).stdout.split(":")[1].strip()
    OUT.mkdir(parents=True, exist_ok=True)
    for sname in a.sets:
        fn = OUT / f"{sname}.json"
        if fn.exists() and not a.force:
            print("skip", sname); continue
        ds, cut = split(sname)
        if cut == "sessions":
            rows = run_chat(ds)
        else:
            rows = [run_file(name, b.decode("utf-8", "ignore")) for name, b in texts(sname).items()]
        ok = all(v["roundtrip"] for x in rows for v in {**x["parquet"], **x["classical"]}.values())
        fn.write_text(json.dumps(dict(data=sname, cpu=cpu, pyarrow=pa.__version__, rows=rows), indent=1))
        print("wrote", fn, len(rows), "rows; all round trips:", ok)


if __name__ == "__main__":
    main()
