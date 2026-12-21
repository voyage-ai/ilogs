"""Benchmark inputs, one entry per dataset, so every experiment stores one result file per dataset and cut
(results/<experiment>/<set>.json) and adding or dropping a dataset never forces a rerun of the others.

A set id is "<dataset>-<cut>":
  cut <n>k/<n>m: the first n thousand / million bytes of each sample file (invalid UTF-8 at the cut dropped); 10k is the cut
                of report 01 Tables 5-6
  cut full:     the whole sample files (raw bytes)
  cut sessions: every session of the dataset's 20-session sample directory (stored agent chat, JSONL)
A dataset "<base>_min" is <base> with each JSONL line minified (minify(): compact separators; unminify() restores the stored
bytes exactly, checked by data/benchmarks/minify_ablation.py); use it with whole files or sessions, since a byte cut of the
minified text covers more content than the same cut of the original.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "data" / "sample_texts"
N10K = 10_000
# dataset: (display name, sample files for the 10k / full cuts, session directory or None)
DATASETS = {
    "loghub": ('<a href="https://github.com/logpai/loghub">Loghub</a> logs', "*.log", None),
    "swe_chat": ('<a href="https://huggingface.co/datasets/SALT-NLP/SWE-chat">SWE-chat</a> sessions', "swe_chat_*.jsonl", "data/swe_chat/sample"),
    "pairlogs": ('<a href="https://huggingface.co/datasets/zanwenfu/PairLogs">PairLogs</a> sessions', "pairlogs_*.jsonl", "data/pairlogs/sample"),
    # PairLogsLong: the two longest PairLogs sessions of each of OpenCode, Claude Code and Codex among the converted shards
    # (all over 1 MB; no Cursor session is). They stay in the /data20 conversion output (data/pairlogs/convert.py)
    "pairlogs_long": ('<a href="https://huggingface.co/datasets/zanwenfu/PairLogs">PairLogsLong</a> (OpenCode, Claude Code, Codex sessions over 1 MB)',
                      [f"/data20/chandan.singh/data/pairlogs/sessions/{f}.jsonl" for f in (
                          "entire-97a8457ea218b225", "entire-e389a4297c937e50",     # OpenCode, 2.05 / 1.90 MB
                          "entire-962c011007c81d7c", "entire-f509303d3b318fe5",     # Claude Code, 1.51 / 1.30 MB
                          "entire-9eb064acd0634165", "entire-5e823f0d2fde4dff")],  # Codex, 3.39 / 1.60 MB
                      None),
    # SWE-chat's longest Claude Code and Codex sessions (0.52 / 0.84 MB; no SWE-chat session reaches 1 MB), from the /data20
    # conversion output (data/swe_chat/convert.py); used for the long-input timings (data/benchmarks/timing_long.py)
    "swe_chat_long": ('<a href="https://huggingface.co/datasets/SALT-NLP/SWE-chat">SWE-chat long</a> (longest Claude Code and Codex sessions)',
                      ["/data20/chandan.singh/data/swe_chat/sessions/b87fd1f8-04af-4031-bfeb-2a57d393cf9e.jsonl",   # Claude Code
                       "/data20/chandan.singh/data/swe_chat/sessions/019ed936-c4f5-7a21-ad41-d1eed95dc4df.jsonl"],  # Codex
                      None),
    # enwik8 (data/enwik8/make_sample.py): 8 slices of about 100 KB, each starting at an article, spread evenly over enwik8
    "enwik8": ('<a href="https://mattmahoney.net/dc/textdata.html">enwik8</a> (Wikipedia XML)', "enwik8_*.xml", None),
    # the same 8 slice starts, 1 MB each (data/enwik8/make_sample.py --long), kept on /data20; report 01 Sec. 1 at 1 MB
    "enwik8_long": ('<a href="https://mattmahoney.net/dc/textdata.html">enwik8</a> (Wikipedia XML, 1 MB slices)',
                    [f"/data20/chandan.singh/data/enwik8/enwik8_{k}.xml" for k in range(8)], None),
    # held-out data types for v9 decisions (data/benchmarks/make_heldout.py): not in the fine-tuning mix of ilogs-lm-0.0x
    "code_long": ('Python source (numpy, sympy, pandas, networkx; held out)',
                  [f"/data20/chandan.singh/data/heldout/code_{p}.py.txt" for p in ("numpy", "sympy", "pandas", "networkx")], None),
    "mongo_long": ('<a href="https://www.mongodb.com/docs/atlas/sample-data/">MongoDB sample data</a> (JSON documents; held out)',
                   [f"/data20/chandan.singh/data/mongodb_sample/collections/{c}.jsonl" for c in (
                       "sample_airbnb.listingsAndReviews", "sample_mflix.comments", "sample_analytics.transactions",
                       "sample_mflix.movies")], None),
}
MINIFIED = {f"{d}_min": d for d in ("swe_chat", "pairlogs", "pairlogs_long")}
for _m, _d in MINIFIED.items():
    DATASETS[_m] = (DATASETS[_d][0] + ", minified", *DATASETS[_d][1:])
SHORT_SETS = ["loghub", "swe_chat", "pairlogs"]  # the datasets of report 01 Sec. 2
SETS_10K = [f"{d}-10k" for d in SHORT_SETS]
# report 01 Sec. 2 datasets run with only some methods (classical and GPT-2): shown as their own rows, not in the means
EXTRA_SETS_10K = ["enwik8-10k"]
CUT = re.compile(r"^(\d+)([km])$")


def split(set_id):
    ds, cut = set_id.rsplit("-", 1)
    if ds not in DATASETS or not (cut in ("full", "sessions") or CUT.match(cut)):
        raise ValueError(f"unknown set {set_id!r}")
    return ds, cut


def paths(set_id):
    ds, cut = split(set_id)
    if cut == "sessions":
        return sorted(p for p in (ROOT / DATASETS[ds][2]).iterdir() if p.is_file() and p.suffix == ".jsonl")
    files = DATASETS[ds][1]
    return [Path(f) for f in files] if isinstance(files, list) else sorted(SAMPLE.glob(files))


def minify(raw):
    """Stored chat JSONL (json.dumps defaults, ensure_ascii=False) -> the same lines with compact separators."""
    return b"".join(json.dumps(json.loads(l), separators=(",", ":"), ensure_ascii=False).encode() + b"\n"
                    for l in raw.splitlines())


def unminify(raw):
    """Inverse of minify for the stored chat JSONL: re-serialize each line with the json.dumps defaults."""
    return b"".join(json.dumps(json.loads(l), ensure_ascii=False).encode() + b"\n" for l in raw.splitlines())


def cut_bytes(cut):
    """Byte count of an <n>k / <n>m cut, None for full files and sessions."""
    m = CUT.match(cut)
    return int(m.group(1)) * (1000 if m.group(2) == "k" else 1_000_000) if m else None


def texts(set_id):
    """{file name: bytes} for a set, in a fixed order."""
    ds, cut = split(set_id)
    n = cut_bytes(cut)
    out = {}
    for p in paths(set_id):
        raw = minify(p.read_bytes()) if ds in MINIFIED else p.read_bytes()
        out[p.name] = raw[:n].decode("utf-8", "ignore").encode() if n else raw
    return out
