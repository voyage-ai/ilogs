"""Rebuild the ilogs evaluation sets from their public sources and check every byte against manifest.json.

    huggingface-cli login            # or set HF_TOKEN; first accept PairLogs' terms on its Hugging Face page
    python data/benchmarks/eval_data/build.py OUT [--enwik9]

Writes OUT/sets/<set>/<NNNN>.txt, the stored bytes of each input in evaluation order, and OUT/built.json (sizes and
sha256 of what was built). Exits non-zero if anything differs from manifest.json. Downloads: 137 PairLogs parquet shards
(36 MB, pinned commit), enwik8.zip (36 MB) and, with --enwik9, enwik9.zip (322 MB). Needs the repo (it reuses
data/pairlogs/convert.py and ilogs_research.minify), pyarrow and huggingface_hub. The rules are described in README.md here.
"""
import argparse
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "data" / "pairlogs"), str(ROOT / "data")]
MAN = json.loads((HERE / "manifest.json").read_text())
ENWIK = {"enwik8": "https://mattmahoney.net/dc/enwik8.zip", "enwik9": "https://mattmahoney.net/dc/enwik9.zip"}
T1_PAIRLOGS = ["entire-97a8457ea218b225", "entire-e389a4297c937e50",  # OpenCode: the two longest converted sessions
               "entire-962c011007c81d7c", "entire-f509303d3b318fe5",  # Claude Code
               "entire-9eb064acd0634165", "entire-5e823f0d2fde4dff"]  # Codex
RATE_LIMIT = 64 << 20  # rate sets: inputs in order until the coded (minify_exact) bytes reach 64 MiB


def sha(b):
    return hashlib.sha256(b).hexdigest()


def enwik(name, out):
    """the bytes of enwik8 / enwik9 (Hutter Prize; the source the Hugging Face dataset LTCB/enwik8 loads), cached in out"""
    z = out / f"{name}.zip"
    if not z.exists():
        print("downloading", ENWIK[name], flush=True)
        urllib.request.urlretrieve(ENWIK[name], z)
    with zipfile.ZipFile(z) as f:
        data = f.read(name)
    want = MAN["sources"][name]
    assert (len(data), sha(data)) == (want["bytes"], want["sha256"]), f"{name}: unexpected bytes"
    return data


def pairlogs_sessions(out):
    """{file id: stored-chat JSONL bytes} of every session in the pinned PairLogs shards (data/pairlogs/convert.py)"""
    import collections
    import hashlib as h
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    src = MAN["sources"]["pairlogs"]
    raw = out / "pairlogs_raw"
    for f, want in src["shards"].items():
        p = Path(hf_hub_download(src["repo"], f, repo_type="dataset", revision=src["revision"], local_dir=raw))
        assert sha(p.read_bytes()) == want, f"PairLogs shard {f} differs from the pinned commit"
    sys.argv = [sys.argv[0], str(raw), str(out / "pairlogs_sessions")]  # convert.py reads its paths from argv on import
    import convert
    files = sorted((raw / "conversations").glob("*/part-*.parquet"))
    rows = pa.concat_tables([pq.read_table(f, columns=convert.COLS) for f in files], promote_options="default").to_pylist()
    by = collections.defaultdict(list)
    for r in rows:
        by[r["session_key"]].append(r)
    sess = {}
    for key in sorted(by):
        rs = by[key]
        if any(convert.is_aider(r["source"]) or convert.is_aider(r["agent"]) for r in rs):
            continue
        fid = f"{rs[0]['source']}-{h.sha1(key.encode()).hexdigest()[:16]}"
        sess[fid] = convert.session_text(convert.convert_session(rs, collections.Counter())).encode("utf-8")
    return sess


def first_mb(raw):
    """Table 1's cut: the first 10^6 bytes (an incomplete UTF-8 character at the cut dropped), back to the last line end"""
    v = raw[:10 ** 6].decode("utf-8", "ignore").encode()
    return v[:v.rindex(b"\n") + 1]


def mib_chunks(raw):
    """1 MiB inputs cut at line ends (rate_enwik8, gb_enwik9)"""
    out, i = [], 0
    while i < len(raw):
        j = raw.rfind(b"\n", i, i + (1 << 20)) + 1 or min(len(raw), i + (1 << 20))
        out.append(raw[i:j])
        i = j
    return out


def until_limit(inputs):
    from ilogs_research.minify import minify_exact
    out, n = [], 0
    for raw in inputs:
        out.append(raw)
        n += len(minify_exact(raw)[0])
        if n >= RATE_LIMIT:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--enwik9", action="store_true", help="also check enwik9, the 1 GB calibration input (322 MB download)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    from ilogs_research.minify import minify_exact
    e8 = enwik("enwik8", a.out)
    sess = pairlogs_sessions(a.out)
    starts = [e8.index(b"  <page>", k * 10 ** 8 // 8) for k in range(8)]  # 8 slices, each from the first article after k/8
    sets = {
        "t1_enwik8": [e8[s:e8.rindex(b"\n", s, s + 10 ** 6) + 1] for s in starts],
        "t1_pairlogs": [first_mb(sess[f]) for f in T1_PAIRLOGS],
        "rate_enwik8": until_limit(mib_chunks(e8)),
        "rate_pairlogs": until_limit([sess[f] for f in sorted(sess)]),
    }
    built, bad = {"sets": {}}, []
    for name, inputs in sets.items():
        d = a.out / "sets" / name
        d.mkdir(parents=True, exist_ok=True)
        for i, x in enumerate(inputs):
            (d / f"{i:04d}.txt").write_bytes(x)
        coded = b"".join(minify_exact(x)[0] for x in inputs)
        built["sets"][name] = dict(n_inputs=len(inputs), bytes=sum(map(len, inputs)), coded_sha256=sha(coded),
                                   files=[dict(bytes=len(x), sha256=sha(x)) for x in inputs])
        want = MAN["sets"][name]
        ok = built["sets"][name]["coded_sha256"] == want["coded_sha256"] and all(
            (f["bytes"], f["sha256"]) == (w["bytes"], w["sha256"]) for f, w in zip(built["sets"][name]["files"], want["files"])
        ) and len(inputs) == len(want["files"])
        print(f"{'ok ' if ok else 'BAD'} {name}: {len(inputs)} inputs, {sum(map(len, inputs)):,} bytes", flush=True)
        bad += [] if ok else [name]
    if a.enwik9:
        e9 = enwik("enwik9", a.out)
        print(f"ok  gb_enwik9: {len(mib_chunks(e9))} inputs, {len(e9):,} bytes (enwik9 itself)")
    (a.out / "built.json").write_text(json.dumps(built, indent=1) + "\n")
    if bad:
        sys.exit(f"differs from manifest.json: {', '.join(bad)}")
    print("all sets match manifest.json")


if __name__ == "__main__":
    main()
