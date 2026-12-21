"""DEV type panel: 11 text types end to end (data/benchmarks/results/fable_overfit_critique.md Sec. 2, plan step 2). CPU only.

Builds the input files under OUT (/data20/chandan.singh/data/type_panel_dev/<type>/<file>) from
  - on-disk data in no training mix (v2-v6): held-out code files, MongoDB collections not in the panel, and sessions of the
    critique's row 5 / row 7 sources (zeek_iscx2017, proxy_http_traces, clp_hadoop_part1, openhands_evals, amongus_x,
    swarmworld_repl, nebius_openhands), all tokenizer-only sources outside every training mix;
  - downloads of fetch.sh (DL; licences in LICENCES), read as data only (run this script with python -I);
  - seeded synthetic generators (rows 8, 9, 11).
Every file is cut at a line end unless the row is about byte cuts (row 11). A reference type "ref" (t1_enwik8 8 MB and
t1_pairlogs 5.9 MB, both DEV / Table 1) gives the headline workload's seconds per MB at the same sizes in the same job.
Writes data/benchmarks/results/type_panel/dev_manifest.json (per file: type, source, bytes, sha256, how it was made).
The leak check (leak.py) then marks files to drop; bench.py skips dropped files.
Run: .venv/bin/python -I data/benchmarks/type_panel/build.py [--only TYPE,...]
"""
import argparse, base64, bz2, glob, gzip, hashlib, io, json, lzma, os, random, re, tarfile, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DL = Path("/data20/chandan.singh/data/downloads/type_panel")
SESS = Path("/data20/chandan.singh/data/agent_logs/sessions")
OUT = Path("/data20/chandan.singh/data/type_panel_dev")
MAN = ROOT / "data/benchmarks/results/type_panel/dev_manifest.json"
MB = 1 << 20
SEED = 20261213
LICENCES = {
    "usgs_quakes": "USGS earthquake feed, public domain (US Government work)",
    "ghcn_2026": "NOAA GHCN-Daily by_year/2026.csv.gz (first 24 MB of the gzip stream), public domain (US Government work)",
    "pageviews": "Wikimedia pageviews 2026-12-12 12:00, CC0",
    "gharchive": "GH Archive 2026-12-12 hours 12-17 (public GitHub events; gharchive.org)",
    "tatoeba": "Tatoeba per-language sentences (deu, jpn, eng), CC-BY 2.0 FR",
    "wikinews": "Wikinews dumps (ja, zh, ar, de, ko) pages-articles, CC-BY 2.5 / 4.0",
    "oasst2": "OpenAssistant oasst2 ready messages, Apache-2.0",
    "peps": "python/peps, public domain / CC0-1.0",
    "rust_book": "rust-lang/book, MIT / Apache-2.0",
    "cpython": "CPython 3.14.2 source tarball, PSF-2.0 (Lib, Modules, Objects, Doc)",
    "cdnjs_min": "cdnjs minified bundles (React, three.js, Bootstrap, jQuery, lodash, d3, Vue, ECharts, plotly.js, Chart.js, moment, "
                 "TensorFlow.js, Font Awesome free CSS, MathJax, Leaflet, Ace, Mermaid): MIT / BSD / Apache-2.0",
    "ubuntu_irc": "Ubuntu IRC logs 2026-11-15 .. 2026-12-12 (irclogs.ubuntu.com, public)",
    "sessions": "tokenizer-only sources on disk (data/agent_logs/catalog.py TOKENIZER_ONLY), in no training mix or held-out set",
    "synthetic": "seeded generators in this script",
}

files = []  # manifest entries


def sha(b):
    return hashlib.sha256(b).hexdigest()


def put(typ, name, data, source, how):
    data = data.encode("utf-8") if isinstance(data, str) else bytes(data)
    p = OUT / typ / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    files.append(dict(type=typ, file=f"{typ}/{name}", source=source, bytes=len(data), sha256=sha(data), how=how))
    print(f"{typ}/{name}: {len(data):,} B ({source})", flush=True)


def cut(text, n):
    """the text up to n UTF-8 bytes, ending at a line end when there is one"""
    b = text.encode("utf-8")
    if len(b) <= n:
        return text
    b = b[:n]
    k = b.rfind(b"\n")
    return (b[:k + 1] if k > 0 else b).decode("utf-8", "ignore")


def fill(pieces, n, sep=""):
    """concatenate pieces (in the given order) until n bytes, then cut at a line end"""
    out, tot = [], 0
    for p in pieces:
        out.append(p + sep); tot += len(p.encode("utf-8")) + len(sep)
        if tot >= n:
            break
    return cut("".join(out), n)


def sessions(src, n, max_doc=4 * MB, seed=SEED, whole=True, as_list=False, contiguous=False):
    """whole non-secret sessions of a source in seeded order until n bytes (sessions over max_doc are skipped when whole,
    else cut at a line end); the text joined with newlines"""
    import pyarrow.parquet as pq
    fs = sorted(glob.glob(str(SESS / src / "part-*.parquet")))
    idx = []
    for fi, f in enumerate(fs):
        pf = pq.ParquetFile(f)
        off = 0
        for g in range(pf.metadata.num_row_groups):
            t = pf.read_row_group(g, columns=["n_bytes", "secrets"])
            nb, se = t.column("n_bytes").to_pylist(), t.column("secrets").to_pylist()
            idx += [(fi, g, r, nb[r]) for r in range(len(nb)) if not se[r] and nb[r] > 0 and (not whole or nb[r] <= max_doc)]
    if contiguous:  # log sources stored as one record per row: a seeded start, then rows in stored (time) order
        st = random.Random(f"{seed}:{src}").randrange(max(1, len(idx) - n // 64))
        idx = idx[st:] + idx[:st]
    else:
        random.Random(f"{seed}:{src}").shuffle(idx)
    pick, tot = [], 0
    for it in idx:
        if tot >= n:
            break
        pick.append(it); tot += min(it[3], max_doc)
    want = {}
    for fi, g, r, _ in pick:
        want.setdefault((fi, g), []).append(r)
    texts = {}
    for (fi, g), rows in want.items():
        col = pq.ParquetFile(fs[fi]).read_row_group(g, columns=["text"]).column("text")
        for r in rows:
            texts[(fi, g, r)] = col[r].as_py()
    out = []
    for fi, g, r, _ in pick:
        t = texts[(fi, g, r)]
        t = t if whole else cut(t, max_doc)
        out.append(t if t.endswith("\n") else t + "\n")
    if as_list:
        return out
    return cut("".join(out), n), len(pick)


def tar_members(path, pred, seed):
    """[(name, text)] of tar members matching pred, in seeded order"""
    out = []
    with tarfile.open(path) as tf:
        for m in tf:
            if m.isfile() and pred(m.name):
                b = tf.extractfile(m).read()
                try:
                    out.append((m.name, b.decode("utf-8")))
                except UnicodeDecodeError:
                    pass
    out.sort()
    random.Random(seed).shuffle(out)
    return out


def one(pattern):
    (p,) = glob.glob(str(DL / pattern))
    return Path(p)


# ------------------------------------------------------------------------------------------------------------- types
def t_code():
    cp = one("cpython/*.tar.xz")
    for ext, lab in ((".py", "py"), (".c", "c")):
        mem = tar_members(cp, lambda n, e=ext: n.endswith(e) and ("/Lib/" in n or "/Modules/" in n or "/Objects/" in n or "/Python/" in n)
                          and "/test" not in n, f"{SEED}:cpython{ext}")
        put("code", f"cpython_{lab}.txt", fill([t for _, t in mem], 4 * MB, "\n"), "cpython", f"seeded draw of {ext} files of Lib/Modules/Objects/Python (no tests), 4 MB")
    mem = tar_members(one("cpython/*.tar.xz"), lambda n: n.endswith((".sh", ".asm", ".S", ".bat", ".ps1", ".m4", ".js", ".html", ".css")),
                      f"{SEED}:cpython-misc")
    put("code", "cpython_misc.txt", fill([t for _, t in mem], 1 * MB, "\n"), "cpython", "shell / asm / m4 / js / css files, 1 MB")
    rs = tar_members(one("rust_book/*.tar.gz"), lambda n: n.endswith(".rs"), f"{SEED}:rust")
    put("code", "rust_book_rs.txt", fill([t for _, t in rs], 2 * MB, "\n"), "rust_book", "all .rs listings in seeded order (up to 2 MB)")
    for f in sorted(glob.glob("/data20/chandan.singh/data/heldout/code2_*.txt")):
        put("code", Path(f).name, Path(f).read_text(), "heldout_code2", "on disk (DEV, reserved stackv2 shard 763)")
    put("code", "code_numpy.py.txt", Path("/data20/chandan.singh/data/heldout/code_numpy.py.txt").read_text(), "heldout_code", "on disk (DEV)")


def gh_records():
    recs = []
    for f in sorted(glob.glob(str(DL / "gharchive/*.json.gz"))):
        with gzip.open(f, "rt", encoding="utf-8") as g:
            recs += [ln for ln in g if ln.strip()]
    return recs


def t_json():
    recs = gh_records()
    put("json", "gharchive_8m.jsonl", fill(recs, 8 * MB), "gharchive", "first 8 MB of 2026-12-12 hours 12-17, compact JSON lines as served")
    sub = recs[len(recs) // 2:]
    comp = fill(sub, 2 * MB)
    n = comp.count("\n")
    put("json", "gharchive_compact_2m.jsonl", comp, "gharchive", "2 MB from the middle of the hours (compact)")
    put("json", "gharchive_pretty.json", "".join(json.dumps(json.loads(x), indent=2, ensure_ascii=False) + "\n" for x in sub[:n]),
        "gharchive", "the same records as gharchive_compact_2m, pretty-printed (indent 2, ensure_ascii off)")
    for c in ("sample_guides.planets", "sample_mflix.sessions", "sample_mflix.users"):
        put("json", c + ".jsonl", Path(f"/data20/chandan.singh/data/mongodb_sample/collections/{c}.jsonl").read_text(), "mongodb_sample",
            "MongoDB collection not in the panel (on disk)")


def t_csv():
    put("csv", "usgs_all_month.csv", one("usgs_quakes/all_month.csv").read_text(), "usgs_quakes", "whole feed (numeric table + place names)")
    raw = one("ghcn_2026/2026_head.csv.gz").read_bytes()
    d = zlib_partial(raw)
    put("csv", "ghcn_2026_6m.csv", cut(d, 6 * MB), "ghcn_2026", "first 6 MB (numeric station-day table)")
    with gzip.open(one("pageviews/pageviews-*.gz"), "rt", encoding="utf-8", errors="strict") as g:
        put("csv", "pageviews_4m.txt", cut(g.read(8 * MB), 4 * MB), "pageviews", "first 4 MB (space-separated: project, title, views, 0)")
    with bz2.open(one("tatoeba/deu_sentences.tsv.bz2"), "rt", encoding="utf-8") as g:
        put("csv", "tatoeba_deu_2m.tsv", cut(g.read(3 * MB), 2 * MB), "tatoeba", "first 2 MB (id, lang, German sentence)")


def zlib_partial(raw):
    import zlib
    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
    out = d.decompress(raw)
    return out.decode("utf-8", "ignore")


def wiki_pages(path, seed, n):
    pages = []
    ns = None
    with bz2.open(path, "rb") as f:
        for ev, el in ET.iterparse(f, events=("end",)):
            tag = el.tag.rsplit("}", 1)[-1]
            if tag == "page":
                q = {c.tag.rsplit("}", 1)[-1]: c for c in el}
                rev = next((c for c in el if c.tag.endswith("revision")), None)
                txt = None
                if rev is not None:
                    tt = next((c for c in rev if c.tag.endswith("text")), None)
                    txt = tt.text if tt is not None else None
                if q.get("ns") is not None and q["ns"].text == "0" and "redirect" not in q and txt and len(txt) > 200:
                    pages.append(txt)
                el.clear()
    random.Random(seed).shuffle(pages)
    return fill(pages, n, "\n\n")


def t_multiling():
    for l in ("ja", "zh", "ar", "de", "ko"):
        p = one(f"wikinews_{l}/*.xml.bz2")
        put("multiling", f"wikinews_{l}.txt", wiki_pages(p, f"{SEED}:{l}", 2 * MB if l != "ko" else 1 * MB), "wikinews",
            f"{l} articles (namespace 0, no redirects) in seeded order, wikitext, up to 2 MB")
    with bz2.open(one("tatoeba/jpn_sentences.tsv.bz2"), "rt", encoding="utf-8") as g:
        put("multiling", "tatoeba_jpn_1m.tsv", cut(g.read(2 * MB), 1 * MB), "tatoeba", "first 1 MB (Japanese sentences TSV)")


def t_logs():
    # proxy_http_traces (critique row 5) has every session flagged as holding API keys, so it is not used; deepresearchgym_logs
    # (agentic search API logs, tokenizer-only, untouched) takes its place and leaves the FINAL pool (final_eval_build.DEV_SOURCES)
    for s, n in (("zeek_iscx2017", 6 * MB), ("deepresearchgym_logs", 4 * MB), ("clp_hadoop_part1", 4 * MB)):
        t, k = sessions(s, n, max_doc=64 * MB, whole=False, contiguous=True)
        put("logs", f"{s}.log", t, s, f"{k} non-secret sessions (rows) in stored order from a seeded start, joined with newlines, cut at a line end")


def t_docs():
    peps = tar_members(one("peps/*.tar.gz"), lambda n: re.search(r"/peps/pep-\d+\.(rst|md|txt)$", n) is not None, f"{SEED}:peps")
    put("docs", "peps.rst", fill([t for _, t in peps], 4 * MB, "\n"), "peps", "PEP sources in seeded order, 4 MB")
    md = tar_members(one("rust_book/*.tar.gz"), lambda n: n.endswith(".md"), f"{SEED}:rbmd")
    put("docs", "rust_book.md", fill([t for _, t in md], 3 * MB, "\n"), "rust_book", "Markdown chapters in seeded order (up to 3 MB)")
    doc = tar_members(one("cpython/*.tar.xz"), lambda n: "/Doc/" in n and n.endswith(".rst"), f"{SEED}:pydoc")
    put("docs", "cpython_doc.rst", fill([t for _, t in doc], 4 * MB, "\n"), "cpython", "Doc/*.rst in seeded order, 4 MB")


def irc_text():
    fs = sorted(glob.glob(str(DL / "ubuntu_irc/*.txt")))
    return "".join(Path(f).read_text(errors="replace") for f in fs), len(fs)


def t_chat():
    t, k = irc_text()
    put("chat", "ubuntu_irc.txt", cut(t, 4 * MB), "ubuntu_irc", f"{k} channel-day logs in date order (human IRC chat)")
    with gzip.open(one("oasst2/*.jsonl.gz"), "rt", encoding="utf-8") as g:
        lines = g.readlines()
    random.Random(f"{SEED}:oasst").shuffle(lines)
    put("chat", "oasst2_4m.jsonl", fill(lines, 4 * MB), "oasst2", "messages JSONL in seeded order, 4 MB (LLM chat with metadata)")
    for s, n in (("openhands_evals", 3 * MB), ("amongus_x", 3 * MB), ("swarmworld_repl", 2 * MB), ("nebius_openhands", 2 * MB)):
        t, k = sessions(s, n, max_doc=n)
        how = f"{k} whole non-secret sessions (<= file size) in seeded order"
        if not t:  # every session is larger than the file (swarmworld_repl): one session cut at a line end
            t, k = sessions(s, n, max_doc=n, whole=False)
            how = f"{k} non-secret sessions in seeded order, cut at a line end (all sessions exceed {n:,} B)"
        put("chat", f"{s}.txt", t, s, how)


def rand_bytes(n, seed):
    return random.Random(seed).randbytes(n)


def hexdump(b):
    out = io.StringIO()
    for i in range(0, len(b), 16):
        c = b[i:i + 16]
        out.write(f"{i:08x}: {' '.join(c[j:j + 2].hex() for j in range(0, len(c), 2)):<39}  {''.join(chr(x) if 32 <= x < 127 else '.' for x in c)}\n")
    return out.getvalue()


def png_and_zip():
    """(png bytes, zip bytes): the largest PNG of the rust book tarball, and a deflate zip of cpython Lib/json"""
    best = b""
    with tarfile.open(one("rust_book/*.tar.gz")) as tf:
        for m in tf:
            if m.isfile() and m.name.endswith(".png") and m.size > len(best):
                best = tf.extractfile(m).read()
    z = io.BytesIO()
    with tarfile.open(one("cpython/*.tar.xz")) as tf, zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for m in tf:
            if m.isfile() and "/Lib/json/" in m.name or (m.isfile() and "/Lib/email/" in m.name):
                zf.writestr(m.name, tf.extractfile(m).read())
    return best, z.getvalue()


def wrap64(b):
    s = base64.b64encode(b).decode()
    return "\n".join(s[i:i + 76] for i in range(0, len(s), 76)) + "\n"


def binaryish(seed, typ="binary", base=None, blobs=None, ca=True):
    """rows 8 (a)-(e); base: the agent text that gets embedded blobs (default 2 MB of openhands_evals sessions)"""
    r = rand_bytes(3 * MB, f"{seed}:b64")
    put(typ, "b64_random.txt", wrap64(r), "synthetic", "base64 (76-char lines) of 3 MiB of seeded random bytes; entropy bound ratio 1.351")
    put(typ, "hexdump_random.txt", hexdump(rand_bytes(MB // 2, f"{seed}:hex")), "synthetic", "xxd-style hex dump of 0.5 MiB of random bytes")
    png, zp = blobs or png_and_zip()
    put(typ, "b64_png.txt", wrap64(png), "rust_book" if not blobs else "synthetic", f"base64 of a PNG ({len(png):,} B)")
    put(typ, "b64_zip.txt", wrap64(zp), "cpython" if not blobs else "synthetic", f"base64 of a deflate zip ({len(zp):,} B)")
    # agent session text with embedded base64 blobs (as screenshots in tool results), and its two parts alone
    if base is None:
        base, _ = sessions("openhands_evals", 2 * MB, max_doc=2 * MB, seed=f"{seed}:emb")
    lines = base.splitlines(keepends=True)
    rng = random.Random(f"{seed}:emb")
    blobs, out = [], []
    step = max(1, len(lines) // 12)
    for i, ln in enumerate(lines):
        out.append(ln)
        if i % step == step - 1:
            b = png[: rng.randrange(20_000, 60_000)] + rng.randbytes(2000)
            s = base64.b64encode(b).decode()
            blobs.append(s)
            out.append('{"type": "image", "data": "' + s + '"}\n')
    put(typ, "agent_with_b64.txt", "".join(out), "openhands_evals+synthetic", f"2 MB of sessions with {len(blobs)} base64 image blobs as JSON lines")
    put(typ, "agent_with_b64_text_only.txt", base, "openhands_evals", "the text part of agent_with_b64 alone")
    put(typ, "agent_with_b64_blobs_only.txt", "".join('{"type": "image", "data": "' + s + '"}\n' for s in blobs), "synthetic",
        "the blob lines of agent_with_b64 alone")
    cap = Path("/etc/ssl/certs/ca-certificates.crt")
    if ca and cap.exists():
        put(typ, "ca_bundle.pem", cap.read_bytes(), "ca_bundle", "system CA bundle (PEM, Mozilla roots)")


def repetitive(seed, typ="repetitive", block=None, block_src="zeek_iscx2017"):
    """row 9; block: about 100 KB of real log text (default zeek_iscx2017 sessions)"""
    if block is None:
        block, _ = sessions("zeek_iscx2017", 100_000, max_doc=64 * MB, whole=False, seed=f"{seed}:rep", contiguous=True)
    z = cut(block, 100_000)
    put(typ, "block100k_x80.log", z * (8 * MB // len(z.encode())), block_src, "a 100 KB real log block repeated to 8 MB")
    put(typ, "one_line.txt", "2026-12-12T10:00:00Z INFO healthcheck ok service=api latency_ms=3\n" * (4 * MB // 66), "synthetic",
        "one 66-byte line repeated to 4 MB")
    rng = random.Random(f"{seed}:tmpl")
    ts, out, n = 1765531200.0, [], 0
    while n < 8 * MB:
        ts += rng.random() * 0.05
        s = f"{ts:.6f} worker-03 request id={n // 120} status=200 path=/api/v1/items bytes=512\n"
        out.append(s); n += len(s)
    put(typ, "template_counter.log", "".join(out), "synthetic", "template log: only a counter and a timestamp change, 8 MB")


def t_minified():
    fs = sorted(glob.glob(str(DL / "cdnjs_min/*")))
    big = [f for f in fs if os.path.getsize(f) >= 900_000]
    for f in big:
        put("minified", Path(f).name, Path(f).read_bytes(), "cdnjs_min", "one minified bundle as served")
    rest = [f for f in fs if f not in big]
    put("minified", "bundle_misc.min.js", b"\n".join(Path(f).read_bytes() for f in rest), "cdnjs_min",
        f"{len(rest)} smaller minified files joined with newlines")
    recs = gh_records()
    sub = recs[: len(recs) // 3]
    out, n = [], 0
    for x in sub:
        out.append(x.strip()); n += len(x)
        if n >= 6 * MB:
            break
    put("minified", "one_line.json", "[" + ",".join(out) + "]", "gharchive", "6 MB JSON array of GH events on one line, no newline at all")


def t_short(seed=SEED, typ="short", bases=None):
    """row 11: byte-exact prefixes of three base texts (code, chat, log; bytes) at the tier edges of ilogs/api.py (64 KiB xz
    choice) and the gb_archive size tiers (1, 4 MiB) and compact layout (32 MiB, log only), plus CRLF / invalid UTF-8 / no final
    newline variants of the chat text"""
    sizes = [0, 1, 10, 100, 1000, 10_000, (64 << 10) - 1, 64 << 10, (64 << 10) + 1, MB - 1, MB + 1, 4 * MB - 1, 4 * MB + 1]
    if bases is None:
        code = Path(OUT / "code/cpython_py.txt").read_bytes() + Path(OUT / "code/cpython_c.txt").read_bytes()
        chat = (OUT / "chat/oasst2_4m.jsonl").read_bytes() + (OUT / "chat/openhands_evals.txt").read_bytes()
        log, _ = sessions("zeek_iscx2017", 34 * MB, max_doc=64 * MB, whole=False, seed=f"{seed}:short", contiguous=True)
        bases = dict(code=code, chat=chat, log=log.encode())
    code, chat, log = bases["code"], bases["chat"], bases["log"]
    for lab, b in (("code", code), ("chat", chat), ("log", log)):
        assert len(b) > 4 * MB + 1
        for n in sizes:
            put(typ, f"{lab}_{n}.txt", b[:n], f"{typ}:{lab}", f"first {n} bytes (byte cut)")
    for n in ((32 << 20) - 1, (32 << 20) + 1):
        put(typ, f"log_{n}.txt", log[:n], f"{typ}:log", f"first {n} bytes (byte cut; compact layout edge 32 MiB)")
    base = chat[:MB]
    put(typ, "crlf_1m.txt", base.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"), f"{typ}:chat", "1 MiB of chat text with CRLF line ends")
    rng = random.Random(f"{seed}:bad")
    bb = bytearray(base)
    for i in rng.sample(range(len(bb)), len(bb) // 100):
        bb[i] = rng.choice([0x80, 0xC0, 0xFF, 0xFE, 0xED])
    put(typ, "invalid_utf8_1pct.txt", bytes(bb), f"{typ}:chat", "1 MiB of chat text with 1% of bytes set to invalid UTF-8 lead / continuation bytes")
    put(typ, "no_trailing_newline.txt", base.rstrip(b"\n")[: MB // 2].rstrip(b"\n"), f"{typ}:chat", "512 KiB of chat text without a final newline")


def t_ref():
    for d, lab in (("t1_enwik8", "enwik8_8m.txt"), ("t1_pairlogs", "pairlogs.txt")):
        b = b"".join(Path(f).read_bytes() for f in sorted(glob.glob(f"/data20/chandan.singh/data/t1_inputs/{d}/*")))
        put("ref", lab, b, d, "Table 1 input files concatenated in name order (DEV; headline workload reference)")


TYPES = {"code": t_code, "json": t_json, "csv": t_csv, "multiling": t_multiling, "logs": t_logs, "docs": t_docs, "chat": t_chat,
         "binary": lambda: binaryish(SEED), "repetitive": lambda: repetitive(SEED), "minified": t_minified, "short": t_short,
         "ref": t_ref}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    only = a.only.split(",") if a.only else list(TYPES)
    old = json.loads(MAN.read_text()) if MAN.exists() else dict(files=[])
    for t in only:
        TYPES[t]()
    keep = [f for f in old["files"] if f["type"] not in only]
    allf = sorted(keep + files, key=lambda f: (list(TYPES).index(f["type"]), f["file"]))
    MAN.parent.mkdir(parents=True, exist_ok=True)
    MAN.write_text(json.dumps(dict(
        what="DEV type panel (fable_overfit_critique.md Sec. 2); every file here is DEV once scored", root=str(OUT), seed=SEED,
        licences=LICENCES, types=list(TYPES), files=allf,
        bytes_by_type={t: sum(f["bytes"] for f in allf if f["type"] == t) for t in TYPES}), indent=1) + "\n")


if __name__ == "__main__":
    main()
