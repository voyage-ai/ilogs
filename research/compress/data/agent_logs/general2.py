"""Filters of the second set of general (non agent-log) sources, catalog.GENERAL2: permissive code, JSON / YAML / XML / CSV
files and multilingual web text, for the next ilogs fine-tune. Used by build.py (handlers stack_file, fw2_file) and
download.py (stackv2_cp, multiling_fw2).

Every document passes, in order:
  1. licence    stackv2 (Common Pile's openly licensed Stack v2): every licence detected in the file's repository must be in
                LICENCES; FineWeb-2 is ODC-By as a whole (no per-page licence)
  2. Wikipedia  build.WIKI_URL / WIKI_TEXT (the FineWeb-Edu filter), plus localized "From Wikipedia" wordings and wiki
                names (WIKI_LOCAL) for FineWeb-2; for files, a repository or path naming a Wikimedia project (WIKI_PATH),
                or many wikipedia.org / wikimedia.org / wikidata.org links in the text (WIKI_LINKS)
  3. held-out   files of repositories named numpy / sympy / pandas / networkx, or with such a directory in their path
                (forks, vendored copies); files whose repository or path names a MongoDB sample dataset (MONGO_NAMES)
  4. fingerprint the 32-token Qwen3 window hashes of eval_overlap.py (1/16 sampling) of every document, stored text and
                minified text (prepare.py tokenizes the minified one), matched against the same hashes of the eval files:
                every report 01 benchmark file (eval_overlap.eval_files(), data/benchmarks/datasets.py), all held-out code
                (/data20/.../heldout/code_*.py.txt; code2_*.txt from 2026-12-08, built after code_python) and all MongoDB sample collections, each raw and minified.
                build.py stores the matched hashes; xfilter() then drops every document with a rare matched hash (found in at
                most BOILER documents of the source; code and structured files) or with any matched hash (FineWeb-2,
                like catalog.GENERAL in eval_overlap.py), rewrites the shards and writes data/agent_logs/general2_filter.json.
Counts only; no text is printed or logged.
Run: .venv/bin/python data/agent_logs/build.py code_permissive struct_json ...   (calls xfilter at the end of each source)
     .venv/bin/python data/agent_logs/general2.py --stats                         (rebuild general2_filter.json from the logs
                                                                                  and the token counts of tokens/qwen3_min)
"""
import collections, glob, json, re, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = Path("/data20/chandan.singh/data/agent_logs")
LOGS = ROOT / "logs" / "general2"  # per raw file drop counts, written by the build handlers
MODEL = "/data20/chandan.singh/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/"
EXTRA_EVAL = sorted(glob.glob("/data20/chandan.singh/data/heldout/code_*.py.txt")) + \
    sorted(glob.glob("/data20/chandan.singh/data/heldout/code2_*.txt")) + \
    sorted(glob.glob("/data20/chandan.singh/data/mongodb_sample/collections/*.jsonl"))
BOILER = 20  # as eval_overlap.py: a matched hash in more than 20 documents of a source is boilerplate (licence headers)
FP_ANY = {"multiling_fw2", "code_python", "code_python2", "multiling_fw2b"}  # web text and code_python: any matched hash drops the document (no boilerplate exemption)

# SPDX ids allowed (commercial use and training, no copyleft): MIT, Apache, BSD, CC0, CC-BY, Unlicense (+ ISC, 0BSD, MIT-0,
# which are MIT-style). Everything else (BSL, Zlib, Artistic, Python-2.0, MS-PL, AFL, ...) is dropped to stay on the list.
LICENCES = {"MIT", "MIT-0", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "0BSD", "ISC", "CC0-1.0", "CC-BY-4.0", "CC-BY-3.0",
            "Unlicense"}
HELDOUT_PKG = {"numpy", "sympy", "pandas", "networkx"}
MONGO_NAMES = re.compile(r"sample_(mflix|airbnb|analytics|geospatial|supplies|training|weatherdata|restaurants)", re.I)
WIKI_PATH = re.compile(r"wikipedia|wikimedia|wiktionary|wikisource|wikidata|wikibooks|wikiquote|wikivoyage|wikinews|wikiversity|"
                       r"wikispecies|mediawiki|enwik[89]|dbpedia|wikitext", re.I)
WIKI_LINKS = re.compile(r"wikipedia\.org|wikimedia\.org|wikidata\.org", re.I)
LINKS_MAX = {"code_permissive": 10, "code_python": 10, "code_python2": 10}  # more links than this drops a file (structured files: 3)
WIKI_LOCAL = re.compile(  # "From Wikipedia, the free encyclopedia" in the FineWeb-2 languages, and Wikipedia's local names
    r"Материал из Википедии|Матеріал з Вікіпедії|フリー百科事典『ウィキペディア|维基百科，自由的百科全书|維基百科，自由的百科全書|"
    r"aus Wikipedia, der freien Enzyklopädie|Wikipédia, l'encyclopédie libre|De Wikipedia, la enciclopedia libre|"
    r"z Wikipedii, wolnej encyklopedii|Vikipedi, özgür ansiklopedi|Bách khoa toàn thư mở Wikipedia|위키백과, 우리 모두의 백과사전|"
    r"ويكيبيديا، الموسوعة الحرة|ויקיפדיה, האנציקלופדיה החופשית|Βικιπαίδεια, την ελεύθερη εγκυκλοπαίδεια|विकिपीडिया, एक मुक्त ज्ञानकोश|"
    r"วิกิพีเดีย สารานุกรมเสรี|ویکی‌پدیا، دانشنامهٔ آزاد|উইকিপিডিয়া, মুক্ত বিশ্বকোষ")
WIKI_NAMES = re.compile(r"Википеди|Вікіпеді|ウィキペディア|维基百科|維基百科|Wikipedia|Wikipédia|Wikipedii|Vikipedi|위키백과|ويكيبيديا|"
                        r"ויקיפדיה|Βικιπαίδεια|विकिपीडिया|วิกิพีเดีย|ویکی‌پدیا|উইকিপিডিয়া")
WIKI_HOST = re.compile(r"^https?://[^/]*(ruwiki|wiki5\.ru|wikiwand|wikizero|wikiredia|wikibrief|wiki\.kidzsearch|wikiaro|"
                       r"vikipedi|xn--[^/]*wiki)", re.I)
NAMES_MAX = 3  # a page naming Wikipedia more often than this is dropped


# ---------------------------------------------------------------- what is taken
# common-pile/stackv2: 18 of 764 shards, evenly spread (each shard holds a few dozen languages). Text bytes per language in
# these shards (profile of 2026-12-07, before any filter), and the bytes wanted per source and language: a file is kept when
# sha1(blob_id) falls below cap / available (seeded by the blob id, so a rebuild keeps the same files).
STACK_SHARDS = [0, 25, 70, 115, 160, 205, 250, 300, 345, 390, 435, 480, 525, 570, 615, 660, 705, 750]
STACK_AVAIL = {"JavaScript": 5.91, "PHP": 2.52, "C++": 1.88, "C#": 1.62, "Python": 1.16, "Go": 1.07, "Java": 1.02, "CSS": 0.94,
               "SQL": 0.87, "TypeScript": 0.72, "C": 0.55, "Objective-C": 0.26, "HTML": 4.63, "JSON": 14.16, "YAML": 11.45,
               "XML": 5.65, "CSV": 19.62}  # GB; languages not listed are taken whole when selected
_CODE = ["JavaScript", "PHP", "C++", "C#", "Python", "Go", "Java", "CSS", "SQL", "TypeScript", "TSX", "C", "Objective-C", "Ruby",
         "Rust", "Perl", "R", "Assembly", "Pascal", "Swift", "Kotlin", "Scala", "Lua", "Haskell", "Shell", "Makefile", "CMake",
         "Dockerfile", "Groovy", "Erlang", "Common Lisp", "Vue", "VHDL", "HTML", "Dart", "Julia", "Fortran", "Elixir",
         "OCaml", "Clojure", "PowerShell", "Batchfile", "Cuda"]
# not taken: Smali (disassembled Android apps: the repository licence rarely covers the app), JavaScript files flagged generated
# (minified bundles; dropped with all generated files)
STACK_CAP = {  # source -> {language: GB wanted (None: all)}
    "code_permissive": {**{l: None for l in _CODE}, "JavaScript": 0.8, "PHP": 0.6, "C++": 0.9, "C#": 0.8, "Go": 0.8, "CSS": 0.25,
                        "SQL": 0.3, "HTML": 0.3},
    "struct_json": {"JSON": 1.5, "JSON5": None, "JSON with Comments": None, "JSONLD": None, "GeoJSON": None},
    "struct_yaml": {"YAML": 1.0},
    "struct_xml": {"XML": 1.0},
    "struct_csv": {"CSV": 0.6, "TSV": None},
}
# code_python (2026-12-08): more Python, since the fine-tuned coder lost most on the held-out Python files (+14% bits per byte
# against the base model; code_permissive holds about 11% Python). stackv2 shards are grouped by language and most hold no
# Python (of 20 evenly spread new shards, 11 had none: e.g. shard 12 is all Jupyter notebooks). PY_SHARDS are the 9 of them
# with Python, none of STACK_SHARDS: 2.13 GB of Python (length_bytes, before filters: 240 102 MB, 278 308, 316 312, 355 203,
# 393 135, 583 242, 659 207, 697 225, 735 393). Sampled (seeded by blob id, as STACK_CAP) to PY_CAP GB, about 330M Qwen3
# tokens at ~0.27 tokens per byte, before the fingerprint filter. Only .py files of permissive repos (LICENCES), not
# generated, not vendored; exact copies of code_permissive files (same blob id, i.e. same content) dropped; any eval
# fingerprint drops the file (FP_ANY).
PY_SHARDS = [240, 278, 316, 355, 393, 583, 659, 697, 735]
PY_AVAIL, PY_CAP = 2.13, 1.25
STACK_CAP["code_python"] = {"Python": PY_CAP}
# held-out shard: heldout_code2 (non-Python held-out code, research/compress/ilogs_research/finetune/heldout_eval.py) is cut from this shard; it must never
# be added to STACK_SHARDS, PY_SHARDS or any other training source
HELDOUT_SHARDS = [763]
assert not set(HELDOUT_SHARDS) & set(STACK_SHARDS + PY_SHARDS) and not set(STACK_SHARDS) & set(PY_SHARDS)
# code_python2 (mix v6, 2026-12-13; user: "scale up the data by doubling it again"): more Python, so Python stays about half of
# the code domain at 2x the tokens. Its own directory (code_python is unchanged, so mixes v2-v5 read the same shards):
#   (a) the Python files of PY_SHARDS that code_python's sampling left out (sha1(blob id) above PY_CAP / PY_AVAIL), and
#   (b) every Python file of PY2_NEW, 14 more whole shards (none of STACK_SHARDS / PY_SHARDS / HELDOUT_SHARDS). Shard heads do not
#       show whether a shard holds Python (files are sorted by language), so they were picked midway between PY_SHARDS; shards
#       without Python give nothing. Built 2026-12-13 (logs/general2/code_python2): Python in 259 (240 MB kept), 335 (473),
#       374 (180), 716 (329), 754 (13), 678 (5); none in 297, 412, 450, 488, 507, 545, 602, 640. The PY_SHARDS remainder gave
#       0.69 GB. 381,457 files, 573M training tokens (995 dropped by the fingerprint filter). 11 more probe shards (10, 49, 87, 125,
#       164, 202, 431, 469, 508, 546, 622) were downloaded, held no Python worth building (508: 10K files) and were deleted.
# Same per-file filters as code_python (.py only, not generated / vendored, permissive LICENCES, Wikimedia, held-out paths,
# canaries, any eval / held-out fingerprint) and exact copies (blob id) of code_permissive or code_python files dropped.
PY2_NEW = [259, 297, 335, 374, 412, 450, 488, 507, 545, 602, 640, 678, 716, 754]
PY2_SHARDS = PY_SHARDS + PY2_NEW
STACK_CAP["code_python2"] = {"Python": None}
assert not set(HELDOUT_SHARDS) & set(PY2_SHARDS) and not set(PY2_NEW) & set(STACK_SHARDS + PY_SHARDS)


def shards(src):
    """stackv2 shard numbers a source is built from."""
    return PY_SHARDS if src == "code_python" else PY2_SHARDS if src == "code_python2" else STACK_SHARDS


# FineWeb-2: 15 languages over 11 scripts; per language, seeded row groups (1,000 pages each) of its train files until
# FW2_BYTES of text
FW2_LANGS = ["rus_Cyrl", "cmn_Hani", "jpn_Jpan", "kor_Hang", "arb_Arab", "hin_Deva", "tha_Thai", "ell_Grek", "heb_Hebr", "kat_Geor",
             "deu_Latn", "fra_Latn", "spa_Latn", "tur_Latn", "vie_Latn"]
FW2_BYTES, FW2_SEED = 300 << 20, 20261207
# multiling_fw2b (mix v6, 2026-12-13): as many row groups again, same languages and bytes, another seed; row groups already in
# multiling_fw2 are skipped (download.fetch_fw2 with exclude), so the two sources share no page
FW2B_SEED = 20261213
SOURCES = list(STACK_CAP) + ["multiling_fw2", "multiling_fw2b"]


def stack_rate(src, lang):
    cap = STACK_CAP[src].get(lang, 0)
    if cap is None:
        return 1.0
    return min(1.0, cap / (PY_AVAIL if src == "code_python" else STACK_AVAIL.get(lang, cap)))


def sampled(key, rate):
    import hashlib
    return rate >= 1 or int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) < rate * 2**32


def heldout_path(repo, path):
    """True for files of a numpy / sympy / pandas / networkx repository or package directory, or of a MongoDB sample set."""
    parts = {p.lower() for p in re.split(r"[/\\]", path or "") if p}
    name = (repo or "").split("/")[-1].lower()
    if name in HELDOUT_PKG or parts & HELDOUT_PKG:
        return "heldout_path"
    if MONGO_NAMES.search(repo or "") or MONGO_NAMES.search(path or ""):
        return "mongo_path"
    return None


# ---------------------------------------------------------------- fingerprints (eval_overlap.py method)
_T = _E = None


def tokenizer():
    global _T
    if _T is None:
        from transformers import AutoTokenizer
        from transformers.utils import logging
        logging.set_verbosity_error()  # long documents: the max-length warning does not apply (no model call)
        _T = AutoTokenizer.from_pretrained(sorted(glob.glob(MODEL))[0])
    return _T


def token_fps(text):
    """Unique sampled 32-token window hashes of a text (tokenized in newline-aligned 4 MB pieces, as prepare.py does)."""
    import eval_overlap as E
    from ilogs_research.finetune.prepare import pieces
    tok = tokenizer()
    ids = np.concatenate([np.asarray(tok(p, add_special_tokens=False)["input_ids"], np.uint32) for p in pieces(text)] or
                         [np.zeros(0, np.uint32)])
    return np.unique(E.fingerprints(ids)[1])


def text_fps(text):
    """Hashes of the stored text and of its minified form (the text prepare.py tokenizes)."""
    from minify import minify
    m = minify(text)[0]
    a = token_fps(text)
    return a if m == text else np.union1d(a, token_fps(m))


def eval_fp():
    """Sorted unique hashes of every eval / held-out file, raw and minified; cached in ROOT/general2_eval_fp.npz."""
    global _E
    if _E is not None:
        return _E
    import eval_overlap as E
    files = sorted(set(E.eval_files()) | set(EXTRA_EVAL))
    key = json.dumps([(f, Path(f).stat().st_size) for f in files])
    cache = ROOT / "general2_eval_fp.npz"
    if cache.exists():
        z = np.load(cache)
        if str(z["key"]) == key:
            _E = z["fp"]
            return _E
    from multiprocessing import Pool
    from minify import minify
    from ilogs_research.finetune.prepare import pieces
    jobs = []
    for f in files:
        t = open(f, encoding="utf-8", errors="replace").read()
        m = minify(t)[0]
        jobs += pieces(t) + (pieces(m) if m != t else [])
    with Pool(min(48, len(jobs))) as p:
        fps = p.map(token_fps, jobs, chunksize=1)
    _E = np.unique(np.concatenate(fps))
    np.savez(cache, fp=_E, key=np.array(key))
    print(f"eval fingerprints: {len(files)} files, {len(_E):,} hashes", flush=True)
    return _E


def hits(text):
    """Matched eval hashes of one document (list of int, usually empty)."""
    e = eval_fp()  # sorted unique
    h = text_fps(text)
    i = np.minimum(np.searchsorted(e, h), len(e) - 1)
    return h[e[i] == h].astype(np.int64).tolist()


_S = None


def syslog_eval():
    """{target: sorted unique hashes} for the round 7 syslog build filter (build.syslog_xfilter): every eval_fp() file (report 01
    eval files incl. Loghub Apache_2k / HDFS_2k / Linux_2k / OpenSSH_2k, heldout code, heldout_json), raw and minified, and the
    43 frozen heldout_syslog documents (their tokens in tokens/qwen3_min_tokonly; heldout_sets.json). Cached in
    ROOT/syslog_eval_fp.npz (rebuilt when a file size or the frozen document list changes)."""
    global _S
    if _S is not None:
        return _S
    import eval_overlap as E
    from minify import minify
    from ilogs_research.finetune.prepare import pieces
    files = sorted(set(E.eval_files()) | set(EXTRA_EVAL))
    docs = json.loads((HERE / "results" / "heldout_sets.json").read_text())["sets"]["heldout_syslog"]["docs"]
    key = json.dumps([[(f, Path(f).stat().st_size) for f in files], [(d["source"], d["shard"], d["row"], d["sha1"]) for d in docs]])
    cache = ROOT / "syslog_eval_fp.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if str(z["key"]) == key:
            names = [str(n) for n in z["names"]]
            _S = {n: z[f"t{i}"] for i, n in enumerate(names)}
            return _S
    out = {}
    for f in files:
        t = open(f, encoding="utf-8", errors="replace").read()
        m = minify(t)[0]
        out[f"eval:{Path(f).name}"] = np.unique(np.concatenate([token_fps(p) for p in pieces(t) + (pieces(m) if m != t else [])]
                                                               or [np.zeros(0, np.uint64)]))
    tok_root = ROOT / "tokens" / "qwen3_min_tokonly"
    per = collections.defaultdict(list)
    for d in docs:
        base = tok_root / d["source"] / d["shard"]
        dd = np.load(str(base) + ".docs.npy")
        t = np.memmap(str(base) + ".bin", dtype=np.uint32, mode="r")
        for r in dd[(dd["row"] == d["row"]) & (dd["sha1"] == d["sha1"])]:
            per[d["source"]].append(E.fingerprints(np.asarray(t[r["offset"]:r["offset"] + r["ntok"]]))[1])
    for src, v in per.items():
        out[f"heldout_syslog:{src}"] = np.unique(np.concatenate(v))
    names = sorted(out)
    np.savez(cache, key=np.array(key), names=np.array(names), **{f"t{i}": out[n] for i, n in enumerate(names)})
    print(f"syslog eval fingerprints: {len(files)} files, {len(per)} heldout_syslog sources, "
          f"{sum(len(v) for v in out.values()):,} hashes", flush=True)
    _S = out
    return _S


_SU = None


def syslog_hits(text):
    """Matched hashes of one document against syslog_eval() (list of int, usually empty)."""
    global _SU
    if _SU is None:
        _SU = np.unique(np.concatenate(list(syslog_eval().values())))
    h = text_fps(text)
    i = np.minimum(np.searchsorted(_SU, h), len(_SU) - 1)
    return h[_SU[i] == h].astype(np.int64).tolist()


def syslog_targets():
    """hash (int) -> [target names] of syslog_eval(), for reporting what a dropped document matched."""
    out = collections.defaultdict(list)
    for n, v in syslog_eval().items():
        for h in v.astype(np.int64).tolist():
            out[h].append(n)
    return out


# ---------------------------------------------------------------- per raw file drop counts (build handlers)
def log_drops(src, rel, kept, drops, extra=None):
    d = LOGS / src
    d.mkdir(parents=True, exist_ok=True)
    (d / (re.sub(r"[^\w.-]", "_", rel) + ".json")).write_text(json.dumps(dict(file=rel, kept=kept, drops=dict(drops), **(extra or {}))))


def xfilter(src):
    """Drop documents with matched eval hashes (rare ones for files, any for web text); strip the hashes from meta."""
    import pyarrow as pa, pyarrow.parquet as pq
    shards = sorted((ROOT / "sessions" / src).glob("part-*.parquet"))
    df = collections.Counter()
    for s in shards:
        for m in pq.read_table(s, columns=["meta"]).column("meta").to_pylist():
            df.update(set(json.loads(m).get("fp", [])))
    rare = {h for h, c in df.items() if c <= BOILER}
    n0 = n1 = 0
    for s in shards:
        t = pq.read_table(s)
        metas = [json.loads(m) for m in t.column("meta").to_pylist()]
        keep = [not (set(m.get("fp", [])) if src in FP_ANY else set(m.get("fp", [])) & rare) for m in metas]
        for m in metas:
            m.pop("fp", None)
        t = t.set_column(t.schema.get_field_index("meta"), "meta", pa.array([json.dumps(m, ensure_ascii=False) for m in metas]))
        t = t.filter(pa.array(keep))
        n0 += len(keep); n1 += t.num_rows
        pq.write_table(t, str(s) + ".part", compression="zstd", row_group_size=256)
        Path(str(s) + ".part").replace(s)
    st = dict(docs_before=n0, docs_after=n1, fingerprint_dropped=n0 - n1, matched_hashes=len(df), rare_hashes=len(rare),
              boilerplate_hashes=len(df) - len(rare), rule="any matched hash" if src in FP_ANY else f"a hash in <= {BOILER} docs")
    (LOGS / src).mkdir(parents=True, exist_ok=True)
    (LOGS / src / "_fingerprint.json").write_text(json.dumps(st))
    print(f"{src}: fingerprint filter {n0} -> {n1} documents ({st['rare_hashes']} rare / {st['boilerplate_hashes']} boilerplate hashes)", flush=True)
    stats()
    return st


def token_stats(src):
    """Qwen3 token counts of a source in tokens/qwen3_min (prepare.py; minified text), None before it is tokenized."""
    docs = [np.load(f) for f in sorted((ROOT / "tokens" / "qwen3_min" / src).glob("part-*.docs.npy"))
            if (ROOT / "sessions" / src / (f.name[: -len(".docs.npy")] + ".parquet")).exists()]
    if not docs:
        return None
    d = np.concatenate(docs)
    tr = d["split"] == 0
    return dict(docs=len(d), tokens=int(d["ntok"].sum()), train_tokens=int(d["ntok"][tr].sum()), val_tokens=int(d["ntok"][~tr].sum()),
                bytes=int(d["nbytes"].sum()), secret_docs=int(d["secret"].sum()))


def stats():
    """data/agent_logs/general2_filter.json: per source, kept documents and drops by reason (from the per-file logs)."""
    out = {}
    for d in sorted(LOGS.glob("*")):
        tot, kept, langs = collections.Counter(), 0, collections.Counter()
        files = 0
        for f in d.glob("*.json"):
            if f.name == "_fingerprint.json":
                continue
            x = json.loads(f.read_text()); files += 1
            kept += x["kept"]; tot.update(x["drops"]); langs.update(x.get("lang_bytes", {}))
        fp = json.loads((d / "_fingerprint.json").read_text()) if (d / "_fingerprint.json").exists() else None
        out[d.name] = dict(raw_files=files, kept_before_fingerprint=kept, drops=dict(tot.most_common()), fingerprint=fp,
                           kept_bytes_by_language=dict(langs.most_common()), tokens=token_stats(d.name))
    (HERE / "general2_filter.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    return out


if __name__ == "__main__":
    if "--stats" in sys.argv:
        print(json.dumps({k: (v["kept_before_fingerprint"], v["drops"]) for k, v in stats().items()}))
