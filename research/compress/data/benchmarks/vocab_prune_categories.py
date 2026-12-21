"""Categories of Qwen3 tokens that could be pruned (v13 co-design), from token_usage.py's counts.

Core usage = agent logs (training + tokenizer-only sources) + code + structured + FineWeb-Edu + PairLogs corpus + benchmarks
(enwik8, PairLogs, held-out code, MongoDB, loghub); the multilingual FineWeb-2 sample is reported separately. A token's
rate is its count per million tokens in each domain group; candidates are byte-level BPE tokens (ids 256 .. 151642; bytes and
special tokens always stay) with a core rate below a threshold, classified by what they decode to. Pruning a token also
removes every token whose merge uses it (BPE closure), which is counted. Writes data/benchmarks/results/vocab_prune/categories.json.
"""
import json, sys, unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL = "/data20/chandan.singh/models/ilogs-lm-0.04h"
NBPE = 151643  # ids >= this are special tokens


def byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


SCRIPTS = [("CJK", ("CJK", "IDEOGRAPH")), ("Japanese kana", ("HIRAGANA", "KATAKANA")), ("Hangul", ("HANGUL",)), ("Cyrillic", ("CYRILLIC",)),
           ("Arabic", ("ARABIC",)), ("Hebrew", ("HEBREW",)), ("Thai", ("THAI",)), ("Indic", ("DEVANAGARI", "BENGALI", "TAMIL", "TELUGU", "GUJARATI", "GURMUKHI", "KANNADA", "MALAYALAM", "ORIYA", "SINHALA")),
           ("Greek", ("GREEK",)), ("Georgian/Armenian", ("GEORGIAN", "ARMENIAN")), ("Other scripts", ("LAO", "KHMER", "MYANMAR", "TIBETAN", "ETHIOPIC", "MONGOLIAN"))]


def classify(s, b):
    """-> category of a token's decoded bytes."""
    try:
        t = b.decode("utf-8")
    except UnicodeDecodeError:
        return "partial UTF-8 (byte fragments of a multi-byte character)"
    if t.strip() == "":
        return "whitespace runs"
    names = [unicodedata.name(ch, "") for ch in t if not ch.isascii()]
    for cat, keys in SCRIPTS:
        if any(any(k in n for k in keys) for n in names):
            return cat
    if names:
        if all("LATIN" in n for n in names if n):
            return "Latin with accents (European languages)"
        if any(unicodedata.category(ch) in ("So", "Sk", "Sm") for ch in t if not ch.isascii()):
            return "emoji and symbols"
        return "other non-ASCII (punctuation, marks)"
    core = t.strip()
    if core.isdigit():
        return "ASCII digits"
    if core.isalpha():
        return "ASCII words / word pieces"
    if any(ch.isalnum() for ch in core):
        return "ASCII mixed (identifiers, code)"
    return "ASCII punctuation / operators"


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    tj = json.load(open(Path(MODEL) / "tokenizer.json"))
    vocab, merges = tj["model"]["vocab"], tj["model"]["merges"]
    Z = np.load("/data20/chandan.singh/runs/vocab_prune/counts.npz")
    doms = list(Z["domains"]); C = Z["counts"]
    groups = {"agent logs": ["agent", "agent_tokonly", "pairlogs_corpus", "bench_pairlogs", "bench_loghub", "bench_mongo"],
              "code": ["code", "structured", "bench_code"], "English web / Wikipedia": ["fineweb", "bench_enwik8"]}
    rate = {g: C[[doms.index(d) for d in ds]].sum(0) / C[[doms.index(d) for d in ds]].sum() * 1e6 for g, ds in groups.items()}
    multi = C[doms.index("multilingual")] / C[doms.index("multilingual")].sum() * 1e6
    bench = C[[i for i, d in enumerate(doms) if d.startswith("bench_")]].sum(0)
    core_rate = np.maximum.reduce(list(rate.values()))  # max over the three core groups, per million
    bd = byte_decoder()
    id2s = {v: k for k, v in vocab.items()}
    raw = {i: bytes(bd[c] for c in id2s[i]) for i in range(NBPE) if i in id2s}
    cat = {i: classify(id2s[i], raw[i]) for i in raw}
    # BPE: a token can only be removed if no kept token is built from it, so every merge part (ancestor) of a kept token stays
    parts = {}
    for m in merges:
        a, b = m.split(" ") if isinstance(m, str) else m
        parts[vocab[a + b]] = (vocab[a], vocab[b])
    out = {}
    for thr in (0.0, 0.01, 0.1, 1.0):  # per million, max over core groups
        cand = {i for i in raw if i >= 256 and core_rate[i] <= thr and bench[i] == 0}
        keep = set(raw) - cand
        stack = list(keep)
        while stack:
            for q in parts.get(stack.pop(), ()):
                if q not in keep:
                    keep.add(q); stack.append(q)
        clos = set(raw) - keep  # prunable
        rescued = cand - clos
        extra = set()
        by = defaultdict(list)
        for i in clos:
            by[cat[i]].append(i)
        cats = {}
        for k, ids in sorted(by.items(), key=lambda kv: -len(kv[1])):
            ids_sorted = sorted(ids, key=lambda i: -core_rate[i])
            cats[k] = dict(n=len(ids), closure_only=len(set(ids) & extra),
                           share_of_core_tokens_ppm={g: float(r[ids].sum()) for g, r in rate.items()},
                           examples=[raw[i].decode("utf-8", "replace") for i in ids_sorted[:25]])
        out[f"core_rate<= {thr}/M"] = dict(n=len(clos), kept_as_merge_parts=len(rescued), vocab_after=NBPE - len(clos) + 22, categories=cats)
        print(thr, len(clos), len(rescued), {k: v["n"] for k, v in cats.items()}, flush=True)
    R = ROOT / "data/benchmarks/results/vocab_prune"
    json.dump(out, open(R / "categories.json", "w"), indent=1, ensure_ascii=False)
    # all-token category totals (for context)
    tot = defaultdict(int)
    for i in raw:
        tot[cat[i]] += 1
    json.dump(dict(tot), open(R / "category_totals.json", "w"), indent=1)
    print(dict(tot))


if __name__ == "__main__":
    main()
