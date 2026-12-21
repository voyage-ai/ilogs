"""Zip tokenization with tiktoken (prep speed work, 2026-12-12; ILOGS_TOK_TIKTOKEN=1, default off).

A tiktoken Encoding built from the HF fast tokenizer of the version's model (Qwen3: byte-level BPE, 151,387 merges, no
normalizer on the zip path): the same pre-tokenizer regex (the Split pattern of tokenizer.json), mergeable ranks = HF ids
(merge i makes id 256 + i, so the rank order is the merge order) and the added tokens as special tokens (HF matches them
inside any text, also with add_special_tokens=False, so encode allows all of them).
tiktoken merges the adjacent pair whose concatenation has the lowest rank; HF merges the pair with the lowest merge rule.
They agree unless a pair concatenates to a vocab token that no merge rule makes from that pair, and the regex engines
(fancy-regex here, onig in HF) agree on every class in the pattern on all tested text; data/benchmarks/tok_tiktoken_check.py
compares the ids on every bench set and on adversarial unicode. Callers keep the fast_detok byte check on every text and
retokenize a text with HF when it fails (tok_seg: counted in FALLBACKS).
"""
import json
import os

ON = os.environ.get("ILOGS_TOK_TIKTOKEN", "0") == "1"
_ENC = {}


def _bytes_of():
    """GPT-2 byte-level alphabet: {unicode char: byte}."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def build(fast):
    """tiktoken.Encoding equal to the HF tokenizers.Tokenizer fast (BPE, ByteLevel, Split regex pre-tokenizer)."""
    import tiktoken
    j = json.loads(fast.to_str())
    m = j["model"]
    if m["type"] != "BPE" or m.get("byte_fallback") or m.get("dropout") or m.get("continuing_subword_prefix") or m.get("end_of_word_suffix"):
        raise ValueError("tok_tiktoken: unsupported BPE options")
    pre = j["pre_tokenizer"]
    ps = pre["pretokenizers"] if pre and pre["type"] == "Sequence" else [pre]
    if (len(ps) != 2 or ps[0]["type"] != "Split" or ps[0]["behavior"] != "Isolated" or ps[0]["invert"]
            or ps[1]["type"] != "ByteLevel" or ps[1]["use_regex"] or ps[1]["add_prefix_space"]):
        raise ValueError("tok_tiktoken: unsupported pre-tokenizer")
    if j.get("normalizer") is not None:
        raise ValueError("tok_tiktoken: the tokenizer has a normalizer (the zip path removes it)")
    tbl = {ord(c): x for c, x in _bytes_of().items()}  # byte-level char -> the latin-1 char of its byte
    ranks = {t.translate(tbl).encode("latin-1"): i for t, i in m["vocab"].items()}
    if len(ranks) != len(m["vocab"]) or any(bytes([x]) not in ranks for x in range(256)):
        raise ValueError("tok_tiktoken: vocab is not byte-level")
    v, mg = m["vocab"], m["merges"]
    cat = ["".join(x) for x in mg] if mg and not isinstance(mg[0], str) else [x.replace(" ", "") for x in mg]
    if [v[x] for x in cat] != list(range(256, 256 + len(cat))):  # rank order must be merge order
        raise ValueError("tok_tiktoken: merge order differs from id order")
    special = {t["content"]: t["id"] for t in j["added_tokens"]}
    if any(t["lstrip"] or t["rstrip"] or t["single_word"] or t["normalized"] for t in j["added_tokens"]):
        raise ValueError("tok_tiktoken: unsupported added-token options")
    return tiktoken.Encoding(name="ilogs-qwen", pat_str=ps[0]["pattern"]["Regex"], mergeable_ranks=ranks, special_tokens=special)


def prebuild(fast):
    """start building fast's Encoding in a background thread (get joins it)."""
    import threading
    import tiktoken  # noqa: F401  (imported here, not in the thread: no import lock held by it when the field child forks)
    k = id(fast)
    if k not in _ENC:
        box = {}
        th = threading.Thread(target=lambda: box.update(enc=build(fast)), daemon=True)
        _ENC[k] = (th, box)
        th.start()


def get(fast):
    k = id(fast)
    if k not in _ENC:
        _ENC[k] = build(fast)
    v = _ENC[k]
    if isinstance(v, tuple):
        th, box = v
        th.join()
        if "enc" not in box:
            raise RuntimeError("tok_tiktoken: building the Encoding failed")
        _ENC[k] = v = box["enc"]
    return v


def encode_batch(enc, segs):
    """[list of ids] per segment (all special tokens allowed, as HF)."""
    return enc.encode_batch(segs, num_threads=1, allowed_special="all")
