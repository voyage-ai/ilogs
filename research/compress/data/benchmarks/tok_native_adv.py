"""Adversarial exactness test of ilogs/tok/native.py against the HF fast tokenizer (2026-12-12): every code point in several
contexts, random mixed-script / combining / emoji / rare code point / digit and whitespace run / \\r\\n / contraction /
added-token strings, run with small work units (ILOGS_TOK_NATIVE_UNIT=64) so the safe cuts are exercised too.
Run: ILOGS_TOK_NATIVE_UNIT=64 .venv/bin/python data/benchmarks/tok_native_adv.py [N_RANDOM]
"""
import json, os, random, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import tok_native_bench as B  # noqa: E402
from ilogs.tok import native as tok_native  # noqa: E402


def texts(n_random, seed=0):
    R = random.Random(seed)
    cps = [c for c in range(0x110000) if not 0xD800 <= c < 0xE000]
    out = []
    ctx = ["a{}b", "{}{}", " {}a", "'{}", "'{}e x", "'l{}x", "{} ", "\n{}", "{}\r\n", "1{}2", "{}'s", "<{}|", "  {}  \n"]
    for k in range(0, len(cps), 256):
        out.append("".join(f.format(chr(c), chr(c)) for c in cps[k:k + 256] for f in ctx))
    ws = [" ", "\t", "\n", "\r", "\r\n", "\v", "\f", "\x85", "\xa0", "　", " ", " ", "\x1c", "\x1f", "​", "᠎", "﻿"]
    pieces = ["'s", "'S", "'ſ", "'re", "'RE", "'rE", "'ve", "'Ll", "'lL", "'d", "'M", "'t", "'x", "''", "n't", "it's",
              "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>",
              "<|im_start|", "<<think>>", "<|fim_prefix|><|fim_pad|>", "<|object_ref_start|>", "<|box_start|", "</tool_",
              "é", "́́", "König", "ñ", "日本語テキスト", "中文", "한국어", "العربية", "עברית", "हिन्दी", "ไทย",
              "😀", "👍🏽", "👨‍👩‍👧", "🇺🇸", "\U0001F9D1‍\U0001F4BB", "�", "￿", "\U0010FFFF", "", "\U000E0001",
              "0123456789" * 3, "١٢٣", "²³", "Ⅻ", "½", "𝟘𝟙", "    ", "\t\t\t", "\n\n\n", " \n ", "\r\n\r\n", "  \r\n  x",
              "foo.bar", "x=1;y=2", "{\"k\": [1, 2]}", "http://a.b/c?d=e", "--flag", "...", "!!!\n", "a_b", "CamelCase", "ẞß", "İı",
              "K", "Å", "ǅǈ", "ﬀﬁ", "ᾈ", "\x00", "\x01\x7f", "\x80\x9f"]
    alpha = [chr(c) for c in range(32, 127)] + ws + pieces + [chr(R.choice(cps)) for _ in range(500)]
    for _ in range(n_random):
        k = R.choice([5, 20, 100, 1000])
        t = "".join(R.choice(alpha) for _ in range(k))
        if R.random() < 0.3:
            t = t + " " * R.randint(1, 40) + "\n" * R.randint(0, 3) + "x"
        if R.random() < 0.2:
            t = "9" * R.randint(1, 5000) + t
        out.append(t)
    for n in (1, 2, 3, 1000, 70000):  # long runs
        for c in (" ", "\n", "a", "1", "!", "　", "日", "'s", " \n"):
            out.append(c * n)
    out += ["", " ", "\n", "x"]
    return out


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    tok = B.tokenizer()
    T = texts(n)
    nt = tok_native.NativeTok(tok)
    got = nt.encode(T)
    ref = [np.array(e.ids, dtype=np.int32) for e in tok._tokenizer.encode_batch_fast(T, add_special_tokens=False)]
    bad = [i for i, (a, b) in enumerate(zip(ref, got)) if not np.array_equal(a, b)]
    r = dict(texts=len(T), chars=sum(map(len, T)), mismatch_texts=len(bad), unit=tok_native.UNIT, **nt.stats())
    print(json.dumps(r))
    for i in bad[:5]:
        print(repr(T[i][:200]), ref[i][:20], got[i][:20])
    open(ROOT / "data/benchmarks/results/prep/tok_native_adv.json", "w").write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
