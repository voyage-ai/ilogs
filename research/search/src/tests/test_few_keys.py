"""grams.bin of small segments, which has only the keys that occur: the same answers as with all keys and as a walk over the
texts, and the file against the text (ilogs_grams check). A segment from GRAMS_ALL_KEYS bytes on has all keys.
  python tests/test_few_keys.py FOLDER [ROUNDS=6]     SEED: environment"""

import json
import os
import random
import re
import shutil
import struct
import subprocess
import sys

C = os.path.dirname(os.path.abspath(__file__)) + "/.."
sys.path[:0] = [C, C + "/ilogs_search/builders"]
from add import build
from search import Search

W, ROUNDS = os.path.abspath(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 6
r = random.Random(int(os.environ.get("SEED", 0)))
BIN = f"{C}/ilogs_search/{os.environ.get('ILOGS_BIN', 'build')}/ilogs_grams"
asked = found = 0
for n in range(ROUNDS):
    shutil.rmtree(W, ignore_errors=True)
    os.makedirs(W)
    signs = r.choice(["abc", "etaoinshrdlu0123456789", "".join(map(chr, range(32, 127))) + "\u00e9\u4e2d\U0001f600"])
    words = ["".join(r.choices(signs, k=r.randrange(1, 12))) for _ in range(r.choice([5, 300, 5000]))]
    texts = [" ".join(r.choices(words, k=min(3000, int(20 * r.paretovariate(1.1))))) for _ in range(r.choice([3, 200, 3000]))]
    with open(W + "/a.jsonl", "w") as f:
        f.writelines(json.dumps({"text": t, "source": "x", "session": f"s{i // 9}"}) + "\n" for i, t in enumerate(texts))
    S, size = {}, {}
    os.environ["GRAMS_FROM"] = "0"
    for form, least in (("all", 0), ("few", 1 << 40)):
        os.environ["GRAMS_ALL_KEYS"] = str(least)
        build([W + "/a.jsonl"], f"{W}/{form}", 4, 0, (), several=True)
        head = open(f"{W}/{form}/grams.bin", "rb").read(8)
        assert head == (b"ilsgram4" if form == "all" else b"lsgram4s"), (form, head)
        subprocess.run([BIN, f"{W}/{form}", "4", "check"], check=True, stdout=subprocess.DEVNULL)
        size[form] = os.path.getsize(f"{W}/{form}/grams.bin")
        S[form] = Search(f"{W}/{form}", threads=2, ram=r.random() < 0.5)
    assert size["few"] < size["all"], size
    for _ in range(150):
        t = r.choice(texts)
        at = r.randrange(len(t))
        q = t[at : at + r.choice([1, 2, 3, 4, 8, 30, 200])]
        if r.random() < 0.3:  # often nowhere, with keys that do not occur
            at = r.randrange(len(q))
            q = q[:at] + r.choice("~qz#\u00df") + q[at + 1 :]
        x = r.choice(words)
        ask = r.choice([dict(text=q), dict(text=[q, x]), dict(any=[q, x]), dict(text=x, none=[q]), dict(text=q, ignore_case=True), dict(regex=re.escape(q[:20]) + ".{0,9}" + re.escape(x)), dict(fuzzy=q)])  # fmt: skip
        out = []
        for s in S.values():
            try:
                g = s.raw(**ask, limit=10**6, count=True, threads=2)
                out.append((g["events"], sorted(map(int, g["top"]))))
            except (ValueError, RuntimeError) as e:
                out.append(str(e))
        assert out[0] == out[1], (n, ask)
        if "ignore_case" not in ask and "regex" not in ask and "fuzzy" not in ask:
            has = lambda t, k: all(y in t for y in ([ask[k]] if isinstance(ask[k], str) else ask[k]))
            want = [i for i, t in enumerate(texts) if (any(y in t for y in ask["any"]) if "any" in ask else has(t, "text")) and not ("none" in ask and has(t, "none"))]  # fmt: skip
            assert out[0] == (len(want), want), (n, ask, out[0], want[:9])
        asked, found = asked + 1, found + bool(out[0][0])
shutil.rmtree(W)
print(f"few keys: ok, {asked} searches, {found} with hits")
