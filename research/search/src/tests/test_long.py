"""Logs with long runs of one byte, long periods and long equal starts: an index of each kind is built, and the text at
its rows, one after the other, must be all suffixes of the text in order. Usage: python tests/test_long.py DIR"""

import json, os, random, sys

import common
import ilogs_search

sys.path.insert(0, os.path.join(common.HERE, "..", "ilogs_search", "builders"))
import add  # noqa: E402

R = random.Random(int(os.environ.get("SEED", "1")))


def some(k):
    return "".join(R.choices("abcdefghijklmnopqrstuvwxyz0123456789", k=k))


KINDS = {
    "ends": lambda i: some(5) + "A" * R.randrange(1, 9000) + some(30),
    "same_end": lambda i: some(5) + "A" * R.choice((10, 900, 20000)) + '"}}]',
    "same_start": lambda i: ("A" * 9000 if i % 2 else "ab" * 4000) + some(40),
    "periods": lambda i: some(3) + some(p := R.randrange(1, 40)) * R.randrange(1, 9000 // p) + some(R.randrange(9)),
    "mixed": lambda i: " " * R.randrange(2000) + "=" * R.randrange(2000) + "0, " * R.randrange(700) + "\0" * (i % 50),
    "sparse": lambda i: "".join("1" if R.random() < 0.03 else "0" for _ in range(3000)) * 3 + some(9),
    "one": lambda i: "z" * 60000,
    "tiny": lambda i: "",
}
for name, make in KINDS.items():
    D = f"{sys.argv[1]}/{name}"
    os.makedirs(D, exist_ok=True)
    n = {"one": 1, "tiny": 3}.get(name, 50)
    with open(D + "/a.jsonl", "w") as f:
        f.writelines(json.dumps({"text": make(i), "session": f"s{i % 9}", "line": i}) + "\n" for i in range(n))
    add.build(D + "/a.jsonl", D + "/ix", 8)
    ix = ilogs_search.Index(D + "/ix", True)
    text = ix.text_slice(0, 0, ix.shard_n(0) - 1) + b"\xfa"
    at = [ix.locate(0, r) for r in range(len(text))]
    assert sorted(at) == list(range(len(text))), name
    for a, b in zip(at, at[1:]):
        x, y = text[a : a + 4096], text[b : b + 4096]
        assert x < y or (x == y and text[a:] < text[b:]), (name, a, b)
    print("ok", name, len(text), "rows")
