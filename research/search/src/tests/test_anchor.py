"""Anchor table against brute force: long patterns cut from the text (many across 4 MB borders of the builder) and altered ones, with the heavy-string tree on
and off and with different limits. Then the same on tables built with other limits and windows (ILOGS_BIN has ilogs_anchor):
strings with two positions, with a list of them, with a list of 255 and more, and with too many.
ILOGS_BUILD=... python tests/test_anchor.py INDEX [n]"""

import os, random, shutil, subprocess, sys, tempfile

import common  # noqa: F401 (the paths)
import ilogs_search

ix = ilogs_search.Index(sys.argv[1], True)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 300
r = random.Random(11)
ts = [ix.text_slice(s, 0, ix.shard_n(s) - 1) for s in range(ix.num_shards)]
bad = used = 0


def brute(q):
    c = 0
    for t in ts:
        i = t.find(q)
        while i >= 0:
            c += 1
            i = t.find(q, i + 1)
    return c


for _ in range(n):
    t = r.choice(ts)
    L = r.choice([40, 46, 47, 48, 51, 60, 80, 120, 200, 511, 513, 900])
    B = 1 << 22
    p = (
        r.randrange(1, max(2, len(t) // B + 1)) * B - r.randrange(L)
        if r.random() < 0.3 and len(t) > B + L
        else r.randrange(max(1, len(t) - L))
    )
    q = t[p : p + L]
    if r.random() < 0.2:
        q = q[: L // 2] + b"~" + q[L // 2 + 1 :]
    b = brute(q)
    for ht in (0, 1):
        for few in (0, 24, 5000):
            ilogs_search.set_param("ht", ht)
            ilogs_search.set_param("an_few", few)
            ilogs_search.last_lookup()
            c = ix.count_il(q)
            used += ilogs_search.last_lookup()[0] == 1
            if c != b:
                bad += 1
                print("WRONG", len(q), ht, few, c, b)
    ilogs_search.set_param("ht", 1)
    ilogs_search.set_param("an_few", 24)
    s = ix.snippets(q, 3, 20)
    bad += s[0] != b or len(s[1]) != min(3, b)
print(
    "ok" if not bad and used else "FAIL", n, "patterns, wrong", bad, ", answered by the anchor table", used, "of", 6 * n
)


def variant(limit, k, w):
    """this test on a copy of the index whose an.bin is built with these settings; its last line"""
    tmp = tempfile.mkdtemp(prefix="an_", dir=os.environ.get("TMPDIR"))
    try:
        for e in os.listdir(sys.argv[1]):
            a = os.path.join(sys.argv[1], e)
            if not os.path.isdir(a):
                shutil.copy(a, tmp)
                continue
            os.mkdir(os.path.join(tmp, e))
            for f in os.listdir(a):  # the other files are only read
                if f != "an.bin":
                    os.symlink(os.path.realpath(os.path.join(a, f)), os.path.join(tmp, e, f))
            exe = os.path.join(common.HERE, "..", "ilogs_search", os.environ.get("ILOGS_BIN", "build"), "ilogs_anchor")
            made = subprocess.run(
                [exe, os.path.join(tmp, e), "4", str(k), str(w)],
                env=dict(os.environ, ILOGS_AN_LIM=str(limit)),
                capture_output=True,
                text=True,
            )
            if made.returncode:
                return "FAIL ilogs_anchor " + made.stderr[-200:]
        out = subprocess.run(
            [sys.executable, os.path.abspath(__file__), tmp, str(max(40, n // 3))],
            env=dict(os.environ, AN_VARIANT="1"),
            capture_output=True,
            text=True,
        )
        return (
            (out.stdout.strip().split("\n") or ["FAIL no output"])[-1]
            if not out.returncode
            else "FAIL " + out.stderr[-300:]
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if not os.environ.get("AN_VARIANT"):
    ok = not bad and used
    for limit, k, w in ((2, 24, 24), (5, 24, 24), (300, 24, 24), (60000, 16, 8), (1024, 8, 2)):
        line = variant(limit, k, w)
        print("limit", limit, "k", k, "w", w, ":", line)
        ok = ok and line.startswith("ok")
    print("ok" if ok else "FAIL", "with 5 other tables")
