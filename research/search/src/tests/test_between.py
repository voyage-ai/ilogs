"""Lines that start or end between two pieces: A[\\s\\S]*^.*B is not A[\\s\\S]*B, as A and B must not be on one line. Drawn
expressions with ^ $ \\b \\A \\Z in and beside gaps, on events in which their strings mostly stand in the right order, against
PCRE2. (Some events hold all printable bytes: .* counts as a gap only where more than 64 different bytes occur.)
  SEED=1 python tests/test_between.py FOLDER [EXPRESSIONS=60]          (ILOGS_PCRE2: path of libpcre2-8.so)"""

import ctypes
import json
import os
import pickle
import random
import re
import subprocess
import sys

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, H + "/ilogs_search/builders", H + "/ilogs_search/builders"]
W, COUNT = os.path.abspath(sys.argv[1]), int((sys.argv[2:] or [60])[0])
MODES = ["", "ILOGS_SCAN=1", "ILOGS_NOSCAN=1", "ILOGS_NOROWS=1", "ILOGS_SMALL=1", "ILOGS_RX_STEPS=1", "DISK=1"]
MODES += [f"ILOGS_RX_WAY={i} ILOGS_SCAN=1" for i in (1, 2, 3, 4)]
ALL = r"[\s\S]*"
GAP = [ALL, ALL, ".*", r"\s+", "[^x]*", "[^;]*;", r"\n", ALL + "^", "$" + ALL, ALL + "^.*", ".*$" + ALL]
GAP += [
    ".*$" + ALL + "^.*",
    ALL + r"\n",
    ALL + r"\b",
    ALL + r"^\s*",
    ALL + "(?:^|x).*",
    ".*(?:$|x)" + ALL,
    r"[\s\S]+^.*",
]
GAP += [r"[\s\S]{0,60}^.*", r"(?:.*\n)+", r"(?:.*\n)*.*", ALL + "^.*x.*", ALL + "(?=^.*)", ALL + "^.*$" + ALL]
LEFT = [""] * 6 + ["^", "^.*", r"\A", r"\A" + ALL, ALL + "^.*", r"\b", "(?:^|x)", r"\A[\s\S]*^.*"]
RIGHT = [""] * 6 + ["$", ".*$", r"\Z", ALL + r"\Z", ".*$" + ALL, r"\b", "(?:$|x)", "(?!x)"]


def matching(p, ic, T):
    """the numbers of the texts that PCRE2 matches"""
    P, Z = ctypes.c_void_p, ctypes.c_size_t
    x = ctypes.CDLL(os.environ.get("ILOGS_PCRE2", "libpcre2-8.so.0"))
    x.pcre2_compile_8.restype = x.pcre2_match_data_create_8.restype = P
    x.pcre2_compile_8.argtypes = [ctypes.c_char_p, Z, ctypes.c_uint32, P, P, P]
    x.pcre2_match_data_create_8.argtypes = [ctypes.c_uint32, P]
    x.pcre2_match_8.argtypes = [P, ctypes.c_char_p, Z, Z, ctypes.c_uint32, P, P]
    err, at, p = ctypes.c_int(), Z(), p.encode()
    c = x.pcre2_compile_8(p, len(p), 0x400 | 8 * ic, ctypes.byref(err), ctypes.byref(at), None)  # MULTILINE, CASELESS
    m = x.pcre2_match_data_create_8(1, None)
    got = [x.pcre2_match_8(c, t, len(t), 0, 0, m, None) for t in T]
    assert min(got) >= -1, (p, min(got))
    return [i for i, g in enumerate(got) if g >= 0]


def child():
    from search import Search

    S = Search(W + "/index", ram="DISK" not in os.environ)
    asked = bad = 0
    for x, ic, want in pickle.load(open(W + "/work.pkl", "rb")):
        for threads in (1, 4):
            for how in (dict(count=True, limit=0), dict(limit=1), dict(limit=10), dict(count=True, limit=10)):
                a = S.raw(regex=x, ignore_case=ic, threads=threads, **how)
                asked += 1
                if list(map(int, a["top"])) != want[: how["limit"]] or ("count" in how and a["events"] != len(want)):
                    bad += 1
                    if bad < 4:
                        print("DIFFERENT", x, how, a["plan"], a["events"], "of", len(want))
    print(asked, bad)


def main():
    from add import build

    r = random.Random(int(os.environ.get("SEED", 1)))
    letters = "".join(map(chr, range(33, 127)))

    def fill(n):
        return "".join(r.choice(letters + "      \n") for _ in range(n))

    Q, T = [], [fill(r.choice([20, 500, 3000])) for _ in range(300)]
    fixed = [r"A[\s\S]*^.*B", r"A.*$[\s\S]*B", r"A.*$[\s\S]*^.*B", r"A[\s\S]*^.*B.*$[\s\S]*C", r"(?:A.*$|A7)[\s\S]*B"]
    for j in range(COUNT):
        strings = [f"foo{j}q", f"bar{j}z", f"baz{j}w"]
        if j < len(fixed):
            x = fixed[j].replace("A", strings[0]).replace("B", strings[1]).replace("C", strings[2])
        else:
            s = r.sample(strings, r.choice([2, 2, 3])) if r.random() < 0.7 else [r.choice(strings) for _ in range(2)]
            x = r.choice(LEFT) + s[0] + "".join(r.choice(GAP) + y for y in s[1:]) + r.choice(RIGHT)
        Q.append((x, r.random() < 0.1))
        between = ["\n", "\n", " ", "x", "\nx", "x\n", "\n\n", "", ";", " x\n;", fill(5), fill(30), fill(300)]
        for _ in range(60):
            near = re.findall(r"ba[rz]\d+[zw]|foo\d+q", x)
            some = near if r.random() < 0.6 else [r.choice(strings) for _ in range(r.randrange(1, 6))]
            t = "".join(r.choice(between) + (y if r.random() < 0.95 else r.choice(strings)) for y in some)
            T.append(t + r.choice(["", "", "\n", "x", fill(8)]))
    r.shuffle(T)
    os.makedirs(W, exist_ok=True)
    with open(W + "/logs.jsonl", "w") as f:
        f.writelines(json.dumps({"text": t, "source": "a"}) + "\n" for t in T)
    build([W + "/logs.jsonl"], W + "/index", 8, 0, (), several=True)
    B = [t.encode() for t in T]
    Q = [(x, ic, matching(x, ic, B)[::-1]) for x, ic in Q]
    pickle.dump(Q, open(W + "/work.pkl", "wb"))
    asked = bad = 0
    for mode in MODES:
        env = dict(os.environ, LINES_CHILD="1", **dict(y.split("=") for y in mode.split()))
        o = subprocess.run([sys.executable, os.path.abspath(__file__), W], env=env, capture_output=True, text=True)
        L = o.stdout.strip().split("\n")
        if o.returncode:
            sys.exit(f"{mode}: {o.stderr[-2000:]}")
        a, b = map(int, L[-1].split())
        asked += a
        bad += b
        if b:
            print(f"[{mode or 'default'}]", *L[:-1], sep="\n")
    some = sum(bool(w) for *_, w in Q)
    print(f"{COUNT} expressions, {some} of them with matches, {len(T)} events, {asked} searches, {bad} different")
    sys.exit(bad != 0)


if __name__ == "__main__":
    child() if "LINES_CHILD" in os.environ else main()
