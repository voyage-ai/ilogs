"""Expressions next to strings and other conditions, on events with several lines, against Python's re over the raw
events: what stands at the start and the end of a line, what looks around, and classes that a line break is in. The
segments have from none to very many line breaks, as their events are searched in another way when these are few.
  SEED=1 python tests/test_lines.py FOLDER [EVENTS=300] [SEGMENTS=10] [LOGS.jsonl..]
With LOGS the events are cut from their texts, else they are drawn. ILOGS_BUILD=build_clock: also with the clock for tests"""

import collections, json, os, random, re, shutil, sys, warnings

warnings.simplefilter("ignore")
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, H + "/ilogs_search", H + "/ilogs_search/builders"]
from add import build
from search import Search

W = os.path.abspath(sys.argv[1])
SIZE, SEGMENTS = [int(x) for x in (sys.argv[2:4] + ["300", "10"][len(sys.argv[2:4]) :])]
SEED = int(os.environ.get("SEED", 1))
CLOCK = os.environ.get("ILOGS_BUILD") == "build_clock"
r = random.Random(SEED * 1000003 + SIZE)
WORDS = "error done ok file.py x_1 total: (end) ab zz return 42 7 user Error DONE a, b= - the job-12 docker".split()
real = []
for f in sys.argv[4:]:
    for line in open(f, encoding="utf-8"):
        t = json.loads(line)["text"]
        try:  # what the agent wrote or read, with its line breaks, instead of the JSON around it
            d = json.loads(t)
            t = d["content"] if isinstance(d, dict) and isinstance(d.get("content"), str) else t
        except ValueError:
            pass
        real.append("".join(c if "\t" <= c < "\x7f" else "?" for c in t)[:3000])


def one_line():
    return " ".join(r.choice(WORDS) for _ in range(r.randrange(0, 7)))


def event(breaks):
    if real and r.random() < 0.9:
        t = r.choice(real)
        a = r.randrange(len(t) + 1)
        t = t[a : a + r.choice([5, 60, 400, 3000])]
        return t if breaks else t.replace("\n", " ")
    if not breaks:
        return one_line()
    return "\n".join(one_line() for _ in range(r.randrange(1, 6))) + r.choice(["", "", "\n", "\n\n", " ", "\r\n"])


def short(t, k=None):
    """a piece of the text t in one line, mostly next to a line break"""
    lines = [x for x in t.split("\n") if x] or ["ab"]
    x, k = r.choice(lines), k or r.choice([1, 2, 3, 5, 9])
    c = r.random()
    a = 0 if c < 0.35 else max(0, len(x) - k) if c < 0.7 else r.randrange(len(x))
    return x[a : a + k] or "a"


def expression(t):
    e = re.escape
    i = t.find("\n", r.randrange(len(t) + 1))
    if i < 0:
        i = r.randrange(len(t) + 1)
    k = r.choice([1, 2, 4, 8])
    left, right = t[max(0, i - k) : i].split("\n")[-1], t[i + 1 : i + 1 + k].split("\n")[0]
    A, B, c = e(left or "b"), e(right or "a"), r.choice("abe1 ")
    between = r.choice([r"\s", r"\s+", r"\W", r"\W+", f"[^{c}]", f"[^{c}]+", r"(.|\n)", r"[\s\S]", r"\n", r"[\s\S]*", ".*",
                        r"\s*", r"[\n ]", "[^a-z]", r"$\s", r"\s^", r"\b.*", r"(?!\w)\s", r"(?s:.)", r"\r?\n"])  # fmt: skip
    return r.choice([
        A + "$", A + "$", "^" + B, "^" + B, A + between + B, A + between + B, A + between + B, A + r"(?!\w)", A + r"(?![a-z ])",
        r"(?<!\w)" + B, r"(?<![a-z ])" + B, A + r"(?=\s)", A + r"(?=\n)", r"(?<=\s)" + B, r"(?<=\n)" + B, A + r"\b", r"\b" + B + r"\b",
        "(?m)" + A + "$", "(?m)^" + B, "(?s)" + A + "." + B, "(?s)" + A + ".*" + e(short(t)), "(?i)" + A.upper() + "$", "(?i)^" + B.lower(),
        f"({A}|zzq)$", f"^({B}|zzq)", f"{A}$|^{B}", r"\w+$", r"^\w+", r"\d+$", r"^\W+", r"[a-z]{3,}$", r"^[^\n]{1,9}$", "^$", r"^\s*$", r"\s$",
        f"{A}\\w*$", f"^\\w*{B}", f"{A}.*$", f"^.*{B}", f"^{e(short(t))}.*{A}$", f"{A}(\\s|$)", f"(^|\\s){B}", f"{A}($|,)", r"(\w+)$[\s\S]*^\1",
    ])  # fmt: skip


def as_python(x):
    """Python also finds ^ behind the line break that ends a text, PCRE2 and ilogs do not"""
    return re.sub(r"(?<!\\)(?<!\[)\^", r"(?:\\A|^(?!\\Z))", x)


n, bad = collections.Counter(), 0
shutil.rmtree(W, ignore_errors=True)
for seg in range(SEGMENTS):
    os.makedirs(W)
    few = r.choice([0, 1, 1, 3, 10, 60, SIZE // 2, SIZE])
    with_breaks = set(r.sample(range(SIZE), min(SIZE, few)))
    T = [event(i in with_breaks) for i in range(SIZE)]
    source = [r.choice("aab") for _ in T]
    when = [0] * SIZE  # rank: the time, which an event that is JSON says; without it the newest event comes first
    if not real and r.random() < 0.4:
        for i in r.sample(range(SIZE), SIZE // 2 + 1):
            when[i] = 1782860000 + r.randrange(10**6)
            T[i] = json.dumps({"timestamp": when[i], "content": one_line()}, indent=1 if i in with_breaks else None)
    ends = sorted({SIZE, *(r.randrange(1, SIZE + 1) for _ in range(r.choice([0, 0, 0, 2])))})
    S = None
    for a, b in zip([0] + ends, ends):
        with open(f"{W}/{a}.jsonl", "w") as f:
            for i in range(a, b):
                f.write(json.dumps({"text": T[i], "source": source[i]}) + "\n")
        if S is None:
            build([f"{W}/{a}.jsonl"], W + "/i", 1, 0, (), several=True)
            S = Search(W + "/i")
        else:
            S.add([f"{W}/{a}.jsonl"], threads=1)
    gone = set(r.sample(range(SIZE), SIZE // 20)) if r.random() < 0.3 else set()
    if gone:
        S.delete(gone)
    n["segments"] += len(ends)
    n["with 1 to 1,000 line breaks"] += sum(0 < sum(x.count("\n") for x in T[a:b]) <= 1000 for a, b in zip([0] + ends, ends))
    if CLOCK:
        import ilogs_search
    for _ in range(60):
        t = T[r.choice(sorted(with_breaks))] if with_breaks and r.random() < 0.8 else r.choice(T)
        x, q = expression(t), dict(limit=r.choice([1, 10, 10**6]), threads=r.choice([1, 4]))
        icase = "(?i)" not in x and r.random() < 0.15
        if icase:
            q["ignore_case"] = True
        c = r.random()
        if c < 0.55:
            q["text"] = [short(t) for _ in range(r.choice([1, 1, 2]))]
        elif c < 0.75:
            q["any"] = [short(t), short(r.choice(T))]
        if r.random() < 0.15:
            q["none"] = [short(r.choice(T), 5)]
        if r.random() < 0.25:
            q["where"] = ["source", "Eq", r.choice("ab")]
        c = r.random()
        if c < 0.3:
            q["count"] = True
        elif c < 0.45:
            q["by"] = "source"
        elif c < 0.6 and not real:
            q["rank"] = "time"
        if not real and not any(when) and r.random() < 0.3:  # (the same as long as nothing is escaped)
            q["typed"] = True
        low = (lambda v: v.lower()) if icase else (lambda v: v)
        X = re.compile(as_python(x), re.M | re.A | (re.I if icase else 0))  # \s: of ASCII
        want = [  # (ignore_case does not go for `none`)
            i for i, y in enumerate(T)
            if i not in gone and ("where" not in q or source[i] == q["where"][2]) and all(low(z) in low(y) for z in q.get("text", ()))
            and ("any" not in q or any(low(z) in low(y) for z in q["any"])) and not any(z in y for z in q.get("none", ())) and X.search(y)
        ][::-1]  # fmt: skip
        order = sorted(want, key=lambda i: (-when[i], -i)) if "rank" in q else want
        for clock in [0] + [r.randrange(1, 1 << 40) for _ in range(3)] * CLOCK:
            if CLOCK:
                ilogs_search.set_param("clock", clock)
            try:
                a = S.raw(regex=x, **q)
            except RuntimeError as err:
                n["refused: " + str(err)[:60]] += 1
                continue
            got = [list(a["top"])]
            should = [order[: q["limit"]]]
            if q.get("count"):
                got, should = got + [a["events"]], should + [len(want)]
            if q.get("by"):
                got, should = got + [dict(a["groups"])], should + [dict(collections.Counter(source[i] for i in want))]
            n["searches"] += 1
            n["with a string"] += "text" in q or "any" in q
            n["with a match"] += bool(want)
            if got != should:
                bad += 1
                n["different, " + ("with" if "text" in q or "any" in q else "without") + " a string"] += 1
                if bad < 9:
                    print("DIFFERENT", dict(q, regex=x), "clock", clock, "segments", ends, "got", str(got)[:150], "for", str(should)[:150], flush=True)  # fmt: skip
    if CLOCK:
        ilogs_search.set_param("clock", 0)
    del S
    shutil.rmtree(W)
print(f"lines {SEED}, {SIZE} events: {dict(n)}, {bad} different")
sys.exit(bad > 0)
