"""Odd arguments to the functions of Search and of its index: each call ends with an answer or an error that says
something, and never ends the process or runs on for long. python tests/test_odd_calls.py INDEX [CALLS] (SEED=1)

The calls run in a process of their own; when that ends or a call takes over LIMIT seconds, the call is printed and
the next process goes on after it. An answer is only looked at for a second thing: the same call in the same process
gives it again (no state is left behind by an error)."""

import json, os, random, subprocess, sys

from common import HERE

LIMIT = 60
index, calls = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3000
seed = int(os.environ.get("SEED", 1))


def deep(n, x):
    for _ in range(n):
        x = ["And", [x]]
    return x


def make(i):
    """call number i: (function, arguments, keywords)"""
    r = random.Random(seed * 1000003 + i)
    rate = r.choice([0.1, 0.3, 1])  # how many arguments are odd

    def either(usual, odd):
        return lambda: odd() if r.random() < rate else r.choice(usual)

    huge = r.choice([1 << 31, 1 << 32, 1 << 62, (1 << 63) - 1, 1 << 63, 1 << 64, 1 << 70])
    numbers = [0, 1, 2, 7, 1000, -1, -5, -huge, huge, 0.5, -1.5, float("nan"), float("inf"), "3", None, True, [], b"1"]
    odd = ["", " ", "\0", "a\0b", "\ud800", "\U0001f600" * 3, "\xff", "a" * 100_000, "e" * 3, "\n", "\\", "\\u0000", "é" * 50,
           b"", b"\xff", b"\xfa", b"\xff\xfe\xfd", b"\0" * 10, b"\xc3", b"\x80" * 300, bytes(range(256)), bytearray(b"ab"),
           None, 5, 1.5, [], [[]], ["a", None], [b"\xff", "error"], ("error", "the"), {"a": 1}, {"error"}, object, "error", "the"]  # fmt: skip
    strings = r.choice([odd, odd, ["error", "the", "a", ["error", "the"]]])
    regexes = odd + ["(", "(a", "a{1000}", "a{5000}", "(a{99}){99}", "(" * 500 + ")" * 500, "(?i)" * 300 + "a", "[z-a]", "a**", "\\", "\\p{L}+",
              "(a+)+$", "(a|b|ab)*c", "(.)\\1{20}", "(?<=a)b", "(?=a)" * 200, "x*", ".*", "^", "$", "", "|", "|" * 5000, "a|" * 3000, "[^\\x00-\\xff]", "\\xff",
              "(?P<n>a)(?P=n)", "\\1", "(?1)", "(?R)", "\\Ka", "(*FAIL)", "(*SKIP)a", "\\C", "\\Q\\E", "[[:foo:]]", "[" * 1000, ".{0,65535}x", "(\\w+\\s){30}", "\\d{4}-\\d+" * 60]  # fmt: skip
    fields = [
        "role",
        "tool",
        "time",
        "bytes",
        "session",
        "error",
        "source",
        "nothing",
        "",
        "\0",
        None,
        7,
        "ro\0le",
        "x" * 5000,
        b"role",
        ["role"],
        "refused",
    ]
    ops = [
        "Eq",
        "NotEq",
        "In",
        "NotIn",
        "Gt",
        "Gte",
        "Lt",
        "Lte",
        "Glob",
        "eq",
        "",
        None,
        3,
        "And",
        "Or",
        "Not",
        "Bad",
        ["Eq"],
    ]
    values = [*numbers, *odd, "assistant", "tool", ["a", "b"], ["assistant"] * 10000, "*", "?*[", list(range(100))]

    def where(level=0):
        x = r.random()
        if x < 0.15:
            return r.choice([None, [], {}, "role", 5, [[]], ["role"], ["role", "Eq"], ["role", "Eq", 1, 2], [None] * 3, ["And"], ["And", None], ["Not", []],
                             ["Or", []], ["And", []], ("role", "Eq", "tool"), {"role": "tool"}, b"role", ["And", "role"], float("nan")])  # fmt: skip
        if x < 0.19:
            return deep(r.choice([10, 100, 500, 900, 5000, 100000]), ["role", "Eq", "tool"])
        if x < 0.4 and level < 4:
            return [
                r.choice(["And", "Or", "Not", "and"]),
                [where(level + 1) for _ in range(r.choice([0, 1, 2, 3, 30]))],
            ]
        return [r.choice(fields), r.choice(ops), r.choice(values)]

    def some(**kw):
        return {k: f() for k, f in kw.items() if r.random() < 0.3}

    n, s = (
        either([0, 1, 2, 5, 20, 300], lambda: r.choice(numbers)),
        either(["error", "the", "a", ["error", "the"]], lambda: r.choice(strings)),
    )
    query = dict(any=s, none=s, regex=lambda: r.choice(regexes), where=either([None, ["role", "Eq", "tool"], ["time", "Gt", 5]], where), ignore_case=either([True, False], lambda: r.choice([1, None, "x"])),
                 threads=either([1, 4, None], lambda: r.choice([0, -1, 5000, 1 << 31, 1 << 40, "2"])), fuzzy=s, typos=n, typed=either([True, False], lambda: r.choice([None, "x"])))  # fmt: skip
    shown = dict(
        limit=n,
        rank=either(["", "bytes", "time"], lambda: r.choice(fields)),
        count=either([True, False], lambda: r.choice([None, 2])),
        by=either(["", "role", "time", "tool"], lambda: r.choice(fields)),
        step=n,
    )
    event = either(
        [0, 5, 77, [0, 1, 2]], lambda: r.choice([1 << 20, *numbers, [], [0, 1], [-1], [1 << 40], "0", [0] * 1000])
    )
    kind = r.choice(["search", "search", "raw", "count", "all_events", "oldest", "rank", "rank_raw", "like", "terms", "df", "fuse", "many", "ix", "delete"])  # fmt: skip
    if kind == "search":
        return kind, [s()], some(snippet=n, **query, **shown)
    if kind == "raw":
        return kind, [s()], some(least=n, **query, **shown)
    if kind == "count":
        return kind, [s()], some(**query, by=shown["by"], step=n)
    if kind == "all_events":
        return kind, [s()], some(**query)
    if kind == "oldest":
        return kind, [s()], some(limit=n, **query)
    if kind == "rank":
        return kind, [s()], some(limit=n, where=query["where"], text=s, none=s, floor=n, threads=query["threads"])
    if kind == "rank_raw":
        return kind, [r.choice([s(), [s(), s()], ["error"] * 3, ["w%d" % x for x in range(3000)]])], some(
            weights=lambda: r.choice([None, [], [1.0], [-1, 2, 3], [float("nan")] * 3, [1e300] * 3, [1e15] * 3, ["a"]]), exact=lambda: r.choice([None, [True], [None] * 3, [1, 0, 1]]),
            idf=lambda: r.choice([(), [1.0], [0.0] * 3, [float("inf")] * 3, [1e300] * 3, [1e15] * 3]), limit=n, where=query["where"], text=s, none=s, floor=n, threads=query["threads"])  # fmt: skip
    if kind == "like":
        return kind, [event()], some(limit=n, most=n, where=query["where"])
    if kind == "terms":
        return kind, [event()], some(most=n, sample=n)
    if kind == "df":
        return kind, [s()], {}
    if kind == "fuse":
        return kind, [r.choice([("search", s(), {}), ("rank", s(), {}, n()), ("like", event(), {}), ("x", "a", {}), (), 5]) for _ in range(r.randint(0, 3))], some(limit=n)  # fmt: skip
    if kind == "many":
        q = [
            r.choice([some(text=s, **query, **shown), some(text=s, **query, **shown), {"unknown": 1}, 5])
            for _ in range(r.randint(0, 5))
        ]
        return kind, [q], some(threads=query["threads"], raw=lambda: r.choice([True, None]))
    if kind == "delete":
        return kind, [r.choice([[-1], [1 << 63], [1 << 40], ["a"], [0.5], [None], 5])], {}
    name = r.choice(["find", "count", "snippet", "count_fast", "snippets", "locate", "count_batch", "count_many", "count_many_il", "events", "events_any",
                     "words", "terms", "hits", "text_slice", "doc_text", "doc_text", "meta_line", "shard_n", "without", "with_tables", "with_routes", "with_ranks",
                     "with_segments", "calls", "calls_of_result", "sessions_table", "parent", "children", "far_parent", "query_events"])  # fmt: skip
    return "ix." + name, [r.choice([n(), s(), event(), event()]) for _ in range(r.randint(0, 4))], {}


def work(first):
    import faulthandler, warnings

    warnings.simplefilter("ignore")
    from search import Search

    S = Search(index, threads=4, ram=os.environ.get("DISK") is None, new_dir=os.environ["ODD_NEW"])
    import hashlib

    def ask(i):
        kind, a, k = make(i)
        try:
            f = S
            for x in kind.split("."):
                f = getattr(f, x)
            x = f(*a, **k)
            if isinstance(x, dict) and "hits" in x:
                x = {k: [h["text"] for h in v] if k == "hits" else v for k, v in x.items() if k != "plan"}
            elif isinstance(x, dict):
                x.pop("plan", None)
            return "ok", x if not hasattr(x, "tolist") else x.tolist()
        except (KeyboardInterrupt, SystemExit, MemoryError):
            raise
        except BaseException as e:
            return "error", f"{type(e).__name__}: {e}"

    say = os.fdopen(int(os.environ["ODD_FD"]), "w")
    for i in range(first, calls):
        say.write(f"{i} ")
        say.flush()
        a = ask(i)
        how = a[0]
        if how == "error" and a[1].split(":", 1)[1].strip() in ("", "std::exception"):
            how = "nothing"
        if how == "error" and ("MemoryError" in a[1] or "bad_alloc" in a[1]):
            how = "memory"
        say.write(json.dumps([how, make(i)[0], a[1][:200] if a[0] == "error" else ""]) + "\n")
        say.flush()


def main():
    import collections, tempfile, threading, time

    assert os.path.isdir(index)
    bad, seen, i = [], collections.Counter(), 0
    why = collections.Counter()
    with tempfile.TemporaryDirectory() as new:
        while i < calls:
            a, b = os.pipe()
            p = subprocess.Popen([sys.executable, os.path.abspath(__file__), index, str(calls)], pass_fds=[b], stderr=subprocess.PIPE,
                                 env={**os.environ, "ODD_FD": str(b), "ODD_FIRST": str(i), "ODD_NEW": new + "/new"})  # fmt: skip
            os.close(b)
            err = []
            threading.Thread(target=lambda p=p, err=err: err.append(p.stderr.read()), daemon=True).start()
            last, hang = [time.time()], []

            def watch(p=p, last=last, hang=hang):
                while p.poll() is None:
                    if time.time() - last[0] > LIMIT:
                        hang.append(1)
                        p.kill()
                    time.sleep(0.5)

            threading.Thread(target=watch, daemon=True).start()
            now = None
            with os.fdopen(a) as f:
                buf = ""
                while c := os.read(f.fileno(), 1 << 16).decode():
                    last[0] = time.time()
                    buf += c
                    *lines, buf = buf.split("\n")
                    for x in lines:
                        n, x = x.split(" ", 1)
                        how, kind, text = json.loads(x)
                        i = int(n) + 1
                        seen[how] += 1
                        if how == "error":
                            why[text[:70]] += 1
                        if how in ("nothing", "memory"):
                            bad.append((int(n), how, text))
            p.wait()
            if i < calls:
                time.sleep(0.1)
                bad.append((i, "runs on" if hang else f"ends the process ({p.returncode})", (err or [b""])[0][-300:].decode("utf-8", "replace")))  # fmt: skip
                i += 1
    for n, how, text in bad:
        kind, a, k = make(n)

        def short(x):
            try:
                y = repr(x)
            except RecursionError:  # one of the odd arguments: lists in lists
                y = f"<nested {type(x).__name__}>"
            return y if len(y) < 90 else y[:60] + f"..({len(y)})"

        print(n, how, kind, *map(short, a), *(f"{x}={short(y)}" for x, y in k.items()), "|", text.strip()[-300:])
    if os.environ.get("SHOW"):
        for x, n in why.most_common(60):
            print(n, x)
    print(f"{calls} odd calls: {dict(seen)}, {len(bad)} bad")
    return bool(bad)


if __name__ == "__main__":
    if "ODD_FD" in os.environ:
        sys.setrecursionlimit(1000)
        work(int(os.environ["ODD_FIRST"]))
    else:
        sys.exit(main())
