"""Which segments a search over many skips (route.bin, index/catalog.hpp): every query must give the same answer with
the bits of the segments one by one, with many of them in one file (ilogs_route merge), and without any; and Catalogs
must keep every segment that holds an event of the answer, with a highest value that is not too low.
  SEED=1 python tests/test_routes.py WORKDIR SEGMENT.. [N=300]"""

import multiprocessing as mp
import os, random, re, subprocess, sys

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H + "/..")
from search import SCORES, Catalog, Search


def answer(pipe, segments):
    s = Search(segments[0], ram=False)
    ix = s.ix.with_segments(1, segments[1:], False)
    assert not any(f.endswith("route.bin") for f in ix.files())
    s.ix = ix
    while True:
        q = pipe.recv()
        pipe.send(ask(s, q))


def ask(s, q):
    out = []
    for k in (10, 0):
        a = dict(q, limit=k, count=not k)
        if a.get("rank") and not k:
            continue
        try:
            x = s.raw(**a)
        except (RuntimeError, ValueError) as e:
            out.append(re.sub(r"\d+", "N", str(e))[:60])
            continue
        out.append(
            (list(map(int, x["top"])), list(map(int, x["scores"])), x["events"] if not k else None, x["regex_gave_up"])
        )
    if not q.get("rank") and not isinstance(out[0], str):
        out.append(list(map(int, s.all_events(**q))))
    return out


if __name__ == "__main__":
    work = sys.argv[1]
    N = int(sys.argv[-1][2:]) if sys.argv[-1].startswith("N=") else 300
    segments = [x for x in sys.argv[2:] if not x.startswith("N=")]
    r = random.Random(int(os.environ.get("SEED", 1)))
    os.makedirs(work, exist_ok=True)
    program = os.path.join(H, "../ilogs_search", os.environ.get("ILOGS_BIN", "build"), "ilogs_route")

    def merged(name, files):
        p = f"{work}/{name}"
        subprocess.run([program, "merge", p, "8", *files], check=True, stdout=subprocess.DEVNULL)
        return p

    route = [s + "/route.bin" for s in segments]
    one = Search(segments[0], ram=False)
    B = one.ix.with_segments(1, segments[1:], False)  # a segment with its own bits each
    assert len(B.files()) and sum(f.endswith("route.bin") for f in B.files()) == len(segments)
    # groups that begin at odd places, one of them merged from merged files, some segments left alone
    n = len(segments)
    cut = sorted(r.sample(range(1, n), 3))
    parts = [route[a:b] for a, b in zip([0] + cut, cut + [n])]
    two = merged("ab", [merged("a", parts[0]), merged("b", parts[1])])
    groups = [two] + ([merged("d", parts[3])] if len(parts[3]) > 1 else [])
    C = B.with_routes(groups, False)
    assert sum(f.endswith("route.bin") for f in C.files()) == len(parts[2]) + (
        len(parts[3]) if len(parts[3]) == 1 else 0
    )
    os.environ["ILOGS_NOROUTE"] = "1"
    catalogs = [Catalog(route), Catalog([two] + parts[2] + parts[3]), Catalog([merged("all", [two] + route[cut[1] :])])]
    # the same segments in a process that does not read any bits
    ctx = mp.get_context("spawn")
    other, theirs = ctx.Pipe()
    ctx.Process(target=answer, args=(theirs, segments), daemon=True).start()

    base, at = [0], 0
    for i in range(n):
        base.append(base[-1] + B.text_slice(i, 0, B.shard_n(i) - 1).count(b"\xff"))
    texts = []
    for i in r.sample(range(n), min(n, 40)):
        x = B.text_slice(i, 0, B.shard_n(i) - 1).split(b"\xff")[1:]
        texts += r.sample(x, min(len(x), 20))
    values = {f: set() for f in ("source", "role", "tool", "error", "model", "session")}
    for s in r.sample(segments, min(n, 40)):
        f = open(s + "/cols.txt").read().split("\n")
        v = open(s + "/cols.vals", "rb").read()
        p = 0
        for l in f:
            if l:
                name, _, _, _, k = l.split()
                for _ in range(int(k)):
                    m = int.from_bytes(v[p : p + 4], "little")
                    if name in values:
                        values[name].add(v[p + 4 : p + 4 + m].decode())
                    p += 4 + m
    values = {f: sorted(v) for f, v in values.items()}
    times = [
        int(x) for x in B.query([], [], None, False, False, ["time", "Gte", 1], 5000, False, "", 1, 8, "time")["scores"]
    ]

    def piece(most):
        t = r.choice(texts)
        m = r.randint(1, most)
        a = r.randrange(max(1, len(t) - m))
        return t[a : a + m].decode("utf-8", "ignore") or "a"

    def where(depth=0):
        c = r.random()
        if c < 0.12 and depth < 2:
            return [r.choice(["And", "Or"]), [where(depth + 1) for _ in range(r.randint(1, 3))]]
        if c < 0.18 and depth < 2:
            return ["Not", where(depth + 1)]
        if c < 0.6:
            f = r.choice(list(values))
            v = r.choice(values[f]) if r.random() < 0.9 else "no such value"
            if r.random() < 0.2:
                return [f, r.choice(["In", "NotIn"]), [v, r.choice(values[f])]]
            return [f, "Eq" if r.random() < 0.9 else "NotEq", v]
        if c < 0.8 and times:
            t = r.choice(times) + r.randint(-4000, 4000)
            if r.random() < 0.6:
                return [
                    "And",
                    [["time", "Gte", t], ["time", "Lt", t + r.choice([1, 100, 7200, 86400, 9 * 86400, 90 * 86400])]],
                ]
            return ["time", r.choice(["Gt", "Gte", "Lt", "Lte", "Eq"]), t]
        if c < 0.97:
            return [r.choice(SCORES), r.choice(["Gte", "Lte", "Gt", "Lt"]), r.random()]
        return [r.choice(["no field", "bytes", "tool"]), "Gte", r.randrange(3000)]

    wrong = kept = held = asked = 0
    for i in range(N):
        q, c = {}, r.random()
        if c < 0.45:
            q["text"] = [piece(r.choice([4, 12, 40])) for _ in range(r.choice([1, 1, 2]))]
        elif c < 0.55:
            q["any"] = [piece(30), piece(30)]
        elif c < 0.72:
            x = [re.escape(re.sub(r"[^ -~]", "", piece(20))) for _ in range(3)]
            lines = r.choice(texts).decode("utf-8", "replace").split("\n")  # ^ and $ are at lines
            line, m = r.choice(lines), r.randint(1, 12)
            start, end = re.escape(line[:m]), re.escape(line[-m:])
            letter = r.choice("aelnrst")
            q["regex"] = r.choice(
                [
                    x[0] + r"\w*",
                    f"({x[0]}|{x[1]})",
                    x[0] + ".*" + x[1],
                    f"(?i){x[0]}",
                    rf"{x[0]}[0-9a-f]+{x[1]}",
                    r"\d+ " + x[2],
                    r"\b" + x[0][:9],
                    f'(?<="){x[0][:5]}',
                    f"(^|{x[1]}){x[0][:3]}",
                    f"{x[0]}$" + r.choice(["", x[1]]),
                    f"^({start}|{x[1]})",
                    f"({end}|{x[1]})$",
                    # strings that a segment is asked for as they are (Needed): cut at letters in both cases, more than
                    # one way, optional and repeated parts, what lookarounds find, events with line breaks
                    f"[{letter}{letter.upper()}]{x[1]}",
                    f"({x[0]}|{x[1]}).{{0,30}}({x[2]}|{start})",
                    f"({x[0]})?{x[1]}",
                    f"({x[0][:6]}){{2,3}}",
                    f"(?=.*{x[0]}).*{x[1]}",
                    f"(?!{x[0]}){start}",
                    end + r.choice(["\n", r"\n"]),
                    f"(?i:{x[0]}){x[1]}",
                ]
            )
        elif c < 0.8:
            y, q["typos"] = list(piece(40)), r.choice([1, 1, 2, 3])
            for _ in range(r.randint(1, q["typos"])):
                p = r.randrange(len(y))
                y[p : p + r.randint(0, 1)] = r.choice(["", "x", r.choice(y), "_"])
                y = y or ["a"]
            q["fuzzy"] = "".join(y)
        if r.random() < 0.15:
            q["none"] = [piece(6)]
        if r.random() < 0.25 and "fuzzy" not in q:
            q["ignore_case"] = True
            if "text" in q:
                q["text"] = [x.swapcase() if x.isascii() else x for x in q["text"]]
        if r.random() < 0.55 or not q:
            q["where"] = where()
        if r.random() < 0.3:
            q["rank"] = r.choice(SCORES + ("time",))
        q["typed"] = r.random() < 0.5
        other.send(q)
        got = []
        for ix in (B, C):
            one.ix = ix
            got.append(ask(one, q))
        right = other.recv()
        if got != [right, right]:
            wrong += 1
            print(
                "differs",
                i,
                {
                    k: v if k != "text" else len(v)
                    for k, v in q.items()
                    if k in ("where", "rank", "typed", "ignore_case")
                },
                [str(x)[:150] for x in got + [right]],
            )
            continue
        if isinstance(right[0], str):
            continue
        need, sc = {}, right[0][1]
        events = right[0][0] if q.get("rank") else right[-1]
        seg = 0
        for j, e in sorted(enumerate(events), key=lambda x: x[1]):
            while base[seg + 1] <= e:
                seg += 1
            need[seg] = max(need.get(seg, 0), sc[j] if q.get("rank") else 0)
        for c in catalogs:
            left, most, _ = c.route(**q)
            most = dict(zip(map(int, left), map(int, most)))
            if not set(need) <= set(map(int, left)) or q.get("rank") and any(most[s] < v for s, v in need.items()):
                wrong += 1
                print("left out", i, sorted(set(need) - set(map(int, left)))[:5], q.get("where"), q.get("rank"))
                break
        kept, held, asked = kept + len(left), held + len(need), asked + 1
    assert not wrong, f"{wrong} of {N} wrong"
    # segments added one by one: every 3 in one file, every 3 such files in one; the same after opening the index again
    A = Search(segments[0], ram=False, new_dir=f"{work}/new")
    for s in segments[1:]:
        A.new.append((s, []))
        ix, old = A._together(A.ix.with_segments(A.ix.num_shards, [s], False), 3)
        A._state(ix)
        [os.remove(f) for f in old]  # as add() does
    A = [A, Search(segments[0], ram=False, new_dir=f"{work}/new")]
    for x in A:
        assert sum(f.endswith("route.bin") for f in x.ix.files()) == 1 + (n - 1) % 3, x.groups["routes"]
        assert sum(k for _, k in x.groups["routes"]) == (n - 1) // 3 * 3
        assert len([f for f in os.listdir(work + "/new") if re.fullmatch(r"routes_\d+.bin", f)]) == len(
            x.groups["routes"]
        )
        for t in r.sample(texts, 100):
            q = dict(text=t[:30], limit=0, count=True)
            assert (
                x.raw(**q)["events"] == B.query([[t[:30]]], [], None, False, False, None, 0, True, "", 1, 8)["events"]
            )
    print(
        f"ok {N} queries over {n} segments: asked {kept / asked:.1f} segments on average, {held / asked:.1f} hold a match"
    )
