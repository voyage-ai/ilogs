"""A damaged segment never answers wrongly: every file of a copy is damaged in several ways, and the searches give the
answers of the whole segment or an error that names the file, in memory and from a disk. An old segment without
checksums still opens; ilogs_check finds what is wrong.
  SEED=1 python tests/test_damage.py SEGMENT OTHER_SEGMENT WORKDIR [QUESTIONS]      both with checksums (sums.bin)"""

import collections, hashlib, json, os, random, re, shutil, struct, subprocess, sys, warnings
from concurrent.futures import ThreadPoolExecutor

from common import HERE

PROGRAM = os.path.join(HERE, "..", "ilogs_search", os.environ.get("ILOGS_BIN", "build"), "ilogs_check")
HOW = ["bit", "zeros", "cut", "other", "gone", "every", "keys"]  # every: page inside; keys: of listed.bin


def ask(segment, ram, questions):
    from search import Search

    warnings.simplefilter("ignore")
    try:
        S = Search(segment, ram=ram, threads=2, new_dir=segment + ".none")
    except Exception as e:
        return print(json.dumps(["opening", str(e)]))
    for i, (kind, a, k) in enumerate(json.load(open(questions))):
        try:
            r = getattr(S, kind)(*a, **k)
            if kind in ("search", "rank", "like"):  # only a count says the exact number
                r = [[h["id"], h["text"], h["source"]] for h in r["hits"]], r.get("events") if k.get("count") else None
            r = r.tolist() if hasattr(r, "tolist") else r
            print(json.dumps([i, hashlib.md5(json.dumps(r).encode()).hexdigest()]), flush=True)
        except Exception as e:
            print(json.dumps([i, "error", str(e)]), flush=True)


def heads(folder):
    """opens every copy in the folder; a line for each, so that the one that ends the process is known"""
    from search import Search

    for d in sorted(os.listdir(folder)):
        print(d, end=" ", flush=True)
        try:
            Search(f"{folder}/{d}", ram=True, threads=1, new_dir=f"{folder}/none")
            print("opened", flush=True)
        except Exception as e:
            print("message" if "sums.bin" in str(e) or "format" in str(e) else f"other: {e}", flush=True)


def questions(segment, n):
    from search import Search

    S, r = Search(segment), random.Random(int(os.environ.get("SEED", 1)))
    text = lambda: S.ix.doc_text(r.randrange(S.ix.ndocs())).decode("utf-8", "ignore")

    def cut(a, b):
        t = text()
        i = r.randrange(max(1, len(t) - b))
        return t[i : i + r.randint(a, b)].strip("\\") or "error"

    word = lambda: r.choice(re.findall(r"\w{4,}", cut(80, 200)) or ["error"])
    out = []
    for _ in range(n):
        w = r.choice([None, ["role", "Eq", "assistant"], ["time", "Gt", 1000], ["error", "Eq", "error"]])
        out += [("count", [cut(3, 30)], dict(where=w)), ("search", [cut(3, 20)], dict(where=w, count=True)),
                ("count", [word()], dict(by="tool", ignore_case=True)), ("search", [[word(), word()]], {}),
                ("search", [], dict(regex=re.escape(word()) + r"\W+\w+", count=r.random() < 0.5, where=w)),
                ("rank", [word() + " " + word()], {}), ("all_events", [word()], dict(where=w)),
                ("search", [], dict(fuzzy=cut(12, 16), typos=1)), ("like", [r.randrange(S.ix.ndocs())], {}),
                ("search", [word()], dict(rank="bytes"))]  # fmt: skip
    return out


def damage(path, how, r, other):
    b = bytearray(open(path, "rb").read())
    if how == "gone":
        return os.remove(path)
    if how == "bit" and b:
        for page in r.sample(range(len(b) // 4096 + 1), len(b) // 4096 // 100 + 1):
            b[min(len(b) - 1, page * 4096 + r.randrange(4096))] ^= 1 << r.randrange(8)
    elif how == "zeros":
        for page in r.sample(range(len(b) // 4096 + 1), len(b) // 4096 // 100 + 1):
            b[page * 4096 : page * 4096 + 4096] = bytes(len(b[page * 4096 : page * 4096 + 4096]))
    elif how in ("every", "keys"):  # so a page that is read without being compared cannot go unnoticed
        pages = 1 + struct.unpack_from("<Q", b, 16)[0] if path.endswith("/listed.bin") else 1 << 40  # then the keys
        # "every" spares the last page, which most files read when they are opened: no search would run
        for page in range(1, (len(b) + 4095) // 4096 - (how == "every")):
            if (page < pages) == (how == "every"):
                b[min(len(b) - 1, page * 4096 + r.randrange(4096))] ^= 1 << r.randrange(8)
    elif how == "cut":
        del b[r.randrange(len(b)) if b else 0 :]
    elif how == "other" and os.path.exists(other):
        b = open(other, "rb").read()
    os.remove(path)  # it is a link to the good file
    with open(path, "wb") as f:
        f.write(b)


def main():
    segment, other, work = (os.path.abspath(x) for x in sys.argv[1:4])
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 15
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    asked = f"{work}/questions.json"
    json.dump(questions(segment, n), open(asked, "w"))

    def answers(folder, ram):
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "ask", folder, str(int(ram)), asked], text=True,
                           capture_output=True, env={**os.environ, "OMP_NUM_THREADS": "2"}, timeout=300)  # fmt: skip
        v = [json.loads(x) for x in p.stdout.splitlines() if x.endswith("]")]
        return v, p.returncode, p.stderr

    def copy(name, without=()):
        os.makedirs(f"{work}/{name}")
        for f in os.listdir(segment):
            if f not in without:
                os.link(f"{segment}/{f}", f"{work}/{name}/{f}")
        return f"{work}/{name}"

    good = {ram: answers(segment, ram)[0] for ram in (True, False)}
    assert len(good[True]) == 10 * n and good[True] == good[False], "in memory and from the disk"
    old = copy("old", ["sums.bin"])
    v, _, err = answers(old, False)
    assert v == good[True], "without checksums"
    assert subprocess.run([PROGRAM, old], capture_output=True).returncode == 1
    assert subprocess.run([PROGRAM, segment], capture_output=True).returncode == 0
    # sums.bin itself: each bit of its header (core/sums.hpp, SumsHeader: 48 bytes)
    sums = open(f"{segment}/sums.bin", "rb").read()
    for bit in range(48 * 8):
        d = copy(f"heads/{bit:03d}", ["sums.bin"])
        with open(f"{d}/sums.bin", "wb") as f:
            f.write(sums[: bit // 8] + bytes([sums[bit // 8] ^ 1 << bit % 8]) + sums[bit // 8 + 1 :])
    p = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "heads", f"{work}/heads"], text=True, capture_output=True
    )
    said = dict((x.split(" ", 1) + [""])[:2] for x in p.stdout.splitlines())
    wrong = {int(k): v for k, v in said.items() if v != "message"}
    assert p.returncode == 0 and len(said) == 48 * 8 and not wrong, (
        f"header of sums.bin, by bit: {wrong}, ended with {p.returncode}"
    )
    shutil.rmtree(f"{work}/heads")
    kinds = collections.Counter()

    def one(job):
        f, how, ram = job
        d = copy(f"{f}_{how}_{int(ram)}")
        damage(f"{d}/{f}", how, random.Random(f"{f}{how}{os.environ.get('SEED', 1)}"), f"{other}/{f}")
        same = os.path.exists(f"{d}/{f}") and open(f"{d}/{f}", "rb").read() == open(f"{segment}/{f}", "rb").read()
        v, code, err = answers(d, ram)
        c = subprocess.run([PROGRAM, d, "2"], capture_output=True, text=True)
        shutil.rmtree(d)
        assert (c.returncode == 0) == same and (same or f in c.stdout), f"ilogs_check on {f}, {how}: {c.stdout}"
        what = "same"
        if v and v[0][0] == "opening":
            assert f in v[0][1] and not same, f"{f}, {how}: {v[0][1]}"
            return "message at opening"
        for x in v:
            if x != good[ram][x[0]]:
                assert x[1] == "error", f"WRONG: {f}, {how}, ram {ram}, question {x[0]}"
                assert f in x[2] or "damaged" in x[2], f"{f}, {how}: {x[2]}"
                what = "message"
        # a page with numbers that say where to read next is compared before they are used
        assert not code, f"{f}, {how}, ram {ram}: ended with {code} {err[-300:]}"
        assert len(v) == 10 * n, f"{f}, {how}, ram {ram}: {len(v)} answers"
        return what

    files = sorted(os.listdir(segment))
    if os.environ.get("ONLY"):
        files = os.environ["ONLY"].split(",")
    jobs = [(f, how, ram) for f in files if f not in ("parts.txt", "sums.bin") for how in HOW for ram in (True, False)
            if how != "keys" or f == "listed.bin"]  # fmt: skip
    with ThreadPoolExecutor(int(os.environ.get("JOBS", 16))) as pool:
        for (f, how, ram), x in zip(jobs, pool.map(one, jobs)):
            kinds["in memory" if ram else "disk", x] += 1
    shutil.rmtree(work)
    print(f"{len(jobs)} damaged segments, {10 * n} questions each, no wrong answer:",
          *(f"{a}, {x}: {k};" for (a, x), k in sorted(kinds.items())))  # fmt: skip


if __name__ == "__main__":
    if sys.argv[1] == "ask":
        ask(sys.argv[2], sys.argv[3] == "1", sys.argv[4])
    elif sys.argv[1] == "heads":
        heads(sys.argv[2])
    else:
        main()
