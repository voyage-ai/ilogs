"""A change of the index that fails while state.json is written (as on a full disk) leaves everything as it was, for the
same Search and for the next one: add, merge, delete, tabulate.
  python tests/test_failed.py FOLDER"""

import json, os, shutil, sys

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, H + "/ilogs_search/builders"]
from add import build
from search import Search

W = sys.argv[1]
shutil.rmtree(W, ignore_errors=True)
os.makedirs(W)


def logs(k, n=30):
    with open(f"{W}/{k}.jsonl", "w") as f:
        for i in range(n):
            f.write(json.dumps({"text": f"event {k}.{i} common", "metadata": {"source": f"from {k}"}}) + "\n")
    return f"{W}/{k}.jsonl"


def shown(S):
    """all that a search sees: the events with their numbers, and counts with and without the table"""
    r = S.search("event", limit=10**6, count=True)
    n = [S.count(x) for x in ("common", "event", ".7 ", "event 2.")]
    return [(h["id"], h["text"]) for h in r["hits"]], r["events"], n


def fails(S, change):
    """state.json can not be written during this change"""
    os.mkdir(S.new_dir + "/state.json.tmp")
    try:
        change()
    except OSError:
        return
    finally:
        os.rmdir(S.new_dir + "/state.json.tmp")
    raise AssertionError("no error")


bad = []


def same(what, a, b):
    if a != b:
        bad.append(what)
        print("DIFFERENT", what, str(a[1:]), "for", str(b[1:]), len(set(a[0]) ^ set(b[0])), "other events", flush=True)


def opened(what, index, want):
    try:
        same(what + ", opened again", shown(Search(index)), want)
    except Exception as e:
        bad.append(what)
        print("DIFFERENT", what, "can not be opened:", type(e).__name__, flush=True)


def index(name):
    build([logs(0)], f"{W}/{name}", 2, 0, (), several=True)
    S = Search(f"{W}/{name}")
    for k in (1, 2, 3):
        S.add([logs(k)], threads=2)
    S.delete([3, 31, 40, 65, 100])
    return S, f"{W}/{name}"


for change in ("merge", "merge, drop", "merge the last two, drop", "delete", "add", "tabulate", "tabulate again"):
    for then in ("delete", "add", "merge", "merge, drop", "tabulate"):
        what = f"{change} failed, then {then}"
        S, at = index("i")
        if change == "tabulate again":
            S.tabulate(2)
            S.add([logs(4)], threads=2)
        before = shown(S)
        fails(
            S,
            {
                "merge": lambda: S.merge(threads=2),
                "merge, drop": lambda: S.merge(threads=2, drop=True),
                "merge the last two, drop": lambda: S.merge(threads=2, last=2, drop=True),
                "delete": lambda: S.delete([50, 51]),
                "add": lambda: S.add([logs(5)], threads=2),
            }.get(change, lambda: S.tabulate(2)),
        )
        same(what + ": before it", shown(S), before)
        opened(what + ": before it", at, before)
        try:
            texts = [t for _, t in before[0]]
            if then == "delete":
                d, gone = before[0][20]
                S.delete([d])
                texts.remove(gone)
            elif then == "add":
                S.add([logs(6)], threads=2)
                texts = [f"event 6.{i} common" for i in reversed(range(30))] + texts
            elif then == "tabulate":
                S.tabulate(2)
            else:
                S.merge(threads=2, drop="drop" in then)
            now = shown(S)
            n = [sum(x in t for t in texts) for x in ("common", "event", ".7 ", "event 2.")]
            same(what, ([t for _, t in now[0]], *now[1:]), (texts, len(texts), n))
            opened(what, at, now)
        except Exception as e:
            bad.append(what)
            print("DIFFERENT", what, type(e).__name__, str(e)[:100], flush=True)
        shutil.rmtree(at)
        shutil.rmtree(at + ".new")

shutil.rmtree(W)
assert not bad, f"{len(bad)} different"
print("ok")
