"""Each step of a build fails: at once, in the middle (its process is killed), and after it has said all that it says. A plain
build, add() and merge() then end soon with the error of this step, nothing of the segment is left, and the next add() works.
A merge that lost its files to another Search raises Changed. python tests/test_step_fails.py WORKDIR"""

import glob, json, os, shutil, sys, threading, time

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, H + "/ilogs_search/builders", H + "/ilogs_search/builders"]
import add
from search import Changed, Search

W = os.path.realpath(sys.argv[1])
shutil.rmtree(W, ignore_errors=True)
os.makedirs(W)
real, real_python, seen = add.run, add.run_python, []


def logs(k):
    with open(f"{W}/{k}.jsonl", "w") as f:
        for i in range(30):
            f.write(json.dumps({"text": f"event {k}.{i} common", "metadata": {"source": "s", "session": k}}) + "\n")
    return f"{W}/{k}.jsonl"


class Kill(set):
    """the processes of a build: the one of the step is killed as soon as it runs"""

    def __init__(self, all):
        self.all = all

    def add(self, p):
        self.all.add(p)
        time.sleep(0.002)
        p.kill()

    def discard(self, p):
        self.all.discard(p)


def failing(function, at, name, how):
    """run or run_python of add.py; at: where its arguments have the name of the step"""

    def f(*a, live=None, **k):
        step = os.path.basename(a[at])
        seen.append(step)
        if step != name:
            return function(*a, live=live, **k)
        if how == "at once":
            raise RuntimeError(f"{name} has failed")
        function(*a, live=Kill(live) if how == "killed" and live is not None else live, **k)
        raise RuntimeError(f"{name} has failed")

    return f


def fail(name, how=""):
    add.run, add.run_python = failing(real, 0, name, how), failing(real_python, 1, name, how)


def there():
    memory = glob.glob("/dev/shm/ilogs_da" + W.replace("/", "_") + "*")
    return sorted(memory + [x for x in glob.glob(f"{W}/*") + glob.glob(f"{W}/new/*") if x[-6:] != ".jsonl"])


def ends(what, change, name, error=RuntimeError):
    said = []

    def work():
        try:
            change()
            said.append(AssertionError("no error"))
        except Exception as e:
            said.append(e)

    t = threading.Thread(target=work, daemon=True)
    t.start()
    t.join(120)
    if t.is_alive():
        print(what, "waits for ever", flush=True)
        os._exit(1)
    assert type(said[0]) is error and name in str(said[0]), (what, said)


add.build([logs("a")], f"{W}/index", 2, 0, (), several=True)
S = Search(f"{W}/index", new_dir=f"{W}/new")
S.add(logs("b"), threads=2)
S.add(logs("c"), threads=2)
S.delete(text="event b.7 ")
state = lambda: open(f"{W}/new/state.json", "rb").read()
logs("d")
changes = {
    "build": lambda: add.build([f"{W}/d.jsonl"], f"{W}/plain", 2, 0, (), several=True),
    "add": lambda: S.add(f"{W}/d.jsonl", threads=2),
    "merge": lambda: S.merge(threads=2, drop=True),
}
steps = {}
for what, change in changes.items():  # which steps each of them has: it fails in none, but its last word does
    fail("")
    seen.clear()
    if what == "build":
        change()
        shutil.rmtree(f"{W}/plain")
        shutil.rmtree(f"{W}/plain.prep", ignore_errors=True)
    else:
        os.mkdir(f"{W}/new/state.json.tmp")
        ends(what, change, "state.json.tmp", IsADirectoryError)
        os.rmdir(f"{W}/new/state.json.tmp")
    steps[what] = sorted(set(seen))
    assert {"ilogs_build2", "ilogs_anchor", "ilogs_words", "fields"} <= set(steps[what]), steps
before, now, n, longest = there(), state(), 0, 0
for what, change in changes.items():
    for name in steps[what]:
        for how in ("at once", "killed", "at its end"):
            fail(name, how)
            t = time.monotonic()
            ends((what, name, how), change, name)
            longest = max(longest, time.monotonic() - t)
            assert there() == before, (what, name, how, "left", set(there()) - set(before))
            assert state() == now and S.count("common") == 89, (what, name, how)
            n += 1

fail("")
O = Search(f"{W}/index", new_dir=f"{W}/new")  # another one merges while S has begun to
add.build, build = lambda *a, **k: (setattr(add, "build", build), O.merge(threads=2), build(*a, **k))[2], add.build
ends("merged by another one", lambda: S.merge(threads=2), "another Search", Changed)
S = Search(f"{W}/index", new_dir=f"{W}/new")
S.add(f"{W}/d.jsonl", threads=2)
S.merge(threads=2)
assert Search(f"{W}/index", new_dir=f"{W}/new").count("common") == 119
shutil.rmtree(W)
print(f"ok: {n} times a step failed, the longest took {longest:.1f} s;", steps)
