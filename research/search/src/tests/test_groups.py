"""Expressions with two repeats beside each other in a group that is referred to, on events with one byte many times: a
search counts the events that Python's re finds. python tests/test_groups.py WORKDIR"""

import json, os, re, shutil, sys

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, H + "/ilogs_search/builders", H + "/ilogs_search/builders"]
from add import build
from search import Search

W = os.path.abspath(sys.argv[1])
shutil.rmtree(W, ignore_errors=True)
os.makedirs(W)
some = ["aa a _", "x 11 ab 1 _", "aa _"]
events = [some[i % 3] if i < 30 else f"xy {i}" for i in range(300)]
with open(f"{W}/a.jsonl", "w") as f:
    f.writelines(json.dumps({"text": t, "metadata": {"session": "s"}}) + "\n" for t in events)
build([f"{W}/a.jsonl"], f"{W}/index", 2, 0, ())
S = Search(f"{W}/index")
wrong = []
for p in (r"((?:[ab]*?){2})\1[a-c]\W+?", r"(\w+\w*)\W.*\1 _", r"([a-z]+\w*) .*\1 _", r"([0-9]+[a-z0-9]*) .*\1 _"):
    want, got = sum(bool(re.search(p, t)) for t in events), S.search(regex=p, count=True)["events"]
    assert want in (10, 20, 30)
    if got != want:
        wrong.append((p, got, want))
assert not wrong, f"(expression, events, events that re finds): {wrong}"
shutil.rmtree(W)
print("ok")
