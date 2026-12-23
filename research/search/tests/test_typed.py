"""Expressions and strings as typed (typed=True) against Python's re on the decoded messages of the events, for ^, $ and \\b: test_typed.py INDEX. Events count as right when a decoded
message matches; the search may also match JSON around it, so only misses are errors and extra events are reported"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from search import Search
S = Search(sys.argv[1]); ix = S.ix; docs = [d for s in range(ix.num_shards) for d in ix.text_slice(s, 0, ix.shard_n(s) - 1).split(b"\xff")[1:]]; M = []
def strs(x):
    if isinstance(x, str): yield x
    for v in x.values() if isinstance(x, dict) else x if isinstance(x, list) else (): yield from strs(v)
for d in docs:
    try: M.append(list(strs(json.loads(d))))
    except ValueError: M.append([d.decode("utf-8", "replace")])
for p in ("^def ", "^import |^from ", r"\.py$", r"^class \w+", r"\bgit\b", "^#", r"^\s*return$", r"^error", r";$", r"^(FAIL|ERROR)", r"\bfoo", r"^\d+ passed"):
    want = {i for i, m in enumerate(M) if any(re.search(p, y, re.M) for y in m)}; got = set(S.raw(regex=p, typed=True, limit=len(docs))["top"]); old = set(S.raw(regex=p, limit=len(docs))["top"])
    print(f"{p:22s} right {len(want):5d}  missed {len(want - got):3d}  extra {len(got - want):4d}  | without typed: missed {len(want - old)}")
