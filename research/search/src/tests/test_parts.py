"""Thousands of small files, each with a prepared part of its own, are added and merged: their names are more than Linux
takes as arguments of a program. And a build that is refused leaves the prepared parts that it was given.
python tests/test_parts.py WORKDIR [FILES]"""

import json, os, shutil, sys

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, H + "/ilogs_search/builders"]
import add
from search import Search

W, N = os.path.realpath(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 6000
shutil.rmtree(W, ignore_errors=True)
os.makedirs(W + "/logs")


def log(name):
    with open(f"{W}/logs/{name}.jsonl", "w") as f:
        f.write(json.dumps({"text": f"needle {name}"}) + "\n")
    return f.name


parts, _ = add.build([log("first")], W + "/ix/shard_000", 4, several=True, again=True)
memory, add.memory = add.memory, lambda: 1
try:
    add.build(parts, W + "/ix/shard_000", 4, several=True, again=True)
    raise SystemExit("this build should be refused")
except ValueError as e:
    assert "memory" in str(e), e
finally:
    add.memory = memory
assert all(os.path.exists(parts[0] + x) for x in (".text", ".meta", ".doff", ".moff")), "a refused build took its input"
assert not os.path.exists(W + "/ix/shard_000") and not os.path.exists(W + "/ix/shard_000.plan")
add.build(parts, W + "/ix/shard_000", 4, several=True, again=True)
os.rename(W + "/ix/shard_000.prep", W + "/prep")  # (parts are beside added segments only)
s = Search(W + "/ix")
for b in range(2):
    s.add([log(f"{b}_{i}_" + "x" * 60) for i in range(N)])
s.delete([5])
s.merge()
s.merge(drop=True)
assert s.raw("needle", count=True)["events"] == 2 * N == s.ix.ndocs(), s.ix.ndocs()
assert s.raw(f"needle 1_{N - 1}_", count=True)["events"] == 1
add.Helper.end_all()
print("ok", 2 * N, "parts merged")
