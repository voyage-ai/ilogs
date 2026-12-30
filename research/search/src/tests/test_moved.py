"""A segment built by add.build holds its text: it answers the same after its folder is moved and the prepared parts
are gone.
  ILOGS_BUILD=build ILOGS_BIN=build python tests/test_moved.py INDEX FILE.jsonl WORKDIR"""

import os, random, shutil, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../ilogs_search/builders")
from add import build
from search import Search

index, logs, work = sys.argv[1:4]
shutil.rmtree(work, ignore_errors=True)
os.makedirs(work)
S = Search(index, new_dir=work + "/unused")
here = os.getcwd()
os.chdir(work)  # a relative path, as a caller may give it
parts, _ = build(os.path.join(here, logs) if not os.path.isabs(logs) else logs, "seg", 8, S.ix.mean, ())
os.chdir(here)
assert not os.path.exists(work + "/seg/parts.txt") and os.path.exists(work + "/seg/text.bin")


def answers(folder):
    X = Search(index, new_dir=work + "/unused")
    first = X.ix.num_shards
    X._state(X.ix.with_segments(first, [folder]))
    texts = X.ix.text_slice(first, 0, X.ix.shard_n(first) - 1).split(b"\xff")[1:]
    r = random.Random(4)
    out = []
    for t in r.sample(texts, min(60, len(texts))):
        if len(t) < 12:
            continue
        a = r.randrange(len(t) - 8)
        w = t[a : a + r.randint(4, 8)]
        if b"\n" in w or not w.isascii():
            continue
        w = w.decode()
        out.append((X.count(w, typed=False), X.raw(w, limit=20, count=True, typed=False)["top"]))
        assert out[-1][0] >= 1
    return len(texts), texts, out


before = answers(work + "/seg")
os.makedirs(work + "/elsewhere")
shutil.move(work + "/seg", work + "/elsewhere/moved")
shutil.rmtree(work + "/seg.prep")
after = answers(work + "/elsewhere/moved")
assert before == after, "answers differ after the move"
print(f"ok {before[0]} events, {len(before[1])} texts and {len(before[2])} queries the same after the move")
shutil.rmtree(work)
