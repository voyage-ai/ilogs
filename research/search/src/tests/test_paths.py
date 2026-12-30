"""An index in folders with odd names: spaces, and what glob takes for a pattern. Another index whose name fits such a
pattern stays out of it.  python test_names.py CODE FOLDER"""

import json, os, shutil, sys

code, work = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
sys.path[:0] = [code, code + "/ilogs_search/builders", code + "/ilogs_search/builders"]
import add
from search import Search

shutil.rmtree(work, ignore_errors=True)
bad = 0
for name in ("plain", "aXb", "a*b", "with space", "br[1]ack", "quo'te", "\u00fcn\u00ef", "%s"):
    logs, index = f"{work}/{name}/logs", f"{work}/{name}/index"
    os.makedirs(logs), os.makedirs(index)
    with open(logs + "/my log.jsonl", "w") as f:
        f.writelines(json.dumps({"text": f"hello {i} of {name}"}) + "\n" for i in range(50))
    try:
        add.build([logs + "/my log.jsonl"], index + "/new_0", 4, several=True, again=True)
        got = []
        os.rename(index + "/new_0.prep", work + "/prep")  # (only add() may leave prepared parts beside a segment)
        os.rename(index + "/new_0", index + "/shard_000")
        s = Search(index)
        got.append(s.raw("hello", count=True)["events"])
        s.add([logs + "/my log.jsonl"])
        s.add([logs + "/my log.jsonl"])
        s.delete([60])
        s.merge(drop=True)
        got.append(s.raw(f"of {name}", count=True)["events"])
        got.append(Search(index).raw("hello", count=True)["events"])
        os.rename(work + "/prep", index + "/new_0.prep")
        want = [50, 149, 149]
    except Exception as e:
        got, want = f"{type(e).__name__}: {str(e)[-200:]}", None
    bad += got != want
    print(repr(name), "ok" if got == want else f"WRONG: {got}, not {want}")
add.Helper.end_all()
sys.exit(bool(bad))
