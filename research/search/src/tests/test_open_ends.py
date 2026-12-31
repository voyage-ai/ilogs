"""ilogs_search/builders/ends.py: a segment without the open ends of calls, as older versions wrote it, gets the calls.bin that a build
of today gives it, byte for byte. Damaged files are refused, and a run that was stopped can be started again.
  python tests/test_open_ends.py FOLDER"""

import json
import os
import random
import shutil
import subprocess
import sys

H = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [H + "/..", H + "/../ilogs_search/builders"]
import arrays  # noqa: E402
from add import build, finish  # noqa: E402

W = os.path.abspath(sys.argv[1])
NEW = ("open_event", "open_id", "open_wait", "late_event", "late_id", "late_failed", "mark", "more_mark")


def log(r, n, form):
    out, ids = [], []
    for i in range(n):
        if r.random() < 0.5:
            ids.append(f"c{r.randrange(n)}")
            calls = [{"function": {"name": r.choice(["Bash", "Read"]), "arguments": json.dumps({"x": r.randrange(3)})}}
                     for _ in range(r.choice([1, 1, 3]))]  # fmt: skip
            if form == "ids":
                calls[0]["id"] = ids[-1]
            e = {"role": "assistant", "content": "I look", "tool_calls": calls}
        else:
            e = {"role": "tool", "content": f"out {i}", "is_error": r.random() < 0.3}
            if form == "ids":
                e["tool_call_id"] = r.choice(ids or ["c0"])
        out.append({"text": json.dumps(e), "source": "x"} | ({"session": f"s{r.randrange(9)}"} if r.random() < 0.9 else {}))
    return out


def ends(index):
    p = subprocess.run([sys.executable, H + "/../ilogs_search/builders/ends.py", index, "--procs", "2"], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


for seed in range(6):
    r = random.Random(seed)
    shutil.rmtree(W, ignore_errors=True)
    os.makedirs(W)
    with open(W + "/a.jsonl", "w") as f:
        f.writelines(json.dumps(e) + "\n" for e in log(r, r.choice([1, 40, 3000]), r.choice(["ids", "none"])))
    build([W + "/a.jsonl"], W + "/i", 2)
    path, sums = W + "/i/calls.bin", W + "/i/sums.bin"
    whole = open(path, "rb").read()
    head = [int.from_bytes(whole[k : k + 8], "little") for k in (8, 32)]  # events, stamp
    old = {k: v for k, v in arrays.read(path).items() if k not in NEW}
    arrays.write(path, old, *head)
    if seed % 2:
        finish([W + "/i"], 2)
        code, said = ends(W + "/i")
    else:  # the checksums are those of another file: refused, and nothing changed. Without any it goes on
        before = open(path, "rb").read()
        code, said = ends(W + "/i")
        assert code and "damaged" in said and open(path, "rb").read() == before, said
        os.remove(sums)
        code, said = ends(W + "/i")
    assert not code and "were added" in said and os.path.exists(sums), said
    assert open(path, "rb").read() == whole, (seed, len(whole))
    os.remove(sums)
    code, said = ends(W + "/i")
    assert not code and "has them already" in said and os.path.exists(sums), said
shutil.rmtree(W)
print("open ends of older segments: ok")
