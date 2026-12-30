"""Logs whose last event is empty: its position is the end of the text, where no part of the text begins any more. In v14 a
build of some sizes crashed on it (TextStore::part_of).   python tests/test_empty_last.py WORKDIR"""

import json
import os
import random
import shutil
import sys

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, H + "/ilogs_search/builders", H + "/ilogs_search/builders"]  # builders: up to v14
from add import build
from search import Search

W = os.path.abspath(sys.argv[1])
shutil.rmtree(W, ignore_errors=True)
os.makedirs(W)
r = random.Random(int(os.environ.get("SEED", 1)))
WORDS = ["".join(r.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(r.randrange(2, 10))) for _ in range(5000)]
bad = 0
for mb in (0, 1, 8, 16, 20, 24, 26, 33):
    T = [" ".join(r.choices(WORDS, k=100)) for _ in range(mb * 1600 + 3)] + ["the last with text", ""]
    log, out = f"{W}/{mb}.jsonl", f"{W}/index{mb}"
    with open(log, "w") as f:
        f.writelines(json.dumps({"text": t, "source": "ab"[i % 2]}) + "\n" for i, t in enumerate(T))
    try:
        build([log], out, 8, 0, (), several=True)
        S = Search(out)
        for ask, want in (
            (dict(regex=r"^$"), [len(T) - 1]),
            (dict(regex=r"text$"), [len(T) - 2]),
            (dict(text=T[1]), [1]),
        ):
            a = S.raw(**ask, count=True, limit=5)
            if list(map(int, a["top"])) != want or a["events"] != 1:
                bad += 1
                print("DIFFERENT", mb, "MB", list(ask), a["events"], list(a["top"])[:5], "for", want)
        del S
    except RuntimeError as e:
        bad += 1
        print("FAILED", mb, "MB:", str(e)[:200])
    shutil.rmtree(out, ignore_errors=True)
    os.remove(log)
print(f"logs of 8 sizes with an empty last event, {bad} faults")
sys.exit(bad > 0)
