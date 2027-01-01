"""Adds the open ends of calls (sessions.py, Calls._ends) to a segment of a version that did not write them, so that the
calls of sessions which go on in later segments are linked. Reads the texts of the segment, changes only calls.bin and the
checksums, and can be started again if it was stopped. An open search has the new file after it opens the index again.

  python ilogs_search/builders/ends.py SEGMENT [--procs N]
"""

import argparse
import json
import multiprocessing as mp
import os
import subprocess

import arrays
import numpy as np
import processes
import sessions

EVENTS = 50_000  # read at a time


def _read(index, first, end):
    """what these events say, as a sessions.Collector, and how many they are"""
    import forms  # finds the folder of the engine
    import ilogs_search

    ix = ilogs_search.Index(os.path.abspath(index), False)
    texts = [ix.doc_text(e) for e in range(first, end)]
    metas = [ix.meta_line(e) for e in range(first, end)]
    metas = [(m.encode() if isinstance(m, str) else m).rstrip(b"\n") + b"\n" for m in metas]
    text = np.frombuffer(b"\xff" + b"\xff".join(texts) + b"\xff", np.uint8)
    start = np.cumsum([1] + [len(x) + 1 for x in texts], dtype=np.int64)
    meta_at = np.cumsum([0] + [len(x) for x in metas], dtype=np.int64)
    for by_python in (False, True):  # as fields.settled: if a form is read otherwise than by Python, Python reads all
        r = forms.read(text, start[:-1], start[1:] - 1, b"".join(metas), meta_at, by_python)
        if not r["differ"]:
            break
    c = sessions.Collector(r)
    return c.call, c.result


def add_ends(index, procs=16):
    """True: they are there now; False: they were there"""
    from add import BIN, H, finish

    path, sums = os.path.join(index, "calls.bin"), os.path.join(index, "sums.bin")
    old = {k: np.array(v) for k, v in arrays.read(path).items()}
    if "open_event" in old and "mark" in old:
        if not os.path.exists(sums):  # stopped before the last step
            finish([index], procs)
        return False
    if (
        os.path.exists(sums)
        and subprocess.run([os.path.join(H, BIN, "ilogs_check"), index, str(procs)]).returncode == 1
    ):
        raise ValueError(f"{index} is damaged: nothing was changed")
    with open(index + "/cols.json") as f:
        col = json.load(f)["cols"]["session"]
    from archived import column_data

    session = np.frombuffer(column_data(index), col["type"], col["n"], offset=col["offset"]).copy()
    base = list(range(0, len(session), EVENTS))
    with processes.Pool(min(procs, max(1, len(base)))) as pool:
        got = pool.later(_read, [(index, a, min(a + EVENTS, len(session))) for a in base])()
    joined = []
    for k in range(2):  # calls, results
        first = [np.concatenate([x[k][0].astype(np.int64) + b for x, b in zip(got, base)])]
        joined.append(first + [np.concatenate([x[k][i] for x in got]) for i in range(1, len(got[0][k]))])
    calls = sessions.Calls(*joined, session, int(session.max(initial=0)) + 1)
    new = calls.arrays(len(session))
    for name in ("event", "hash", "result", "failed", "more_event", "more_hash", "more_result", "more_failed"):
        if not np.array_equal(new[name], old[name]):
            raise ValueError(
                f"{index} was built with other rules for calls: build the index again. Nothing was changed"
            )
    if os.path.exists(sums):  # without checksums a segment opens, with wrong ones it does not
        os.remove(sums)
    arrays.write(
        path, {**new, **{k: v for k, v in old.items() if k not in new}}, len(session), arrays.stamp_of(session)
    )
    finish([index], procs)
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("index")
    p.add_argument("--procs", type=int, default=mp.cpu_count())
    a = p.parse_args()
    print("the open ends were added" if add_ends(a.index, a.procs) else "the segment has them already")
