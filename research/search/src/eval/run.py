"""Runs the plans of arms.py on invented logs and prints a table: correct answers, calls, tokens, time.

  ILOGS_BUILD=build_audit python run.py SEARCH_FOLDER WORK_FOLDER [--seeds 20] [--runs 1] [--tickets 110] [--out FILE]

SEARCH_FOLDER: a copy of search/ with audit.py and the files of ilogs_search/builders/sessions.py; the logs are indexed with its add.py."""

import argparse
import collections
import json
import os
import statistics
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))


def make(work, seed, runs, tickets, build):
    folder = f"{work}/s{seed}_{runs}_{tickets}"
    if not os.path.exists(folder + "/index"):
        subprocess.run(
            [
                sys.executable,
                f"{HERE}/swarm_log.py",
                folder,
                "--seed",
                str(seed),
                "--runs",
                str(runs),
                "--tickets",
                str(tickets),
                "--agents",
                str(10 + seed % 11),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        build(folder + "/logs.jsonl", folder + "/index", 8)
    return folder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("search")
    ap.add_argument("work")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--tickets", type=int, default=110)
    ap.add_argument("--repeat", type=int, default=3, help="every plan so many times; the fastest counts for time")
    ap.add_argument("--out")
    a = ap.parse_args()
    sys.path[:0] = [a.search, a.search + "/ilogs_search/builders", HERE]
    import arms
    import tasks
    from add import build
    from audit import Audit
    from search import Search

    rows, events = collections.defaultdict(list), []
    for seed in range(1, a.seeds + 1):
        folder = make(a.work, seed, a.runs, a.tickets, build)
        log = tasks.Log(folder)
        events.append(len(log.ids))
        search = Search(folder + "/index", threads=8)
        audit = Audit(search, threads=8)
        for task, question, truth in tasks.questions(log):
            for make_arm in (
                lambda: arms.Grep(folder),
                lambda: arms.Api(search, log.ids),
                lambda: arms.Tools(audit, log.ids),
            ):
                best = None
                for _ in range(a.repeat):
                    arm = make_arm()
                    try:
                        right = arms.answer(arm, task, question) == truth
                    except Exception:
                        right = False
                        if "TRACE" in os.environ:
                            traceback.print_exc()
                    if best is None or arm.meter.seconds < best["seconds"]:
                        best = {"right": right, **vars(arm.meter)}
                rows[task, arm.name].append(best)
    report(rows, events)
    if a.out:
        json.dump({"events": events, "made": time.time(), "rows": [[*k, v] for k, v in rows.items()]}, open(a.out, "w"))


def report(rows, events):
    print(f"{len(events)} logs, {min(events)} to {max(events)} events")
    print(f"{'task':50} {'arm':12} {'correct':>9} {'calls':>5} {'tokens':>8} {'sent':>5} {'ms':>8} {'as text':>8}")
    for (task, arm), v in rows.items():
        mid = {k: statistics.median(x[k] for x in v) for k in ("calls", "returned", "sent", "seconds", "shown")}
        print(
            f"{task:50} {arm:12} {sum(x['right'] for x in v):>4}/{len(v):<4} {mid['calls']:>5.0f} {mid['returned']:>8.0f} {mid['sent']:>5.0f} {mid['seconds'] * 1e3:>8.2f} {mid['shown']:>8.0f}"
        )


if __name__ == "__main__":
    main()
