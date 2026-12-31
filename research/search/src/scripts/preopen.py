"""One verified, read-only index snapshot shared by Linux worker processes.

Run from the source root with
  PYTHONPATH=. OMP_WAIT_POLICY=passive python scripts/preopen.py INDEX 'error.*test' 'failed' --workers 16 --ram

Only for a dedicated Linux launcher. The engine supports fork. Other loaded libraries may not.
Create all workers while no other application thread is running. Use the same immutable snapshot for
the lifetime of this pool. A parent must open the new index and start a new pool to see later updates.
"""

import argparse
import multiprocessing as mp
import sys


def newest(expression):
    answer = snapshot.raw(regex=expression, limit=10)
    if any(answer.get(k) for k in ("regex_gave_up", "regex_as_text", "regex_as_grep")):
        raise RuntimeError("expression was not evaluated as requested")
    return [int(i) for i in answer["top"]]


def main():
    global snapshot
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index")
    parser.add_argument("patterns", nargs="+")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--ram", action="store_true")
    args = parser.parse_args()
    if sys.platform != "linux" or args.workers < 1:
        parser.error("use Linux with at least one worker")
    from search import Search

    snapshot = Search(args.index, ram=args.ram, threads=1)
    if args.workers == 1:
        result = list(map(newest, args.patterns))
    else:
        # Fork inherits mappings, private checked copies and the already built search structures.
        # Pass each worker a query, never a pickled Search or a path to reopen.
        with mp.get_context("fork").Pool(args.workers) as pool:
            result = pool.map(newest, args.patterns, chunksize=1)
    for ids in result:
        print(ids)


if __name__ == "__main__":
    main()
