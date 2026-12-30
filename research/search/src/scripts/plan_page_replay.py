"""Screen one extra page per demand round, using disjoint train and test query families.
Input JSONL records: {"family":"opaque-id","rounds":[["generation/file/page", ...], ...]}.
Rounds must contain true demand dependencies; keys identify fixed-size pages. CPU only.
"""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path


def records(path):
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            if not isinstance(row["family"], str) or not row["family"] or not isinstance(row["rounds"], list):
                raise ValueError("expected a family ID and an array of demand rounds")
            for batch in row["rounds"]:
                if not isinstance(batch, list) or not all(isinstance(x, str) and x for x in batch):
                    raise ValueError("expected a list of page keys for each round")
            yield row


def first_reads(rounds):
    seen = set()
    for batch in rounds:
        pages = set(batch) - seen
        if pages:
            seen.update(pages)
            yield pages


def train(rows):
    visits, after = Counter(), defaultdict(Counter)
    families = set()
    for row in rows:
        families.add(row["family"])
        prev = set()
        for pages in first_reads(row["rounds"]):
            visits.update(pages)
            # Bound fitting work on wide scan batches. They still count in the denominator.
            if len(pages) <= 8 and len(prev) <= 8:
                for a in prev:
                    after[a].update(pages)
            prev = pages
    transitions = {}
    for a, counts in after.items():
        b, n = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if n >= 3 and n / visits[a] >= 0.6:
            transitions[a] = (n / visits[a], b)
    return transitions, families


def replay(rounds, transitions):
    seen = set()
    waves = 0
    for pages in first_reads(rounds):
        missing = pages - seen
        if not missing:
            continue
        waves += 1
        seen.update(missing)
        choices = [transitions[a] for a in missing if a in transitions and transitions[a][1] not in seen]
        if choices:
            _, b = min(choices, key=lambda c: (-c[0], c[1]))
            seen.add(b)
    return waves, len(seen)


def compare(train_rows, test_rows):
    transitions, families = train(train_rows)
    base, trial = [], []
    for row in test_rows:
        if row["family"] in families:
            raise ValueError("query family appears in both splits")
        base.append(replay(row["rounds"], {}))
        trial.append(replay(row["rounds"], transitions))
    if not base:
        raise ValueError("test split is empty")
    result = {"test_queries": len(base), "learned_edges": len(transitions)}
    for label, rows in (("baseline", base), ("one_extra_page", trial)):
        waves, pages = zip(*rows)
        result[label] = {
            "rounds": sum(waves),
            "p95_rounds": sorted(waves)[math.ceil(0.95 * len(rows)) - 1],
            "pages_read": sum(pages),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--self-check", action="store_true")
    a = parser.parse_args()
    if a.self_check:
        train_rows = [{"family": f"fit-{i}", "rounds": [["A"], ["B"]]} for i in range(3)]
        test_rows = [{"family": "new-1", "rounds": [["A"], ["B"]]}, {"family": "new-2", "rounds": [["A"], ["C"]]}]
        out = compare(train_rows, test_rows)
        assert out["baseline"]["rounds"] == 4 and out["one_extra_page"]["rounds"] == 3
        assert out["baseline"]["pages_read"] == 4 and out["one_extra_page"]["pages_read"] == 5
        assert replay([["A", "B"], ["B"], []], {}) == (1, 2)
    elif a.train and a.test:
        out = compare(records(a.train), records(a.test))
    else:
        parser.error("supply --train and --test, or --self-check")
    print(json.dumps(out, indent=2))
