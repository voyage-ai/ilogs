"""results_tb19.py OUT_DIR NODE_LOG AGAIN_DIR: aggregates of the paired builds of v18 and v19, as JSON on stdout.

OUT_DIR/merge2_K holds build_{i}_{base,new}.json of build_watch.py and the three paired search audits in both page
orders (bn: pages of v18 read first, nb: pages of v19 first). AGAIN_DIR/merge2_12 is
a repeat of segment 12 with two builds of each version. Only sums and quantiles leave this script."""
import collections, glob, json, os, re, statistics as st, sys

HELD = list(range(9, 21))
TRIED = [0, 3, 5]


def quantile(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))]


def builds(out, k):
    runs = collections.defaultdict(list)
    for f in sorted(glob.glob(f"{out}/merge2_{k}/build_*.json")):
        d = json.load(open(f))
        runs[f.rsplit("_", 1)[1][:-5]].append(d)
    assert len(runs["base"]) == len(runs["new"]) >= 1
    mean = lambda v, f: st.mean(f(d) for d in runs[v])
    r = dict(segment=k, runs=len(runs["base"]), first="v18" if k % 2 == 0 else "v19")
    for name, f in (("wall_s", lambda d: d["seconds"]["all"]), ("cpu_s", lambda d: d["cpu"]),
                    ("peak_gb", lambda d: d["peak_gb"]), ("bytes", lambda d: d["size"]), ("text", lambda d: d["text"]),
                    ("events", lambda d: d["events"])):  # fmt: skip
        r[name] = [mean("base", f), mean("new", f)]
    return r


def total(rows):
    r = {x: [sum(d[x][i] for d in rows) for i in (0, 1)] for x in ("wall_s", "cpu_s", "bytes", "text", "events")}
    r["peak_gb"] = [max(d["peak_gb"][i] for d in rows) for i in (0, 1)]
    return dict(r, segments=len(rows), smaller=sum(d["bytes"][1] < d["bytes"][0] for d in rows),
                faster=sum(d["wall_s"][1] < d["wall_s"][0] for d in rows))  # fmt: skip


def searches(out, segments):
    pooled = collections.defaultdict(lambda: ([], []))
    equal, changed = 0, set()
    for k in segments:
        for audit in ("boundary_audit", "mix_audit", "guard"):
            two = [json.load(open(f"{out}/merge2_{k}/{audit}_{o}.json")) for o in ("bn", "nb")]
            for mode in ("ram", "disk"):
                per = []
                for d in two:
                    m = d["modes"][mode]
                    # a search for the newest may leave its optional total out (-1) when counting takes long, never give a wrong one
                    for i, _, _, x, y in m["optional_count_changes"]:
                        assert m["labels"][i].endswith("_newest")
                        assert {x, y} == {-1, m["requested_counts"][str(m["clusters"][i])]}
                        changed.add((k, audit, mode, i))
                    equal += m["equal_answers"]
                    a, b = m["query_ns"]
                    if len(a) != len(m["labels"]):  # by round, then by request
                        a, b = zip(*a, strict=True), zip(*b, strict=True)
                    a, b = ([st.median(r) for r in x] for x in (a, b))
                    assert len(a) == len(b) == len(m["labels"])
                    per.append((a, b) if d["reference"] == "base" else (b, a))
                labels = [d["modes"][mode]["labels"] for d in two]
                assert labels[0] == labels[1]
                for i, label in enumerate(labels[0]):
                    for name in (f"{audit}_{mode}", f"{audit}_{mode}/{label}"):
                        for v in (0, 1):
                            pooled[name][v].append((per[0][v][i] + per[1][v][i]) / 2)
    return equal, len(changed), {
        name: dict(n=len(a), median_us=[quantile(x, 0.5) / 1e3 for x in (a, b)], p99_us=[quantile(x, 0.99) / 1e3 for x in (a, b)],
                   total_s=[sum(x) / 1e9 for x in (a, b)])
        for name, (a, b) in sorted(pooled.items())
    }  # fmt: skip


def node(log):
    text = open(log).read()
    keys = ("s", "text_gb", "index_gb", "gb_per_h", "cpu_s_per_gb", "peak_gb")
    runs = [dict(version={"base": "v18", "merge2": "v19"}[m[0]], **dict(zip(keys, map(float, m[1:]))))
            for m in re.findall(r"MANY (\w+) s (\d+) text GB ([\d.]+) index GB ([\d.]+) GB/h (\d+) CPU-s/GB (\d+) peak GB (\d+)", text)]  # fmt: skip
    assert len(runs) == 3 and "FAILED" not in text
    return dict(segments=8, cpus=176, runs=runs, unpack_s=int(re.search(r"unpacked in (\d+) s", text)[1]))


if __name__ == "__main__":
    out, log, again = sys.argv[1:]
    rows = {k: builds(out, k) for k in TRIED + HELD}
    equal, optional, families = searches(out, HELD)
    held = [rows[k] for k in HELD]
    first, second = (searches(x, [12])[2]["boundary_audit_ram"] for x in (out, again))
    json.dump(
        dict(held=total(held), tried=total([rows[k] for k in TRIED]),
             held_v18_first=total([r for r in held if r["first"] == "v18"]), held_v19_first=total([r for r in held if r["first"] == "v19"]),
             rows=list(rows.values()), equal_answers=equal, optional_totals_changed=optional, families=families, node=node(log),
             repeat=dict(segment=12, build=builds(again, 12), first=first, second=second)),
        sys.stdout, indent=1)  # fmt: skip
