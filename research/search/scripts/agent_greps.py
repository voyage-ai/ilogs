"""What agents search for: the patterns of grep-like tool calls in the agent-log corpus ("pattern" arguments; grep / rg / git grep in shell commands).
Prints and saves aggregates only (no pattern): share of plain strings, regex features, length of the longest literal piece, options.
  python scripts/agent_greps.py --chunks DIR --out FILE [--gb 12]"""

import argparse, collections, glob, json, os, re, shlex
from multiprocessing import Pool

ARG = re.compile(rb'\\*"pattern\\*"\s*:\s*\\*"((?:[^"\\]|\\+[^"\\]|\\\\+")*?)\\*"')
CMD = re.compile(rb'(?:^|[\s;|&"(])((?:git )?(?:grep|egrep|fgrep|rg|ripgrep)\s[^\n]{2,300}?)(?=\\n|\\*"[,}]| \| |&&|;)')
META = re.compile(r"(?<!\\)[.*+?\[\](){}|^$]|\\[bBwWdDsS]")


def unesc(s):
    for _ in range(3):
        t = s.replace("\\\\", "\0").replace('\\"', '"').replace("\\n", "\n").replace("\0", "\\")
        if t == s:
            break
        s = t
    return s


def literal(p):  # longest run of plain characters of any alternative
    best = 0
    for alt in re.split(r"(?<!\\)\|", p):
        q = re.sub(r"\\[bBwWdDsS]", "\0", alt)
        q = re.sub(r"\\(.)", r"\1", re.sub(r"(?<!\\)(?:\[[^\]]*\]|.[*?]|\{[^}]*\}|[.^$()+])", "\0", q))
        best = max(best, max(len(x) for x in q.split("\0")))
    return best


def weakest(p):  # a pattern is searchable by literals only if every alternative has one
    return min((literal(a) for a in re.split(r"(?<!\\)\|", p)), default=0)


def one(a):
    f, limit = a
    C = collections.Counter()
    S = collections.Counter()
    with open(f, "rb") as h:
        for line in h:
            if h.tell() > limit:
                break
            if b"pattern" not in line and b"grep" not in line and b"rg " not in line:
                continue
            got = []
            for m in list(ARG.finditer(line))[:20]:
                got.append(("tool", unesc(m.group(1).decode("utf-8", "ignore")), False, False))
            for m in list(CMD.finditer(line))[:20]:
                try:
                    w = shlex.split(unesc(m.group(1).decode("utf-8", "ignore")))
                except ValueError:
                    continue
                o = [x for x in w[1:] if x.startswith("-")]
                r = [x for x in w[1:] if not x.startswith("-")]
                if w[0] == "git" and r:
                    r = r[1:]
                if r:
                    fl = "".join(x[1:] for x in o if not x.startswith("--"))
                    got.append(
                        (
                            "shell",
                            r[0].replace("\\|", "|"),
                            "i" in fl or "--ignore-case" in o,
                            "F" in fl or w[0] == "fgrep",
                        )
                    )
            for kind, p, ic, fixed in got:
                if not 1 <= len(p) <= 500:
                    continue
                if kind == "tool" and (p.startswith("**") or re.search(r"\*\.\w+$", p)):
                    C["file globs"] += 1
                    continue
                C["all"] += 1
                C[kind] += 1
                C["ignore case"] += ic
                plain = fixed or not META.search(p)
                C["plain string"] += plain
                C["alternation"] += not plain and "|" in p
                C["has .*"] += not plain and ".*" in p
                C["class or \\w"] += not plain and bool(re.search(r"\[|\\[wdsWDSbB]", p))
                L = len(p) if plain else weakest(p)
                for t in (1, 3, 4, 8, 12, 24, 47):
                    C[f"literal >= {t}"] += L >= t
                C["len_" + str(min(200, len(p)))] += 1
                S[(p, bool(plain), bool(ic))] += 1
    return C, S


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gb", type=float, default=12)
    ap.add_argument(
        "--queries",
        default="",
        help="also write 3,000 searches, drawn as often as they occur (quotes logs: keep out of git)",
    )
    a = ap.parse_args()
    fs = sorted(glob.glob(a.chunks + "/*.jsonl"))
    per = int(a.gb * 1e9 / len(fs))
    tot = collections.Counter()
    src = collections.Counter()
    pats = collections.Counter()
    with Pool(24) as p:
        for f, (c, sm) in zip(fs, p.imap(one, [(f, per) for f in fs])):
            tot += c
            pats += sm
            src[os.path.basename(f).rsplit("_", 1)[0]] += c["all"]
    n = tot["all"]
    ls = sorted((int(k[4:]), v) for k, v in tot.items() if k.startswith("len_"))
    acc = 0
    med = None
    for l, v in ls:
        acc += v
        if med is None and acc >= n / 2:
            med = l
    r = {
        "patterns": n,
        "median_length": med,
        "share": {k: round(v / n, 4) for k, v in tot.items() if k != "all" and not k.startswith("len_")},
        "sources_with_patterns": sum(v > 0 for v in src.values()),
        "top_source_share": round(max(src.values()) / n, 3),
    }
    json.dump(r, open(a.out, "w"), indent=1)
    print(json.dumps(r, indent=1))
    if a.queries:
        import random

        rng = random.Random(0)
        k = list(pats)
        out = []
        for p, plain, ic in rng.choices(k, [pats[x] for x in k], k=3000):
            alts = [p] if plain else [x for x in re.split(r"(?<!\\)\|", p)]
            out.append(
                {
                    "cls": "plain"
                    if plain
                    else "alternatives"
                    if len(alts) > 1 and not any(META.search(x) for x in alts)
                    else "regex",
                    "q": p,
                    "ic": ic,
                    "alts": alts if len(alts) > 1 else [],
                    "len": len(p.encode()),
                }
            )
        json.dump(out, open(a.queries, "w"))
        print(collections.Counter(x["cls"] for x in out), "distinct searches", len(k))
