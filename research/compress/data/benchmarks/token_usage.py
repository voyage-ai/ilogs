"""Token usage of the Qwen3 tokenizer across the fine-tuning corpus and the benchmarks, for pruning the vocabulary (v13
co-design). Samples up to --per-source tokens of every tokenized source (seeded shard order) from
/data20/chandan.singh/data/agent_logs/tokens/{qwen3_min,qwen3_min_tokonly}/<source>/part-*.bin, groups sources by domain
(data/agent_logs/catalog.py), and tokenizes the benchmark parts (enwik8 / pairlogs 1m, held-out code / mongo 4m, minified as
the coder does; loghub samples in data/sample_texts). Writes counts [domain, V] and per-source counts to
/data20/chandan.singh/runs/vocab_prune/counts.npz and a summary to data/benchmarks/results/vocab_prune/usage.json.
"""
import argparse, glob, json, os, random, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "agent_logs")); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import catalog  # noqa: E402
TOK = Path("/data20/chandan.singh/data/agent_logs/tokens")
V = 151936
OUTD = Path("/data20/chandan.singh/runs/vocab_prune")


def domain(src, tokonly):
    if tokonly:
        return "agent_tokonly"
    if src in catalog.SOURCES:
        return "agent"
    if src in ("code_permissive", "code_python"):
        return "code"
    if src.startswith("struct_"):
        return "structured"
    if src == "fineweb_edu":
        return "fineweb"
    if src == "multiling_fw2":
        return "multilingual"
    if src == "pairlogs":
        return "pairlogs_corpus"
    return "other"


def count_source(args):
    d, cap = args
    files = sorted(glob.glob(str(d / "part-*.bin")))
    random.Random(0).shuffle(files)
    c = np.zeros(V, np.int64); n = 0
    for f in files:
        a = np.fromfile(f, dtype=np.uint32, count=cap - n)
        c += np.bincount(a, minlength=V)[:V]; n += len(a)
        if n >= cap:
            break
    return d.name, d.parent.name.endswith("tokonly"), c, n


def bench_counts(model):
    from transformers import AutoTokenizer
    from long_bench import inputs
    from ilogs_research.minify import minify_exact
    tok = AutoTokenizer.from_pretrained(model)
    out = {}
    for p, size in (("enwik8", "1m"), ("pairlogs", "1m"), ("code", "ho4m"), ("mongo", "ho4m")):
        c = np.zeros(V, np.int64)
        for raw in inputs(p, size).values():
            c += np.bincount(np.array(tok(minify_exact(raw)[0].decode("utf-8", "ignore"), add_special_tokens=False)["input_ids"]), minlength=V)[:V]
        out["bench_" + p] = c
    c = np.zeros(V, np.int64)
    for f in sorted(glob.glob(str(ROOT / "data/sample_texts/*_2k.log"))):
        c += np.bincount(np.array(tok(open(f, errors="replace").read(), add_special_tokens=False)["input_ids"]), minlength=V)[:V]
    out["bench_loghub"] = c
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-source", type=int, default=50_000_000)
    ap.add_argument("--procs", type=int, default=24)
    ap.add_argument("--model", default="/data20/chandan.singh/models/ilogs-lm-0.04h")
    a = ap.parse_args()
    dirs = [d for r in ("qwen3_min", "qwen3_min_tokonly") for d in sorted((TOK / r).iterdir()) if d.is_dir() and glob.glob(str(d / "part-*.bin"))]
    per, dom, ntok = {}, {}, {}
    with ProcessPoolExecutor(a.procs) as ex:
        for name, tokonly, c, n in ex.map(count_source, [(d, a.per_source) for d in dirs]):
            key = name + ("@tokonly" if tokonly else "")
            per[key] = c; ntok[key] = n
            g = domain(name, tokonly)
            dom[g] = dom.get(g, 0) + c
            print(key, g, n, flush=True)
    dom.update(bench_counts(a.model))
    OUTD.mkdir(parents=True, exist_ok=True)
    names = sorted(dom)
    np.savez_compressed(OUTD / "counts.npz", domains=np.array(names), counts=np.stack([dom[k] for k in names]),
                        sources=np.array(sorted(per)), source_counts=np.stack([per[k] for k in sorted(per)]))
    R = ROOT / "data/benchmarks/results/vocab_prune"; R.mkdir(parents=True, exist_ok=True)
    allc = sum(dom.values())
    json.dump(dict(per_source_cap=a.per_source, sources={k: dict(tokens=int(ntok[k]), domain=domain(k.split("@")[0], k.endswith("@tokonly"))) for k in sorted(per)},
                   domains={k: int(dom[k].sum()) for k in names}, unused_everywhere=int((allc == 0).sum()), V=V),
              open(R / "usage.json", "w"), indent=1)
    print("unused everywhere:", int((allc == 0).sum()))


if __name__ == "__main__":
    main()
