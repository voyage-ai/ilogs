"""Native tokenizer (ilogs/tok/native.py, ILOGS_TOK_NATIVE=1) vs the current zip tokenize path (tok_seg.SegTok), 2026-12-12.
  dump SET MB: hoist + field extraction as gb_archive's prep (ilogs-gpu-v19.4), texts pickled to /data20/.../tok_native/SET_MB.pkl
  bench SET MB [--reps N]: times SegTok.encode and NativeTok.encode on the dumped texts in this process (CPU only) and checks
    that every text's ids are equal; appends a row to data/benchmarks/results/prep/tok_native.jsonl
Run: GB_VERSION=ilogs-gpu-v19.4 .venv/bin/python data/benchmarks/tok_native_bench.py bench rate_pairlogs 64
"""
import json, os, pickle, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
from ilogs.archive import gb as GA
from ilogs.archive import fields as F
from ilogs.archive import hoist as H
from ilogs.archive import cpu_par  # noqa: E402
from ilogs_research import versions  # noqa: E402

VER = os.environ.get("GB_VERSION", "ilogs-gpu-v19.4")
V = versions.VERSIONS[VER]
DUMP = Path(os.environ.get("TOK_DUMP", "/data20/chandan.singh/runs/tok_native"))


def tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(V["model"])
    if tok._tokenizer.normalizer is not None:
        tok._tokenizer.normalizer = None  # as EngineCoder (ILOGS_TOK_NORM unset)
    return tok


def dump(gset, mb):
    import gb_header_probe as G
    texts = [d.decode("utf-8", "replace") for d in G.docs(gset, int(mb * (1 << 20)))]
    th = V["coder"]["hoist"]
    hs = [(x if o is None else o, f) for x, (o, f) in zip(texts, cpu_par.pmap(lambda x: (lambda r: r if r[1] else (None, False))(H.hoist(x, th)), texts))]
    texts = [o for o, _ in hs]
    texts, _ = cpu_par.in_child(F.extract, texts, tuple(V["archive"].get("fields") or ()))
    DUMP.mkdir(parents=True, exist_ok=True)
    pickle.dump(texts, open(DUMP / f"{gset}_{mb:g}.pkl", "wb"))
    print(gset, len(texts), sum(len(t) for t in texts))


def bench(gset, mb, reps):
    from ilogs_research import tok_seg
    from ilogs.tok import native as tok_native
    texts = pickle.load(open(DUMP / f"{gset}_{mb:g}.pkl", "rb"))
    tok = tokenizer()
    t = time.perf_counter(); nt = tok_native.NativeTok(tok); t_init = time.perf_counter() - t
    row = dict(set=gset, mb=mb, version=VER, texts=len(texts), chars=sum(len(x) for x in texts), init_s=round(t_init, 3),
               node=os.uname().nodename, cpus=len(os.sched_getaffinity(0)), job=os.environ.get("SLURM_JOB_ID"))
    for rep in range(reps):
        t = time.perf_counter(); ref = tok_seg.SegTok(tok).encode(texts); row[f"seg_s{rep}"] = round(time.perf_counter() - t, 3)
        t = time.perf_counter(); out = nt.encode(texts); row[f"nat_s{rep}"] = round(time.perf_counter() - t, 3)
    bad = [i for i, (a, b) in enumerate(zip(ref, out)) if not np.array_equal(a, b)]
    row.update(tokens=int(sum(len(a) for a in ref)), mismatch_texts=len(bad), **nt.stats())
    print(json.dumps(row), flush=True)
    od = ROOT / "data/benchmarks/results/prep"; od.mkdir(parents=True, exist_ok=True)
    open(od / "tok_native.jsonl", "a").write(json.dumps(row) + "\n")
    if bad:
        raise SystemExit(f"{len(bad)} texts differ, first {bad[:5]}")


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    reps = int(sys.argv[sys.argv.index("--reps") + 1]) if "--reps" in sys.argv else 2
    (dump if a[0] == "dump" else lambda s, m: bench(s, m, reps))(a[1], float(a[2]))
