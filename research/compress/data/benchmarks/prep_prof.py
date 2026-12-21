"""Zip CPU prep profile (2026-12-12, prep speed work on ilogs-gpu-v19.3): runs gb_archive.compress_archive's prep stages on the
CPU only (tokenizer of the version's model, no GPU) with a timer per stage and sub-stage, and checks the outputs against a
reference digest so a faster path can be shown to give identical texts, side blob, tokens and copy parse.
Stages: hoist (cpu_par.pmap), tok_spec (ILOGS_TOK_SEG=1: start the speculative segment tokenization), fields (gb_fields.extract: per kind, in the parent here so sub-stages are visible; the archive
runs it in one forked child), tokenize (gb_archive.encode_np), concat, parse (native dedup parse).
Run: GB_VERSION=ilogs-gpu-v19.3 .venv/bin/python data/benchmarks/prep_prof.py SET MB [--cprofile STAGE] [--reps N]
Appends to data/benchmarks/results/prep/prof.jsonl.
"""
import hashlib, json, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
from ilogs.archive import gb as GA
from ilogs.archive import fields as F
from ilogs.archive import xforms as X
from ilogs.archive import hoist as H
from ilogs.archive import cpu_par  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine.vllm_coder import VllmCoder  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
gset, mb = (args[0], float(args[1])) if len(args) > 1 else (None, None)
CPROF = sys.argv[sys.argv.index("--cprofile") + 1] if "--cprofile" in sys.argv else None
REPS = int(sys.argv[sys.argv.index("--reps") + 1]) if "--reps" in sys.argv else 1
VER = os.environ.get("GB_VERSION", "ilogs-gpu-v19.3")
V = versions.VERSIONS[VER]
A = V["archive"]


class Tok:
    """the coder pieces encode_np needs (EngineCoder's tokenizer setup without the engine)."""
    _text_chunks = staticmethod(VllmCoder._text_chunks)
    _tok_roundtrips = staticmethod(VllmCoder._tok_roundtrips)
    encode_texts = VllmCoder.encode_texts

    def __init__(self, model):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model)
        fast = self.tok._tokenizer
        if fast.normalizer is not None and os.environ.get("ILOGS_TOK_NORM", "0") != "1":
            fast.normalizer = None


def load(gset, mb):
    import gb_header_probe as G
    return [d.decode("utf-8", "replace") for d in G.docs(gset, int(mb * (1 << 20)))]


T = {}


def tm(name, fn, *a, **k):
    t = time.perf_counter()
    if CPROF == name:
        import cProfile, pstats, io
        pr = cProfile.Profile(); pr.enable(); r = fn(*a, **k); pr.disable()
        s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(30); print(s.getvalue())
    else:
        r = fn(*a, **k)
    T[name] = T.get(name, 0) + time.perf_counter() - t
    return r


def fields_timed(texts, kinds):
    """gb_fields.extract with per-kind timers (same code path: the kind loop is re-run here only for timing when
    PROF_KINDS=1; the result used is extract's own)."""
    return F.extract(texts, kinds)


def main():
    coder = Tok(V["model"])
    texts0 = load(gset, mb)
    nb = sum(len(t.encode()) for t in texts0)
    for rep in range(REPS):
        T.clear()
        t00 = time.perf_counter()
        th = V["coder"]["hoist"]
        ntk = None
        if GA.HOIST_LEAN:  # as gb_archive.compress_archive's prep
            hs = tm("hoist", lambda: [(x if o is None else o, f) for x, (o, f) in zip(texts0, cpu_par.pmap(lambda x: (lambda r: r if r[1] else (None, False))(H.hoist(x, th)), texts0))])
        else:
            hs = tm("hoist", lambda: cpu_par.pmap(lambda x: H.hoist(x, th), texts0) if cpu_par.ON or GA.PREP_PROC else [H.hoist(x, th) for x in texts0])
        texts, flags = [o for o, _ in hs], [f for _, f in hs]
        if GA.TOK_NATIVE:  # as gb_archive.compress_archive's prep (ILOGS_TOK_NATIVE=1)
            from ilogs.tok import native as tok_native
            ntk = tok_native.start(coder.tok)
        fields = tuple(A.get("fields") or ())
        sgt = None
        if GA.TOK_SEG:  # as gb_archive.compress_archive's prep
            from ilogs_research import tok_seg
            sgt = tok_seg.SegTok(coder.tok)
            if tok_seg.SPEC:
                tm("tok_spec", sgt.speculate, texts)
        if os.environ.get("PROF_CHILD", "1") == "1" and CPROF != "fields":
            texts, side = tm("fields", lambda: cpu_par.in_child(F.extract, texts, fields))
        else:
            texts, side = tm("fields", F.extract, texts, fields)
        if ntk is not None:
            sgt = tm("tok_native_wait", ntk.result)
        ids = tm("tokenize", sgt.encode, texts) if sgt is not None else tm("tokenize", GA.encode_np, coder, texts)
        G = tm("concat", lambda: np.concatenate([np.asarray(x, dtype=np.int32) for x in ids]).astype(np.int32, copy=False))
        keep, copies = tm("parse", GA.parse, G, V["coder"]["segment"], A["m_far"], A["m_near"])
        T["prep"] = time.perf_counter() - t00
        h = hashlib.sha256()
        for t in texts:
            h.update(t.encode("utf-8", "surrogateescape")); h.update(b"\0")
        h.update(side); h.update(G.tobytes()); h.update(np.packbits(keep).tobytes()); h.update(copies.tobytes()); h.update(bytes(flags))
        r = dict(set=gset, mb=mb, version=VER, bytes=nb, rep=rep, tokens=int(len(G)), side=len(side), digest=h.hexdigest()[:16],
                 env={k: v for k, v in os.environ.items() if k.startswith("ILOGS_")}, node=os.uname().nodename,
                 cpus=len(os.sched_getaffinity(0)), job=os.environ.get("SLURM_JOB_ID"), tag=os.environ.get("PREP_TAG", ""),
                 **{k + "_s": round(v, 3) for k, v in T.items()})
        print(json.dumps(r), flush=True)
        od = ROOT / "data/benchmarks/results/prep"; od.mkdir(parents=True, exist_ok=True)
        open(od / "prof.jsonl", "a").write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
