"""CPU phases of a GB archive zip and unzip (ilogs/archive/gb.py) with the GPU stubbed out, phase by phase, at several sizes.

The coder is a stub that carries the version's tokenizer, hoist, segment and framing; the GPU parts are replaced:
  zip   : _zip_bounds returns fixed bounds (2 bits per token) so the arithmetic coder does realistic work; gains are off
          (GPU, a fixed cost per archive); P.set_engine only sets eng.V.
  unzip : _decode returns the segments recorded at zip time, so the header parse, pair expansion, copy expansion,
          detokenize, field restore and unhoist all run for real on the real archive layout.
Each phase is timed by wrapping the module function; "other" is the rest of the wall. The archive is not decodable on a
real coder (fake bounds); the round trip of the CPU path is checked (texts == unzip(zip(texts))).

--gpu: the version's real EngineCoder on one GPU instead of the stub (gains off: a fixed cost per archive); the GPU phases
(g_zip_bounds, g_decode = _zip_bounds / _decode_spec wall) are timed too, and g_decode_host = _decode_spec wall minus the
coder's unzip_gpu_s (setup before the decode loop and the token copy after it).
Run (16 cores, as a -c16 job): taskset -c 0-15 .venv/bin/python data/benchmarks/cpu_phase_prof.py SET MB [MB ...] [--prof] [--gpu]
Writes data/benchmarks/results/cpuov/phases[_gpu]_<SET>.json ({mb: {zip: {phase: s}, unzip: {phase: s}}}).
"""
import cProfile
import functools
import json
import os
import pstats
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as GHP  # noqa: E402
from ilogs.archive import gb as GA
from ilogs.archive import pairs as P
from ilogs.archive import hoist as H
from ilogs.archive import fields as F
from ilogs.archive import dedup as D
from ilogs.engine import vllm_coder as vc  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402

VER = os.environ.get("GB_VERSION", "ilogs-gpu-v18.2-short-window-model")
V = versions.VERSIONS[VER]
T = {}


def timed(name, f):
    @functools.wraps(f)
    def w(*a, **k):
        t = time.perf_counter()
        try:
            return f(*a, **k)
        finally:
            T[name] = T.get(name, 0.0) + time.perf_counter() - t
    return w


class Eng:
    def __init__(self, meta):
        self.V, self.meta = 151680, meta

    def set_pack(self, present):
        pass

    def head_logits(self):
        pass


def set_engine(eng, pairs, rule, int_path=None):
    eng.V = 151680 if pairs is None else P.BASE + len(pairs)


class Stub(EngineCoder):
    def __init__(self):
        from transformers import AutoTokenizer
        from safetensors import safe_open
        c = V["coder"]
        self.segment, self.prime, self.n3, self.hoist = c["segment"], 0, 0.0, int(c["hoist"])
        self.dedup, self.dedup_near, self.dedup_cols, self.frame2 = c["dedup"], c["dedup_near"], True, True
        self.tok = AutoTokenizer.from_pretrained(V["model"])
        self.tok._tokenizer.normalizer = None  # as EngineCoder (v17)
        self.start = self.tok.convert_tokens_to_ids("<|endoftext|>")
        self.fp = b"stubfp00"; self.stats = {}; self._graphs = {}; self._hflags = None; self._mk = None; self._cuts = None
        self.marker = None; self.spec = 7
        meta = json.loads(safe_open(c["int_model"], "np").metadata()["ilogs"])
        self.eng = Eng(meta)
        self.int_model = c["int_model"]
        self._segs = None

    def _zip_bounds(self, segs):
        T["zip_bounds_stub"] = T.get("zip_bounds_stub", 0.0)
        out = []
        for s in segs:
            lo = np.zeros(len(s), np.int64); out.append((lo, lo + (1 << 28)))
        return out

    def _zip_bounds_mk(self, segs, segm):
        self._segs = [list(s) for s in segs]  # recorded for the unzip stub (not timed as CPU: the GPU job owns these copies)
        t = time.perf_counter()
        r = EngineCoder._zip_bounds_mk(self, segs, segm)
        T["zip_mk_insert"] = T.get("zip_mk_insert", 0.0) + time.perf_counter() - t
        return r

    def _decode(self, jobs):
        sm = getattr(self, "_stream", None)
        if sm is not None:  # ILOGS_UNZIP_STREAM: the hooks of _decode_spec on a CPU stand-in for the GPU token log
            import torch
            from types import SimpleNamespace
            t = time.perf_counter()
            sm.start(jobs)
            cn = [j[2][0] for j in jobs]
            order = sm.order(cn, 2007)
            cnt = np.array([len(x) for x in self._segs], dtype=np.int64)
            off = np.concatenate([[0], np.cumsum(cnt + 1)[:-1]]).astype(np.int64)
            tok = np.zeros(int(off[-1] + cnt[-1] + 1), dtype=np.int64)
            for k, x in enumerate(self._segs):
                tok[off[k]:off[k] + cnt[k]] = x
            g = SimpleNamespace(tok=torch.from_numpy(tok), off=torch.from_numpy(off), count=torch.from_numpy(cnt))
            T["stream_hooks_setup"] = time.perf_counter() - t
            for a in range(0, len(order), 64):
                sm.on_done([j for j in order[a:a + 64] if cn[j] > 0], g)
        out = {}
        for (i, *_r), s in zip(jobs, self._segs):
            out.setdefault(i, []).append(np.asarray(s, dtype=np.int64) if getattr(self, "_np_log", False) else s)
        return out


def install(stub=True):
    if stub:
        P.set_engine = set_engine
    H.hoist = timed("z_hoist", H.hoist); H.unhoist = timed("u_unhoist", H.unhoist)
    F.extract = timed("z_fields", F.extract); F.restore = timed("u_fields", F.restore)
    vc.VllmCoder.encode_texts = timed("z_tokenize", vc.VllmCoder.encode_texts)
    vc.VllmCoder._tok_roundtrips = staticmethod(timed("z_tok_check", vc.VllmCoder._tok_roundtrips))
    GA.encode_np = timed("z_tokenize", GA.encode_np)
    from ilogs.tok import detok as FDT
    FDT.decode_many = timed("detok_fast", FDT.decode_many)
    GA.parse = timed("z_parse", GA.parse)
    P.zip_side = timed("z_pairs", P.zip_side)
    D.encode_copies_cols = timed("z_copies_enc", D.encode_copies_cols)
    GA._vocab_enc = timed("z_vocab_enc", GA._vocab_enc)
    GA.markers = timed("markers", GA.markers)
    EngineCoder.compress_tokens_many = timed("z_coder", EngineCoder.compress_tokens_many)
    vc.VllmCoder.decompress_tokens_many = timed("u_coder_parse", vc.VllmCoder.decompress_tokens_many)
    P.expand = timed("u_pair_expand", P.expand)
    GA.expand = timed("u_copy_expand", GA.expand)
    GA._vocab_dec = timed("u_vocab_dec", GA._vocab_dec)
    D.decode_copies_cols = timed("u_copies_dec", D.decode_copies_cols)
    D.check_copies = timed("u_check_copies", D.check_copies)
    GA._keep_from = timed("u_keep_from", GA._keep_from)
    from ilogs.archive import cpu_par as CP
    CP.pmap = timed("par_map", CP.pmap); CP.in_child = timed("par_child", CP.in_child)


def run(c, x, prof=False):
    A = V["archive"]
    kw = dict(vmask=True, marker=A["marker"], vmask_min_tokens=A["vmask_min_tokens"], vmask_max_frac=A["vmask_max_frac"],
              vpack=True, pairs=A["pairs"], fields=tuple(A["fields"]))
    T.clear()
    t = time.perf_counter()
    pr = cProfile.Profile() if prof else None
    pr and pr.enable()
    blob = GA.compress_archive(c, x, A["m_far"], A["m_near"], **kw)
    pr and pr.disable()
    zw = time.perf_counter() - t
    z = dict(T); T.clear()
    if prof:
        pstats.Stats(pr).sort_stats("cumulative").print_stats(35)
    t = time.perf_counter()
    pr = cProfile.Profile() if prof else None
    pr and pr.enable()
    y = GA.decompress_archive(c, blob)
    pr and pr.disable()
    uw = time.perf_counter() - t
    u = dict(T); T.clear()
    if prof:
        pstats.Stats(pr).sort_stats("cumulative").print_stats(35)
    u.pop("z_coder", None)
    z["wall"], u["wall"] = zw, uw
    inner = ("wall", "zip_mk_insert", "z_tok_check", "g_zip_bounds", "g_zip_mk")  # inside z_coder / tokenize
    z["other"] = zw - sum(v for k, v in z.items() if k not in inner)
    u["other"] = uw - sum(v for k, v in u.items() if k not in ("wall", "u_copies_dec", "u_check_copies", "g_decode", "u_gpurange", "u_logged", "u_cpudraft_init"))
    if "g_decode" in u:
        u["g_decode_host"] = u["g_decode"] - c.stats.get("unzip_gpu_s", 0.0)
        u["unzip_gpu_s"] = c.stats.get("unzip_gpu_s", 0.0)
    st = c.archive_stats
    import hashlib
    return dict(sha=hashlib.sha256(blob).hexdigest()[:16], zip={k: round(v, 3) for k, v in z.items()}, unzip={k: round(v, 3) for k, v in u.items()}, roundtrip=y == x,
                tokens=st["tokens"], residual=st["residual"], events=st.get("events"), inputs=st["inputs"])


def real_coder():
    import torch
    from ilogs.engine import gpu_range
    from ilogs.engine import cpu_draft as CD
    c = EngineCoder(V["model"], **dict(V["coder"], **({"segment": int(os.environ["GB_SEGMENT"])} if os.environ.get("GB_SEGMENT") else {})))
    c.decompress_many(c.compress_many(["hello\n" * 50]))
    EngineCoder._zip_bounds = timed("g_zip_bounds", EngineCoder._zip_bounds)
    EngineCoder._zip_bounds_mk = timed("g_zip_mk", EngineCoder._zip_bounds_mk)
    EngineCoder._decode_spec = timed("g_decode", EngineCoder._decode_spec)
    gpu_range.GpuRange.__init__ = timed("u_gpurange", gpu_range.GpuRange.__init__)
    gpu_range.GpuRange.logged = timed("u_logged", gpu_range.GpuRange.logged)
    CD.CpuDrafter.__init__ = timed("u_cpudraft_init", CD.CpuDrafter.__init__)
    sync = torch.cuda.synchronize
    return c, sync


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    gset, mbs = args[0], [float(m) for m in args[1:]]
    gpu = "--gpu" in sys.argv
    if gpu:
        c, _ = real_coder()
        install(stub=False)
    else:
        install()
        c = Stub()
    res = {}
    for mb in mbs:
        x = [d.decode("utf-8", "replace") for d in GHP.docs(gset, int(mb * (1 << 20)))]
        nb = sum(len(t.encode()) for t in x)
        r = run(c, x, prof="--prof" in sys.argv and mb == mbs[-1])
        r["bytes"] = nb
        print(gset, mb, json.dumps(r), flush=True)
        res[f"{mb:g}"] = r
    out = ROOT / "data/benchmarks/results/cpuov"; out.mkdir(parents=True, exist_ok=True)
    tag = os.environ.get("PROF_TAG", "")
    json.dump(res, open(out / f"phases{'_gpu' if gpu else ''}_{gset}{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
