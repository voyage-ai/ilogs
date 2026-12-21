"""Zip on the Mac (Apple GPU): main's own gb_archive.compress_archive (code from a HEAD snapshot of main) with a MacCoder whose
coding pass runs the int-v3 model on the Metal rows engine (xplat/iv2_metal.py) instead of main's CUDA engine. Measurement
only (report 03 Sec. 7.7): zip time per stage on the Mac and whether the archive is byte-identical to the H100's.

What runs where:
  - every CPU stage of compress_archive is main's code unchanged: hoist, typed fields, tokenize (Rust tokenizer, decode check),
    global copy parse, splice markers, token pairs (zip_side), copy list, vocabulary record, header, framing, and the range
    coder (_native.encode_bounds, built on the Mac from the snapshot's C sources);
  - the coding pass (EngineCoder._zip_bounds: row p of segment [start] + seg gives the interval of seg[p]) runs teacher-forced
    on Metal: each step feeds up to E known positions of every live segment (step_rows) and head_cdf mode 1 gives (lo, hi)
    of the known next token; main's compress_tokens_many / _mk_cuts / _zip_bounds_mk are used as they are (taken from the
    snapshot's engine_coder.py source, since that module needs triton);
  - per-archive gain tuning (archive_gains.Tuner: the float HF model with fa4 attention, trained on CUDA, plus a triton
    held-out guard) is CUDA-only. --gains-from takes the gain deltas of an H100 archive instead (the same option as
    iv2_make_gb.py), so everything else can be compared byte for byte; the H100's gains_s is reported as a Linux-only stage.

Inputs are the set's .txt files with minify_exact, as iv2_make_gb.py --files (not timed: the H100 zip_s excludes it too).

    cd ~/ilogs-xplat/ilogs && ../venv/bin/python xplat/mac_zip.py --snap ~/ilogs-xplat/snap_f346d70 \
        --version ilogs-gpu-v18.11-short-window-model --model <int file> --tokenizer <merged dir> --segment 8192 \
        --files-dir ~/ilogs-xplat/macinputs/rate_pairlogs_64 --gains-from <H100 archive dir> --out <dir>
"""
import argparse, ast, hashlib, json, os, sys, time
from unittest.mock import MagicMock

ap = argparse.ArgumentParser()
ap.add_argument("--snap", required=True, help="dir holding main's ilogs package (HEAD snapshot, _native built on this machine)")
ap.add_argument("--version", required=True)
ap.add_argument("--model", required=True, help="the int-v3 file (pairs.npy next to it)")
ap.add_argument("--tokenizer", required=True, help="dir with the merged model's tokenizer files (AutoTokenizer, as EngineCoder)")
ap.add_argument("--segment", type=int, default=None)
ap.add_argument("--files-dir", required=True)
ap.add_argument("--gains-from", default=None, help="archive dir whose gain deltas (flag 4) replace the tuning")
ap.add_argument("--tune", default=None, help="merged float model dir (Mac copy): tune the gains on MPS (xplat/mac_gains.py)")
ap.add_argument("--gains-sample-mb", type=float, default=None, help="override the version's gains sample_bytes (smoke tests)")
ap.add_argument("--pair-map", default=None, help="LINUX_DIR=MAC_DIR of the pair dictionary named in the int file's meta (--tune)")
ap.add_argument("--h100", default=None, help="the H100 archive dir of the same set and segment: compare bytes")
ap.add_argument("--slots", type=int, default=384)
ap.add_argument("--rows", type=int, default=4, help="known positions per segment per step (E)")
ap.add_argument("--out", required=True)
ap.add_argument("--fmt0", action="store_true", help="drop fmt / compact_max_bytes / size_tiers, as iv2_make_gb.py --fmt0 (the per-GB bench's GB_FMT0=1)")
a = ap.parse_args()

# CUDA-side modules imported at module level but never called on this path: vllm_coder's triton kernels (fused_cdf, gpu_draft,
# gpu_range; triton itself is not stubbed: torch's inductor would take a stub for an install), copy_dp's numba (ILOGS_COPY_DP
# off), prepare's pyarrow (dataset building only)
import importlib.util
_MISSING = {m for m in ("numba", "pyarrow") if importlib.util.find_spec(m) is None}   # real numba when installed (v19 copy hints)
for mod in ("ilogs.fused_cdf", "ilogs.gpu_draft", "ilogs.gpu_range", "numba", "pyarrow", "pyarrow.parquet"):
    if mod.startswith("ilogs.") or mod.split(".")[0] in _MISSING:
        sys.modules.setdefault(mod, MagicMock())
sys.path.insert(0, a.snap)
if not hasattr(os, "sched_getaffinity"):                      # macOS: main's thread counts (tok_native, v19.7) read the
    os.sched_getaffinity = lambda pid: set(range(os.cpu_count() or 1))   # affinity mask; every core here
os.environ.setdefault("ILOGS_GAINS_DROP_PCT", "100")         # as the H100 bench (iv3_h100eval.sbatch): keep the gains
import numpy as np
import torch
from ilogs import gb_archive as GA, pairs as P, vllm_coder as vc, dedup as dedup_mod, versions
from ilogs.minify import minify_exact
from ilogs.vllm_coder import MAGIC, _varint
assert os.path.dirname(GA.__file__).startswith(os.path.abspath(a.snap)), GA.__file__
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iv2, iv2_metal, gb_expand, mac_gains
if a.tune:
    mac_gains.install(a.snap, dict([a.pair_map.split("=", 1)]) if a.pair_map else {})

T0 = time.time()
V = versions.VERSIONS[a.version]
CF, ACFG = dict(V["coder"]), dict(V["archive"])
ACFG.pop("xz_pick", None)                                         # v21: read by ilogs/api.py only, not a gb_archive option
if a.fmt0:
    for _k in ("fmt", "compact_max_bytes", "size_tiers"):
        ACFG.pop(_k, None)
SEG = a.segment or CF["segment"]
if a.gains_sample_mb and ACFG.get("gains"):
    ACFG["gains"] = dict(ACFG["gains"], sample_bytes=int(a.gains_sample_mb * 1e6))


def _engine_coder_methods(names):
    """EngineCoder methods from the snapshot's engine_coder.py source (the module imports triton and CUDA kernels)."""
    src = open(os.path.join(a.snap, "ilogs", "engine_coder.py")).read()
    cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "EngineCoder")
    ns = dict(np=np, time=time, MAGIC=MAGIC, _varint=_varint, dedup_mod=dedup_mod, vc=vc, torch=torch,
              ZIP_NP=os.environ.get("ILOGS_ZIP_NP", "1") == "1")
    out = {}
    for f in cls.body:
        if isinstance(f, ast.FunctionDef) and f.name in names:
            f.decorator_list = []
            exec(compile(ast.Module(body=[f], type_ignores=[]), "engine_coder.py", "exec"), ns)
            out[f.name] = ns[f.name]
    assert set(out) == set(names), set(names) - set(out)
    return out


class MacEng:
    """What compress_archive asks of coder.eng: V, meta, head_logits (presence), set_pack, vmask, _hg_key."""
    head_logits = True

    def __init__(self, m):
        self.m, self.meta, self.V = m, m.meta, m.V
        self.vmask = self._hg_key = None
        self.present = None

    def set_pack(self, present):
        self.present = None if present is None else np.asarray(present, dtype=bool).copy()


def _set_engine(eng, pairs, rule, int_path=None):
    """pairs.set_engine for the Mac model: the int file's trained rows are already loaded (iv3.IntV3M); only V moves."""
    if pairs is None:
        eng.V = eng.m.V
        return
    if rule != "file" or len(pairs) != eng.m.NP or P.sha8(np.asarray(pairs)) != P.sha8(eng.m.pair_dict[:len(pairs)]):
        raise ValueError("only the int file's own dictionary with its trained rows (rule file) is ported")
    eng.V = P.BASE + len(pairs)


class MacCoder:
    _zip_stream = _zip_up32 = False                              # v20.2+ coder options: the Mac pass returns the bounds list (no sink)

    def __init__(self, m, tok, fp, start):
        self.m, self.eng, self.tok, self.fp, self.start = m, MacEng(m), tok, fp, start
        self.segment, self.hoist, self.int_model = SEG, CF.get("hoist", 0), a.model
        self.dedup = CF.get("dedup", 0); self.dedup_near = CF.get("dedup_near", 0)
        self.dedup_cols, self.frame2, self.n3 = CF.get("dedup_cols", False), CF.get("frame2", False), CF.get("n3", 0.0)
        self.marker = self._mk = self._cuts = self._hflags = None
        self._graphs, self.stats, self.archive_stats = {}, {}, {}
        self.gpu_log = []

    _text_chunks = staticmethod(vc.VllmCoder._text_chunks)

    def encode_texts(self, texts):
        raise RuntimeError("fast tokenizer path expected (gb_archive.encode_np)")

    def _zip_bounds(self, segs):
        """[(lo, hi) int64 per segment]: row p of segment [start] + seg gives the interval of seg[p] (EngineCoder._zip_bounds),
        teacher-forced on the Metal rows engine (mac_gains.teacher_bounds), after the gains are added to m (as iv2_unzip)."""
        # present None: no packed vocabulary (inputs under vmask_min_tokens; a model without pairs): the engine's full-vocabulary
        # CDF, as the H100's unpacked path (with pairs the engine default is set_full_pack)
        lohi = mac_gains.teacher_bounds(self.m, segs, self.start, self.eng.present, a.slots, a.rows, self.gpu_log)
        if getattr(self, "_nmix", None) is not None:   # v20 n-gram draft mixture (main ngram_mix): exact int64 from the plain bounds
            import time as _t
            import nmix_mac
            from ilogs import ngram_mix as NMX
            t0 = _t.time()
            pres = np.asarray(self.eng.present, bool) if self.eng.present is not None else np.ones(int(self.eng.V), bool)  # unpacked: every column
            inv = np.cumsum(pres) - 1
            mixed, st = nmix_mac.zip_mixed(NMX, segs, self.marker, self.segment, self._nmix, lohi, inv, pres, int(pres.sum()))
            if getattr(self, "_probe_mixed", None) is not None:  # v20.3 probe (_zip_nmix_choice): keep both, return the plain ones
                self._probe_mixed.append([(np.asarray(q, np.int64), mx) for q, mx in zip(segs, mixed)])
            else:
                lohi = mixed
            ns = self.stats.setdefault("nmix", dict(zip_draft_s=0.0, rows=0, drafts=0))
            ns["zip_draft_s"] = round(ns["zip_draft_s"] + _t.time() - t0, 3); ns["rows"] += st["rows"]; ns["drafts"] += st["drafts"]
        return lohi

def _zip_nmix_choice(self, heads, segs, segm, owner, uniform):
    """v20.3 per-archive mixture choice (EngineCoder._zip_nmix_choice; v21.1's batched probe writes the same bytes): one Metal pass
    gives the plain bounds; the mixed ones come from them on the CPU (nmix_mac.zip_mixed = main's zip_rows + mixed_bounds_np,
    over the rows with markers, as the mixed pass drafts them; marker rows then dropped as _zip_bounds_mk); both range-coded;
    the mixture is kept only if its bytes plus the 2-byte version-7 wrapper are fewer, else self._nmix = None (plain archive)."""
    import time as _t
    self._nmix_probe = False
    t0 = _t.time()
    self._probe_mixed = []
    try:
        plain = self._zip_bounds(segs) if self._mk is None else self._zip_bounds_mk(segs, segm)
        mixed = [mx if self._mk is None else (mx[0][q != self.marker], mx[1][q != self.marker])
                 for part in self._probe_mixed for q, mx in part]
    finally:
        self._probe_mixed = None
    assert len(mixed) == len(plain) == len(segs), (len(mixed), len(plain), len(segs))
    self.stats["zip_gpu_s"] = _t.time() - t0

    def enc(lo, hi):
        en = vc.Encoder()
        vc._native.encode_bounds(en._state, np.ascontiguousarray(lo), np.ascontiguousarray(hi))
        return en.finish()
    enc_p = [enc(lo, hi) for lo, hi in plain]
    enc_m = [enc(lo, hi) for lo, hi in mixed]
    bp, bm = sum(len(d) for d, _ in enc_p), sum(len(d) for d, _ in enc_m)
    keep = bm + 2 < bp
    if not keep:
        self._nmix = None
    self.stats["nmix_probe"] = dict(segs=len(segs), bytes_plain=bp, bytes_mixed=bm, keep=bool(keep), s=round(_t.time() - t0, 3))
    out = [bytearray(h) for h in heads]
    for k, (i, seg) in enumerate(zip(owner, segs)):
        data, padding = (enc_m if keep else enc_p)[k]
        out[i] += (b"" if uniform else _varint(len(seg))) + _varint(8 * len(data) + padding) + data
    return [bytes(b) for b in out]


MacCoder._zip_nmix_choice = _zip_nmix_choice
for name, f in _engine_coder_methods(["compress_tokens_many", "_mk_cuts", "_zip_bounds_mk"]).items():
    setattr(MacCoder, name, f)
P.set_engine = _set_engine
P.file_pairs = lambda eng: eng.m.pair_dict                       # the dictionary loaded and sha-checked by iv3.IntV3M
GA._set_gains = lambda eng, deltas, sign: gb_expand.apply_gains(eng.m, deltas, sign) if deltas else None

# the gains: an H100 archive's deltas (CUDA-only tuner), as iv2_make_gb.py --gains-from
GFROM = None
if a.gains_from:
    from ilogs.finetune import archive_gains as AG
    b = open(os.path.join(a.gains_from, "archive.ilgb"), "rb").read()
    pos, fl = 14, b[13]
    assert fl & 4, "archive has no gains"
    if fl & 1:
        L, pos = GA._read_varint(b, pos); pos += L
    if fl & 2:
        _, pos = GA._read_varint(b, pos)
    L, pos = GA._read_varint(b, pos)
    GFROM = bytes(b[pos:pos + L])
    gd0 = {n: v for n, v in AG.deserialize(GFROM).items() if np.any(v)}
    assert AG.serialize(gd0) == GFROM
    GA.tune_gains = lambda coder, texts, **k: (gd0, {})
elif ACFG.get("gains") and not a.tune:
    sys.exit("per-archive gain tuning: pass --tune <merged dir> (MPS port) or --gains-from <archive>")
GAINS_LOG = []

ref = json.load(open(os.path.join(a.h100, "index.json"))) if a.h100 else None
t = time.time()
m = iv2.load_model(a.model, "mps")
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.tokenizer)
fast = getattr(tok, "_tokenizer", None)
if fast is not None and fast.normalizer is not None and os.environ.get("ILOGS_TOK_NORM", "0") != "1":
    fast.normalizer = None                                       # as EngineCoder (v17)
load_s = time.time() - t
fp = bytes.fromhex(ref["fp"]) if ref else None                    # the config fingerprint (a hash of the coder's settings)
assert fp is not None, "--h100 needed for the config fingerprint"
coder = MacCoder(m, tok, fp, tok.convert_tokens_to_ids("<|endoftext|>"))
if a.tune and not a.gains_from:                                  # gb_archive.tune_gains builds AG.Tuner(coder.int_model, head_windows=..)
    from ilogs.finetune import archive_gains as AG
    MacTuner = mac_gains.mac_tuner_class(m, GAINS_LOG)
    AG.Tuner = lambda int_model, head_windows=None, **k: MacTuner(int_model, src=a.tune, device="mps", head_windows=head_windows)
assert ref is None or str(coder.start) == ref["config"]["start"], (coder.start, ref["config"]["start"])

files = sorted(os.listdir(a.files_dir))
raws = [open(os.path.join(a.files_dir, f), "rb").read() for f in files]
x = [(minify_exact(r)[0] if V.get("minify") else r).decode("utf-8", "replace") for r in raws]
if ref:
    assert [hashlib.sha256(s.encode()).hexdigest() for s in x] == [f["coded_sha256"] for f in ref["files"]], "inputs differ from the H100 run's"
nb = sum(len(s.encode()) for s in x)

t = time.time()
blob = GA.compress_archive(coder, x, **ACFG)
torch.mps.synchronize()
zip_s = time.time() - t
st = {k: v for k, v in coder.archive_stats.items() if not isinstance(v, (dict, list))}
os.makedirs(a.out, exist_ok=True)
open(os.path.join(a.out, "archive.ilgb"), "wb").write(blob)
res = dict(version=a.version, segment=SEG, files_dir=a.files_dir, inputs=len(x), bytes=nb, archive_bytes=len(blob),
           ratio=round(nb / len(blob), 4), flags=blob[13], archive_sha256=hashlib.sha256(blob).hexdigest(),
           gains_from=a.gains_from, gains_blob_sha256=hashlib.sha256(GFROM).hexdigest() if GFROM else None,
           model_load_s=round(load_s, 2), zip_s_mac=round(zip_s, 2), zip_gpu_s=round(st.get("zip_gpu_s", 0), 2),
           tokens=st.get("tokens"), residual=st.get("residual"), events=st.get("events"),
           coded_tokens=sum(g["tokens"] for g in coder.gpu_log), gpu_log=coder.gpu_log,
           tokens_per_s=round(sum(g["tokens"] for g in coder.gpu_log) / max(st.get("zip_gpu_s", 1e-9), 1e-9), 1),
           stages={k: round(v, 3) for k, v in st.items() if k.endswith("_s")},
           gains_tuned_on_mac=bool(a.tune and not a.gains_from), gains_info=coder.archive_stats.get("gains_info"), gains_log=GAINS_LOG, slots=a.slots, rows_per_step=a.rows,
           ilogs_path=os.path.dirname(GA.__file__), torch=torch.__version__, wall_s=round(time.time() - T0, 1))
if ref:
    hb = open(os.path.join(a.h100, ref["gb"]), "rb").read()
    same = hb == blob
    res.update(h100_dir=a.h100, h100_archive_sha256=hashlib.sha256(hb).hexdigest(), h100_archive_bytes=len(hb), zip_identical=same)
    if not same:
        n = min(len(hb), len(blob))
        d = next((i for i in range(n) if hb[i] != blob[i]), n)
        res.update(first_diff_offset=d)
json.dump(res, open(os.path.join(a.out, "mac_zip.json"), "w"), indent=1, default=str)
if ref:   # the decoder's index (iv2_unzip.py): the H100 run's, with this archive's numbers (same inputs, fingerprint, segment)
    json.dump(dict(ref, archive_bytes=len(blob), ratio=res["ratio"], flags=blob[13], gains=bool(blob[13] & 4), mac_zip=True,
                   gains_tuned_on_mac=res["gains_tuned_on_mac"], archive_config={k: (v if not isinstance(v, dict) else dict(v)) for k, v in ACFG.items()},
                   zip_s=res["zip_s_mac"], stats=None, gpu=None, job=None), open(os.path.join(a.out, "index.json"), "w"), indent=0, default=str)
print(json.dumps({k: v for k, v in res.items() if k not in ("gpu_log", "gains_log", "gains_info")}, default=str), flush=True)
print("MAC_ZIP_IDENTICAL" if res.get("zip_identical") else "MAC_ZIP_DIFFERS" if ref else "MAC_ZIP_DONE", flush=True)
