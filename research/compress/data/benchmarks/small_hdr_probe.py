"""Small-archive overhead probe (2026-12-12, user: "small but exact improvements that may help at a small scale (e.g. a 1MB
file)"): every byte of an ilogs-gpu-v19.7 GB archive that is not range-coded payload, and the fixed seconds of a small zip/unzip.

  gpu   : (1 GPU) load v19.7's coder, then zip + unzip each set as ONE GB archive (gb_archive.compress_archive with the version's
          archive options) and save the archive to $SMALL_DIR (default /data20/chandan.singh/runs/small_hdr/<fmt>/<set>.ilgb).
          Sets: pl1m_K / e81m_K (K-th 1 MB file of PairLogsLong / enwik8, long_bench.inputs(part, "1m"), minified as Table 1),
          pl10 / e810 (the first 10 MB of the rate sets), pl64 / e864 (64 MB rate sets). The first set is zipped and unzipped twice
          (first call vs warm: graph capture and Triton warmup). SMALL_FMT=1: archives in the compact format (gb_archive FMT_COMPACT).
          Writes data/benchmarks/results/small_hdr/gpu_fmt<fmt>_<job>_<set>.json. One set per process (the slurm script loops; two archives
          in one process hit a CUDA graph-capture allocator assert on the second unzip, job 2678796); SMALL_REPS=2 zips and unzips twice.
  parse : (CPU) the byte breakdown of saved archives (parse_archive below) -> results/small_hdr/breakdown_<fmt>.json
  recode: (CPU) every saved fmt-0 archive -> compact (gb_compact.to_compact) -> the decoder's parse (gb_compact.read) checked
          against the version-2 parse, part by part; sizes and times -> results/small_hdr/recode.json
Run: .venv/bin/python data/benchmarks/small_hdr_probe.py gpu|parse|recode [SET ...]
"""
import hashlib, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
OUT = ROOT / "data/benchmarks/results/small_hdr"
VER = os.environ.get("SMALL_VERSION", "ilogs-gpu-v19.7")
FMT = int(os.environ.get("SMALL_FMT", "0"))
SDIR = Path(os.environ.get("SMALL_DIR", "/data20/chandan.singh/runs/small_hdr"))
SETS = ["pl1m_0", "pl1m_1", "pl1m_2", "e81m_0", "e81m_1", "e81m_2", "pl10", "e810", "pl64", "e864"]
PART = {"pl": "pairlogs", "e8": "enwik8"}


def texts(name):
    """the set's inputs (str), as gb_archive_bench reads them"""
    import gb_header_probe as GH
    from ilogs_research.minify import minify_exact
    from long_bench import inputs
    if "1m_" in name:
        raw = list(inputs(PART[name[:2]], "1m").values())[int(name.split("_")[1])]
        return [minify_exact(raw)[0].decode("utf-8", "replace")]
    mb = int(name[2:])
    return [d.decode("utf-8", "replace") for d in GH.docs(f"rate_{PART[name[:2]]}", mb << 20)]


def gpu(sets):
    t0 = time.time()
    import torch
    from ilogs.archive import gb as gb_archive
    from ilogs_research import versions
    from ilogs.engine.coder import EngineCoder
    V = versions.VERSIONS[VER]
    AR = {k: v for k, v in V["archive"].items() if k in ("vmask_min_tokens", "vmask_max_frac", "vpack", "pairs", "fields", "copy_dp_on", "m_far", "m_near", "marker", "vmask", "vfull_max_tokens", "compact_max_bytes")}
    if os.environ.get("SMALL_VFULL"):  # the archive option vfull_max_tokens (full vocabulary below this many tokens)
        AR["vfull_max_tokens"] = int(os.environ["SMALL_VFULL"])
    if os.environ.get("SMALL_GATE"):  # the archive option compact_max_bytes (compact layout only below this size)
        AR["compact_max_bytes"] = int(os.environ["SMALL_GATE"])
    t_imp = time.time() - t0; t = time.time()
    c = EngineCoder(V["model"], **V["coder"])
    torch.cuda.synchronize(); t_init = time.time() - t; t = time.time()
    c.decompress_many(c.compress_many(["hello\n" * 50]))
    torch.cuda.synchronize(); t_hello = time.time() - t
    d = SDIR / f"fmt{FMT}"; d.mkdir(parents=True, exist_ok=True)
    res = dict(version=VER, fmt=FMT, job=os.environ.get("SLURM_JOB_ID"), import_s=round(t_imp, 2), init_s=round(t_init, 2), hello_s=round(t_hello, 2), sets={})
    for i, name in enumerate(sets):
        x = texts(name)
        nb = sum(len(s.encode("utf-8", "surrogateescape")) for s in x)
        runs = []
        for rep in range(int(os.environ.get("SMALL_REPS", "1"))):
            torch.cuda.synchronize(); t = time.time()
            a = gb_archive.compress_archive(c, x, **dict(AR, **({"fmt": FMT} if FMT else {})))
            torch.cuda.synchronize(); z = time.time() - t
            st = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.archive_stats.items() if not isinstance(v, (dict, list))}
            zs = {k: c.stats.get(k) for k in ("zip_gpu_s",)}
            t = time.time(); y = gb_archive.decompress_archive(c, a); torch.cuda.synchronize(); u = time.time() - t
            ust = {k: c.stats.get(k) for k in ("drain_s", "drain_steps", "unzip_steps", "unzip_gpu_s", "steady_s", "capture_s", "cap_slots", "n_jobs")}
            runs.append(dict(zip_s=round(z, 3), unzip_s=round(u, 3), out_bytes=len(a), ratio=nb / len(a), roundtrip=y == x,
                             sha=hashlib.sha256(a).hexdigest()[:16], zstats=dict(st, **zs), ustats=ust))
            print(name, rep, json.dumps(runs[-1])[:400], flush=True)
        tag = name + (f"_vs{gb_archive.VSUPER}" if gb_archive.VSUPER else "") + ("p" if gb_archive.VSUPER and gb_archive.VSUPER_PAIRS else "") + ("_vf" if AR.get("vfull_max_tokens") else "") + ("_g" if AR.get("compact_max_bytes") else "") + ("_np" if os.environ.get("ILOGS_TOK_PREWARM") == "0" else "")  # ILOGS_VSUPER arms (zip-side head superset)
        (d / f"{tag}.ilgb").write_bytes(a)
        res["sets"][tag] = dict(bytes=nb, inputs=len(x), vsuper=gb_archive.VSUPER, runs=runs)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"gpu_fmt{FMT}_{res['job']}_{tag}_p{os.getpid()}.json").write_text(json.dumps(res, indent=1))


def parse_archive(blob):
    """{component: bytes} of a fmt-0 v19.7 archive (no gains / scales): every header field and, per input and per segment, the
    framing bytes vs the range-coded payload (with the bits of padding in the last byte)."""
    from ilogs.archive import gb as GA
    from ilogs.engine.vllm_coder import _read_varint
    from ilogs.archive import pairs as P
    b = blob
    br = {}
    def add(k, n):
        br[k] = br.get(k, 0) + n
    if b[:4] == b"ILGC":
        return dict(compact_total=len(b))
    add("magic+version", 5); add("fingerprint", 8); add("flags", 1)
    pos = 14; fl = b[13]
    def vl(key):
        nonlocal pos
        p0 = pos; L, pos = _read_varint(b, pos); add(key + " len", pos - p0); return L
    if fl & 1:
        L = vl("vocab"); add("vocab record", L); vrec = b[pos:pos + L]; pos += L
    if fl & 2:
        p0 = pos; _, pos = _read_varint(b, pos); add("marker id", pos - p0)
    assert not fl & 4 and b[4] == GA.VERSION
    if fl & 64:
        L = vl("pairs"); rec = b[pos:pos + L]
        add("pair record: mode/seg/rule", 3)
        q = 3
        if rec[0] == 1:
            add("pair record: dict sha8", 8); q0 = q + 8; _, q = _read_varint(rec, q0); add("pair record: n", q - q0)
        q0 = q; Lm, q = _read_varint(rec, q); add("pair record: mk len", q - q0); add("pair record: mk pairs (LZMA2)", Lm)
        pos += L
    if fl & 128:
        L = vl("fields"); side = b[pos:pos + L]; pos += L
        q0 = 0; n, q = _read_varint(side, 0); add("fields: n kinds", q)
        for _ in range(n):
            add("fields: kind byte", 1); q += 1
            q0 = q; Lp, q = _read_varint(side, q); add("fields: placeholder", q - q0 + Lp); q += Lp
            q0 = q; Lp, q = _read_varint(side, q); add("fields: payload len", q - q0)
            pay = side[q:q + Lp]; q += Lp
            if pay[:6] == b"\xfd7zXZ\x00":
                import lzma
                raw = lzma.decompress(pay)
                rawz = lzma.compress(raw, format=lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME}])
                add("fields: xz container", len(pay) - len(rawz)); add("fields: payload (raw LZMA2)", len(rawz))
            else:
                add("fields: payload (xform)", Lp)
    for k in ("m_far", "m_near", "n inputs"):
        p0 = pos; _, pos = _read_varint(b, pos); add(k, pos - p0)
    L = vl("copies"); add("copy list", L); pos += L
    nseg = 0
    while pos < len(b):
        p0 = pos; _, pos = _read_varint(b, pos); add("per input: token count", pos - p0)
        p0 = pos; L, pos = _read_varint(b, pos); add("per input: body len", pos - p0)
        end = pos + L
        p0 = pos; _, pos = _read_varint(b, pos); add("body: residual count", pos - p0)
        add("body: hoist flag", 1); pos += 1
        add("body: frame2 byte", 1); pos += 1
        while pos < end:
            p0 = pos; _, pos = _read_varint(b, pos); add("seg: event count", pos - p0)
            p0 = pos; bits, pos = _read_varint(b, pos); add("seg: bit length", pos - p0)
            nb_ = bits >> 3
            add("seg: range-coded payload", nb_); add("seg: padding bits / 8", (bits % 8) / 8); pos += nb_; nseg += 1
        assert pos == end
    br["segments"] = nseg
    return br


def parse(sets):
    d = SDIR / f"fmt{FMT}"
    out = {}
    for name in sets:
        f = d / f"{name}.ilgb"
        if f.exists():
            blob = f.read_bytes()
            out[name] = dict(total=len(blob), **parse_archive(blob))
            print(name, json.dumps(out[name]))
    (OUT / f"breakdown_fmt{FMT}.json").write_text(json.dumps(out, indent=1))


def stub_coder(fp):
    """an EngineCoder without a model (fingerprint from the archive; segment, hoist and frame2 from the version)"""
    from types import SimpleNamespace
    from ilogs_research import versions
    from ilogs.engine.coder import EngineCoder
    CO = versions.VERSIONS[VER]["coder"]
    c = object.__new__(EngineCoder)
    c.fp, c.segment, c.hoist, c.frame2 = fp, CO["segment"], CO["hoist"], CO["frame2"]
    c.eng = SimpleNamespace(V=151936)
    return c


def recode(sets):
    """CPU: v2 archive -> compact (gb_compact.to_compact) -> the decoder's parse (gb_compact.read) equals the v2 parse:
    counts, coder containers, copies, marker pair counts, vocabulary set, field payloads; sizes and times."""
    import numpy as np
    from ilogs.archive import gb as GA
    from ilogs.archive import compact as GC
    from ilogs.archive import pairs as P
    d = SDIR / "fmt0"
    out = {}
    for f in sorted(d.glob("*.ilgb")):
        name = f.stem
        if sets and name not in sets and name.split("_vs")[0] not in sets:
            continue
        blob = f.read_bytes()
        c = stub_coder(blob[5:13])
        t = time.time(); comp = GC.to_compact(c, blob); tc = time.time() - t
        t = time.time(); R = GC.read(c, comp); tr = time.time() - t
        fl, marker, gd, sd, pr, prule, mkp, fside, m_far, m_near, counts, bodies, copies, mblob = GA._read_v2(c, blob)
        V = P.BASE + len(pr) if pr is not None else c.eng.V
        same = dict(counts=R["counts"] == counts, bodies=R["bodies"] == bodies, copies=bool(np.array_equal(R["copies"], copies)),
                    marker=R["marker"] == marker, mfar=(R["m_far"], R["m_near"]) == (m_far, m_near),
                    pairs=pr is None or bool(np.array_equal(R["pr"], pr)) and R["prule"] == prule and bool(np.array_equal(R["mkp"], mkp)),
                    vocab=bool(np.array_equal(GA._vocab_dec(mblob, fl, V), GC.vocab_from_raw(R["vraw"], R["fl"], V))) if fl & 1 else True,
                    flags=(R["fl"] & ~48) == (fl & ~48),
                    fields=fside is None or [x[:2] + (x[2],) for x in GC._fields_raw(fside)] == [x[:2] + (x[2],) for x in GC._fields_raw(R["fside"])])
        info = dict(old=len(blob), compact=len(comp), saved=len(blob) - len(comp), exact=all(same.values()), checks=same,
                    to_s=round(tc, 3), read_s=round(tr, 3))
        out[name] = info
        print(name, json.dumps(info))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "recode.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    cmd, sets = sys.argv[1], sys.argv[2:] or SETS
    dict(gpu=gpu, parse=parse, recode=recode)[cmd](sets)
