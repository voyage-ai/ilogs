"""The public ilogs API: lossless compression of text and logs with a language model (one NVIDIA GPU).

    import ilogs
    blob = ilogs.compress(b"...")          # bytes or str in, bytes out
    data = ilogs.decompress(blob)          # the original bytes, exactly
    ilogs.compress_file("large_text.txt")  # writes large_text.txt.ilog (streams; any size)
    ilogs.decompress_file("large_text.txt.ilog")  # writes large_text.txt
    ilogs.info("large_text.txt.ilog")      # coder, sizes, ratio, writer environment (reads headers only, no model)
    ilogs.doctor()                         # can this machine run ilogs? (versions, compiler, GPU, weights, self-test)

Format 4 (the first released format): MAGIC | u8 format (4) | u8 coder id | [u8 len(coder) | coder name, id 255 only] | frame*
  coder id: CODER_IDS below, 1 = the default model (Hugging Face imodels/ilogs-lm), 2 = the long-window model
  (imodels/ilogs-lm-long); 0 = no coder (the input is one frame and it is not a model frame, so tiny and binary inputs carry
  no coder name); 255 = a research coder (ILOGS_RESEARCH=1), its name follows. Archives of unreleased research builds (formats 2
  and 3) are not read.
  frame = u8 mode | varint raw bytes | u32 crc32(raw) | varint payload bytes | payload
  mode 0 (model): 8-byte sha256 prefix of the integer weights | 8-byte sha256 prefix of tokenizer.json | varint len, writer
         environment (ascii: ilogs, torch, triton versions, GPU) | varint 0 (reserved) | ilogs GB archive
         (ilogs/archive/gb.py) of the frame's text
  mode 2 (stored): the raw bytes (when no coder makes them smaller, e.g. inputs of a few bytes)
  mode 3 (lzma2): the raw bytes as a raw LZMA2 stream (preset 9e, no xz container: the frame's own length and CRC32 check
         it), for binary data, text the tokenizer cannot take, and small inputs where it is smaller
  mode 4 (model, PUA): as mode 0, for data that is not valid UTF-8 (at most MAX_PUA of its bytes): the model codes a text
         with each invalid byte b as the private-use character U+E000+b (_pua)
xz pick (archive option xz_pick, a coder version's choice; no format change): a text frame of at least SMALL bytes is also
coded with raw LZMA2 9e, in background threads while the model codes it, and becomes a mode-3 frame when that is smaller than
the model frame. Frames up to XZ_SAMPLE bytes are compared exactly. Larger frames first code a fixed strided sample (16 windows
of 64 KiB); the whole-frame LZMA2 run (started at once, abandoned otherwise) is waited for only when the sample's xz ratio is
at least XZ_COMMIT x the model frame's ratio, and kept only when it is smaller. The choice depends on sizes only (deterministic).
A frame holds at most FRAME bytes, cut after a newline, so memory stays bounded and a 1 GB log is one frame, the size the
benchmarks measure. decompress checks every frame's length and CRC32, and checks the weight and tokenizer hashes before it
starts the model, so a mismatched install fails at once with a clear message instead of after a long decode.

Safety: a coder is self-tested on first load on each machine setup (a fixed text must give a known archive and decode
back; passes are cached), and compress(verify=True) decodes its own output before returning it (the CLI does so before --rm deletes
an input), so an archive that would not decode is never handed out. Research flags (ILOGS_* environment
variables) can change archive bytes and are refused unless ILOGS_RESEARCH=1.

Input bytes are coded as given (no JSON minification), as in the per-GB benchmarks.

Weights: a coder version needs its tokenizer + config dir, its integer model file and its token-pair dictionary, found in
a model bundle under $ILOGS_HOME when that is set, else at the paths in ilogs/versions.py, else in a bundle under
~/.cache/ilogs. `python -m ilogs.bundle VERSION DEST` writes a bundle; its directory names are part of the archive
fingerprint, so archives come out byte-identical either way.
"""
import hashlib
import io
import json
import lzma
import os
import re
import shutil
import stat
import struct
import sys
import threading
import zlib
from pathlib import Path

from ilogs import __version__

MAGIC = b"ILGZ"
FORMAT = 4  # the only format read and written
# the released coders (append-only: an id is never reused or renumbered); others run only with ILOGS_RESEARCH=1
CODER_IDS = {1: "ilogs-gpu-v21.1", 2: "ilogs-gpu-v21-long-window"}
CODERS = tuple(CODER_IDS.values())
NO_CODER, NAMED = 0, 255
SUFFIX = ".ilog"  # archive extension
DEFAULT_CODER = "ilogs-gpu-v21.1"
# released weights on the Hugging Face Hub: coder -> (repo, revision, sha256 of the integer weights). The repo holds the flat
# layout of `python -m ilogs.bundle --hf`; revision None (before the upload) means the coder is not downloadable yet
HUB = {"ilogs-gpu-v21.1": ("imodels/ilogs-lm", "99b2285d538279cedc980d7236bd9801c9afc66b", "034f5cc8c83be1b2c9042ca94592b327ad9120c16722a1d963bcc3b032070d3d"),
       "ilogs-gpu-v21-long-window": ("imodels/ilogs-lm-long", "4a90ead24baaa06dd012c31ffad6ea5c0b7ef3ab",
                                     "cd1a215bdb54b344139565221c614de83f1c803f386b36b39199604510b86a09")}
LONG_CODER = "ilogs-gpu-v21-long-window"  # `ilogs --long`: higher ratio, about 7x slower
# what users type and see: "default" / "long" or the Hugging Face repo name. They map to the internal ids above only at the
# API boundary; archives, identities, HUB pins and the self-test keep the internal ids, so archive bytes do not change
NAMES = {DEFAULT_CODER: "default", LONG_CODER: "long"}
ALIASES = {**{n: c for c, n in NAMES.items()}, **{HUB[c][0]: c for c in NAMES}, **{c: c for c in NAMES}}


def coder_id(name):
    """the internal coder id of a user-facing name ("default", "long", "imodels/ilogs-lm", ...); other names unchanged"""
    return ALIASES.get(name, name)


def coder_label(name):
    """the user-facing label of a coder, e.g. "default (imodels/ilogs-lm)"; research coders keep their names"""
    c = coder_id(name)
    return f"{NAMES[c]} ({HUB[c][0]})" if c in NAMES else name
FRAME = 1 << 30  # max raw bytes per frame
SMALL = 64 << 10  # below this, keep the smaller of the model archive and xz
MAX_PUA = 0.05  # a frame with more non-UTF-8 bytes than this fraction goes to xz (binaries, legacy CJK encodings, UTF-16)
XZ_SAMPLE = (16, 64 << 10)  # xz pick: windows x bytes of the strided sample (frames up to 1 MiB: the whole frame, exact)
XZ_COMMIT = 0.85  # xz pick: wait for the whole-frame LZMA2 run when sample xz ratio >= this x model ratio (sample/whole xz
#                   ratio: median 0.9 on the DEV type panel, since 64 KiB windows lack the history the whole frame has)
API_OPTS = ("xz_pick",)  # archive options the API reads itself (not passed to gb_archive)
MIN_FREE_GB = 12  # free GPU memory the coder needs (weights, kernels and a few hundred KV slots)
ALLOWED_ENV = {"ILOGS_HOME", "ILOGS_RESEARCH", "ILOGS_GPU_GB", "ILOGS_MAC_KV_GB", "ILOGS_MAC_CACHE", "ILOGS_DEVICE",
               "ILOGS_CPU_RAM_GB", "ILOGS_CPU_FUSE", "ILOGS_CPU_FUSE_AFTER"}  # ILOGS_GPU_GB / ILOGS_MAC_KV_GB /
# ILOGS_CPU_RAM_GB: caps on this process's KV cache (same bytes); ILOGS_MAC_CACHE: where the load-time engine check caches
# its result; ILOGS_DEVICE: auto, cuda, mps or cpu; ILOGS_CPU_FUSE(_AFTER): the CPU engine's compiled layers (same bytes)
TESTED = dict(python="3.12", torch="2.15", triton="3.9", transformers="5.27", numba="0.68", gpu="NVIDIA H100 (sm90)")
# known-answer self-test, measured on H100 2026-12-12/13: coder -> (_identity: hash of its weights and its versions.py entry,
# sha256 prefixes of the archives of _selftest_text(), one per archive path: each size tier, then the default path, and for
# coders with a per-archive n-gram mixture choice (nmix_probe) the same paths again with the mixture forced on, and for coders
# with the xz pick the archive of _selftest_xz_text() marked "+xz" when LZMA2 is smaller, as it must be). An
# entry whose identity no longer matches (a version redefined) is ignored, and the self-test then checks the round trip only.
SELFTEST = {
    "ilogs-gpu-v21.1": ("f6750a102b8032f0", ("e347cd33e98d74d3", "948e545244892eb1", "ab3b2424c9592898",  # probe decides
                                         "a5902ddaf15cd23e", "81ac1465e4315142", "e0035032c9b78549",  # mixture forced
                                         "c49cc2d27a9a5aef+xz")),  # _selftest_xz_text: the model archive, and LZMA2 wins
    "ilogs-gpu-v21-long-window": ("3c3fa8bb899a29d1", ("a46d0f421aae2927", "39131fdfa89a1909", "e7a3f2eb9e2bf678",
                                                   "f9f31d62b55928c6", "00fe6e631fad48e2", "8e91c2fd9ce9e3e4",
                                                   "98959f584965383d")),  # xz text: the engine copies the repeats, model wins
}
# CPU mode's first-load check (the table above takes about 100 min on CPU; the release gate runs all of it there): the
# engine's own load-time check (ilogs/mac/selfcheck.py), then one archive of the first CPU_SELFTEST_CHARS characters of
# _selftest_text() on the smallest tier (variant 0 of _selftest_hashes: model, token pairs, packed vocabulary, mixture
# wrapper), about 1-2 min. coder -> (_identity, sha256 prefix), recorded on H100 and reproduced on CPU.
CPU_SELFTEST_CHARS = 3000
CPU_SELFTEST = {"ilogs-gpu-v21.1": ("f6750a102b8032f0", "7ef761c30374342d"),  # H100 and CPU (16 threads: 99 s / 135 s)
                "ilogs-gpu-v21-long-window": ("3c3fa8bb899a29d1", "259f1de351eef924")}
MODEL, STORED, LZMA2, MODEL_PUA = 0, 2, 3, 4  # MODEL_PUA: model frame of the PUA text of non-UTF-8 data (_pua)
MODELS = (MODEL, MODEL_PUA)
_L2 = [{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME}]


class FormatError(ValueError):
    """Not an ilogs archive, a truncated or corrupted one, or a newer format."""


class CoderMismatch(RuntimeError):
    """The archive's coder weights or tokenizer differ from the ones installed here."""


# --------------------------------------------------------------------------- the coder (one per process, loaded on first use)
_lock = threading.RLock()
_cur = None  # (coder name, EngineCoder, archive options, pid)
CPU_SPEED = "about 0.3-0.9 min per MB to compress and 0.5-1.5 min per MB to decompress on 16 cores, less with --fast; the first run checks this machine (about 2 min)"  # CPU mode (ilogs/mac cpu engine)
_kv_scale = [1.0]  # halved after a CUDA out-of-memory error (KV slots do not change archive bytes)
_orphans = []  # coders inherited through fork: kept alive, since collecting one would run the parent's cleanup


def _home():
    return Path(os.environ.get("ILOGS_HOME", Path.home() / ".cache" / "ilogs"))


def _cache_dir():
    for d in (_home(), Path.home() / ".cache" / "ilogs", Path(os.environ.get("TMPDIR", "/tmp")) / "ilogs"):
        try:
            d.mkdir(parents=True, exist_ok=True)
            if os.access(d, os.W_OK):
                return d
        except OSError:
            pass
    return None


def _cache(name, update=None):
    """read (update=None) or merge-and-write a small JSON cache file; best effort"""
    d = _cache_dir()
    p = d / name if d else None
    try:
        cur = json.loads(p.read_text()) if p and p.exists() else {}
    except (OSError, ValueError):
        cur = {}
    if update is not None and p:
        cur.update(update)
        try:
            tmp = p.with_name(p.name + f".{os.getpid()}")
            tmp.write_text(json.dumps(cur, indent=1))
            os.replace(tmp, p)
        except OSError:
            pass
    return cur


def _sha8(path):
    """8-byte sha256 prefix of a file, cached by (path, size, mtime)"""
    st = os.stat(path)
    key = f"{os.path.realpath(path)}:{st.st_size}:{st.st_mtime_ns}"
    hit = _cache("hashes.json").get(key)
    if hit:
        return bytes.fromhex(hit)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    _cache("hashes.json", {key: h.hexdigest()[:16]})
    return h.digest()[:8]


def _versions():
    """the coder registry: the released coders, plus, with ILOGS_RESEARCH=1, the research coders of the repo's research
    package (ilogs_research, when installed)"""
    from ilogs.versions import VERSIONS
    if os.environ.get("ILOGS_RESEARCH") == "1":
        try:
            import ilogs_research.versions  # noqa: F401  (adds its coders to VERSIONS)
        except ImportError:
            pass
    return VERSIONS


def _paths(name):
    """(model dir, int model file, pairs dir or None) of a coder version."""
    VERSIONS = _versions()
    name = coder_id(name)
    if name not in CODERS and (name not in VERSIONS or os.environ.get("ILOGS_RESEARCH") != "1"):
        raise ValueError(f"unknown ilogs coder {name!r}: ilogs {__version__} ships {coder_label(DEFAULT_CODER)} and "
                         f"{coder_label(LONG_CODER)} (`ilogs --long`)")
    v = VERSIONS[name]
    if v.get("kind") != "engine" or not v["coder"].get("int_model"):
        raise ValueError(f"{name} is a research coder; the API runs integer-engine coders (default {coder_label(DEFAULT_CODER)})")
    model, imodel = Path(v["model"]), Path(v["coder"]["int_model"])
    b = _home() / imodel.parent.name
    bm, bi = b / model.name, b / imodel.parent.name / imodel.name
    found = [(bm, bi, b / "pairs")] if "ILOGS_HOME" in os.environ else []  # an explicit bundle wins
    local = [(model, imodel, None)] if model.is_absolute() else []  # the installed wheel names no local paths
    for m, i, p in found + local + [(bm, bi, b / "pairs")]:
        if (m / "config.json").exists() and (m / "tokenizer.json").exists() and i.exists():
            return m, i, p
    if name in HUB and HUB[name][1] is not None:
        return _from_hub(name, model, imodel, b)
    raise FileNotFoundError(f"weights of {coder_label(name)} not found: expected a model bundle at {b} (set ILOGS_HOME, or "
                            f"write one with `python -m ilogs.bundle {NAMES.get(name, name)} DIR` on a machine that has the weights)")


FLAT = ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json")  # the Hub repo's files (plus pairs/)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def _from_hub(name, model, imodel, b):
    """download (once; the Hub cache) the pinned revision of a released coder, check its weights, and link it into bundle b
    under the original directory names, which are part of the archive fingerprint (so archives are byte-identical)"""
    try:
        from huggingface_hub import snapshot_download
        repo, rev, sha = HUB[name]
        snap = Path(snapshot_download(repo, revision=rev))
    except Exception as e:  # noqa: BLE001  (offline, no access, ...)
        dead = [str(x) for x in b.rglob("*") if x.is_symlink() and not x.exists()] if b.exists() else []
        hint = (f"; the bundle at {b} links to deleted files ({dead[0]}{' ...' if len(dead) > 1 else ''}): delete it, or "
                f"point ILOGS_HOME at a complete bundle" if dead else "")
        if isinstance(e, PermissionError):
            hint += (f"; the Hugging Face cache is not writable (HF_HOME={os.environ.get('HF_HOME', '~/.cache/huggingface')}): "
                     f"set HF_HOME to a writable directory")
        raise FileNotFoundError(f"weights of {coder_label(name)} not found locally and the download from huggingface.co/{HUB[name][0]} "
                                f"failed ({type(e).__name__}: {e}){hint}") from None
    return _link_flat(snap, sha, model.name, imodel, b)


def _link_flat(snap, sha, model_name, imodel, b):
    """(model dir, int file, pairs dir or None) of bundle b made of symlinks to the flat directory snap; the weights are
    checked against sha once per file (size and mtime remembered)"""
    w = snap / "model.safetensors"
    st = w.stat()
    key = f"{w.resolve()}|{st.st_size}|{st.st_mtime_ns}"
    if _cache("weights.json").get(key) != sha:
        if _sha256(w) != sha:
            raise RuntimeError(f"ilogs: {w} does not have the expected sha256 {sha} (a damaged download? delete it and retry)")
        _cache("weights.json", {key: sha})
    m, i = b / model_name, b / imodel.parent.name / imodel.name
    m.mkdir(parents=True, exist_ok=True)
    i.parent.mkdir(parents=True, exist_ok=True)
    for src, dst in [(snap / f, m / f) for f in FLAT[1:]] + [(w, i)] + ([(snap / "pairs", b / "pairs")] if (snap / "pairs").exists() else []):
        if dst.is_symlink() or dst.exists():
            if dst.resolve() == src.resolve():
                continue
            dst.unlink()
        dst.symlink_to(src.resolve())
    return m, i, (b / "pairs") if (b / "pairs").exists() else None


def _ids(name):
    """(weights sha8, tokenizer sha8) of the installed coder"""
    model, imodel, _ = _paths(name)
    return _sha8(imodel), _sha8(model / "tokenizer.json")


def _identity(name):
    """16 hex digits identifying a coder version: its integer weights and its versions.py entry (paths excluded)"""
    VERSIONS = _versions()
    v = {k: x for k, x in VERSIONS[name].items() if k != "model"}
    v["coder"] = {k: x for k, x in v["coder"].items() if k != "int_model"}
    return hashlib.sha256(_ids(name)[0] + repr(v).encode()).hexdigest()[:16]


def _check_env():
    flags = sorted(k for k in os.environ if k.startswith("ILOGS_") and k not in ALLOWED_ENV)
    if flags and os.environ.get("ILOGS_RESEARCH") != "1":
        raise RuntimeError(f"ilogs: research flags are set ({', '.join(flags)}); they can change archive bytes, so the API "
                           "refuses them (unset them, or set ILOGS_RESEARCH=1 to accept archives other installs may not read)")


def _backend():
    """"cuda" (an NVIDIA GPU), "mps" (Apple silicon, the Metal backend in ilogs/mac) or "cpu" (the same integer engine on
    the CPU: exact, very slow); ILOGS_DEVICE = auto (default: the first of cuda, mps, cpu, so a GPU machine never takes a
    slower path) or one of them. None when the requested device is not usable."""
    import torch
    want = os.environ.get("ILOGS_DEVICE", "auto").strip().lower() or "auto"
    if want not in ("auto", "cuda", "mps", "cpu"):
        raise ValueError(f"ILOGS_DEVICE={want!r}: use auto, cuda, mps or cpu")
    if want in ("auto", "cuda") and torch.cuda.is_available():
        return "cuda"
    from ilogs import mac
    if want in ("auto", "mps") and mac.available():
        return "mps"
    return "cpu" if want in ("auto", "cpu") else None


def _mac_chip():
    import platform
    import subprocess
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                              timeout=5).stdout.strip() or platform.machine()
    except (OSError, subprocess.SubprocessError):
        return platform.machine()


def _cpu_name():
    import platform
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _env_text():
    import torch
    b = _backend()
    if b in ("mps", "cpu"):
        import platform
        osv = f"macOS {platform.mac_ver()[0]}" if platform.system() == "Darwin" else f"{platform.system()} {platform.release()}"
        chip = _mac_chip() if platform.system() == "Darwin" else _cpu_name()
        return f"ilogs {__version__}; torch {torch.__version__}; {chip} {b}; {osv}"
    import triton
    p = torch.cuda.get_device_properties(torch.cuda.current_device())
    return f"ilogs {__version__}; torch {torch.__version__}; triton {triton.__version__}; {p.name} sm{p.major}{p.minor}"


def _drop():
    global _cur
    if _cur is not None:
        same = _cur[3] == os.getpid()
        _cur = None
        if same:
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif torch.backends.mps.is_available():
                torch.mps.empty_cache()


def _selftest_text():
    """a fixed 20 KB mix of log lines, JSON, CJK, emoji and control characters (deterministic, no files)"""
    x, out = 12345, []
    words = "error warn info debug request user session token retry timeout cache disk agent tool call result".split()
    for i in range(240):
        x = (x * 1103515245 + 12345) % 2**31
        w = " ".join(words[(x >> k) % len(words)] for k in range(0, 24, 4))
        out.append(f'2026-12-12T{i % 24:02d}:{x % 60:02d}:{(x >> 6) % 60:02d}Z [{words[x % 4].upper()}] pid={x % 9973} {w}\n')
        if i % 10 == 0:
            out.append(json.dumps({"step": i, "tool": words[x % 16], "args": {"path": f"/tmp/{x:x}", "n": x % 1000}}) + "\n")
        if i % 40 == 0:
            out.append("日志压缩测试 café \U0001f680\U0001f9ea‍ tab\there\r\n")
    return "".join(out)


def _selftest_xz_text():
    """a fixed 193 KB input for the xz pick: a 64 KB block of pseudorandom printable ASCII written 3 times. LZMA2 beats
    ilogs-gpu-v21 on it (its entry ends in "+xz"); the long-window engine copies the repeats and keeps the model frame"""
    raw = b"".join(hashlib.sha256(f"p:{i}".encode()).digest() for i in range(2000))
    blk = "".join(chr(33 + b % 94) for b in raw)
    return "\n".join([blk[j:j + 80] for j in range(0, len(blk), 80)] * 3) + "\n"


def _selftest_hashes(coder, opts, only=None, text=None):
    """sha256 prefixes of the self-test archives of a loaded coder (None when a round trip differs); only: the index of
    the one archive to make (CPU mode), returned as a one-element list; text: instead of _selftest_text()"""
    from ilogs.archive import gb as gb_archive
    text = _selftest_text() if text is None else text
    base = {k: v for k, v in opts.items() if k != "size_tiers" and k not in API_OPTS}  # each size tier forced (its bytes do not depend on the
    variants = [dict(base, size_tiers=[(1 << 62, t)]) for _, t in sorted(opts.get("size_tiers") or [], key=lambda x: x[0])]
    variants.append(base)  # limit), then the default path that the largest inputs take
    if base.get("nmix_probe"):  # a per-archive mixture choice may drop the n-gram mixture on this text: code every path
        variants += [dict(o, nmix_probe=False) for o in list(variants)]  # again with the mixture forced on
    got = []
    if only is not None and only >= len(variants):  # the xz-text archive
        variants, opts = [], opts
    elif only is not None:
        variants, opts = [variants[only]], {k: v for k, v in opts.items() if k != "xz_pick"}
    for o in variants:  # each archive path: the small-input tier, and the default path that larger inputs take
        blob = gb_archive.compress_archive(coder, [text], **o)
        (back,) = gb_archive.decompress_archive(coder, blob)
        if back != text:
            got = None
            break
        got.append(hashlib.sha256(blob).hexdigest()[:16])
    if got is not None and opts.get("xz_pick"):  # the xz pick: the model archive of an input where LZMA2 must win
        xt = _selftest_xz_text()
        blob = gb_archive.compress_archive(coder, [xt], **{k: v for k, v in opts.items() if k not in API_OPTS})  # the API path
        (back,) = gb_archive.decompress_archive(coder, blob)
        x = lzma.compress(xt.encode(), format=lzma.FORMAT_RAW, filters=_L2)
        got = None if back != xt else got + [hashlib.sha256(blob).hexdigest()[:16] + ("+xz" if len(x) < len(blob) else "")]
    return got


def _selftest(name, coder, opts):
    import torch
    key = f"{name}|{_env_text()}|cuda {torch.version.cuda}|{SELFTEST.get(name)}|{_identity(name)}"
    if _cache("selftest.json").get(key) == "ok":
        return
    if _backend() == "cpu":
        got = _selftest_hashes(coder, opts, 0, _selftest_text()[:CPU_SELFTEST_CHARS])
        entry = CPU_SELFTEST.get(name)
        want = (entry[1],) if entry and entry[0] == _identity(name) else None
    else:
        got = _selftest_hashes(coder, opts)
        entry = SELFTEST.get(name)
        want = entry[1] if entry and entry[0] == _identity(name) else None
    if got is None or (want is not None and tuple(got) != tuple(want)):
        why = "round trip differs" if got is None else f"archives {got} != expected {list(want)}"
        raise RuntimeError(f"ilogs self-test failed for {coder_label(name)} on this machine ({_env_text()}): {why}; archives written "
                           "here may not decode on other machines, so ilogs will not run (please report this setup)")
    _cache("selftest.json", {key: "ok"})


def _coder(name):
    """(coder, archive options) of a coder version; one coder per process (a coder sets process-wide kernel state and holds
    most of the GPU's memory), so loading another version frees the current one."""
    global _cur
    if _cur is not None and _cur[3] != os.getpid():
        _orphans.append(_cur)  # forked child: the parent's CUDA context is unusable here, and the coder must not be
        _cur = None  # collected (its finalizers would stop the parent's workers and free its shared memory)
        raise RuntimeError("ilogs: the coder was loaded before this process forked; CUDA cannot be shared across fork "
                           "(load ilogs in each worker, or use the 'spawn' start method)")
    if _cur is not None and _cur[0] == name:
        return _cur[1], _cur[2]
    _check_env()
    model, imodel, pairs_dir = _paths(name)
    import torch
    backend = _backend()
    if backend is None:
        raise RuntimeError(f"ilogs: ILOGS_DEVICE={os.environ.get('ILOGS_DEVICE')} is not usable on this machine; run "
                           "`ilogs --doctor` for details")
    if backend in ("mps", "cpu"):
        return _mac_coder(name, model, imodel, pairs_dir, backend)
    if not _compiler():
        raise RuntimeError("ilogs needs a C compiler at run time (Triton builds its launchers with one): install gcc, "
                           "or set CC")
    _drop()
    if "NUMBA_CACHE_DIR" not in os.environ and not os.access(Path(__file__).parent, os.W_OK) and _cache_dir():
        os.environ["NUMBA_CACHE_DIR"] = str(_cache_dir() / "numba")  # site-packages may be read-only
    from ilogs.archive import pairs
    from ilogs.engine.coder import EngineCoder
    VERSIONS = _versions()
    if pairs_dir is not None:
        pairs.PAIRS_DIR = str(pairs_dir)
    v = VERSIONS[name]
    kw = dict(v["coder"], int_model=str(imodel))
    with _gpu_lock():  # processes sharing a GPU load one at a time, so each sees what the others really hold
        free = torch.cuda.mem_get_info()[0] / 2**30  # KV slots are not part of the archive bytes: fit them to this GPU
        if free < MIN_FREE_GB:
            raise RuntimeError(f"ilogs needs about {MIN_FREE_GB} GB of free GPU memory; {free:.1f} GB is free on "
                               f"{torch.cuda.get_device_name()} (pick another GPU with CUDA_VISIBLE_DEVICES, or give each "
                               f"ilogs process on this GPU less memory with ILOGS_GPU_GB=8)")
        total = torch.cuda.mem_get_info()[1] / 2**30
        import multiprocessing
        share = 0.6 if free > 0.9 * total else 0.4  # another process holds memory on this GPU: leave room for more
        if multiprocessing.current_process().name != "MainProcess":
            share = 0.25  # a worker of a pool: its siblings load their own coders on this GPU next
        cap = float(os.environ.get("ILOGS_GPU_GB") or kw.get("kv_gb", 40.0))
        kw["kv_gb"] = max(2.0, min(float(kw.get("kv_gb", 40.0)), cap, share * free) * _kv_scale[0])
        coder, opts = EngineCoder(str(model), **kw), dict(v.get("archive", {}))
        _cur = (name, coder, opts, os.getpid())
        try:
            _selftest(name, coder, opts)
        except BaseException:
            _drop()
            raise
    return coder, opts


def _mac_coder(name, model, imodel, pairs_dir, device="mps"):
    """the portable integer coder (ilogs/mac) on the Mac's Metal GPU (device "mps") or on any CPU ("cpu"): the same
    archives as the H100 (a load-time check of the engine, then the self-test below); segments in flight are sized from
    the GPU's working set (ILOGS_MAC_KV_GB) or the RAM (ILOGS_CPU_RAM_GB)"""
    global _cur
    _drop()
    from ilogs import mac
    from ilogs.archive import pairs
    from ilogs.mac.coder import MacCoder
    if device == "cpu" and not hasattr(mac, "cpu_available"):
        raise RuntimeError("ilogs: no GPU found, and this build has no CPU engine yet (it needs an NVIDIA GPU with CUDA or an "
                           "Apple-silicon Mac)")
    if pairs_dir is not None:
        pairs.PAIRS_DIR = str(pairs_dir)
    v = _versions()[name]
    kw = dict(v["coder"], int_model=str(imodel))
    if device != "mps":
        kw["device"] = device
    coder, opts = MacCoder(str(model), **kw), dict(v.get("archive", {}))
    _cur = (name, coder, opts, os.getpid())
    try:
        _selftest(name, coder, opts)
    except BaseException:
        _drop()
        raise
    return coder, opts


class _gpu_lock:
    """an exclusive lock file per GPU (by UUID) around model loading; a no-op where locking is unavailable"""

    def __enter__(self):
        self.f = None
        try:
            import fcntl
            import torch
            p = torch.cuda.get_device_properties(torch.cuda.current_device())
            d = _cache_dir()
            if d is not None:
                self.f = open(d / f"gpu-{getattr(p, 'uuid', p.name)}.lock".replace(" ", "_"), "w")
                fcntl.flock(self.f, fcntl.LOCK_EX)
        except (ImportError, OSError):
            self.f = None
        return self

    def __exit__(self, *exc):
        if self.f is not None:
            self.f.close()  # releases the lock


class _Progress:
    """Calls cb(done_bytes, total_bytes or None) at the start, after each frame and, inside a model frame, from the
    engine's token counts (coder.progress, when the engine reports them); never goes backwards."""

    def __init__(self, cb, total):
        self.cb, self.total, self.base, self.n, self.last = cb, total, 0, 0, -1
        self.report(0)

    def report(self, done):
        if done > self.last:
            self.last = done
            self.cb(done, self.total)

    def frame(self, n):
        self.n = n

    def inner(self, done, total):  # the engine's (tokens coded, tokens in this coding pass)
        if total:
            self.report(self.base + int(self.n * min(1.0, done / total)))

    def frame_done(self):
        self.base += self.n
        self.n = 0
        self.report(self.base)


def _set_hook(coder, fn):
    try:
        coder.progress = fn  # read by the engine's coding loops (host-side token counts; bytes do not change)
    except AttributeError:  # a coder without the hook: progress per frame only
        pass


_prog = threading.local()  # the _Progress of the call running on this thread (None: no callback)


def _model_call(name, fn):
    with _lock:
        for attempt in range(3):
            try:
                coder, opts = _coder(name)  # inside the try: loading and the self-test can run out of GPU memory too
                p = getattr(_prog, "p", None)
                _set_hook(coder, p.inner if p else None)
                try:
                    return fn(coder, opts)
                finally:
                    _set_hook(coder, None)
            except ValueError as e:
                if "does not survive tokenization" not in str(e):
                    _drop()
                raise
            except BaseException as e:  # unknown coder state after a failure or an interrupt: reload on next use
                _drop()
                import torch
                if attempt < 2 and isinstance(e, torch.OutOfMemoryError):
                    _kv_scale[0] /= 2  # another process took GPU memory: retry with half the KV cache (same bytes)
                    continue
                raise


# --------------------------------------------------------------------------- frames
_BAD = re.compile("[\udc80-\udcff]+")


def _varint(n):
    out = bytearray()
    while True:
        b, n = n & 0x7F, n >> 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _read_varint(f):
    n = shift = 0
    while True:
        c = f.read(1)
        if not c:
            raise FormatError("truncated ilogs archive")
        n |= (c[0] & 0x7F) << shift
        shift += 7
        if not c[0] & 0x80:
            return n
        if shift > 63:
            raise FormatError("corrupted ilogs archive (varint)")


def _read(f, n):
    b = f.read(n)
    if len(b) < n:
        raise FormatError("truncated ilogs archive")
    return b


_PUA_IN = re.compile("[\ue080-\ue0ff\udc80-\udcff]")
_PUA_OUT = re.compile("[\ue080-\ue0ff]")


def _pua(data):
    """(text, number of non-UTF-8 bytes) of data that is not valid UTF-8: each byte b outside valid UTF-8 (always 0x80-0xFF)
    becomes the private-use character U+E000+b, and characters already in U+E080-U+E0FF become the PUA characters of their
    three UTF-8 bytes, so _unpua inverts it exactly. The model codes such text far better than patched-out bytes."""
    s = data.decode("utf-8", "surrogateescape")
    nbad = [0]

    def sub(m):
        c = m.group()
        nbad[0] += c >= "\udc80" and c <= "\udcff"
        return "".join(chr(0xE000 + b) for b in c.encode("utf-8", "surrogateescape"))
    return _PUA_IN.sub(sub, s), nbad[0]


def _unpua(text):
    return _PUA_OUT.sub(lambda m: chr(0xDC00 + ord(m.group()) - 0xE000), text).encode("utf-8", "surrogateescape")


def _xz(data):
    """(mode, payload) of a frame without the model: raw LZMA2, or the bytes as they are when that is not smaller"""
    p = lzma.compress(data, format=lzma.FORMAT_RAW, filters=_L2) if data else b""
    return (LZMA2, p) if len(p) < len(data) else (STORED, bytes(data))


class _XzJob:
    """raw LZMA2 9e of data in a daemon thread (lzma releases the GIL), fed in 4 MiB pieces so stop() can abandon it;
    result() is the payload, or None when stopped or failed"""

    def __init__(self, data):
        self.data, self.out, self.halt = data, None, threading.Event()
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        try:
            c, parts, mv = lzma.LZMACompressor(lzma.FORMAT_RAW, filters=_L2), [], memoryview(self.data)
            for i in range(0, len(mv), 4 << 20):
                if self.halt.is_set():
                    return
                parts.append(c.compress(mv[i:i + (4 << 20)]))
            parts.append(c.flush())
            self.out = b"".join(parts)
        except (MemoryError, lzma.LZMAError):
            self.out = None

    def result(self):
        self.t.join()
        return self.out

    def stop(self):
        self.halt.set()


last_xz_pick = {}  # diagnostics of the last xz pick (bytes, model / xz payload bytes, sample ratio, picked)


def _xz_sample(data):
    """XZ_SAMPLE windows at evenly spaced offsets, concatenated (None when the frame is no larger than the sample)"""
    k, w = XZ_SAMPLE
    n = len(data)
    if n <= k * w:
        return None
    return b"".join(data[i * (n - w) // (k - 1):i * (n - w) // (k - 1) + w] for i in range(k))


def _xz_pick(data, payload, jobs):
    """(mode, payload) of the xz pick: the LZMA2 frame when it was waited for and is smaller than the model payload, else None"""
    full, sample, s = jobs
    st = last_xz_pick
    st.clear()
    st.update(bytes=len(data), model=len(payload))
    if sample is not None:
        z = sample.result()
        st["sample_ratio"] = len(s) / len(z) if z else None
        if not z or len(s) * len(payload) < XZ_COMMIT * len(z) * len(data):  # sample ratio < XZ_COMMIT x model ratio
            return None
    x = full.result()
    st["xz"] = None if x is None else len(x)
    if x is None or len(x) >= len(payload):
        return None
    st["picked"] = True
    return (LZMA2, x) if len(x) < len(data) else (STORED, bytes(data))


def _meta(f):
    """(weights sha8, tokenizer sha8, writer environment) at the start of a model payload"""
    w, t = _read(f, 8), _read(f, 8)
    env = _read(f, _read_varint(f))
    return w, t, env.decode("ascii", "replace")


def _encode(data, name, verify, fast=False):
    """(mode, payload) of one frame."""
    if not data:
        return _xz(data)
    try:
        text, mode = data.decode("utf-8"), MODEL
    except UnicodeDecodeError:
        text, nbad = _pua(data)
        if nbad > MAX_PUA * len(data):
            return _xz(data)
        mode = MODEL_PUA
    jobs = None
    if len(data) >= SMALL and _model_call(name, lambda c, o: o.get("xz_pick")):
        s = _xz_sample(data)
        jobs = (_XzJob(data), None if s is None else _XzJob(s), s)
    try:
        return _encode_model(data, name, verify, text, mode, jobs, fast)
    finally:
        if jobs:
            jobs[0].stop()  # no-op when it finished; else abandons the whole-frame LZMA2 run
            if jobs[1] is not None:
                jobs[1].stop()


def _encode_model(data, name, verify, text, mode, jobs, fast=False):
    from ilogs.versions import fast_options
    from ilogs.archive import gb as gb_archive
    try:
        arch = _model_call(name, lambda c, o: gb_archive.compress_archive(c, [text], **{k: v for k, v in (fast_options(o) if fast else o).items()
                                                                                      if k not in API_OPTS}))
    except ValueError as e:
        if "does not survive tokenization" not in str(e):
            raise
        return _xz(data)
    w, t = _ids(name)
    env = _env_text().encode("ascii", "replace")
    payload = w + t + _varint(len(env)) + env + _varint(0) + arch  # 0: reserved
    if verify and _decode(mode, payload, name, len(data)) != data:
        _drop()
        raise RuntimeError("ilogs: the archive did not decode back to the input on this machine (engine fault); nothing "
                           "was written. Run `ilogs --doctor` and please report this setup")
    if len(data) < SMALL:
        x = _xz(data)
        if len(x[1]) < len(payload):
            return x
    if jobs:
        x = _xz_pick(data, payload, jobs)
        if x is not None:
            return x
    return mode, payload


def _decode(mode, payload, name, n):
    if mode == LZMA2:
        try:  # bounded: a corrupted frame cannot inflate far past its declared length
            d = lzma.LZMADecompressor(lzma.FORMAT_RAW, filters=_L2)
            return d.decompress(payload, max_length=n + 1)
        except lzma.LZMAError as e:
            raise FormatError(f"corrupted ilogs archive (xz frame: {e})") from None
    if mode == STORED:
        return bytes(payload)
    if mode not in MODELS:
        raise FormatError(f"unknown frame mode {mode} (a newer ilogs?)")
    f = io.BytesIO(payload)
    w, t, env = _meta(f)
    hw, ht = _ids(name)
    if (w, t) != (hw, ht):
        raise CoderMismatch(f"this archive was written by {coder_label(name)} with weights {w.hex()} / tokenizer {t.hex()} ({env}); "
                            f"the installed {coder_label(name)} has {hw.hex()} / {ht.hex()}, so it cannot decode it")
    if _read_varint(f) != 0:
        raise FormatError("corrupted ilogs archive (reserved field)")
    from ilogs.archive import gb as gb_archive
    (text,) = _model_call(name, lambda c, o: gb_archive.decompress_archive(c, payload[f.tell():]))
    return _unpua(text) if mode == MODEL_PUA else text.encode("utf-8")


def _frame(data, mode, payload):
    return bytes([mode]) + _varint(len(data)) + struct.pack("<I", zlib.crc32(data)) + _varint(len(payload)), payload


def _write_frames(w, chunks, name, verify, prog=None, fast=False):
    """header + every frame of chunks ((bytes, last) pairs, at least one); the header waits for the first frame, so a
    one-frame input coded without the model gets coder id 0 (no name). Returns the raw bytes written."""
    total = 0
    for i, (data, last) in enumerate(chunks):
        if prog:
            prog.frame(len(data))
        mode, payload = _encode(data, name, verify, fast)
        if i == 0:
            w.write(_header(None if last and mode not in MODELS else name))
        for b in _frame(data, mode, payload):
            w.write(b)
        total += len(data)
        if prog:
            prog.frame_done()
    return total


def _read_header(f):
    """the archive's coder name (None: an archive without model frames)"""
    h = f.read(6)
    if len(h) < 6 or h[:4] != MAGIC:
        raise FormatError("not an ilogs archive")
    if h[4] != FORMAT:
        raise FormatError(f"ilogs archive format {h[4]}; this ilogs ({__version__}) reads format {FORMAT}"
                          + (" (upgrade ilogs)" if h[4] > FORMAT else " (written by an unreleased research build of ilogs)"))
    k = h[5]
    if k == NO_CODER:
        return None
    if k != NAMED:
        if k not in CODER_IDS:
            raise FormatError(f"unknown coder id {k} (a newer ilogs? upgrade ilogs)")
        return CODER_IDS[k]
    k = _read(f, 1)[0]
    try:
        return _read(f, k).decode("ascii")
    except UnicodeDecodeError:
        raise FormatError("corrupted ilogs archive (coder name)") from None


def _frames(f, skip=False):
    """(mode, raw length, crc32, payload) per frame; with skip, payload is the model metadata (or None) and the rest is
    seeked over"""
    while True:
        m = f.read(1)
        if not m:
            return
        n = _read_varint(f)
        if n > FRAME:
            raise FormatError("corrupted ilogs archive (frame length)")
        crc = struct.unpack("<I", _read(f, 4))[0]
        k = _read_varint(f)
        if skip:
            start = f.tell()
            meta = _meta(f) if m[0] in MODELS else None
            f.seek(start + k)
            yield m[0], n, crc, meta
        else:
            yield m[0], n, crc, _read(f, k)


def _fill(r, n):
    """up to n bytes from a reader, reading until n or end of input (raw streams may return short reads)"""
    parts, got = [], 0
    while got < n:
        b = r.read(n - got)
        if not b:
            break
        parts.append(b)
        got += len(b)
    return b"".join(parts)


def _chunks(r):
    """frames of at most FRAME bytes from a binary reader, each cut after its last newline when it has one."""
    for c, _ in _chunks_last(r):
        if c:
            yield c


def _chunks_last(r):
    """(frame, last) pairs: frames of at most FRAME bytes from a binary reader, each cut after its last newline when it has
    one; last is True only where the reader is known to be exhausted (a short final read), else False. An empty input gives
    one empty frame."""
    tail, first = b"", True
    while True:
        buf = tail + _fill(r, FRAME - len(tail))
        if len(buf) < FRAME:
            if buf or first:
                yield buf, True
            return
        first = False
        cut = buf.rfind(b"\n") + 1 or FRAME
        yield buf[:cut], False
        tail = buf[cut:]


def _decompress_stream(r, w, prog=None):
    name = _read_header(r)
    for mode, n, crc, payload in _frames(r):
        if mode in MODELS and name is None:
            raise FormatError("corrupted ilogs archive (model frame without a coder)")
        if prog:
            prog.frame(n)
        data = _decode(mode, payload, name, n)
        if len(data) != n or zlib.crc32(data) != crc:
            raise FormatError("ilogs archive check failed (length or CRC32 of the decoded data)")
        w.write(data)
        if prog:
            prog.frame_done()


def _raw_total(f):
    """the decoded size of a seekable archive (from its frame headers), or None; f is left where it was"""
    start = f.tell()
    try:
        _read_header(f)
        return sum(n for _, n, _, _ in _frames(f, skip=True))
    except (OSError, ValueError):  # a damaged archive: the decode reports it
        return None
    finally:
        f.seek(start)


class _progress_on:
    """with _progress_on(cb, total) as p: p is the _Progress (or None without cb), visible to _model_call"""

    def __init__(self, cb, total):
        self.p = _Progress(cb, total) if cb else None

    def __enter__(self):
        self.prev, _prog.p = getattr(_prog, "p", None), self.p
        return self.p

    def __exit__(self, *e):
        _prog.p = self.prev


_IDS = {v: k for k, v in CODER_IDS.items()}


def _header(name):
    """archive header of coder name (None: no model frames)"""
    if name is None:
        return MAGIC + bytes([FORMAT, NO_CODER])
    if name in _IDS:
        return MAGIC + bytes([FORMAT, _IDS[name]])
    b = name.encode("ascii")
    return MAGIC + bytes([FORMAT, NAMED, len(b)]) + b



# --------------------------------------------------------------------------- public API
def compress(data, *, coder="default", fast=False, verify=False, progress=None):
    """Compress bytes (or a str, taken as UTF-8) losslessly; returns the archive. verify=True decodes each frame before
    returning (it costs a decode), so a faulty engine raises instead of handing out an unreadable archive. progress: an
    optional callable(done_bytes, total_bytes), called as the input is coded (the CLI draws its progress bar with it).
    coder: "default" (Hugging Face imodels/ilogs-lm) or "long" (imodels/ilogs-lm-long: higher ratio, about 7x slower).
    fast: less model work per token, for CPUs (inputs up to 4 MiB gain most); the ratio is 2-6% lower,
    up to 13% on inputs under 1 MB; decompress() as usual."""
    coder = coder_id(coder)
    data = data.encode("utf-8") if isinstance(data, str) else bytes(data)
    w = io.BytesIO()
    with _progress_on(progress, len(data)) as p:
        _write_frames(w, _chunks_last(io.BytesIO(data)), coder, bool(verify), p, bool(fast))
    return w.getvalue()


def decompress(blob, *, progress=None):
    """The exact bytes compress() was given (checked against the archive's lengths and CRC32s). progress: as in
    compress(), counting decoded bytes."""
    r, w = io.BytesIO(bytes(blob)), io.BytesIO()
    with _progress_on(progress, progress and _raw_total(r)) as p:
        _decompress_stream(r, w, p)
    return w.getvalue()


def _replace(tmp, dst, src=None):
    if src is not None:
        st = os.stat(src)
        os.chmod(tmp, st.st_mode & 0o777)
        os.utime(tmp, (st.st_atime, st.st_mtime))
    os.replace(tmp, dst)


def _size(f):
    """the size of a regular file, else None (pipes, devices)"""
    st = os.fstat(f.fileno())
    return st.st_size if stat.S_ISREG(st.st_mode) else None


def _out(src, dst, force, default):
    dst = Path(dst) if dst is not None else default
    if dst.exists() and not force:
        raise FileExistsError(f"{dst} exists (force=True to overwrite)")
    return dst


def compress_file(src, dst=None, *, coder="default", fast=False, force=False, verify=False, progress=None):
    """Compress a file to dst (default src + ".ilog"), streaming frame by frame; returns dst. coder, fast, verify and
    progress as in compress()."""
    coder = coder_id(coder)
    src = Path(src)
    dst = _out(src, dst, force, Path(str(src) + SUFFIX))
    tmp = dst.with_name(dst.name + ".part")
    try:
        with open(src, "rb") as r, open(tmp, "wb") as w, _progress_on(progress, _size(r)) as p:
            _write_frames(w, _chunks_last(r), coder, bool(verify), p, bool(fast))
            w.flush()
            os.fsync(w.fileno())
        _replace(tmp, dst, src)
    finally:
        tmp.unlink(missing_ok=True)
    return dst


def decompress_file(src, dst=None, *, force=False, progress=None):
    """Decompress a file to dst (default: src without ".ilog"); returns dst. progress as in
    decompress()."""
    src = Path(src)
    if dst is None and src.suffix != SUFFIX:
        raise ValueError(f"{src} does not end in {SUFFIX}; pass dst")
    dst = _out(src, dst, force, src.with_suffix(""))
    tmp = dst.with_name(dst.name + ".part")
    try:
        with open(src, "rb") as r, open(tmp, "wb") as w, _progress_on(progress, progress and _raw_total(r)) as p:
            _decompress_stream(r, w, p)
            w.flush()
            os.fsync(w.fileno())
        _replace(tmp, dst, src)
    finally:
        tmp.unlink(missing_ok=True)
    return dst


def info(archive):
    """dict(model, coder, frames, modes, raw_bytes, archive_bytes, ratio, weights, tokenizer, written_by) of an archive (bytes
    or a path); reads headers only."""
    f = io.BytesIO(bytes(archive)) if isinstance(archive, (bytes, bytearray, memoryview)) else open(archive, "rb")
    with f:
        name = _read_header(f)
        fr = list(_frames(f, skip=True))
        size = f.seek(0, 2)
    raw = sum(n for _, n, _, _ in fr)
    metas = [m for _, _, _, m in fr if m]
    return dict(model=coder_label(name) if name else None, coder=name, frames=len(fr), modes=sorted({("model", "?", "stored", "xz", "model")[m] if m < 5 else m for m, _, _, _ in fr}),
                raw_bytes=raw, archive_bytes=size, ratio=round(raw / size, 3) if size else 0.0,
                weights=sorted({m[0].hex() for m in metas}), tokenizer=sorted({m[1].hex() for m in metas}),
                written_by=sorted({m[2] for m in metas}))


def _compiler():
    cc = os.environ.get("CC")
    return shutil.which(cc) if cc else (shutil.which("cc") or shutil.which("gcc") or shutil.which("clang"))


def doctor(coder="default", selftest=True):
    """[(check, ok, detail)]: whether this machine can run ilogs (versions against the tested set, C compiler, native
    extensions, research flags, weights, GPU and free memory, and the coder self-test)."""
    coder = coder_id(coder)
    out = []

    def add(name, fn):
        try:
            ok, detail = fn()
        except Exception as e:  # noqa: BLE001
            ok, detail = False, f"{type(e).__name__}: {e}"
        out.append((name, ok, detail))
        return ok

    add("python", lambda: (sys.version_info >= (3, 11), f"{sys.version.split()[0]} (tested {TESTED['python']})"))

    def ver(mod):
        def f():
            m = __import__(mod)
            return True, f"{m.__version__} (tested {TESTED[mod]})"
        return f
    try:
        backend = _backend()
    except Exception:  # noqa: BLE001  (a bad ILOGS_DEVICE or no torch: the checks below say why)
        backend = None
    cuda = backend == "cuda"  # only the CUDA engine needs Triton and a C compiler at run time
    for mod in ("torch", "triton", "transformers", "numba") if cuda else ("torch", "transformers", "numba"):
        add(mod, ver(mod))
    if cuda:
        add("C compiler", lambda: (bool(_compiler()), _compiler() or "none found (Triton needs one at run time; set CC)"))

    def native():
        import importlib
        bad = []
        for m in ("_native", "_tok", "_dedupf"):
            try:
                importlib.import_module(f"ilogs.{m}")
            except ImportError as e:
                bad.append(f"{m}: {e}")
        return not bad, "ok" if not bad else "; ".join(bad)
    add("native extensions", native)

    def flags():
        set_ = sorted(k for k in os.environ if k.startswith("ILOGS_") and k not in ALLOWED_ENV)
        _check_env()
        return True, "none set" if not set_ else f"{', '.join(set_)} (accepted: ILOGS_RESEARCH=1)"
    add("research flags", flags)
    add("weights", lambda: (True, " | ".join(str(p) for p in _paths(coder) if p)))

    def gpu():
        import torch
        if backend == "mps":
            gb = torch.mps.recommended_max_memory() / 2**30
            return True, f"{_mac_chip()} (Metal), {gb:.0f} GB GPU working set; Mac backend, about 13x slower than an H100"
        if backend == "cpu":
            return True, (f"none used: CPU mode on {_cpu_name()}, {torch.get_num_threads()} threads (exact, very slow: "
                          f"{CPU_SPEED}; set OMP_NUM_THREADS for more threads)")
        if backend is None:
            return False, f"ILOGS_DEVICE={os.environ.get('ILOGS_DEVICE')} is not usable here"
        p = torch.cuda.get_device_properties(torch.cuda.current_device())
        free = torch.cuda.mem_get_info()[0] / 2**30
        note = "" if (p.major, p.minor) == (9, 0) else "; untested GPU type, the self-test checks it"
        return (free >= MIN_FREE_GB and p.major >= 8,
                f"{p.name} sm{p.major}{p.minor}, {free:.0f} GB free (needs {MIN_FREE_GB}){note}")
    add("device", gpu)
    if selftest and all(o for _, o, _ in out):
        def st():
            with _lock:
                _coder(coder)  # loads and self-tests (cached per machine setup)
            return True, f"passed ({_env_text()})"
        add("self-test", st)
    return out
