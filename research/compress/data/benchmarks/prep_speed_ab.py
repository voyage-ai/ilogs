"""A/B of the zip prep speed flags on one GPU (prep-speed work, 2026-12-12): ILOGS_FIELDS_PAR (ilogs/archive/fields_par.py),
ILOGS_PARSE_FAST (ilogs/native/dedup_fast.c) and ILOGS_PAIRS_NB (pairs._pack_nb) and ILOGS_TOKSPEC_SKIP (no tok_seg speculation under the native tokenizer), all off (A) vs all on (B), toggled in
one process on the same loaded coder (ARMS, default ABAB). Each arm zips SET (first MB MiB, gb_header_probe.docs) as one GB
archive with VERSION's archive options; the archive sha must be the same in every arm; the first archive is unzipped and
compared with the inputs. Times: wall seconds of compress_archive (model loaded and warmed, CUDA synchronized), with the
archive's prep stage times. One JSON line per arm appended to data/benchmarks/results/prep_speed/<SET>_<MB>.jsonl.
Run: .venv/bin/python data/benchmarks/prep_speed_ab.py SET MB [ARMS=ABAB]"""
import hashlib, json, os, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as G  # noqa: E402
from ilogs.archive import gb as gb_archive
from ilogs.archive import fields as gb_fields
from ilogs.archive import pairs as P  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402

gset, mb = sys.argv[1], float(sys.argv[2])
arms = sys.argv[3] if len(sys.argv) > 3 else "ABAB"
VER = os.environ.get("GB_VERSION", "ilogs-gpu-v19.6")
V = versions.VERSIONS[VER]
c = EngineCoder(V["model"], **V["coder"])
KW = {k: v for k, v in V.get("archive", {}).items() if k in ("vmask", "vmask_min_tokens", "vmask_max_frac", "vpack", "pairs", "fields", "copy_dp_on", "m_far", "m_near", "marker")}
x = [d.decode("utf-8", "replace") for d in G.docs(gset, int(mb * (1 << 20)))]
nb = sum(len(s.encode()) for s in x)


def setf(on):
    gb_fields.PAR = gb_archive.PARSE_FAST = P.NB = gb_archive.TOKSPEC_SKIP = on


for on in (False, True):  # warm: model, graphs, numba caches of both paths
    setf(on)
    gb_archive.compress_archive(c, x[:3] if len(x) > 3 else [s[:200000] for s in x], **KW)
out = ROOT / "data/benchmarks/results/prep_speed"; out.mkdir(parents=True, exist_ok=True)
shas = set()
for i, a in enumerate(arms):
    setf(a == "B")
    torch.cuda.synchronize(); t = time.time()
    blob = gb_archive.compress_archive(c, x, **KW)
    torch.cuda.synchronize(); z = time.time() - t
    st = c.archive_stats
    sha = hashlib.sha256(blob).hexdigest()[:16]
    r = dict(set=gset, mb=mb, version=VER, segment=c.segment, arm=a, rep=i, bytes=nb, out_bytes=len(blob), ratio=nb / len(blob), zip_s=round(z, 2), sha=sha,
             **{k: round(v, 2) for k, v in st.items() if isinstance(v, float) and k.endswith("_s")}, job=os.environ.get("SLURM_JOB_ID"), node=os.uname().nodename)
    if not shas:
        t = time.time(); y = gb_archive.decompress_archive(c, blob); torch.cuda.synchronize()
        r["unzip_s"] = round(time.time() - t, 2); r["roundtrip"] = y == x
        del y
    shas.add(sha)
    r["same_sha"] = len(shas) == 1
    print(json.dumps(r), flush=True)
    open(out / f"{gset}_{int(mb)}.jsonl", "a").write(json.dumps(r) + "\n")
