"""A/B of the fused gated step (ilogs/engine/gate_fused.py, ILOGS_FUSE_GATE) on one GPU, interleaved in one process: zips SET's first
MB megabytes once as a GB archive (GB_VERSION's mask / vpack / marker, no gains: arm 64/192/mk/g0), then unzips it PAIRS times
as torch step (A) then fused step (B), each from a cold gate calibration (as a fresh process). Every unzip appends one row to
data/benchmarks/results/v15_gb/bench.jsonl (gb_archive_bench's fields; arm "gb64/192/marker/nogains [fusegate0|1<GB_TAG>]")
with roundtrip, archive sha, unzip_s and the unzip stats (steady tokens / s, steps, accepted per step). Prints whether both arms
took the same steps and the same calibration counts (identical drafts; deterministic only with ILOGS_CPU_DRAFT=0, since the
CPU drafter's tables arrive asynchronously).
Run: GB_VERSION=... GB_SEGMENT=4096 .venv/bin/python data/benchmarks/fuse_gate_ab.py SET MB [PAIRS]"""
import hashlib, json, os, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as G  # noqa: E402
from ilogs.archive import gb as gb_archive  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402
import ilogs.engine.gate_fused  # noqa: E402,F401  (loaded at start: the arms run the code of the job's start)

gset, mb = sys.argv[1], float(sys.argv[2])
PAIRS = int(sys.argv[3]) if len(sys.argv) > 3 else 2
VER = os.environ.get("GB_VERSION", "ilogs-gpu-v17.4-s4k")
V = versions.VERSIONS[VER]
A = V.get("archive", {})
VM = {k: v for k, v in A.items() if k in ("vmask_min_tokens", "vmask_max_frac", "vpack")}
t0 = time.time()
c = EngineCoder(V["model"], **dict(V["coder"], **({"segment": int(os.environ["GB_SEGMENT"])} if os.environ.get("GB_SEGMENT") else {})))
x = [d.decode("utf-8", "replace") for d in G.docs(gset, int(mb * (1 << 20)))]
nb = sum(len(t.encode()) for t in x)
c.decompress_many(c.compress_many(["hello\n" * 50]))
LOAD_S = time.time() - t0
torch.cuda.synchronize(); t = time.time()
a = gb_archive.compress_archive(c, x, 64, 192, None, vmask=A.get("vmask", True), marker=A.get("marker"), **VM)
torch.cuda.synchronize(); zip_s = time.time() - t
sha = hashlib.sha256(a).hexdigest()[:16]
out = ROOT / "data/benchmarks/results/v15_gb"
KEYS = ("drain_s", "drain_steps", "unzip_steps", "unzip_gpu_s", "accepted_per_step", "steady_s", "steady_tokens", "tokens_total",
        "capture_s", "cap_slots", "n_jobs", "ngram_index", "slot_steps", "cpu_draft", "fuse_gate")
seen = {}
for pair in range(PAIRS):
    for arm in ("0", "1"):
        os.environ["ILOGS_FUSE_GATE"] = arm
        c._st.pop("gate_cal", None) if hasattr(c, "_st") else None  # cold calibration, as a fresh process
        c.stats.pop("fuse_gate", None)
        torch.cuda.synchronize(); t = time.time()
        y = gb_archive.decompress_archive(c, a); torch.cuda.synchronize(); u = time.time() - t
        ust = {k: c.stats.get(k) for k in KEYS}
        cal = c._st["gate_cal"].cpu().numpy()
        calh = hashlib.sha256(cal.tobytes()).hexdigest()[:12]
        r = dict(arm=f"gb64/192/marker/nogains [fusegate{arm}{os.environ.get('GB_TAG', '')}]", ratio=nb / len(a), zip_s=zip_s, unzip_s=u,
                 roundtrip=y == x, out_bytes=len(a), sha=sha, unzip_stats=ust, pair=pair, cal_sha=calh,
                 steady_tok_s=round(ust["steady_tokens"] / ust["steady_s"], 1) if ust.get("steady_s") else None,
                 ms_per_step=round(1000 * ust["unzip_gpu_s"] / ust["unzip_steps"], 3),
                 set=gset, mb=mb, version=VER, bytes=nb, inputs=len(x), load_s=round(LOAD_S, 2), slots=c.slots,
                 job=os.environ.get("SLURM_JOB_ID"), segment=getattr(c, "segment", None), cpu_draft_env=os.environ.get("ILOGS_CPU_DRAFT"))
        print(json.dumps(r), flush=True)
        if os.environ.get("FG_NOSAVE") != "1":  # smoke tests: print only
            open(out / "bench.jsonl", "a").write(json.dumps(r) + "\n")
        seen.setdefault(arm, []).append((ust["unzip_steps"], ust["slot_steps"], ust["accepted_per_step"], calh))
print("same steps / accepts / calibration in both arms:", {p: seen["0"][p] == seen["1"][p] for p in range(PAIRS)}, seen)
