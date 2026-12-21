"""MoE feasibility, step 1: where one steady unzip step of a GB archive goes, by kernel class (MLP, attention projections,
attention, head + CDF, other), on one H100. Zips SET (first MB MB) with VERSION, then unzips with ILOGS_ENGINE_PROF=1 (the
engine's own sampler: torch.profiler over unzip chunks 4-6, every slot busy, ms per step per kernel). _igemm_rq serves both qkv
and o; it is split by their measured times at the step's rows (data/benchmarks/results/v17_engine/gemm_step_bench.json, M =
4,038: qkv 0.0824 ms, o 0.0441 ms per layer, same shapes as this model). Writes data/benchmarks/results/moe/step_<set>.json.
Run: ILOGS_ENGINE_PROF=1 .venv/bin/python data/benchmarks/moe_step_prof.py VERSION SET MB"""
import collections, json, os, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as G  # noqa: E402
from ilogs.archive import gb as gb_archive  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402

assert os.environ.get("ILOGS_ENGINE_PROF"), "set ILOGS_ENGINE_PROF=1"
ver, gset, mb = sys.argv[1], sys.argv[2], float(sys.argv[3])
out = ROOT / "data/benchmarks/results/moe" / f"step_{gset}.json"
V = versions.VERSIONS[ver]; A = dict(V.get("archive", {}))
c = EngineCoder(V["model"], **V["coder"])
x = [d.decode("utf-8", "replace") for d in G.docs(gset, int(mb * (1 << 20)))]
c.decompress_many(c.compress_many(["hello\n" * 50]))
t = time.time(); a = gb_archive.compress_archive(c, x, **A); torch.cuda.synchronize(); zip_s = time.time() - t
t = time.time(); y = gb_archive.decompress_archive(c, a); torch.cuda.synchronize(); unzip_s = time.time() - t
prof = {k: (v if isinstance(v, (int, float)) else v[0]) for k, v in (c.stats.get("prof") or {}).items()}
QKV_SHARE = 0.0824 / (0.0824 + 0.0441)
CLS = [("MLP: gu GEMM + SiLU + requant", ("_igemm_gu_silu",)), ("MLP: down GEMM", ("_igemm_down",)), ("MLP: silu requant", ("_silureq",)),
       ("attn proj: qkv + o GEMM", ("_igemm_rq",)), ("attn proj: o requant", ("_oreq",)), ("attention", ("_iattn", "attn", "_isk", "_k4")),
       ("q/k norm + RoPE + KV write", ("_qkrope",)), ("RMSNorm + quant", ("_norm8",)), ("head", ("_ihead", "_hfill")),
       ("CDF / search / coder", ("_iblk", "_build", "_bnd", "_dec", "cdf", "_clook", "_post", "_accept", "_count", "search"))]
cls = collections.defaultdict(float)
for k, v in prof.items():
    lab = next((n for n, keys in CLS if any(s in k for s in keys)), "other (draft, torch ops, memsets, copies)")
    cls[lab] += v
step_ms = sum(prof.values())
rq = cls.get("attn proj: qkv + o GEMM", 0.0)
groups = {"MLP (gu+act+down)": sum(v for k, v in cls.items() if k.startswith("MLP")),
          "attn proj qkv": rq * QKV_SHARE, "attn proj o (+requant)": rq * (1 - QKV_SHARE) + cls.get("attn proj: o requant", 0.0),
          "attention (+qk norm/rope)": cls.get("attention", 0.0) + cls.get("q/k norm + RoPE + KV write", 0.0),
          "head + CDF": cls.get("head", 0.0) + cls.get("CDF / search / coder", 0.0),
          "norms + other": cls.get("RMSNorm + quant", 0.0) + cls.get("other (draft, torch ops, memsets, copies)", 0.0)}
st = {k: c.stats.get(k) for k in ("steady_s", "steady_tokens", "tokens_total", "drain_s", "drain_steps", "unzip_steps", "slots",
                                   "cap_slots", "accepted_per_step", "slot_steps", "unzip_gpu_s")}
steady_steps = (st["unzip_steps"] or 0) - (st["drain_steps"] or 0)
res = dict(version=ver, set=gset, mb=mb, bytes=sum(len(s.encode()) for s in x), ratio=sum(len(s.encode()) for s in x) / len(a),
           roundtrip=y == x, zip_s=round(zip_s, 1), unzip_s=round(unzip_s, 1), stats=st,
           steady_ms_per_step_wall=round(1e3 * st["steady_s"] / max(steady_steps, 1), 3) if st["steady_s"] else None,
           rows_per_gemm=2 * (st["cap_slots"] or c.slots), rows_note="gate_k 1: R + K = 2 R rows per GEMM call (R = busy slots)",
           prof_gpu_ms_per_step=round(step_ms, 3), groups_ms={k: round(v, 4) for k, v in groups.items()},
           groups_share={k: round(v / step_ms, 4) for k, v in groups.items()},
           classes_ms={k: round(v, 4) for k, v in sorted(cls.items(), key=lambda kv: -kv[1])},
           kernels_ms={k: round(v, 4) for k, v in sorted(prof.items(), key=lambda kv: -kv[1])[:30]})
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps({k: res[k] for k in ("set", "ratio", "roundtrip", "zip_s", "unzip_s", "steady_ms_per_step_wall", "prof_gpu_ms_per_step",
                                      "rows_per_gemm", "groups_share")}, indent=1))
