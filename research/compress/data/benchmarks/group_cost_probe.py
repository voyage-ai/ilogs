"""Report 01c Sec. 2.1 cost probe: per-token GPU cost of a group model (one heavy update per B tokens + a small local step per
token) against today's committed-token cost, at 776 slots on one H100. Times the local step's real kernels: int8 head at
K = 1024 (today) and K = 256 (low-rank local head), the CDF bounds over the vocabulary, and the integer GEMMs of two 256-wide
local layers. The heavy update is the 18-layer step with one row per slot (ilogs-finetune's measured fit: 1.55 + 0.019 slots +
0.0045 rows ms). Writes data/benchmarks/results/v17_engine/group_cost_probe.json.
Run: .venv/bin/python data/benchmarks/group_cost_probe.py INT_FILE [STEADY_TOK_PER_S]"""
import json, sys
from pathlib import Path
import torch, triton
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs.engine import intv3 as E
from ilogs.engine import vllm_coder as vc  # noqa: E402
from ilogs.engine.int_kernels import igemm_rq  # noqa: E402
from ilogs.engine import intv2_coder as C2  # noqa: E402
vc._OPT.clear(); vc._OPT.update(zn2_zip=True, zn2_unzip=True, fused_cdf=True, gpu_range=True, sparse_mask=True)
C2.install_fused(vc)  # the int coder's fused CDF, as EngineCoder with an int model

m = E.IntV3Fast(sys.argv[1], 8, 64)
steady = float(sys.argv[2]) if len(sys.argv) > 2 else 48300.0  # v16.8-l18-s8k PairLogs 64 MB steady tokens/s (job 2669787 ref)
S = 776
V = m.V


def tm(f, n=30):
    for _ in range(3): f()
    torch.cuda.synchronize(); s, e = torch.cuda.Event(True), torch.cuda.Event(True); s.record()
    for _ in range(n): f()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) / n


r = dict(slots=S, V=V, steady_tok_s=steady, today_ms_per_slot_token=1000 * S / steady)
x = torch.randint(-2 ** 20, 2 ** 20, (S, 1024), dtype=torch.int64, device="cuda")
lg = torch.empty(S, V, dtype=torch.int32, device="cuda")
r["head1024_ms"] = tm(lambda: m.head_logits(x, out=lg, tmax=True))
# low-rank head: the same kernel with K = 256 (random int8 weights [V, 256])
x8 = torch.randint(-100, 100, (S, 256), dtype=torch.int8, device="cuda")
w8 = torch.randint(-100, 100, (V, 256), dtype=torch.int8, device="cuda")
hr = torch.full((S,), 1 << 14, dtype=torch.int64, device="cuda"); sh = torch.full((S,), 20, dtype=torch.int64, device="cuda")
BM, BN, BK, nw, ns = E.HEAD8_CFG
nt = triton.cdiv(V, BN)
tmx = torch.empty(S, nt, dtype=torch.int32, device="cuda")
r["head256_ms"] = tm(lambda: E._ihead8[(triton.cdiv(S, BM), nt)](x8, w8, m.hm32, hr, sh, lg, tmx, S, V, 256, BM=BM, BN=BN, BK=min(BK, 256),
                                                                 WMAX=1, num_warps=nw, num_stages=ns, VM=m.hm32, HASM=0))
m.exp_cdf32 = m.exp_cdf.to(torch.int32).contiguous(); C2._ENG[0] = m  # as IntV3Engine.__init__
m.last, m.last_tmax = m.head_logits(x, out=lg, tmax=True)
tok = torch.randint(0, V, (S,), device="cuda")
r["cdf_bounds_ms"] = tm(lambda: vc.bounds_rows_block(lg, tok))
# two local layers, width 256, MLP 1024: qkv (768), o (256), gu (2048), down (256) GEMMs
ones, zeros = torch.ones(S, dtype=torch.int32, device="cuda"), torch.zeros(S, dtype=torch.int32, device="cuda")
shapes = dict(qkv=(768, 256), o=(256, 256), gu=(2048, 256), down=(256, 1024))
W = {k: (torch.randint(-100, 100, s, dtype=torch.int8, device="cuda"), torch.full((s[0],), 1 << 14, dtype=torch.int32, device="cuda"),
         torch.full((s[0],), 20, dtype=torch.int32, device="cuda")) for k, s in shapes.items()}
A = {k: torch.randint(-100, 100, (S, s[1]), dtype=torch.int8, device="cuda") for k, s in shapes.items()}


def layers():
    for _ in range(2):
        for k in shapes:
            igemm_rq(A[k], *W[k][:1], ones, zeros, W[k][1], W[k][2], cfg=m.gcfg)
r["local2x256_gemms_ms"] = tm(layers)
# per committed token, as a fraction of today's (per slot-token: ms for S tokens)
loc = r["head256_ms"] + r["cdf_bounds_ms"] + r["local2x256_gemms_ms"]
r["local_ms_kernels"] = loc
r["local_ms_est"] = loc + 0.5  # + coder / accept / glue kernels and launches in a captured step (assumption, about 40 launches)
heavy = 1.55 + 0.019 * S + 0.0045 * S
r["heavy_1row_ms"] = heavy
for B in (8, 16):
    per = heavy / B + r["local_ms_est"]
    r[f"B{B}_ms_per_slot_token"] = per
    r[f"B{B}_speedup_vs_today"] = r["today_ms_per_slot_token"] / per
r["local_frac_of_today"] = r["local_ms_est"] / r["today_ms_per_slot_token"]
print(json.dumps(r, indent=1))
out = ROOT / "data/benchmarks/results/v17_engine"; out.mkdir(parents=True, exist_ok=True)
json.dump(r, open(out / "group_cost_probe.json", "w"), indent=1)
