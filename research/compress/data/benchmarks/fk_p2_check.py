"""Phase-2 kernel unit checks (fk memo): gate_fused._seld against torch.topk + _count on random and tied scores, and its
in-graph time. Run on one GPU: .venv/bin/python data/benchmarks/fk_p2_check.py"""
import sys, time
from pathlib import Path
import torch, triton
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs.engine import gate_fused as GF  # noqa: E402
torch.manual_seed(0)
R, Dm, K = 2007, 7, 1003
DMP, BLOCK = 8, 2048
BIG = 1 << 40
def scores(mode):
    pr = torch.rand(R, Dm, device="cuda").cumprod(1)
    if mode == "ties":
        pr = (pr * 8).floor() / 8
    j = torch.arange(Dm, device="cuda")
    sco = (pr * 1048576.0).long() * 64 + (Dm - j)
    ok = torch.rand(R, device="cuda") < (0.1 if mode == "few" else 0.9)
    sco = torch.where(ok[:, None], sco, -BIG * 64 - j)
    mk = (torch.rand(R, device="cuda") < 0.05) & ok
    sco[mk, 0] = BIG * 64
    return sco.contiguous()
for mode in ("rand", "ties", "few"):
    for it in range(20):
        sco = scores(mode)
        d0 = torch.zeros(R, dtype=torch.int32, device="cuda"); d1 = torch.full((R,), -1, dtype=torch.int32, device="cuda")
        idx = torch.topk(sco.view(-1), K, sorted=False).indices
        GF._count[(1,)](idx, d0, K, DM=Dm, BK=1024)
        GF._seld[(1,)](sco, d1, R, K, DM=Dm, DMP=DMP, BLOCK=BLOCK, num_warps=8)
        assert int(d1.sum()) == K and int(d1.min()) >= 0 and int(d1.max()) <= Dm, (mode, it, int(d1.sum()))
        # the taken set is a per-row prefix above the K-th value in both; they differ only among elements equal to it
        kth = torch.topk(sco.view(-1), K).values[-1]
        gt = (sco > kth).sum(1).int(); ge = (sco >= kth).sum(1).int()
        assert bool(((d1 >= gt) & (d1 <= ge)).all()) and bool(((d0 >= gt) & (d0 <= ge)).all()), (mode, it)
        if mode == "rand" and int((sco == kth).sum()) == 1:
            assert torch.equal(d0, d1), (mode, it)
    print("FKP2 seld", mode, "ok", flush=True)
def gtime(fn, n=20, reps=50):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n):
            fn()
    g.replay(); torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps / n * 1e3
sco = scores("rand"); d = torch.zeros(R, dtype=torch.int32, device="cuda")
def a():
    idx = torch.topk(sco.view(-1), K, sorted=False).indices
    GF._count[(1,)](idx, d, K, DM=Dm, BK=1024)
def b():
    GF._seld[(1,)](sco, d, R, K, DM=Dm, DMP=DMP, BLOCK=BLOCK, num_warps=8)
print("FKP2 ms topk+count", round(gtime(a), 4), "seld", round(gtime(b), 4), flush=True)
