import sys, time, cProfile, pstats, torch
sys.path.insert(0, "xplat"); sys.path.insert(0, ".")
import bench_xplat as BX, xzip
from data.benchmarks import datasets as D
m = BX.load_model("mps")
texts = list(D.texts(sys.argv[1]).values()); S = int(sys.argv[2])
xzip.compress_many(texts, m, S, 64); torch.mps.synchronize()  # warm
for _ in range(2):
    t0 = time.time(); xzip.compress_many(texts, m, S, 64); torch.mps.synchronize(); print("zip", round(time.time() - t0, 3))
pr = cProfile.Profile(); pr.enable(); xzip.compress_many(texts, m, S, 64); torch.mps.synchronize(); pr.disable()
pstats.Stats(pr).sort_stats("tottime").print_stats(18)
