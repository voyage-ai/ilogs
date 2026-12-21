"""Unzip wall time vs the lockstep batch cap: decompress_many of the committed v8 containers of one set at S,
for each cap; checks the round trip. ILOGS_INT_MODEL=... python xplat/probes/ubatch.py SET S cap..."""
import os, sys, time, glob, torch
sys.path.insert(0, "xplat")
import xzip
from intmodel import IntModel
m = IntModel("mps", path=os.path.join(os.environ["ILOGS_INT_MODEL"], "model.safetensors"))
s, S = sys.argv[1], int(sys.argv[2])
blobs = []
for s1 in (os.listdir("xplat/results/bench/mac_mps_v8/ilx") if s == "all" else [s]):
    d = f"xplat/results/bench/mac_mps_v8/ilx/{s1}/S{S}"
    blobs += [open(os.path.join(d, n), "rb").read() for n in sorted(os.listdir(d))]
nseg = sum(len(xzip._parse(b)[1]) for b in blobs)
xzip.decompress_many(blobs[:1], m, 16)        # warm-up
for cap in [int(c) for c in sys.argv[3:]]:
    torch.mps.synchronize(); t0 = time.time()
    outs = xzip.decompress_many(blobs, m, cap)
    torch.mps.synchronize()
    print(f"{s} S={S} cap={cap}: unzip {time.time() - t0:.2f} s, {len(blobs)} files, {nseg} segments", flush=True)
    ref = outs if cap == int(sys.argv[3]) else ref
    assert outs == ref
