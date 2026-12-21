"""Exactness check of the per-archive channel-scale fold (research/compress/ilogs_research/archive_scales.py).
  1. CPU, reference (intv3_ref.IntV3 on cpu): logits of a 48-token row with ks folded in place (set_scales) == logits of the
     int file patched on disk (apply_tensors + save); set_scales(-1) gives back the base logits; serialize round trip.
  2. GPU, engine (engine_intv3.IntV3Fast): the same row's forward_rows + head_logits with ks in place == the patched file's,
     == the reference's logits (48 tokens: under every window), and the epi3 / qkr32 flags of the patched file's engine equal
     the base file's.
ks: random k in [-300, 300] per column plus k = 1023 on the first 64 columns of every group (forces the m' > 32703 halving).
Run: .venv/bin/python data/benchmarks/scales_check.py [int_model] -> data/benchmarks/results/subset_tune/scales_check.json"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs_research import archive_scales as AS  # noqa: E402
from ilogs_research.finetune import archive_gains as AG  # noqa: E402
from ilogs.engine.intv3_ref import IntV3  # noqa: E402

INT = sys.argv[1] if len(sys.argv) > 1 else "/data20/chandan.singh/models/ilogs-int-v3-kvw16_B/model.safetensors"
tensors, meta = AG.load_int(INT)
L = json.loads(meta["ilogs"])["layers"]
rng = np.random.default_rng(0)
ks = {}
for n in AS.names(L):
    k = rng.integers(-300, 301, tensors[n + ".m"].numel()).astype(np.int16)
    k[:64] = 1023
    ks[n] = k
blob = AS.serialize(ks, L)
back = AS.deserialize(blob)
R = dict(int_model=INT, layers=L, header_bytes=len(blob), roundtrip=all(np.array_equal(back[n], ks[n]) for n in ks), job=os.environ.get("SLURM_JOB_ID"))
pt = AS.apply_tensors(tensors, ks)
R["halved_columns"] = int(sum(int((pt[n + ".sh"] != tensors[n + ".sh"]).sum()) for n in ks))
R["m_max"] = int(max(int(pt[n + ".m"].max()) for n in ks))
fd, path = tempfile.mkstemp(suffix=".safetensors", dir=os.environ.get("TMPDIR", "/tmp")); os.close(fd)
AG.save_int(pt, meta, path)
tok = torch.as_tensor(rng.integers(0, 150000, (1, 48)), dtype=torch.int64)

t0 = time.time()
ref = IntV3(INT, "cpu")
lg0 = ref.logits(ref.forward(tok)[0])
AS.set_scales(ref, ks, 1)
lg1 = ref.logits(ref.forward(tok)[0])
AS.set_scales(ref, ks, -1)
lg0b = ref.logits(ref.forward(tok)[0])
refp = IntV3(path, "cpu")
lgp = refp.logits(refp.forward(tok)[0])
R["cpu"] = dict(inplace_eq_file=bool(torch.equal(lg1, lgp)), restore_eq_base=bool(torch.equal(lg0, lg0b)), changed=bool(not torch.equal(lg0, lg1)),
                seconds=round(time.time() - t0, 1))
print("cpu", R["cpu"], flush=True)
del ref, refp

if torch.cuda.is_available():
    from ilogs.engine.intv2 import tiles_for
    from ilogs.engine.intv3 import IntV3Fast

    def fast_logits(e):
        rs, rp, tl_ = tiles_for([0], [0], [48], 16)
        X = e.forward_rows(tok[0].cuda(), rs, rp, tl_, 16)
        return e.head_logits(X).to(torch.int64).cpu()

    e = IntV3Fast(INT, 1, 64)
    f0 = AS.engine_flags(e)
    g0 = fast_logits(e)
    AS.set_scales(e, ks, 1)
    g1 = fast_logits(e)
    f1 = AS.engine_flags(e)
    AS.set_scales(e, ks, -1)
    g0b = fast_logits(e)
    ep = IntV3Fast(path, 1, 64)
    gp = fast_logits(ep)
    R["gpu"] = dict(inplace_eq_file=bool(torch.equal(g1, gp)), restore_eq_base=bool(torch.equal(g0, g0b)), eng_eq_ref_base=bool(torch.equal(g0, lg0[:, :g0.shape[1]])),
                    eng_eq_ref_scaled=bool(torch.equal(g1, lgp[:, :g1.shape[1]])), flags_base=f0, flags_inplace=f1, flags_file=AS.engine_flags(ep))
    print("gpu", R["gpu"], flush=True)
os.remove(path)
out = ROOT / "data/benchmarks/results/subset_tune/scales_check.json"
out.write_text(json.dumps(R, indent=1))
print(json.dumps(R), flush=True)
