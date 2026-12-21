"""Is the v16 per-archive gains tuning reproducible, and can it be made so? Wraps gb_archive_bench.py (same args) with:
  GDET=1     torch.use_deterministic_algorithms(True, warn_only=True) (set CUBLAS_WORKSPACE_CONFIG=:4096:8 in the env);
             each op that reports itself nondeterministic is logged once ("nondet op: ...")
  ILOGS_CE   'fused' swaps quack's fused CE kernel for the plain-PyTorch FusedCE (research/compress/ilogs_research/finetune/qwen3.py)
and saves every run's tuned int deltas to GDET_OUT/<tag>_<n>.npz (n counts tunes in this process), printing a sha of the
serialized deltas ("gains sha ..."), so runs can be compared entry by entry. Archive shas come from the bench rows.
Run: GDET_TAG=base GDET_OUT=/data20/.../gains_det .venv/bin/python data/benchmarks/gains_det.py rate_pairlogs 64 48/128/mk 48/128/mk --no-base"""
import hashlib
import os
import runpy
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
TAG, OUT = os.environ.get("GDET_TAG", "run"), Path(os.environ.get("GDET_OUT", "/tmp/gains_det"))
OUT.mkdir(parents=True, exist_ok=True)
if os.environ.get("GDET") == "1":
    torch.use_deterministic_algorithms(True, warn_only=True)
    _seen = set()

    def _show(msg, cat, fn, ln, file=None, line=None):
        s = str(msg).split("\n")[0][:200]
        if s not in _seen:
            _seen.add(s); print(f"nondet op: {s}", flush=True)
    warnings.showwarning = _show
    warnings.simplefilter("always", UserWarning)

from ilogs_research.finetune import archive_gains as AG  # noqa: E402

_ser, _n = AG.serialize, [0]


def _serialize(d):
    b = _ser(d)
    _n[0] += 1
    np.savez(OUT / f"{TAG}_{_n[0]}.npz", **{k: np.asarray(v) for k, v in d.items()})
    print(f"gains sha {TAG} #{_n[0]}: {hashlib.sha256(b).hexdigest()[:16]} ({len(b)} B, {sum(np.asarray(v).size for v in d.values())} values)", flush=True)
    return b


AG.serialize = _serialize
sys.argv = [str(ROOT / "data/benchmarks/gb_archive_bench.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
