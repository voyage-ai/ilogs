"""Check that archive_gains.Tuner applies per-KV-head windows (2026-12-12, ilogs-main request after engine 896d466).

1. Default path unchanged: with no head_windows anywhere, Tuner.score bits equal those of the committed archive_gains at
   REF (git show REF:research/compress/ilogs_research/finetune/archive_gains.py), on the same int file and texts.
2. With the arm-A table (report 01c Sec. 8: short KV heads 117 / 181 + 4 sinks in stored layers 3 / 10) the scorer codes
   with the split: bits rise by about the unhealed cost (kvw_probe: +0.47% on v28q for the split alone).
3. A short tune under the split runs (float tuning model gets the same masks) and is scored under the split.
Usage (1 GPU): python data/benchmarks/gains_headwin_check.py INT_FILE [REF]
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "data/benchmarks")]
from passdp_data import corpus  # noqa: E402

from ilogs_research.finetune import archive_gains as AG  # noqa: E402

INT = sys.argv[1]
REF = sys.argv[2] if len(sys.argv) > 2 else "HEAD"
OUT = Path("/data/chandan.singh/misc/ilogs/research/compress/data/benchmarks/results/fk/gains_headwin_check.json")
S = 4096
TABLE_A = [[3, h, 117, 4] for h in (0, 1, 2, 4)] + [[10, h, 181, 4] for h in (0, 1, 2, 3)]

train, info = corpus("dev")
texts = AG.cut_texts(train, 2_000_000)
res = dict(int_file=INT, ref=REF, S=S, texts=len(texts), bytes=sum(len(t.encode()) for t in texts), table=TABLE_A,
           job=os.environ.get("SLURM_JOB_ID"))

# 1. committed module vs the working one, no head windows
src = subprocess.run(["git", "show", f"{REF}:research/compress/ilogs_research/finetune/archive_gains.py"], cwd="/data/chandan.singh/misc/ilogs", capture_output=True, text=True,
                     check=True).stdout
with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, dir=os.environ.get("TMPDIR", "/tmp")) as f:
    f.write(src)
spec = importlib.util.spec_from_file_location("ag_ref", f.name)
ag_ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ag_ref)
os.remove(f.name)
os.environ.pop("ILOGS_HEAD_WINDOWS", None)
t = time.time(); b_ref = ag_ref.Tuner(INT).score(texts, S=S); res["ref_s"] = round(time.time() - t, 1)
tun = AG.Tuner(INT)
assert tun.head_windows == [], tun.head_windows
t = time.time(); b_new = tun.score(texts, S=S); res["new_s"] = round(time.time() - t, 1)
res.update(bits_ref=b_ref, bits_new_default=b_new, default_identical=b_ref == b_new)
print("default", b_ref, b_new, b_ref == b_new, flush=True)
del tun

# 2. split scoring (option) and the env probe give the same bits; both above dense
tun = AG.Tuner(INT, head_windows=TABLE_A)
assert tun.head_windows == sorted(TABLE_A)
b_hw = tun.score(texts, S=S)
os.environ["ILOGS_HEAD_WINDOWS"] = ";".join(",".join(map(str, e)) for e in TABLE_A)
b_env = AG.Tuner(INT).score(texts, S=S)
os.environ.pop("ILOGS_HEAD_WINDOWS")
res.update(bits_split=b_hw, bits_split_env=b_env, split_pct=round(100 * (b_hw / b_new - 1), 3), env_equal=b_hw == b_env)
print("split", b_hw, b_env, res["split_pct"], flush=True)

# 3. short tune under the split
fl = [li for li, layer in enumerate(tun.m.layers) if getattr(layer, "head_win", None)]
res["float_model_split_layers"] = fl
d, st = tun.tune(texts, S=S, lr=3e-3, seed=17, epochs=1, heldout_frac=0)
b_tuned = tun.score(texts, deltas=d, S=S)
res.update(bits_split_tuned=b_tuned, tuned_pct_vs_split=round(100 * (b_tuned / b_hw - 1), 3))
print("tuned", b_tuned, res["tuned_pct_vs_split"], fl, flush=True)
res["ok"] = bool(res["default_identical"] and res["env_equal"] and b_hw > b_new and fl == [3, 10])
OUT.write_text(json.dumps(res, indent=1))
print("ok", res["ok"])
