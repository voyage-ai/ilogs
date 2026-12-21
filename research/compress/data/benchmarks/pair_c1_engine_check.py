"""pairs_engine_check.py for a compositional int file (rule "c1", ilogs/engine/intv3_ref.py 1b): the same checks (embedding,
logits, CDF bounds of the engine vs IntV3) with the engine's pair rows built by ROW_RULES["c1"] (pairs.full_pack(eng, "c1",
int_path=INT)) instead of rule "file". Also reports how many c1 input-row values the +-SATV clamp changes (engine and IntV3).
Run: .venv/bin/python data/benchmarks/pair_c1_engine_check.py INT_FILE MERGED_DIR [B] [T]"""
import runpy, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs.archive import pairs as P  # noqa: E402
INT = sys.argv[1]
_fp = P.full_pack
P.full_pack = lambda eng, rule="file", n=None, int_path=None: _fp(eng, "c1", n, int_path=INT)
from ilogs.engine import intv3_ref  # noqa: E402
ref = intv3_ref.IntV3(INT, "cuda")
print(f"c1 input-row values beyond +-(2^31 - 1) (clamped): {ref.pin_x_sat} of {ref.pin_x.numel()}; max |x| {int(ref.pin_x.abs().max())}")
del ref
runpy.run_path(str(ROOT / "data" / "benchmarks" / "pairs_engine_check.py"), run_name="__main__")
