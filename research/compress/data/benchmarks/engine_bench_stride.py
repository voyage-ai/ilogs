"""engine_bench.py with the strided global layers of research/compress/ilogs_research/engine_stride.py (v11 candidate; until they move into
ilogs/engine/qwen3.py): EngineCoder builds StridedEngine, whose global layers use the checkpoint's "ilogs_stride" (or
ILOGS_STRIDE=s to force one on any model, for timing), and the archive config gains "stride" (other bytes).
Same arguments as engine_bench.py."""
import os, runpy, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import ilogs.engine.coder as EC  # noqa: E402
from ilogs_research.engine_stride import strided_engine_class  # noqa: E402

SE = strided_engine_class()
FORCE = int(os.environ.get("ILOGS_STRIDE", 0)) or None


class _E(SE):
    def __init__(self, *a, **k):
        super().__init__(*a, stride=FORCE, **k)


EC.Qwen3Engine = _E
_init = EC.EngineCoder.__init__


def _patched(self, *a, **k):
    _init(self, *a, **k)
    st = self.eng.strides
    if any(st):
        self.config["stride"] = ",".join(map(str, st))


EC.EngineCoder.__init__ = _patched
sys.argv[0] = str(ROOT / "data/benchmarks/engine_bench.py")
runpy.run_path(sys.argv[0], run_name="__main__")
