"""engine_bench.py with ilogs-int-v2 (ilogs/engine/intv2_coder.py; v11 candidate): EngineCoder builds IntV2Engine on the
integer checkpoint ILOGS_INTV2 (default /data20/chandan.singh/models/ilogs-int-v2-e4/model.safetensors) and codes with the
int-v2 CDF; --model gives the float checkpoint directory whose config.json (windows) and tokenizer the coder reads (the
int-v2 model must come from it). The archive config gains "int": "v2" (other bytes). Same arguments as engine_bench.py."""
import json, os, runpy, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import ilogs.engine.coder as EC  # noqa: E402
from ilogs.engine import intv2_coder as IC  # noqa: E402

INT = os.environ.get("ILOGS_INTV2", "/data20/chandan.singh/models/ilogs-int-v2-e4/model.safetensors")


def _engine(model, slots, max_len, windows=None, ring_rows=0, **k):
    cfg = json.load(open(os.path.join(model, "config.json")))
    return IC.IntV2Engine(INT, slots, max_len, cfg, windows=windows, ring_rows=ring_rows)


EC.Qwen3Engine = _engine
(IC.install if os.environ.get("ILOGS_INTV2_TORCHCDF") else IC.install_fused)(EC.vc)  # fused int CDF unless ILOGS_INTV2_TORCHCDF
_init = EC.EngineCoder.__init__


def _patched(self, *a, **k):
    _init(self, *a, **k)
    self.config["int"] = "v2"


EC.EngineCoder.__init__ = _patched
sys.argv[0] = str(ROOT / "data/benchmarks/engine_bench.py")
runpy.run_path(sys.argv[0], run_name="__main__")
