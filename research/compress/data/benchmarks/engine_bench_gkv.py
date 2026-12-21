"""engine_bench.py with per-layer KV heads (research/compress/ilogs_research/engine_gkv.py; v11 candidate, until it moves into ilogs/engine/qwen3.py):
EngineCoder builds GkvEngine. ILOGS_GKV=n (and ILOGS_GSPLIT=CH: split-K over chunks of CH keys in those layers) forces n KV heads on the global layers of any hybrid checkpoint, pooled from its
heads (a stand-in for timing and exactness; the ratio needs a trained model); else the checkpoint's "ilogs_kv_heads".
--kv-gb is scaled so the cache holds the same bytes as with the given value (more slots fit). Same arguments as
engine_bench.py; the archive config gains "kv_heads" (other bytes)."""
import json, os, runpy, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import ilogs.engine.coder as EC  # noqa: E402
from ilogs.engine.qwen3 import layer_windows, ring_sizes, BN_ATT  # noqa: E402
from ilogs_research.engine_gkv import GkvEngine, global_layers  # noqa: E402

FORCE = int(os.environ.get("ILOGS_GKV", 0)) or None
GSPLIT = int(os.environ.get("ILOGS_GSPLIT", 2048))  # split-K chunk (keys) for the global layers with fewer KV heads (0: off)
model = sys.argv[sys.argv.index("--model") + 1]
seg = int(sys.argv[sys.argv.index("--segment") + 1])
cfg = json.load(open(os.path.join(model, "config.json")))
L, NKV = cfg["num_hidden_layers"], cfg["num_key_value_heads"]
if FORCE:
    gl = set(global_layers(cfg))
    KVH = [FORCE if i in gl else NKV for i in range(L)]
else:
    KVH = cfg.get("ilogs_kv_heads") or [NKV] * L
win, _ = layer_windows(cfg, None)
lens = [BN_ATT + r if r else seg + 2 + 8 for r in ring_sizes(win, 256 if any(win) else 0, seg + 2 + 8)]
scale = NKV * sum(lens) / sum(h * n for h, n in zip(KVH, lens))
if "--kv-gb" in sys.argv:
    j = sys.argv.index("--kv-gb") + 1
    sys.argv[j] = str(float(sys.argv[j]) * scale)
print("kv_heads", KVH, "kv-gb scale", round(scale, 3), flush=True)


class _E(GkvEngine):
    def __init__(self, *a, **k):
        super().__init__(*a, kv_heads=KVH, pool=bool(FORCE), gsplit=GSPLIT, **k)


EC.Qwen3Engine = _E
_init = EC.EngineCoder.__init__


def _patched(self, *a, **k):
    _init(self, *a, **k)
    if any(h != NKV for h in KVH):
        self.config["kv_heads"] = ",".join(map(str, KVH))
        if GSPLIT:
            self.config["gsplit"] = GSPLIT


EC.EngineCoder.__init__ = _patched
sys.argv[0] = str(ROOT / "data/benchmarks/engine_bench.py")
runpy.run_path(sys.argv[0], run_name="__main__")
