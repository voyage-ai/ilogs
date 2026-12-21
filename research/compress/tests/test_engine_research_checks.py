"""Package checks that need research scripts (moved from tests/ so the package tests stay self-contained): the GPU range
decoder against the C decoder (data/benchmarks/gpu_range_check.py) and CPU-coder round trips on small random models of many
architectures (data/benchmarks/row_invariance.py). Run from research/compress."""
import importlib.util
import random
import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[1] / "data" / "benchmarks"
ARCHS = ["gpt2", "llama", "gemma2", "mixtral", "qwen3_moe", "gpt_oss", "deepseek_v3", "qwen3_next", "mamba", "mamba2",
         "falcon_h1", "bamba", "jamba", "lfm2", "granitemoehybrid"]


def repetitive(n, seed):
    rng = random.Random(seed)
    lines = [[rng.randrange(1, 256) for _ in range(rng.randrange(3, 12))] for _ in range(6)]
    out = []
    while len(out) < n:
        line = list(rng.choice(lines))
        line[rng.randrange(len(line))] = rng.randrange(1, 256)  # a varying field
        out += line
    return out[:n]


def test_v3_gpu_range_matches_the_c_decoder():
    """gpu-range: windows identical to the C range decoder at every step, error flag on a wrong interval (GPU only)."""
    import torch
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    spec = importlib.util.spec_from_file_location("grc", BENCH / "gpu_range_check.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    assert m.run(streams=60) is None


@pytest.mark.parametrize("arch", ARCHS)
def test_round_trip_across_architectures(arch):
    """Small random-weight models built from each config (row_invariance.py): dense, sliding window, MoE (experts switched
    to ilogs_tiled), hybrid linear attention and Mamba (cache snapshots instead of crops)."""
    pytest.importorskip("transformers")
    from ilogs import ArithmeticCoder
    sys.path.insert(0, str(BENCH))
    from row_invariance import build
    model = build(arch)
    codec = ArithmeticCoder(model, chunk=16)
    tokens = [t % 509 + 3 for t in repetitive(200, 1)]
    assert codec.decompress_tokens(codec.compress_tokens(tokens)) == tokens
