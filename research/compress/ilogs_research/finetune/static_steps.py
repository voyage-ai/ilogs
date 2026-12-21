"""Static int8 steps of the GEMM inputs for qwen3.set_qat's n / a / d = s8 (ilogs-int-v3): one power-of-two step per layer for
each RMSNorm output (x1, x2), the attention output (a) and SiLU(gate) * up (d), calibrated on validation text by
intfmt.calibrate (the step with the least squared rounding + clamping error; --no-clamp: the smallest step that clamps
nothing). Written as config "ilogs_static_steps" {"x1", "x2", "a", "d": [log2 step per stored layer]} into --dst, one or
more model dirs with the same layer weights as --model (e.g. its copy with a pruned vocabulary: the calibration text is
tokenized with the full vocabulary, so it runs on the full-vocabulary checkpoint).

    python -m ilogs_research.finetune.static_steps --model <merged> --dst <model dir> [<model dir> ...]
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dst", nargs="+", required=True)
    ap.add_argument("--no-clamp", action="store_true")
    a = ap.parse_args()
    from ilogs_research.finetune import intfmt as I
    I.install()
    I.Q.load(a.model, 0, 0, "cuda", attn="fa4")
    steps = {key: [int(math.log2(float(s[key + "max"].clamp(min=1e-20)) / 127) // 1 + 1) if a.no_clamp else I.SEXP[int(np.argmin(s[key + "err"]))]
                   for s in I.STATE["stats"]] for key in I.SKEYS}
    for d in a.dst:
        f = Path(d) / "config.json"
        cfg = json.loads(f.read_text())
        assert cfg["num_hidden_layers"] == len(steps["a"]), (d, cfg["num_hidden_layers"])
        cfg["ilogs_static_steps"] = steps
        f.write_text(json.dumps(cfg, indent=2))
        print(f"{d}: {steps}")


if __name__ == "__main__":
    main()
