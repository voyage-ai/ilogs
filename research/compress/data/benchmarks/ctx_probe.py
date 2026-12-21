"""How much longer segments help (report 01b Sec. 10): teacher-forced bits per token by position in 32,768-token segments.

For each part (benchmark: enwik8, PairLogsLong at 1 MB; held out: Python code, MongoDB documents at 4 MB), the first
32,768 tokens of each input (minified as the coder does; no dedup/hoist) are one segment from position 0. Bits per token
are averaged in position buckets [0, 512), [512, 1k), ..., [16k, 32k). The bits of a segment of length T are the mean
over buckets below T, so the curve says what each doubling of the segment buys and where a model stops using context.
Models: ilogs-lm-0.02 (14 layers, fine-tuned) and Qwen3-0.6B-Base (28 layers). HF transformers, bf16, sdpa.
Writes data/benchmarks/results/v9_ctx/<model>.json.
    python data/benchmarks/ctx_probe.py [--models PATH ...]
"""
import argparse, glob, json, math, sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
from long_bench import inputs  # noqa: E402
from ilogs_research.minify import minify_exact  # noqa: E402

START = 151643
BASE = glob.glob("/data20/chandan.singh/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*")[0]
EDGES = [0, 512, 1024, 2048, 4096, 8192, 16384, 32768]
PARTS = [("enwik8", "1m"), ("pairlogs", "1m"), ("code", "ho4m"), ("mongo", "ho4m")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["/data20/chandan.singh/models/ilogs-lm-0.02", BASE])
    ap.add_argument("--T", type=int, default=32768)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.models[0])
    data = {}
    for p, size in PARTS:
        data[p] = []
        for k, raw in inputs(p, size).items():
            ids = tok(minify_exact(raw)[0].decode("utf-8", "ignore"), add_special_tokens=False)["input_ids"]
            if len(ids) >= a.T - 1:
                data[p].append((k, [START] + ids[:a.T - 1]))
    out = ROOT / "data/benchmarks/results/v9_ctx"; out.mkdir(parents=True, exist_ok=True)
    for mp in a.models:
        name = "Qwen3-0.6B-Base" if mp == BASE else (Path(mp).parent.name if Path(mp).name == "merged" else Path(mp).name)  # runs/<run>/merged
        lm = AutoModelForCausalLM.from_pretrained(mp, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
        res = dict(model=name, T=a.T, edges=EDGES, parts={})
        for p, segs in data.items():
            sums = torch.zeros(len(EDGES) - 1, dtype=torch.float64); cnt = torch.zeros_like(sums)
            for k, s in segs:
                x = torch.tensor([s], device="cuda")
                with torch.no_grad():
                    h = lm.model(x).last_hidden_state[0]
                    y = x[0, 1:]
                    nll = torch.empty(len(y), device="cuda")
                    for c in range(0, len(y), 2048):
                        lg = lm.lm_head(h[c:c + 2048][: len(y) - c]).float()
                        nll[c:c + len(lg)] = F.cross_entropy(lg, y[c:c + len(lg)], reduction="none")
                pos = torch.arange(1, len(y) + 1)
                for b in range(len(EDGES) - 1):
                    m = (pos >= EDGES[b]) & (pos < EDGES[b + 1])
                    sums[b] += float(nll.cpu()[m].sum()); cnt[b] += int(m.sum())
                del h, nll
            res["parts"][p] = dict(inputs=[k for k, _ in segs],
                                   bits=[float(sums[b] / cnt[b] / math.log(2)) if cnt[b] else None for b in range(len(sums))])
            print(name, p, len(segs), [round(v, 3) for v in res["parts"][p]["bits"]], flush=True)
        (out / f"{name}.json").write_text(json.dumps(res, indent=1))
        del lm; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
