"""Compression with a truncated vocabulary, before any fine-tuning (v9 co-design: a smaller LM head; report 01b).

For N in --sizes, the input is tokenized with Qwen's BPE cut to its first N - 256 merges (vocab_trunc.py), and the model's
LM head is cut to its first N rows (softmax over N tokens). Teacher-forced bits over segments of --seg tokens, each
starting from <|endoftext|> (as the coder does), give the ratio input bytes / (bits / 8) per part; N = 151643 is the
model as is. The model never saw the truncated tokenizations, so this bounds the ratio loss from above (fine-tuning on
the truncated tokenizer would recover part of it). Parts: enwik8, PairLogsLong at 1 MB (benchmark), Python code and
MongoDB documents at 4 MB (held out); minified as the coder does, no dedup or hoist. HF transformers, bf16, sdpa.
Writes data/benchmarks/results/v9_vocab/bits_<model>.json.
    python data/benchmarks/vocab_trunc_bits.py [--model DIR] [--sizes ..] [--seg 8192]
"""
import argparse, json, sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
from long_bench import inputs  # noqa: E402
from ilogs_research.minify import minify_exact  # noqa: E402
from vocab_trunc import truncated  # noqa: E402

START = 151643
PARTS = [("enwik8", "1m"), ("pairlogs", "1m"), ("code", "ho4m"), ("mongo", "ho4m")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data20/chandan.singh/models/ilogs-lm-0.02")
    ap.add_argument("--sizes", default="16384,32768,49152,65536,98304,151643")
    ap.add_argument("--seg", type=int, default=8192)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM
    tj = json.load(open(Path(a.model) / "tokenizer.json"))
    sizes = [int(s) for s in a.sizes.split(",")]
    lm = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    W = lm.lm_head.weight
    texts = {p: [minify_exact(raw)[0].decode("utf-8", "ignore") for raw in inputs(p, size).values()] for p, size in PARTS}
    name = Path(a.model).parent.name if Path(a.model).name == "merged" else Path(a.model).name
    res = dict(model=name, seg=a.seg, sizes=sizes, parts={})
    for p, ts in texts.items():
        nbytes = sum(len(t.encode()) for t in ts)
        row = res["parts"][p] = dict(bytes=nbytes, tokens={}, bits={}, ratio={})
        for n in sizes:
            tk = truncated(tj, n)
            bits, ntok = 0.0, 0
            for t in ts:
                ids = tk.encode(t, add_special_tokens=False).ids
                ntok += len(ids)
                for s in range(0, len(ids), a.seg):
                    seg = ids[s:s + a.seg]
                    x = torch.tensor([[START] + seg[:-1]], device="cuda")
                    y = torch.tensor(seg, device="cuda")
                    with torch.no_grad():
                        h = lm.model(x).last_hidden_state[0]
                        for c in range(0, len(y), 2048):
                            lg = (h[c:c + 2048] @ W[:n].T).float()
                            bits += F.cross_entropy(lg, y[c:c + len(lg)], reduction="sum").item() / 0.6931471805599453
            row["tokens"][n], row["bits"][n], row["ratio"][n] = ntok, bits, nbytes * 8 / bits
            print(p, n, ntok, f"ratio {nbytes * 8 / bits:.3f}", flush=True)
    out = ROOT / "data/benchmarks/results/v9_vocab"; out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / f"bits_{name}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
