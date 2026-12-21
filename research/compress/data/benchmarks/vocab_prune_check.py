"""Check the pruned tokenizer (research/compress/ilogs_research/vocab_prune.py): on the benchmark parts and loghub samples, (1) decoding is lossless,
(2) every id is kept, (3) tokens per byte against the full tokenizer, (4) where the full tokenization uses no pruned token,
the pruned one gives the same tokens. Writes data/benchmarks/results/vocab_prune/check_<name>.json."""
import glob, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
from transformers import AutoTokenizer, PreTrainedTokenizerFast  # noqa: E402
from long_bench import inputs  # noqa: E402
from ilogs_research.minify import minify_exact  # noqa: E402

src, new = sys.argv[1], sys.argv[2]
full = AutoTokenizer.from_pretrained(src)
pr = PreTrainedTokenizerFast(tokenizer_file=str(Path(new) / "tokenizer.json"))
keep = np.load(Path(new) / "keep.npy")
pruned = np.ones(int(keep.max()) + 1, bool); pruned[keep] = False
res = {}
texts = {p: [minify_exact(raw)[0].decode("utf-8", "ignore") for raw in inputs(p, s).values()] for p, s in (("enwik8", "1m"), ("pairlogs", "1m"), ("code", "ho4m"), ("mongo", "ho4m"))}
texts["loghub"] = [open(f, errors="replace").read() for f in sorted(glob.glob(str(ROOT / "data/sample_texts/*_2k.log")))]
for p, ts in texts.items():
    nf = nn = same = docs = 0
    lossless = True
    for t in ts:
        a = full(t, add_special_tokens=False)["input_ids"]; b = pr(t, add_special_tokens=False)["input_ids"]
        lossless &= pr.decode(b) == t
        nf += len(a); nn += len(b); docs += 1
        if not pruned[np.array(a)].any():
            same += int(list(keep[np.array(b)]) == a)
    res[p] = dict(docs=docs, tokens_full=nf, tokens_pruned=nn, increase_pct=100 * (nn / nf - 1), lossless=bool(lossless), same_where_unaffected=same)
    print(p, res[p], flush=True)
res["vocab"] = int(len(keep))
json.dump(res, open(ROOT / f"data/benchmarks/results/vocab_prune/check_{Path(new).name}.json", "w"), indent=1)

# pruned tokens of this tokenizer by category (data/benchmarks/vocab_prune_categories.py classify)
from vocab_prune_categories import classify, byte_decoder  # noqa: E402
import json as _j
full_tj = _j.load(open(Path(src) / "tokenizer.json"))
bd = byte_decoder()
cats = {}
for s_, i in full_tj["model"]["vocab"].items():
    if i < len(pruned) and pruned[i]:
        c = classify(s_, bytes(bd[ch] for ch in s_))
        cats.setdefault(c, []).append(s_)
out = {c: dict(n=len(v)) for c, v in sorted(cats.items(), key=lambda kv: -len(kv[1]))}
json.dump(dict(pruned=int(pruned.sum()), vocab_before=int(len(pruned)), vocab_after=int(len(keep)), categories=out),
          open(ROOT / f"data/benchmarks/results/vocab_prune/pruned_{Path(new).name}.json", "w"), indent=1)
print(out)
