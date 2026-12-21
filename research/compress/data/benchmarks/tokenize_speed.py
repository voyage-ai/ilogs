"""v13: VllmCoder.encode_texts (pieces of ~64 KB cut after a newline followed by a non-space character, one encode_batch on all
cores) against the per-text encode_text of v12 and earlier, on the minified benchmark parts: identical tokens, lossless decode,
wall seconds (one run each, 8 CPU threads of the job). Writes data/benchmarks/results/v13_reflect/tokenize.json."""
import json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
from transformers import AutoTokenizer  # noqa: E402
from long_bench import inputs  # noqa: E402
from ilogs_research.minify import minify_exact  # noqa: E402
from ilogs.engine.vllm_coder import VllmCoder as C  # noqa: E402


class _T:  # the two tokenizer methods without loading a model
    _text_chunks = staticmethod(C._text_chunks)
    encode_text = C.encode_text
    encode_texts = C.encode_texts


c = _T(); c.tok = AutoTokenizer.from_pretrained("/data20/chandan.singh/models/ilogs-lm-0.04h")
res = dict(threads=len(os.sched_getaffinity(0)))
for p, sz in (("enwik8", "1m"), ("pairlogs", "1m"), ("code", "ho4m"), ("mongo", "ho4m")):
    x = [minify_exact(v)[0].decode() for v in inputs(p, sz).values()]
    t = time.time(); a = c.encode_texts(x); ta = time.time() - t
    t = time.time(); b = [c.encode_text(s) for s in x]; tb = time.time() - t
    t = time.time(); d = c.tok._tokenizer.decode_batch(a, skip_special_tokens=False); td = time.time() - t
    t = time.time(); e = [c.tok.decode(i, clean_up_tokenization_spaces=False) for i in a]; te = time.time() - t
    res[p] = dict(inputs=len(x), tokens=sum(map(len, a)), identical=a == b, lossless=d == x and e == x,
                  encode_new_s=ta, encode_old_s=tb, decode_new_s=td, decode_old_s=te)
    print(p, res[p], flush=True)
out = ROOT / "data/benchmarks/results/v13_reflect"; out.mkdir(parents=True, exist_ok=True)
json.dump(res, open(out / "tokenize.json", "w"), indent=1)
