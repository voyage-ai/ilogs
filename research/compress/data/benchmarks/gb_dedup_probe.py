"""v16a probe (CPU): the real dedup parser (ilogs/native/dedup.c) per input document, as the v13 coder runs it, against one
parse over the concatenated token stream of a 1 GB chunk (copies may come from any earlier document). Residual tokens are
what the LLM decodes; copies are coded on the CPU. Segment S = 32,768; m_near = 128 as in v13; m_far swept.
Writes data/benchmarks/results/v16_gb/dedup_<set>.json. Run: .venv/bin/python data/benchmarks/gb_dedup_probe.py SET [GB]"""
import json, sys, time
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data/benchmarks"))
import gb_header_probe as G  # noqa: E402  (reuses its document reader; importing runs nothing heavy, see guard)
from ilogs.archive import dedup as DD  # noqa: E402

name = sys.argv[1]
D = list(G.docs(name, int(float(sys.argv[2] if len(sys.argv) > 2 else 1) * (1 << 30))))
tok = Tokenizer.from_file(G.TOK)
T = [np.concatenate([np.array(e.ids, np.int32) for e in tok.encode_batch([d.decode("utf-8", "replace")[j:j + (1 << 16)]
     for j in range(0, len(d), 1 << 16)], add_special_tokens=False)] or [np.zeros(0, np.int32)]) for d in D]
N = sum(map(len, T)); nbytes = sum(map(len, D))
res = dict(set=name, docs=len(D), bytes=nbytes, tokens=N, S=32768, m_near=128, runs={})
allt = np.concatenate(T)
for mf in (16, 24, 32, 48, 64):
    t0 = time.time()
    per = sum(len(DD.dedup(t, 32768, mf, 128)[0]) for t in T)
    t1 = time.time()
    r, cp = DD.dedup(allt, 32768, mf, 128)
    t2 = time.time()
    blob = len(DD.encode_copies_cols(cp)) if len(cp) else 0
    res["runs"][mf] = dict(per_doc_residual=round(per / N, 4), gb_residual=round(len(r) / N, 4), gb_copies=int(len(cp)),
                           gb_copy_bytes=blob, per_doc_s=round(t1 - t0, 1), gb_s=round(t2 - t1, 1))
    print(name, mf, res["runs"][mf], flush=True)
out = ROOT / "data/benchmarks/results/v16_gb"; out.mkdir(parents=True, exist_ok=True)
json.dump(res, open(out / f"dedup_{name}.json", "w"), indent=1)
