"""Lever 3 precondition of data/benchmarks/results/fable_linux_overlap_plan.md (CPU only): is gb_archive.parse prefix-stable at input
boundaries? Tokens from the p1 tokenizer on SET (gb_header_probe.docs), parse at 16K / 48 / 128; compares parse(G[:offs[k]]) with
the copies of parse(G) that start before offs[k], at about 12 boundaries plus every boundary a copy runs over.
Run: .venv/bin/python data/benchmarks/parse_prefix_check.py rate_pairlogs 64"""
import sys, numpy as np
sys.path.insert(0, "/data/chandan.singh/misc/ilogs"); sys.path.insert(0, "/data/chandan.singh/misc/ilogs/research/compress/data/benchmarks")
import gb_header_probe as G_
from tokenizers import Tokenizer
from ilogs.archive.gb import parse
name, mb = sys.argv[1], float(sys.argv[2])
tok = Tokenizer.from_file(G_.TOK)
docs = [d.decode("utf-8", "replace") for d in G_.docs(name, int(mb * (1 << 20)))]
ids = [np.array(e.ids, np.int32) for e in tok.encode_batch(docs, add_special_tokens=False)]
offs = np.concatenate([[0], np.cumsum([len(x) for x in ids])])
G = np.concatenate(ids)
S, mf, mn = 16384, 48, 128
keep, cp = parse(G, S, mf, mn)
print(name, "tokens", len(G), "inputs", len(ids), "copies", len(cp))
span = sum(1 for i, j, L in cp.tolist() if np.searchsorted(offs, i, "right") != np.searchsorted(offs, i + L - 1, "right"))
print("copies spanning an input boundary:", span)
bad = 0
spanned = sorted({int(np.searchsorted(offs, i, "right")) for i, j, L in cp.tolist() if np.searchsorted(offs, i, "right") != np.searchsorted(offs, i + L - 1, "right")})
for k in sorted(set(list(range(1, len(offs) - 1, max(1, (len(offs) - 2) // 12))) + spanned)):
    n = int(offs[k]); kp, cpp = parse(G[:n], S, mf, mn)
    full = cp[cp[:, 0] < n]
    same = np.array_equal(kp.astype(bool), keep[:n]) and len(cpp) == len(full) and np.array_equal(cpp, full)
    bad += not same
    if not same:
        d = next((q for q in range(min(len(cpp), len(full))) if not np.array_equal(cpp[q], full[q])), min(len(cpp), len(full)))
        print(f"  cut {k} at {n}: DIFF (first differing copy {d}: prefix {cpp[d].tolist() if d < len(cpp) else None} full {full[d].tolist() if d < len(full) else None}; last full copy end {int((full[:,0]+full[:,2]).max()) if len(full) else 0})")
print("cuts differing:", bad)
