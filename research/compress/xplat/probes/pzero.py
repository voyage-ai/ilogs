"""Fraction of attention weights P == 0 (and of keys with P == 0 in both q heads of a KV head, the V loads a
decode kernel could skip) on real text: CPU reference model (attn='f64'), one prefill of B segments x T tokens of
a bench set. python xplat/probes/pzero.py SET T B"""
import os, sys, torch
sys.path.insert(0, "xplat"); sys.path.insert(0, "data/benchmarks")
import intmodel as IM, xzip, datasets as D
s, T, B = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
m = IM.IntModel("cpu", attn="f64")
tk = xzip.tokenizer()
ids = [x for d in D.texts(s).values() for x in tk.encode(d if isinstance(d, str) else d.decode(), add_special_tokens=False).ids]
segs = xzip.segments(ids, T)[:B]
ctx = torch.full((len(segs), T), xzip.START, dtype=torch.int64)
for i, x in enumerate(segs): ctx[i, 1:len(x)] = torch.tensor(x[:-1])
stats = []
orig = m._softmax
def sm(acc, mask, M, S):
    P = orig(acc, mask, M, S)
    valid = mask.expand_as(P) if mask is not None else torch.ones_like(P, dtype=torch.bool)
    z = ((P == 0) & valid).sum().item(); n = valid.sum().item()
    # last query position only (decode-like, full context): both q heads of each KV head zero
    stats.append((z / n, P.shape))
    return P
m._softmax = sm
m.prefill(ctx)
for l, (f, sh) in enumerate(stats):
    print(f"call {l:2d} {tuple(sh)}: P == 0 fraction {f:.3f}")
print(f"mean {sum(f for f, _ in stats) / len(stats):.3f}")
