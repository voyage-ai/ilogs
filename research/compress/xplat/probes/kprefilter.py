"""Decode attention: fraction of keys a high-byte K prefilter can prove dead (e = 0 exactly) on real text. For query
rows at positions t (full causal context, as in decode), k = 256 kh + kl with kl in [0, 255] bounds q.k by
256 q.kh + [255 sum_{q<0} q, 255 sum_{q>0} q]; a key is dead if even its upper bound is Z table units (exp_att[i] = 0
for i >= Z) below the best lower bound. Reports per layer: provably dead in both q heads of a KV head (K and V rows
skippable), and the true P == 0 fraction (both heads). CPU reference (attn='f64').
    python xplat/probes/kprefilter.py SET T B"""
import os, sys, torch
sys.path.insert(0, "xplat"); sys.path.insert(0, "data/benchmarks")
import intmodel as IM, xzip, datasets as D
s, T, B = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
m = IM.IntModel("cpu", attn="f64")
e = m.exp_att
nzi = (e != 0).nonzero()
Z = int(nzi.max()) + 1 if len(nzi) else 0
tk = xzip.tokenizer()
ids = [x for d in D.texts(s).values() for x in tk.encode(d if isinstance(d, str) else d.decode(), add_special_tokens=False).ids]
segs = xzip.segments(ids, T)[:B]
ctx = torch.full((len(segs), T), xzip.START, dtype=torch.int64)
for i, x in enumerate(segs): ctx[i, 1:len(x)] = torch.tensor(x[:-1])
ts = [T // 4, T // 2, 3 * T // 4, T - 1]
last = {}
mm_qk, sm = m.mm_qk, m._softmax
def hook_qk(Q, Kt):
    last["Q"], last["Kt"] = Q, Kt
    return mm_qk(Q, Kt)
res = []
def hook_sm(acc, mask, M, S):
    P = sm(acc, mask, M, S)
    Q, Kt = last["Q"].long(), last["Kt"].long()           # [b, 8, 2T, 128], [b, 8, 128, S]
    kh = Kt >> 8
    dead_b = dead_t = n = 0
    for t in ts:
        rows = [t, T + t]                                  # the two q heads of each KV head
        q = Q[:, :, rows]                                  # [b, 8, 2, 128]
        sc = 256 * (q @ kh[..., :t + 1])                   # [b, 8, 2, t+1]
        hi = 255 * q.clamp(min=0).sum(-1, keepdim=True); lo = 255 * q.clamp(max=0).sum(-1, keepdim=True)
        up, low = sc + hi, sc + lo
        L = low.max(-1, keepdim=True).values
        dead = (((L - up) * M) >> S) >= Z                  # provably e = 0
        dead_b += int(dead.all(2).sum()); n += dead.shape[0] * dead.shape[1] * (t + 1)
        dead_t += int((P[:, :, rows, :t + 1] == 0).all(2).sum())
    res.append((dead_b / n, dead_t / n))
    return P
m.mm_qk, m._softmax = hook_qk, hook_sm
m.prefill(ctx)
for l, (a, b) in enumerate(res):
    print(f"layer {l:2d}: provably dead (both heads) {a:.3f}   true P == 0 (both heads) {b:.3f}")
print(f"mean provably dead {sum(a for a, _ in res) / len(res):.3f}, true {sum(b for _, b in res) / len(res):.3f}  (Z = {Z})")
