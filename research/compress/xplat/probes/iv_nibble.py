"""Fable idea A (exact bound pruning with a split K cache): K = 2^b kh + kl with kl in [0, 2^b - 1]. A pass over kh alone
bounds every score: s in 2^b q.kh + [(2^b - 1) sum(q-), (2^b - 1) sum(q+)]. With LB* = the largest lower bound over the
row's visible keys (<= the true row max M), a key is provably P == 0 when ((LB* - UB) >> SH) >> 6 >= 12 (the P = 0 rule
of iv2._softmax_pv: dd = (M - s) >> SH >= 768). Only the survivors need kl, the exact score and V.

For the global layers of an int-v3 model at query rows just below 4K/8K/16K/32K of a real AgentTrove sequence: the share of
visible keys that are truly alive (P != 0) and that survive the bound, per (row, head) and for 4 consecutive rows x the 2
heads of a KV group (what one grouped threadgroup would have to read), for b = 2, 3, 4.
    python xplat/probes/iv_nibble.py <int-v3 model> <tokenizer.json> [device] > out.json"""
import json, sys, time, torch
sys.path.insert(0, __file__.rsplit("/probes/", 1)[0])
import iv2

path, tokp = sys.argv[1], sys.argv[2]
dev = sys.argv[3] if len(sys.argv) > 3 else "cuda"
T = 32768
TARGETS = {4096, 8192, 16384, 32768}
from tokenizers import Tokenizer
sys.path.insert(0, "/data/chandan.singh/misc/ilogs/research/compress/data/benchmarks")
import gb_header_probe as G
tok = Tokenizer.from_file(tokp)
ids = []
for d in G.docs("agenttrove", 8 << 20):
    ids += tok.encode(d.decode("utf-8", "replace")).ids
    if len(ids) >= T:
        break
ids = ids[:T]
m = iv2.load_model(path, dev)
cur = {}
orig_att, orig_sc, orig_spv = m.attention, m._scores, m._softmax_pv
res = []


def attention(Q, cache, l, pos0, SH, win, chunk=256):
    cur["l"], cur["win"] = l, win
    return orig_att(Q, cache, l, pos0, SH, win, chunk)


def scores(qg, K):
    cur["q"], cur["K"] = qg, K
    return orig_sc(qg, K)


def spv(s, vis, Vv, n, SH):
    if cur["win"] is None and n in TARGETS and vis is not None:
        q, K = cur["q"], cur["K"]                                     # [B, HK, R, HD], [B, HK, HD, n]
        B, HK, R, HD = q.shape
        Tc = R // 2
        rows = torch.cat([torch.arange(Tc - 64, Tc) + g * Tc for g in range(2)]).to(s.device)   # last 64 rows, both heads
        qs, ss, vs = q[:, :, rows], s[:, :, rows], vis[rows][None, None]
        shs = SH[:, :, rows] if torch.is_tensor(SH) else SH
        big = 1 << 62
        mx = torch.where(vs, ss, torch.full_like(ss, -big)).amax(-1, keepdim=True)
        alive = ((m._shift(mx - torch.where(vs, ss, mx), shs) >> 6) < 12) & vs
        r = dict(layer=cur["l"], n=n)
        qd = qs.double()
        for b in (2, 3, 4):
            kh = (K.long() >> b).double()
            hi = torch.matmul(qd, kh).round().long() << b                   # 2^b q.kh, exact in float64
            lo = (1 << b) - 1
            ub = hi + lo * qs.clamp(min=0).sum(-1, keepdim=True)
            lb = hi + lo * qs.clamp(max=0).sum(-1, keepdim=True)
            lbs = torch.where(vs, lb, torch.full_like(lb, -big)).amax(-1, keepdim=True)
            surv = ((m._shift(lbs - torch.where(vs, ub, lbs), shs) >> 6) < 12) & vs
            assert not (alive & ~surv).any(), "bound violated"
            sg = surv.reshape(B, HK, 2, 64, -1).any(2).reshape(B, HK, 16, 4, -1).any(3)   # 4 rows x 2 heads
            r[f"surv_b{b}"] = round(float(surv.sum() / vs.expand_as(surv).sum()), 4)
            r[f"surv4_b{b}"] = round(float(sg.sum() / vs.expand_as(surv).reshape(B, HK, 2, 64, -1).any(2).reshape(B, HK, 16, 4, -1).any(3).sum()), 4)
        ag = alive.reshape(B, HK, 2, 64, -1).any(2).reshape(B, HK, 16, 4, -1).any(3)
        r["alive"] = round(float(alive.sum() / vs.expand_as(alive).sum()), 4)
        r["alive4"] = round(float(ag.sum() / vs.expand_as(alive).reshape(B, HK, 2, 64, -1).any(2).reshape(B, HK, 16, 4, -1).any(3).sum()), 4)
        res.append(r); print(json.dumps(r), file=sys.stderr, flush=True)
    return orig_spv(s, vis, Vv, n, SH)


m.attention, m._scores, m._softmax_pv = attention, scores, spv
c = m.new_cache(1, T)
t0 = time.time()
m.forward(torch.tensor([ids], device=m.dev), c, 0)
print(json.dumps(dict(tokens=T, s=round(time.time() - t0, 1), results=res)))
