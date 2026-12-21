"""Fable idea 1 (exact zero-P skipping): in the int-v3 reference (iv3 / iv2 _softmax_pv), P = min(y >> 3, 4095) >> e is
exactly 0 when dd = (M - s) >> sh >= 768. For the global layers at query positions just below 4K/8K/16K/32K of a real
AgentTrove sequence, the share of 256-key blocks (of the visible keys) where P == 0 for: one (row, head); one row and both
heads of a kv group (what s2g at 1 row could skip); 4 consecutive rows and both heads (s2g at 4 rows).
    python xplat/probes/iv_deadp.py <int-v3 model> <tokenizer.json> [device] > out.json"""
import json, sys, time, torch
sys.path.insert(0, __file__.rsplit("/probes/", 1)[0])
import iv2
from iv2 import POLY

path, tokp = sys.argv[1], sys.argv[2]
dev = sys.argv[3] if len(sys.argv) > 3 else "cuda"
T = 32768
TARGETS = {4096, 8192, 16384, 32768}
WIN = int(__import__("os").environ.get("DEADP_WIN", "0"))   # 1: the windowed layers instead of the global ones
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
orig_att, orig_spv = m.attention, m._softmax_pv
res = []


def attention(Q, cache, l, pos0, SH, win, chunk=256):
    cur["l"], cur["win"] = l, win
    return orig_att(Q, cache, l, pos0, SH, win, chunk)


def spv(s, vis, Vv, n, SH):
    if WIN and cur["win"] is not None and n in TARGETS and vis is not None:   # windowed layer: share of visible keys with P == 0
        mx = torch.where(vis, s, torch.full_like(s, -(1 << 62))).amax(-1, keepdim=True)
        dd = m._shift(mx - torch.where(vis, s, mx), SH)
        z = ((dd >> 6) >= 12) & vis
        B, HK, R, _ = z.shape; Tc = R // 2
        zz = z.reshape(B, HK, 2, Tc, -1)[:, :, :, -64:]; vv = vis.reshape(1, 1, 2, Tc, -1)[:, :, :, -64:].expand_as(zz)
        alive4 = (vv & ~zz).any(2).reshape(B, HK, 16, 4, -1).any(3)                      # alive for 4 rows x 2 heads
        vis4 = vv.any(2).reshape(B, HK, 16, 4, -1).any(3)
        r = dict(layer=cur["l"], n=n, win=True, key_zero=float(zz.sum() / vv.sum()), key_alive_rows4=float(alive4.sum() / vis4.sum()))
        res.append(r); print(json.dumps(r), file=sys.stderr, flush=True)
    if cur["win"] is None and n in TARGETS and vis is not None and not WIN:
        C1, C2, C3 = POLY
        mx = torch.where(vis, s, torch.full_like(s, -(1 << 62))).amax(-1, keepdim=True)
        dd = m._shift(mx - torch.where(vis, s, mx), SH)
        dead = ((dd >> 6) >= 12) | ~vis                                  # P == 0 exactly (dd >= 768) or not visible
        B, HK, R, _ = dead.shape
        Gh = 2; Tc = R // Gh
        nb = n // 256
        d = dead[..., :nb * 256].reshape(B, HK, Gh, Tc, nb, 256).all(-1)  # block dead per (head, row)
        d = d[:, :, :, -64:]                                             # the last 64 rows: positions n-64 .. n-1
        r = dict(layer=cur["l"], n=n, row_head=float(d.float().mean()), row_group=float(d.all(2).float().mean()),
                 rows4_group=float(d.all(2).reshape(B, HK, 16, 4, nb).all(3).float().mean()),
                 key_zero=float(dead[..., -64:, :n].float().mean()))
        dk = dead[..., :nb * 256].reshape(B, HK, Gh, Tc, nb * 256)[:, :, :, -64:]        # [B, HK, 2, 64 rows, keys]
        r["key_alive_group"] = float((~dk.all(2)).float().mean())                        # alive in either head, one row
        r["key_alive_rows4"] = float((~dk.all(2).reshape(B, HK, 16, 4, -1).all(3)).float().mean())
        for bs in (32, 64):
            b = dk.reshape(B, HK, Gh, 64, -1, bs).all(-1)
            r[f"blk{bs}_rows4_dead"] = float(b.all(2).reshape(B, HK, 16, 4, -1).all(3).float().mean())
        res.append(r); print(json.dumps(r), file=sys.stderr, flush=True)
    return orig_spv(s, vis, Vv, n, SH)


m.attention, m._softmax_pv = attention, spv
c = m.new_cache(1, T)
t0 = time.time()
m.forward(torch.tensor([ids], device=m.dev), c, 0)
print(json.dumps(dict(tokens=T, s=round(time.time() - t0, 1), results=res)))
