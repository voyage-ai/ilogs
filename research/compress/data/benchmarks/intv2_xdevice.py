"""Cross-device round trip of ilogs-int-v2: zip on the H100 with the CUDA int-v2 engine (IntV2Engine, fused integer CDF) and
the native range coder, unzip on another machine (the MacBook) with the int64 reference forward (ilogs/engine/intv2_ref.py)
and the same native range coder compiled there; the tokens must come back unchanged.

    zip   (GPU): python intv2_xdevice.py zip --model <int-v2 model.safetensors> --cfg <float model dir> --text <file> --n 256 --out x.json
    unzip (any): python intv2_xdevice.py unzip --ref <dir of intv2_ref.py> --native <dir holding ilogs/_native> --model <model> --inp x.json --out y.json
"""
import argparse, base64, hashlib, json, sys, time
from pathlib import Path

import numpy as np
import torch


def zip_(a):
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))
    from transformers import AutoTokenizer
    from ilogs.engine import intv2_coder as IC
    from ilogs import _native
    from ilogs.engine.intv2 import tiles_for
    from ilogs.engine.intv2_ref import IntV2
    tok = AutoTokenizer.from_pretrained(a.cfg)
    text = open(a.text, encoding="utf-8", errors="replace").read()
    ids = [tok.eos_token_id] + tok(text[a.offset:a.offset + 40 * a.n], add_special_tokens=False)["input_ids"][:a.n]
    T = len(ids)
    cfg = json.load(open(Path(a.cfg) / "config.json"))
    e = IC.IntV2Engine(a.model, 2, T + 64, cfg)
    t = torch.tensor(ids, device="cuda")
    rs, rp, tl_ = tiles_for([1], [0], [T - 1], 16)
    lg = e.logits(e.forward(t[:-1], rs, rp, tl_, qt=16))
    lo, hi = IC.bounds_fused(lg, t[1:])
    ref = IntV2(a.model, "cuda")
    x = ref.forward(t[None])
    rl = ref.logits(x.reshape(-1, 1024))[:-1]
    rlo, rhi = ref.bounds(rl, t[1:])
    same = bool(torch.equal(lo, rlo) and torch.equal(hi, rhi))
    enc = _native.encoder_new()
    _native.encode_bounds(enc, np.ascontiguousarray(lo.cpu().numpy()), np.ascontiguousarray(hi.cpu().numpy()))
    data, pad = _native.terminate(enc)
    raw = tok.decode(ids[1:]).encode()
    json.dump(dict(model_sha256=hashlib.sha256(open(a.model, "rb").read()).hexdigest(), tokens=ids, data=base64.b64encode(data).decode(),
                   padding=pad, coded_bytes=len(data), raw_bytes=len(raw), ratio=len(raw) / len(data), engine_equals_reference=same,
                   device=torch.cuda.get_device_name()), open(a.out, "w"))
    print("zip", T, "tokens", len(raw), "bytes ->", len(data), "ratio", round(len(raw) / len(data), 3), "engine == reference:", same)


def stepper(R):
    """IntV2 with a one-token step over int K/V caches (same integers as IntV2.forward on the prefix)."""
    F64, I64 = torch.float64, torch.int64

    class Step(R.IntV2):
        def qk_at(self, raw, G, m, sh, lim, pos):
            X = (R.l2n(raw, R.TQ) * G + (1 << 13)) >> 14
            c, s = self.cos[pos:pos + 1, None, :], self.sin[pos:pos + 1, None, :]
            a, b = X[..., :R.HD // 2], X[..., R.HD // 2:]
            Rr = torch.cat([(a * c - b * s + (1 << 13)) >> 14, (b * c + a * s + (1 << 13)) >> 14], -1)
            return R.requant(Rr * m, torch.tensor(sh)).clamp(-lim, lim)

        def attn_row(self, q, K, V, SH, win, pos):
            G, HK, HD = R.H // R.HK, R.HK, R.HD
            n = pos + 1
            qg = q.view(HK, G, HD)
            Kt, Vt = K.permute(1, 2, 0).to(F64), V.permute(1, 0, 2).to(F64)   # [8, 128, n], [8, n, 128]
            s = torch.matmul((qg >> 7).to(F64), Kt).to(I64) * 128 + torch.matmul((qg & 127).to(F64), Kt).to(I64)
            kk = torch.arange(n)[None, None, :]
            vis = kk <= pos
            if win is not None:
                vis = vis & ((kk >= pos - (win[0] - 1)) | (kk < win[1]))
            vis = vis.expand(HK, G, n)
            m = torch.where(vis, s, torch.full_like(s, -(1 << 62))).amax(-1, keepdim=True)
            dd = (m - torch.where(vis, s, m)) >> SH
            e, f = dd >> 6, dd & 63
            C1, C2, C3 = R.POLY
            y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6)
            P = ((y >> 3).clamp(max=4095) >> e.clamp(max=31)) * vis
            l = P.sum(-1, keepdim=True).clamp(min=1)
            acc = (torch.matmul((P >> 6).to(F64), Vt).to(I64) * 64 + torch.matmul((P & 63).to(F64), Vt).to(I64)) << R.OSH
            o = torch.sign(acc) * ((acc.abs() + l // 2) // l)
            return o.reshape(1, R.H * HD)

        @torch.no_grad()
        def step(self, tok, pos, cache):
            """-> int64 [1, V] logits after token tok at position pos; cache: list per layer of (K, V) lists."""
            H, HK, HD = R.H, R.HK, R.HD
            x = self.emb[torch.tensor([[tok]])].to(I64)
            for i, (p, win) in enumerate(zip(self.layers, self.win)):
                qkv = p["qkv"](*self.norm8(x, p["G1"]))
                q = self.qk_at(qkv[..., :H * HD].view(1, 1, H, HD), p["Gq"], p["mq"], p["shq"], R.QMAX, pos)
                k = self.qk_at(qkv[..., H * HD:(H + HK) * HD].view(1, 1, HK, HD), p["Gk"], p["mk"], p["shk"], 127, pos)
                v = qkv[..., (H + HK) * HD:].clamp(-127, 127).view(1, HK, HD)
                cache[i][0].append(k.view(1, HK, HD)); cache[i][1].append(v)
                o = self.attn_row(q.view(H, HD), torch.cat(cache[i][0]), torch.cat(cache[i][1]), p["SH"], win, pos)[None]
                A8, M = R.req8(o << p["ev"])
                x = (x + p["o"](A8, *R.rowscale(M))).clamp(-R.SAT, R.SAT)
                g, u = p["gu"](*self.norm8(x, p["G2"])).chunk(2, -1)
                D8, M = R.req8(self.silu_mul(g, u))
                x = (x + p["down"](D8, *R.rowscale(M))).clamp(-R.SAT, R.SAT)
            return self.logits(x.reshape(-1, 1024))
    return Step


def cdf_of(R, m, lg):
    d = (lg.amax(-1, keepdim=True) - lg).clamp(max=m.exp_cdf.shape[0] - 1)
    P = torch.cumsum(m.exp_cdf[d], -1)
    V = P.shape[1]
    C = P[:, -1:]
    k = (R.bitlen(C) - 32).clamp(min=0)
    Cs, Bq = C >> k, R.TOTAL - 2 * V
    j = torch.arange(1, V + 1)
    return torch.cat([torch.zeros(1, dtype=torch.int64), ((P[0] >> k[0]) * Bq) // Cs[0] + 2 * j]).numpy().astype(np.uint32)


def unzip(a):
    sys.path.insert(0, a.native); sys.path.insert(0, a.ref)
    from ilogs import _native
    import intv2_ref as R
    X = json.load(open(a.inp))
    assert hashlib.sha256(open(a.model, "rb").read()).hexdigest() == X["model_sha256"], "model differs"
    torch.set_num_threads(a.threads)
    m = stepper(R)(a.model, "cpu")
    dec = _native.decoder_new(base64.b64decode(X["data"]), X["padding"])
    out = [X["tokens"][0]]
    T = len(X["tokens"])
    cache = [([], []) for _ in m.layers]
    t0 = time.time()
    for i in range(1, T):
        if a.full:  # recompute the prefix (no cache)
            lg = m.logits(m.forward(torch.tensor([out])).reshape(-1, 1024)[-1:])
        else:
            lg = m.step(out[-1], i - 1, cache)
        out.append(int(_native.decode(dec, cdf_of(R, m, lg))))
    ok = out == X["tokens"]
    res = dict(tokens=T, roundtrip=ok, first_diff=None if ok else next(i for i, (p, q) in enumerate(zip(out, X["tokens"])) if p != q),
               s=round(time.time() - t0, 1), mode="full prefix" if a.full else "kv cache", machine=a.machine, zipped_on=X["device"], ratio=X["ratio"])
    json.dump(res, open(a.out, "w"), indent=1)
    print(res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    z = sub.add_parser("zip"); z.add_argument("--model", required=True); z.add_argument("--cfg", required=True)
    z.add_argument("--text", required=True); z.add_argument("--n", type=int, default=256); z.add_argument("--offset", type=int, default=0)
    z.add_argument("--out", required=True)
    u = sub.add_parser("unzip"); u.add_argument("--ref", required=True); u.add_argument("--native", required=True)
    u.add_argument("--model", required=True); u.add_argument("--inp", required=True); u.add_argument("--out", required=True)
    u.add_argument("--threads", type=int, default=16); u.add_argument("--full", action="store_true"); u.add_argument("--machine", default="")
    a = ap.parse_args()
    (zip_ if a.cmd == "zip" else unzip)(a)
