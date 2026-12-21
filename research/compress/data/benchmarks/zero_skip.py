"""How much V the integer attention could skip for p == 0 keys (ilogs-main question, 2026-12-12; probe, no training).

Model: v19.5's int file (kvw16_B). P is formed exactly as the engine does it (intv3_ref.IntV3.attention, which matches the
Triton kernels bit-exactly; `check` runs the real _iattn_loc / _iattn kernels on the reference's integer Q, K, V of a short
segment and compares the outputs). Per windowed layer and head class (layers 3 / 10: short 245 heads and long heads apart):
  pair    fraction of (query row, key) pairs with p == 0 over the keys inside the window; sinks (k < 4 below the window) apart
  dec1    unzip tile of 1 query (n = 1): a key's V is skipped (ILOGS_IATT_LOC_VKEY / ILOGS_IATT_VKEY rule) only if p == 0 on
          every row of the tile (the G = 2 query heads of the KV head); fraction of the V rows the kernel loads that are skipped
  dec8    the same for full 8-query unzip tiles (spec 7: 1 + 7 drafts; R = 8 x 2 rows), tiles aligned at multiples of 8
  zipk    zip tiles (_iattn, 64 queries, R = 128 rows) with the per-key VKEY rule
  zipb    zip tiles with the per-block rule (ILOGS_IBSKIP / split-K VSKIP: a 64-key block skipped only if all its p are 0)
  *v      dec1v / dec8v / zipkv: the same per-key rule counted over the keys some row of the tile can see (window union + sinks),
          not over _iattn's whole 64-key blocks, whose out-of-window keys are hidden (p = 0) and so inflate dec* / zipk
Loaded V rows mirror the kernels: _iattn_loc (W + 7 <= 256, decode) loads [max(p0 - W + 1, 0), p0 + n) plus the sinks below
the window; _iattn (decode long heads, every zip tile) loads key block 0 and blocks first .. cdiv(end, 64) - 1 (keys < end),
first = max((p0 - W + 1) // 64, 1). Data: quality_diag's event segments (p4096_a1bg grid), --segs per set spread over the set.
Writes data/benchmarks/results/zero_skip/zero_skip.json.
Run (1 GPU): .venv/bin/python data/benchmarks/zero_skip.py check; .venv/bin/python data/benchmarks/zero_skip.py run --seg 8192 --segs 3
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch
import torch._dynamo  # noqa: F401  (imported first: later, 'profile' resolved to another module on the GPU node)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data/benchmarks"))
from ilogs.engine.intv3_ref import IntV3, H, HD, POLY, F64, I64, OSH, bitlen, requant  # noqa: E402

INT = "/data20/chandan.singh/models/ilogs-int-v3-kvw16_B/model.safetensors"
MODEL = "/data20/chandan.singh/runs/lp03_ft/kvw16_B/merged"
OUT = ROOT / "data/benchmarks/results/zero_skip"
BN, QDEC, QZIP, NS = 64, 8, 64, 4
KEYS = ("pair_n", "pair_z", "sink_n", "sink_z", "dec1_n", "dec1_z", "dec8_n", "dec8_z", "zipk_n", "zipk_z", "zipb_n", "zipb_z", "dec1v_n", "dec1v_z", "dec8v_n", "dec8v_z", "zipkv_n", "zipkv_z")


def loaded(kind, W, p0, n, nk, dev):
    """bool [tiles, nk] of the V rows each tile (queries p0 .. p0 + n - 1, p0 int64 [tiles, 1]) loads; kind 'loc' (_iattn_loc)
    or 'blk' (_iattn)."""
    k = torch.arange(nk, device=dev)[None, :]
    end = p0 + n
    if kind == "loc":
        st = (p0 - W + 1).clamp(min=0)
        return ((k >= st) & (k < end)) | ((k < NS) & (k < st))
    first = torch.div(p0 - W + 1, BN, rounding_mode="floor").clamp(min=1)
    return (k < end) & ((k < BN) | (k >= first * BN))

class Probe(IntV3):
    """IntV3 whose attention also tallies p == 0 counts per (layer, head class); same integers as IntV3.attention."""

    def forward(self, tokens, per_layer=None):
        self.li = 0
        return super().forward(tokens, per_layer)

    def attention(self, Q, K, V, SH, win, chunk=256, hwin=None):
        li = self.li; self.li += 1
        assert not isinstance(K, tuple) and self.q8
        HK = K.shape[1]
        T, G = Q.shape[0], H // HK
        e = (bitlen(Q.abs().amax(-1, keepdim=True)) - 7).clamp(min=0)
        Q = requant(Q, e).clamp(-127, 127)
        sh = SH - e
        Kt, Vt = K.permute(1, 2, 0).to(F64), V.permute(1, 0, 2).to(F64)
        kk = torch.arange(T, device=Q.device)[None, :]
        out = torch.empty(T, H, HD, dtype=I64, device=Q.device)
        C1, C2, C3 = POLY
        wl = [(hwin or {}).get(h, win)[0] if win else 0 for h in range(HK)]
        for t0 in range(0, T, chunk):
            q = Q[t0:t0 + chunk]
            Tc = q.shape[0]
            grp = lambda t: t.view(Tc, HK, G, -1).permute(1, 2, 0, 3).reshape(HK, G * Tc, -1)  # noqa: E731
            n = t0 + Tc
            s = torch.matmul(grp(q).to(F64), Kt[:, :, :n]).to(I64)
            shg = grp(sh[t0:t0 + chunk])
            pp = (t0 + torch.arange(Tc, device=Q.device))[:, None]
            vis = kk[:, :n] <= pp
            if hwin:
                wh = torch.tensor([hwin.get(h, win)[0] for h in range(HK)], device=Q.device)[:, None, None]
                vis = (vis[None] & ((kk[None, :, :n] >= pp[None] - (wh - 1)) | (kk[None, :, :n] < win[1]))).repeat(1, G, 1)
            else:
                if win is not None:
                    vis = vis & ((kk[:, :n] >= pp - (win[0] - 1)) | (kk[:, :n] < win[1]))
                vis = vis.repeat(G, 1)[None]
            m = torch.where(vis, s, torch.full_like(s, -(1 << 62))).amax(-1, keepdim=True)
            dd = m - torch.where(vis, s, m)
            dd = torch.where(shg >= 0, dd >> shg.clamp(min=0), dd << (-shg).clamp(min=0))
            ee, f = dd >> 6, dd & 63
            y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6)
            P = ((y >> 3).clamp(max=4095) >> ee.clamp(max=31)) * vis
            del s, dd, ee, f, y
            if win is not None and self.stats is not None:
                self.tally(li, P.view(HK, G, Tc, n), t0, Tc, n, wl)
            l = P.sum(-1, keepdim=True).clamp(min=1)
            acc = (torch.matmul((P >> 6).to(F64), Vt[:, :n]).to(I64) * 64 + torch.matmul((P & 63).to(F64), Vt[:, :n]).to(I64)) << OSH
            o = torch.sign(acc) * ((acc.abs() + l // 2) // l)
            out[t0:t0 + Tc] = o.view(HK, G, Tc, HD).permute(2, 0, 1, 3).reshape(Tc, H, HD)
        return out.view(T, H * HD)

    def tally(self, li, P, t0, Tc, n, wl):
        dev = P.device
        k = torch.arange(n, device=dev)[None, :]
        pos = (t0 + torch.arange(Tc, device=dev))[:, None]
        for h in range(P.shape[0]):
            W = wl[h]
            st = self.stats.setdefault(f"{li}:{W}", dict.fromkeys(KEYS, 0))
            ph = P[h]                                   # [G, Tc, n]
            z = ph == 0
            inw = (k <= pos) & (k >= pos - W + 1)       # [Tc, n]
            snk = (k < NS) & (k < pos - W + 1)
            st["pair_n"] += inw.sum() * ph.shape[0]; st["pair_z"] += (z & inw).sum()
            st["sink_n"] += snk.sum() * ph.shape[0]; st["sink_z"] += (z & snk).sum()
            kind = "loc" if W + QDEC - 1 <= 256 else "blk"
            zr = z.all(0)                               # [Tc, n] zero on both query heads
            for tag, qt, kd in (("dec1", 1, kind), ("dec8", QDEC, kind), ("zipk", QZIP, "blk"), ("zipb", QZIP, "blk")):
                assert Tc % qt == 0
                p0 = t0 + torch.arange(0, Tc, qt, device=dev)[:, None]          # [nt, 1]
                ld = loaded(kd, W, p0, qt, n, dev)                               # [nt, n]
                zt = zr.view(Tc // qt, qt, n).all(1)                             # zero on every row of the tile
                if tag == "zipb":                                                # whole 64-key block zero
                    nb = -(-n // BN)
                    zp = torch.ones(zt.shape[0], nb * BN, dtype=torch.bool, device=dev); zp[:, :n] = zt
                    zt = zp.view(-1, nb, BN).all(2).repeat_interleave(BN, 1)[:, :n]
                st[tag + "_n"] += ld.sum(); st[tag + "_z"] += (ld & zt).sum()
                if tag != "zipb":  # the same rule over the keys some row of the tile sees (the loc load set; TMASK for _iattn)
                    lv = loaded("loc", W, p0, qt, n, dev)
                    st[tag + "v_n"] += lv.sum(); st[tag + "v_z"] += (lv & zt).sum()

def load_segments(name, seg):
    from ilogs_research.finetune import prepare as P, pairs as PP
    import quality_diag as QD
    tok = P.tokenizer(MODEL)
    segs, _ = QD.segments(name, tok, seg, "ev", PP.PairDict(QD.DICT))
    return segs, tok.eos_token_id


def cmd_check(a):
    """Run the engine kernels (_iattn_loc for W <= 249, _iattn otherwise) on layer inputs of the reference; compare o."""
    from ilogs.engine.int_attn import iattn
    from ilogs.engine import int_attn as EA
    ref = Probe(INT, "cuda"); ref.stats = None
    segs, eos = load_segments("pairlogs", 8192)
    e = segs[0][:a.T - 1]
    ids = torch.from_numpy(np.concatenate([[eos], e])).cuda()[None]
    cap = {}
    orig = ref.attention

    def hook(Q, K, V, SH, win, chunk=256, hwin=None):
        li = ref.li
        o = orig(Q, K, V, SH, win, chunk, hwin)
        cap[li] = (Q.clone(), K.clone(), V.clone(), SH, win, hwin, o)
        return o
    ref.attention = hook
    ref.forward(ids)
    res = {}
    for li, (Q, K, V, SH, win, hwin, o) in cap.items():
        if win is None:
            continue
        T, HK = Q.shape[0], K.shape[1]
        ev = (bitlen(Q.abs().amax(-1, keepdim=True)) - 7).clamp(min=0)
        q8 = requant(Q, ev).clamp(-127, 127).to(torch.int8).contiguous()
        qe = ev[..., 0].to(torch.int32).contiguous()
        kc = K.to(torch.int8)[None].contiguous(); vc = V.to(torch.int8)[None].contiguous()
        for qt in (QDEC, QZIP):
            nt = -(-T // qt)
            tiles = torch.stack([torch.zeros(nt, dtype=torch.int32), torch.arange(nt, dtype=torch.int32) * qt,
                                 torch.clamp(T - torch.arange(nt) * qt, max=qt).to(torch.int32),
                                 torch.arange(nt, dtype=torch.int32) * qt]).cuda().contiguous()
            groups = {}
            for h in range(HK):
                groups.setdefault((hwin or {}).get(h, win)[0], []).append(h)
            got = torch.zeros(T, H * HD, dtype=torch.int32, device="cuda")
            for W, hs in groups.items():
                heads = torch.tensor(hs, dtype=torch.int32, device="cuda") if len(groups) > 1 else None
                for vkey in (0, 1):
                    EA.LOC_VKEY = EA.VKEY = vkey  # the skip rule must leave the integers unchanged too
                    o2 = iattn(q8, q8, kc, vc, tiles, ref.sig.to(torch.int32), SH, OSH, H // HK, qt, W=W, nsink=win[1], poly=POLY, qe=qe,
                               recomp=int(qt >= 16), heads=heads, out=torch.zeros_like(got))
                    m = torch.zeros(H, dtype=torch.bool, device="cuda")
                    for h in hs:
                        m[h * (H // HK):(h + 1) * (H // HK)] = True
                    mm = m.repeat_interleave(HD)
                    eq = bool((o2[:, mm].long() == o.view(T, H * HD)[:, mm]).all())
                    res[f"l{li}_W{W}_qt{qt}_vkey{vkey}"] = eq
        EA.LOC_VKEY = EA.VKEY = 0
    print(res, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "check.json").write_text(json.dumps(dict(T=a.T, all_equal=all(res.values()), cases=res), indent=1) + "\n")


def cmd_run(a):
    ref = Probe(INT, "cuda")
    res = dict(int=INT, seg=a.seg, segs_per_set=a.segs, poly=POLY, sets={})
    for name in a.sets:
        t0 = time.time()
        segs, eos = load_segments(name, a.seg)
        full = [s for s in segs if len(s) >= a.seg - 1]
        k = max(1, len(full) // a.segs)
        ref.stats = {}
        for e in full[::k][:a.segs]:
            ids = torch.from_numpy(np.concatenate([[eos], e[:a.seg - 1]])).cuda()[None]
            with torch.no_grad():
                ref.forward(ids)
        cnt = {g: {kk: int(v) for kk, v in d.items()} for g, d in ref.stats.items()}
        res["sets"][name] = dict(segments=min(a.segs, len(full[::k])), of=len(segs), counts=cnt, seconds=round(time.time() - t0))
        print(name, res["sets"][name]["seconds"], flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"zero_skip_seg{a.seg}.json").write_text(json.dumps(res, indent=1) + "\n")


def cmd_summary(a):
    """Fractions per layer group and set, pooled over sets, and two layer averages: pooled by loaded V rows (the V-byte share,
    close to each layer's share of window attention time) and weighted by window x KV heads. 'local' = the heads on the one-pass
    kernel (_iattn_loc: the 53 / 117 layers and the 245 heads of layers 3 / 10); 'long' = the 512 / 1024 heads (_iattn)."""
    r = json.loads((OUT / f"zero_skip_seg{a.seg}.json").read_text())
    tags = ("pair", "sink", "dec1", "dec8", "zipk", "zipb", "dec1v", "dec8v", "zipkv")
    fr = lambda c, t: round(100 * c[t + "_z"] / max(c[t + "_n"], 1), 2)  # noqa: E731
    groups = sorted({g for s in r["sets"].values() for g in s["counts"]}, key=lambda g: (int(g.split(":")[0]), int(g.split(":")[1])))
    hk = json.loads(__import__("safetensors").safe_open(INT, "pt").metadata()["ilogs"]).get("head_windows")
    nheads = {}
    for g in groups:
        li, W = (int(x) for x in g.split(":"))
        short = sum(1 for e in hk if e[0] == li)
        nheads[g] = (short if W == 245 else 8 - short) if li in {e[0] for e in hk} else 8
    pooled = {g: dict.fromkeys([t + x for t in tags for x in ("_n", "_z")], 0) for g in groups}
    for s in r["sets"].values():
        for g, c in s["counts"].items():
            for k_, v in c.items():
                pooled[g][k_] += v
    out = dict(seg=a.seg, units="percent of pairs / of loaded V rows with p == 0 (skippable)", per_layer={}, per_set={}, average={})
    for g in groups:
        out["per_layer"][g] = dict(kv_heads=nheads[g], **{t: fr(pooled[g], t) for t in tags},
                                   per_set={n: {t: fr(s["counts"][g], t) for t in tags} for n, s in r["sets"].items()})
    sel = dict(local=[g for g in groups if int(g.split(":")[1]) <= 249], long=[g for g in groups if int(g.split(":")[1]) > 249], all=groups)
    for name, gs in sel.items():
        av = {}
        for t in tags:
            tot = {t + x: sum(pooled[g][t + x] for g in gs) for x in ("_n", "_z")}
            w = {g: int(g.split(":")[1]) * nheads[g] for g in gs}
            av[t] = dict(pooled_by_vrows=fr(tot, t), by_window_x_heads=round(sum(w[g] * fr(pooled[g], t) for g in gs) / sum(w.values()), 2))
        out["average"][name] = av
        for n, s in r["sets"].items():
            tot = {t + x: sum(s["counts"][g][t + x] for g in gs) for t in tags for x in ("_n", "_z")}
            out["per_set"].setdefault(n, {})[name] = {t: fr(tot, t) for t in tags}
    C1, C2, C3 = POLY
    pf = lambda dd: min((32768 - ((dd % 64 * (C1 - ((dd % 64 * (C2 - ((dd % 64 * C3) >> 6))) >> 6))) >> 6)) >> 3, 4095) >> min(dd // 64, 31)  # noqa: E731
    out["p_scale"] = dict(p_max=pf(0), p_min_nonzero=min(pf(d) for d in range(768)), first_dd_p1=min(d for d in range(768) if pf(d) == 1),
                          first_dd_p0=min(d for d in range(4096) if pf(d) == 0), distinct_nonzero_p=len({pf(d) for d in range(768)}),
                          note="dd = (m - s) >> (SH - qe), 64 dd units per factor 2 of weight; p = 0 iff dd >= 768: weight < 2^-12 of the row max (logit gap >= 12 bits = 8.32 nats)")
    (OUT / f"summary_seg{a.seg}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"{'layer:W':10s} {'kvh':>3s} " + " ".join(f"{t:>6s}" for t in tags))
    for g in groups:
        print(f"{g:10s} {nheads[g]:3d} " + " ".join(f"{out['per_layer'][g][t]:6.2f}" for t in tags))
    for name, av in out["average"].items():
        print(f"{name:6s} vrows  " + " ".join(f"{av[t]['pooled_by_vrows']:6.2f}" for t in tags))
        print(f"{name:6s} Wxh    " + " ".join(f"{av[t]['by_window_x_heads']:6.2f}" for t in tags))
    for n, d in out["per_set"].items():
        for name, v in d.items():
            print(f"{n:9s} {name:6s} " + " ".join(f"{v[t]:6.2f}" for t in tags))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("check"); c.add_argument("--T", type=int, default=1024)
    r = sp.add_parser("run"); r.add_argument("--seg", type=int, default=8192); r.add_argument("--segs", type=int, default=3)
    r.add_argument("--sets", nargs="+", default=["agent", "syslog", "pairlogs", "enwik8"])
    m = sp.add_parser("summary"); m.add_argument("--seg", type=int, default=8192)
    a = ap.parse_args()
    dict(check=cmd_check, run=cmd_run, summary=cmd_summary)[a.cmd](a)
