"""Frequency-band output head on v19 = kvw16_B with a frozen trunk (il02-band probe, 2026-12-12).

Question (ilogs-main, from a Fable ranking): split the head's rows into 3 bands by a fixed global frequency order (pair ids
included) and code a token as p(tok) = p(band | h) * p(tok | band, h). p(tok | band) is the softmax of v19's own logits over
that band (frozen, exact); p(band | h) comes from new trained rows on the final hidden state h. When p(band) equals v19's true
band mass this is v19's full softmax, so the cost is Delta bits = log2 P_v19(band(y) | h) - log2 q(band(y) | h) per event.
Unlike head2_v19.py (k-means clusters + scorer, +2.1% unhealed) the bands are a fixed frequency order and only band 0 is
always computed. Kill rules: Fig. 2a Delta bits > +1.5%, or band 0 covering < 80% of enwik8 tokens.

Variants of q (per split):
  r3  3 trained rows + biases: z_b = h u_b + c_b, q = softmax(z). Init: u_b = count-weighted mean of the band's rows, c_b = log of
      the band's count share (a log-mean-exp style start); then cross-entropy on the true band (the coding objective).
  x0  band 0's logits are computed for every event anyway, so z_0 = their exact log-sum-exp l0; z_b = a_b l0 + s_b h u_b + c_b
      for b = 1, 2 (2 trained rows, init u_b = the band's mean row, c_b = log |band|, a_b = 0). One row fewer than r3.
  Masked (the engine's head runs over the archive's present ids only): bands are intersected with the set's present ids, the
  reference is the present-masked full softmax, x0's z_0 is the exact LSE over present band-0 ids and z_1, z_2 get + log f_b, the
  count-weighted share of band b that is present (both sides know the bitmap, so still exact).

Frequency order: event counts on v19's heal data cache (f227608b52fe6b2b.pkl, training data, never eval sets): NCOUNT units spread
over the cache, each unit's tokens packed with p4096_a1bg (pairs.PairDict.pack, as make_rows). Ties (incl. never-seen ids and the
marker / padding rows 151,669..151,935) broken by id; the never-coded padding rows fall in the last band.

Data:
  train  head2_v19's cache (/data20/chandan.singh/runs/head2/v19/train_{h,y}: 128 heal-cache rows, 2.2M events), fitting only.
  eval   quality_diag's sets (enwik8, pairlogs, agent, syslog) + loghub (Loghub 2.0 t1: 14 systems x 384 KiB, built as
         pair_eval.stream_of builds the held-out sets: zip_tokens, gb_archive.parse at S = 4,096, splice markers), each cut into
         4,096-event segments on the p4096_a1bg grid; up to MAXSEG segments per set evenly spread. Each segment is scored alone
         (unpacked: [EOS] first, positions = event index, markers inputs only) under the float QAT forward with the int file's
         fixed K / V steps (seed_code.fixed_kv_grids), so scores do not depend on batching.

  count     -> CACHE/counts.npy (event count per head row), CACHE/order.npy
  cache     -> CACHE/<set>_{h,y}.npy, <set>_present.npy, CACHE/meta.json (GPU)
  fit       -> results/band_head/fit.json (both splits, all variants, every set; GPU)
  table     -> results/band_head/summary.json + printed table
Run: count on CPU (2 min); slurm_scripts/il02_band_head.sbatch with CMD="cache fit table" (1 GPU).

Results (2026-12-12, job 2679082, 10.4 min on 1 GPU = 0.022 node-h; results/band_head/summary.json):
  Frequency order: 122.7M training events (60K heal-cache units); top 8K = 78.7% of them, top 32K 94.7%, top 64K 98.5%.
  KILLED on both rules. Best: x0 (exact band-0 LSE + 2 trained rows), 16K/48K/rest: Fig. 2a +4.98% (pairlogs +5.02, enwik8
  +4.86, agent +5.01, syslog +4.37, loghub +8.62); 8K/24K/rest x0 +7.83%; r3 (3 trained rows) +12.8% / +8.0%. Present-masked
  heads are worse on the small sets (loghub x0 +20.8%). Band-0 hit rate on enwik8: 60.8% (8K), 78.9% (16K), both < 80%.
  Rows per event (3 + |b0| + P(b1)|b1| + P(b2)|b2|): pairlogs 19.3K (8K split) / 23.3K (16K) of 156K head rows; masked to the set's
  55,869 present ids 12.4K / 17.8K (4.5x / 3.1x fewer). The band rows cannot match v19's band mass where v19 is confident
  (bits per event are ~0.5): in-sample on training rows the best variant is already +3.9%, so this is not domain shift alone.
"""
import argparse, json, math, pickle, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data/benchmarks"))
MODEL = "/data20/chandan.singh/runs/lp03_ft/kvw16_B/merged"
DCACHE = "/data20/chandan.singh/runs/lp03_ft/data_cache/f227608b52fe6b2b.pkl"
TRAIN = Path("/data20/chandan.singh/runs/head2/v19")  # head2_v19 cache: train_{h,y}, head.f32.npy
CACHE = Path("/data20/chandan.singh/runs/band_head/v19")
LOGHUB = Path("/data20/chandan.singh/data/loghub/t1")
OUT = ROOT / "data/benchmarks/results/band_head"
NH, D, SEG, MAXSEG, NCOUNT = 156032, 1024, 4096, 256, 60000
PAD0, PAD1 = 151669, 151936
SETS = ("pairlogs", "enwik8", "agent", "syslog", "loghub")
SPLITS = {"8K/24K/rest": (8192, 32768), "16K/48K/rest": (16384, 65536)}
LN2, B = math.log(2), 4096


# ---------------------------------------------------------------- frequency order
def count():
    from ilogs_research.finetune import pairs as PP
    from ilogs_research.finetune.train import FileCorpus
    import quality_diag as QD
    t0 = time.time()
    c = pickle.loads(Path(DCACHE).read_bytes())
    corpus, units = FileCorpus(c["files"], c["counts"]), c["units"]
    pd = PP.PairDict(QD.DICT)
    pick = np.unique(np.linspace(0, len(units) - 1, min(NCOUNT, len(units))).round().astype(int))
    cnt = np.zeros(NH, np.int64)
    for ui in pick:
        fid, off, n = (int(x) for x in units[ui])
        ev, _ = pd.pack(np.asarray(corpus.tokens(fid, off, n)).astype(np.int64))
        cnt += np.bincount(ev, minlength=NH)[:NH]
    from ilogs_research.finetune.splice import MARKER
    cnt[MARKER] = 0; cnt[PAD0:PAD1] = 0
    order = np.lexsort((np.arange(NH), -cnt))  # count desc, then id
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(CACHE / "counts.npy", cnt); np.save(CACHE / "order.npy", order)
    seen = int((cnt > 0).sum())
    cov = {k: round(float(cnt[order[:k]].sum() / cnt.sum()), 4) for k in (4096, 8192, 16384, 32768, 65536)}
    info = dict(units=len(pick), of_units=len(units), events=int(cnt.sum()), seen_ids=seen, seen_pairs=int((cnt[PAD1:] > 0).sum()),
                top_k_share=cov, seconds=round(time.time() - t0))
    (CACHE / "count.json").write_text(json.dumps(info, indent=1) + "\n")
    print("count", info, flush=True)


# ---------------------------------------------------------------- eval hidden states
def loghub_segments(tok, pd_model):
    import pair_eval as PE
    from ilogs_research.finetune import pairs as PP
    from ilogs_research.finetune.prepare_zip import zip_tokens
    from ilogs_research.finetune.splice import MARKER
    from ilogs.archive.gb import parse
    import quality_diag as QD
    raws = [f.read_bytes() for f in sorted(LOGHUB.glob("*.log"))]
    G = np.concatenate([np.asarray(zip_tokens(tok, r.decode("utf-8", "replace"), 8192, 0, 0)[0], np.int64) for r in raws])
    keep, _ = parse(G.astype(np.int32), PE.S, 64, 192)
    first = np.zeros(len(G), bool); first[1:] = keep[1:] & ~keep[:-1]
    pos = np.flatnonzero(keep)
    stream = np.insert(G[keep], np.flatnonzero(first[pos]), MARKER)
    grid = PP.PairDict(QD.DICT)
    assert pd_model.sha256 == grid.sha256
    ev, _ = grid.pack(stream)
    return [ev[a:a + SEG] for a in range(0, len(ev), SEG)], sum(len(r) for r in raws)


def cache():
    import quality_diag as QD, seed_code as SC
    from ilogs_research.finetune.splice import MARKER
    model, tok, pd, spec = SC.load()
    eos = tok.eos_token_id
    W = model.head_weight()
    assert W.shape == (NH, D)
    meta = dict(model=MODEL, qat=spec, kv_grids="seed_code.fixed_kv_grids (int file steps)", seg=SEG, sets={})
    for name in SETS:
        t0 = time.time()
        segs, nbytes = loghub_segments(tok, pd) if name == "loghub" else QD.segments(name, tok, SEG, "ev", pd)
        allev = np.concatenate(segs)
        present = np.unique(allev[allev != MARKER]).astype(np.int32)
        pick = np.unique(np.linspace(0, len(segs) - 1, min(MAXSEG, len(segs))).round().astype(int))
        hs, ys, bits = [], [], 0.0
        for i in pick:
            e = segs[i]; n = len(e)
            Tp = -(-(n + 1) // 128) * 128
            ids = np.full(Tp, eos, np.int64); ids[1:n + 1] = e
            doc = np.zeros(Tp, np.int32); doc[n + 1:] = 1
            it, pt, dt = (torch.from_numpy(x)[None].cuda() for x in (ids, np.arange(Tp, dtype=np.int64), doc))
            with torch.no_grad():
                h = model.hidden(it, pt, model.make_mask(dt, Tp, pt))[0][:n]
                ok = torch.from_numpy(e != MARKER).cuda()
                hh, yy = h[ok], torch.from_numpy(e[e != MARKER]).cuda()
                lg = (hh @ W.t()).float()
                bits += float((torch.logsumexp(lg, -1) - lg.gather(1, yy[:, None])[:, 0]).double().sum()) / LN2
            hs.append(hh.half().cpu()); ys.append(e[e != MARKER].astype(np.int32))
        np.save(CACHE / f"{name}_h.npy", torch.cat(hs).numpy()); np.save(CACHE / f"{name}_y.npy", np.concatenate(ys))
        np.save(CACHE / f"{name}_present.npy", present)
        frac = len(pick) / len(segs)
        meta["sets"][name] = dict(segments=len(pick), of_segments=len(segs), positions=int(sum(len(y) for y in ys)), present=len(present),
                                  bytes=nbytes, bytes_scored_est=round(nbytes * frac), bits_full_bf16=round(bits, 1),
                                  bpb_est=round(bits / (nbytes * frac), 4), seconds=round(time.time() - t0))
        print(name, meta["sets"][name], flush=True)
    (CACHE / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")


# ---------------------------------------------------------------- band head
class Bands:
    def __init__(self, W, order, cnt, sizes, cols=None):
        """cols: present ids (masked head) or None (full head over all NH rows)."""
        dev = W.device
        rank = torch.empty(NH, dtype=torch.long, device=dev); rank[order] = torch.arange(NH, device=dev)
        band = torch.full((NH,), 2, dtype=torch.long, device=dev)
        band[rank < sizes[1]] = 1; band[rank < sizes[0]] = 0
        self.cols = torch.arange(NH, device=dev) if cols is None else cols
        self.band_all = band
        self.cb = band[self.cols]  # band per column
        self.size = torch.bincount(self.cb, minlength=3)
        self.inv = torch.full((NH,), -1, dtype=torch.long, device=dev); self.inv[self.cols] = torch.arange(len(self.cols), device=dev)
        self.Wc = W[self.cols].contiguous()
        self.c0 = torch.nonzero(self.cb == 0)[:, 0]
        w = cnt.float() + 0.5
        tot = torch.zeros(3, device=dev).index_add_(0, band, w)
        self.logf = (torch.zeros(3, device=dev).index_add_(0, self.cb, w[self.cols]) / tot).log()  # 0 when unmasked

    def exact(self, h):
        """-> (log P_v19(band) [n, 3], LSE over band 0 [n], full LSE [n]) under this head's columns."""
        l = h.float() @ self.Wc.T
        lb = torch.stack([torch.logsumexp(l.masked_fill(self.cb[None] != b, -float("inf")), 1) for b in range(3)], 1)
        lse = torch.logsumexp(lb, 1)
        return lb - lse[:, None], lb[:, 0], lse


class Head(torch.nn.Module):
    """r3: z_b = s_b h u_b + c_b (u_b = count-weighted mean row, c_b = log count share). x0: z_0 = exact band-0 LSE l0;
    z_b = a_b l0 + s_b h u_b + c_b for b = 1, 2, init u_b = the band's plain mean row, c_b = log |band|, a_b = 0 (the
    log-mean-exp / Jensen estimate of the band's LSE)."""
    def __init__(self, W, band, cnt, kind):
        super().__init__()
        w = cnt.float() + 0.5 if kind == "r3" else torch.ones(NH, device=W.device)
        U = torch.stack([(W[band == b] * w[band == b, None]).sum(0) / w[band == b].sum() for b in range(3)])
        c = torch.stack([w[band == b].sum() for b in range(3)]).log()
        if kind == "r3":
            c = c - c.logsumexp(0)
        self.kind = kind
        self.U = torch.nn.Parameter(U.clone()); self.c = torch.nn.Parameter(c.clone())
        self.s = torch.nn.Parameter(torch.ones(3, device=W.device))
        self.a = torch.nn.Parameter(torch.zeros(3, device=W.device))

    def forward(self, h, l0=None, logf=None):
        z = self.s * (h.float() @ self.U.T) + self.c
        if self.kind == "x0":
            z = z + self.a * l0[:, None]
        if logf is not None:
            z = z + logf
        if self.kind == "x0":
            z = torch.cat([l0[:, None], z[:, 1:]], 1)
        return torch.log_softmax(z, 1)


def train_head(W, h, y, bands, cnt, kind, epochs=3, lr=3e-3):
    yb = bands.band_all[y]
    l0 = None
    if kind == "x0":  # exact band-0 LSE (unmasked: all band-0 rows) per training event, precomputed
        W0 = W[bands.band_all == 0]
        l0 = torch.cat([torch.logsumexp(h[i:i + B].float() @ W0.T, 1) for i in range(0, len(h), B)])
    head = Head(W, bands.band_all, cnt, kind)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    n = len(y); steps = epochs * (n // B)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    g = torch.Generator(device=h.device).manual_seed(0)
    log = []
    for ep in range(epochs):
        perm = torch.randperm(n, device=h.device, generator=g); tot = 0.0
        for i in range(0, n - B + 1, B):
            idx = perm[i:i + B]
            lq = head(h[idx], None if l0 is None else l0[idx])
            loss = -lq.gather(1, yb[idx, None]).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tot += loss.item()
        log.append(dict(epoch=ep, ce_bits=round(tot / (n // B) / LN2, 5)))
    return head, log


@torch.no_grad()
def evaluate(head, h, y, bands, masked):
    full = extra = 0.0
    hit = torch.zeros(3, dtype=torch.long, device=h.device)
    for i in range(0, len(h), B):
        hb, yb = h[i:i + B], y[i:i + B]
        lP, l0, lse = bands.exact(hb)
        yi = bands.inv[yb]; assert (yi >= 0).all()
        by = bands.cb[yi]
        ly = (hb.float() * bands.Wc[yi]).sum(1)
        full += float((lse - ly).double().sum())
        if head is not None:
            lq = head(hb, l0, bands.logf if masked else None)
            extra += float((lP.gather(1, by[:, None]) - lq.gather(1, by[:, None])).double().sum())
        hit += torch.bincount(by, minlength=3)
    n = len(y); p = (hit.double() / n).tolist()
    rows = (3 if head is None or head.kind == "r3" else 2) + bands.size[0].item() + p[1] * bands.size[1].item() + p[2] * bands.size[2].item()
    return dict(positions=n, bits_full=full / LN2, extra_bits=extra / LN2, pct=100 * extra / full, band_frac=[round(x, 4) for x in p],
                hit0=round(p[0], 4), hit01=round(p[0] + p[1], 4), band_sizes=bands.size.tolist(), cols=len(bands.cols),
                rows_per_event=round(rows, 1), mac_ratio=round(len(bands.cols) / rows, 3))


def fig2a(r, key="pct"):
    pl, en = r["pairlogs"][key] / 100, r["enwik8"][key] / 100
    return round(100 * (math.exp(0.75 * math.log1p(pl) + 0.25 * math.log1p(en)) - 1), 4)


def fit():
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    W = torch.from_numpy(np.load(TRAIN / "head.f32.npy")).cuda()
    cnt = torch.from_numpy(np.load(CACHE / "counts.npy")).cuda()
    order = torch.from_numpy(np.load(CACHE / "order.npy")).cuda()
    h = torch.from_numpy(np.load(TRAIN / "train_h.f16.npy")).cuda()
    y = torch.from_numpy(np.load(TRAIN / "train_y.i32.npy").astype(np.int64)).cuda()
    heads, res = {}, dict(train_positions=len(y), splits={})
    for sname, sizes in SPLITS.items():
        bands = Bands(W, order, cnt, sizes)
        R = res["splits"][sname] = dict(sizes=list(sizes), train={}, eval={})
        for kind in ("r3", "x0"):
            heads[sname, kind], R["train"][kind] = train_head(W, h, y, bands, cnt, kind)
            R["train"][kind].append(dict(in_sample=evaluate(heads[sname, kind], h[:400000], y[:400000], bands, False)))
            print(sname, kind, R["train"][kind], flush=True)
    del h, y; torch.cuda.empty_cache()
    for name in SETS:
        h = torch.from_numpy(np.load(CACHE / f"{name}_h.npy")).cuda()
        y = torch.from_numpy(np.load(CACHE / f"{name}_y.npy").astype(np.int64)).cuda()
        pres = torch.from_numpy(np.load(CACHE / f"{name}_present.npy").astype(np.int64)).cuda()
        for sname, sizes in SPLITS.items():
            E = res["splits"][sname]["eval"]
            for masked in (False, True):
                bands = Bands(W, order, cnt, sizes, pres if masked else None)
                for kind in ("r3", "x0"):
                    tag = kind + ("_masked" if masked else "")
                    E.setdefault(tag, {})[name] = evaluate(heads[sname, kind], h, y, bands, masked)
                    print(name, sname, tag, {k: E[tag][name][k] for k in ("pct", "hit0", "hit01", "rows_per_event", "cols", "mac_ratio")}, flush=True)
        del h, y; torch.cuda.empty_cache()
    for sname in SPLITS:
        for tag, r in res["splits"][sname]["eval"].items():
            r["fig2a_pct"] = fig2a(r)
    res["seconds"] = round(time.time() - t0)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fit.json").write_text(json.dumps(res, indent=1) + "\n")
    torch.save({f"{s}|{k}": {n: v.detach().cpu() for n, v in m.state_dict().items()} for (s, k), m in heads.items()}, CACHE / "heads.pt")


def table():
    res = json.loads((OUT / "fit.json").read_text())
    meta = json.loads((CACHE / "meta.json").read_text()); cinfo = json.loads((CACHE / "count.json").read_text())
    qd = ROOT / "data/benchmarks/results/quality_diag/score/kvw16_B"
    check = {s: dict(cache_bits_bf16=meta["sets"][s]["bits_full_bf16"], quality_diag_bits=json.loads((qd / f"{s}_ev4096.json").read_text()).get("bits"))
             for s in ("agent", "syslog") if meta["sets"][s]["segments"] == meta["sets"][s]["of_segments"] and (qd / f"{s}_ev4096.json").exists()}
    rows = []
    for sname, R in res["splits"].items():
        for tag, r in R["eval"].items():
            row = dict(split=sname, variant=tag, fig2a_pct=r["fig2a_pct"])
            for s in SETS:
                row.update({f"{s}_pct": round(r[s]["pct"], 3), f"{s}_hit0": r[s]["hit0"], f"{s}_hit01": r[s]["hit01"],
                            f"{s}_rows": r[s]["rows_per_event"], f"{s}_cols": r[s]["cols"], f"{s}_x": r[s]["mac_ratio"]})
            row["kill_bits"] = r["fig2a_pct"] > 1.5
            row["kill_cover"] = r["enwik8"]["hit0"] < 0.80
            rows.append(row)
    (OUT / "summary.json").write_text(json.dumps(dict(kill="fig2a > +1.5% bits, or band-0 hit rate on enwik8 < 80%", count=cinfo, cache=meta["sets"],
                                                      check=check, rows=rows), indent=1) + "\n")
    print("check", check)
    print(f"{'split':13s} {'variant':10s} {'fig2a%':>7s} " + " ".join(f"{s[:7] + '%':>9s}" for s in SETS) + "  " + " ".join(f"{s[:5] + ' h0/h01':>13s}" for s in SETS))
    for x in rows:
        print(f"{x['split']:13s} {x['variant']:10s} {x['fig2a_pct']:+7.3f} " + " ".join(f"{x[s + '_pct']:+9.3f}" for s in SETS) + "  "
              + " ".join(f"{x[s + '_hit0']:6.3f}/{x[s + '_hit01']:.3f}" for s in SETS))
    print("rows per event (cols, x fewer)")
    for x in rows:
        print(f"{x['split']:13s} {x['variant']:10s} " + " ".join(f"{x[s + '_rows']:8.0f} ({x[s + '_cols']:6d}, {x[s + '_x']:5.2f}x)" for s in SETS))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="+", choices=["count", "cache", "fit", "table"])
    for c in ap.parse_args().cmd:
        dict(count=count, cache=cache, fit=fit, table=table)[c]()
