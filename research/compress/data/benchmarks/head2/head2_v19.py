"""Two-level output head (head2.py's exact km hybrid) on v19 = kvw16_B hidden states, with the archive's present-id mask (il02, 2026-12-12).

Unhealed probe: no trunk training, no int packaging. Question: does the exact hybrid head of head2.py stay within
+0.4% bits (Fig. 2a weighting) at >= 4x fewer head rows than the engine's present-id columns on v19?

Model: /data20/chandan.singh/runs/lp03_ft/kvw16_B/merged under its own QAT forward (14 layers, per-KV-head windows, token pairs
p4096_a1bg). Head rows = model.head_weight() = [embed (151,936 rows); pair out rows (4,096)] = NH = 156,032; rows 151,669..151,935
(marker / vocabulary padding) are never coded and belong to no cluster.

Present mask (mirrors gb_archive.py with pairs: present[Ev] = True over the archive's whole event stream, markers excluded;
the engine's head then runs over those P columns only, engine_intv3.set_pack). Per held-out set: the ids of the set's full
event stream (quality_diag segments, ev, 16,384 events per segment). Fixed clusters over all coded rows; each cluster's
members are masked to the present ids, empty clusters are dropped (C' clusters remain):
  q(c | h) = softmax over the C' non-empty clusters of z'_c; z_c = h W_c + b_c (+ log f_c(M) with --corr: the count-weighted
  share of the cluster's members that are present, w = training counts + 0.5; both sides know the bitmap, so still exact);
  for the K clusters with the largest z_c, z'_c = the EXACT log-sum-exp of their present members' logits.
  p(t | h) = q(c(t)) softmax over the present members of c(t). bits(t) - bits_full(t) = log P_c(t) - log q(c(t)), with
  bits_full the present-masked full head (the engine's current head).
  rows per token = C' + present members of the K exact clusters + present members of the target's cluster when it is outside them.

Data (CACHE = /data20/chandan.singh/runs/head2/v19, fp16 h = final RMSNorm output (model.hidden, as quality_diag / event_bits)):
  <set>_{h,y}: quality_diag's event segments at 16,384 events (agent, syslog: every segment; pairlogs, enwik8: MAXSEG evenly
               spread segments); <set>_present.i32: the set's present ids (whole set). Evaluation only.
  train_{h,y}: ROWS rows of v19's heal data cache (f227608b52fe6b2b.pkl, plain rows T = 24,704 tokens, packed with p4096_a1bg by
               pairs.make_rows, <= 16,384 events), every labelled event. Fitting only; fit mask = ids present in these labels.

  cache                     -> CACHE/*.npy, CACHE/meta.json
  fit MAP C K [MAP C K ...] -> results/head2_v19/<MAP>_C<C>_k<K>.json (eval with and without the corr bias; "wide": corr bias,
                               mask = set ids + training ids, ~71K columns as a ~1 GB archive)
  domain                    -> results/head2_v19/domain.json (train-split / pair-target / in-domain fit diagnostics, C8192 K256)
  table                     -> results/head2_v19/summary.json + printed table (Fig. 2a: geometric, 3/4 PairLogs + 1/4 enwik8)
Run: slurm_scripts/il02_head2.sbatch with SCRIPT=head2_v19.py.

Results (2026-12-12, results/head2_v19/summary.json; jobs 2678261 cache, 2678276 / 2678317-2678319 fits, 2678320 domain; 0.10 node-h):
  check: cached agent / syslog bf16 full-head bits = quality_diag kvw16_B ev16384 bits exactly.
  No point passes the bar (Fig. 2a <= +0.4% at >= 4x fewer rows). Best bits: km C4096 K1024 +2.13% Fig. 2a (agent +2.62, syslog
  +1.17) at 1.2-1.8x fewer rows than the set's own present columns (2.6x on the ~71K-column wide mask). km C16384 K512 (the v18
  point): +6.19%. The corr bias makes every point worse (+0.4 to +0.9 points). Smaller C with larger K is better at equal rows.
  Cause (domain): the fitted cluster scorer does not transfer. Fit on half the heal rows: +0.37% in sample, +1.55% on the other
  half, +4.3 to +6.7% on the held-out sets; fitting on other pairlogs / enwik8 segments cuts those sets to +1.5 to +2.5% but not
  agent / syslog. Pair targets carry <= 8% of the extra bits. The held-out sets here are small (11-69K present ids), so the
  per-set row reduction is below the 1 GB archive case; the wide mask estimates that case.
"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data/benchmarks")); sys.path.insert(0, str(Path(__file__).parent))
MODEL = "/data20/chandan.singh/runs/lp03_ft/kvw16_B/merged"
DCACHE = "/data20/chandan.singh/runs/lp03_ft/data_cache/f227608b52fe6b2b.pkl"  # v19's heal data cache (kvw16_B/log.jsonl)
CACHE = Path("/data20/chandan.singh/runs/head2/v19")
OUT = ROOT / "data/benchmarks/results/head2_v19"
NH, D, SEG, T, ROWS, MAXSEG = 156032, 1024, 16384, 24704, 128, 64
PAD0, PAD1 = 151669, 151936  # marker + padding rows: never coded
SETS = ("agent", "syslog", "pairlogs", "enwik8")
LN2 = math.log(2)
B = 4096


def coded_mask(dev):
    m = torch.ones(NH, dtype=torch.bool, device=dev); m[PAD0:PAD1] = False
    return m


# ---------------------------------------------------------------- cache
def cache():
    import pickle
    import quality_diag as QD
    from ilogs_research.finetune import pairs as PP
    from ilogs_research.finetune.splice import MARKER
    from ilogs_research.finetune.train import FileCorpus
    CACHE.mkdir(parents=True, exist_ok=True)
    model, tok, pd, spec, cfg, _ = QD.load_model(argparse.Namespace(model=MODEL, qat=None, master=None))
    eos = tok.eos_token_id
    Wb = model.head_weight()
    W = Wb.float()
    assert W.shape == (NH, D), W.shape
    np.save(CACHE / "head.f32.npy", W.cpu().numpy())
    meta = dict(model=MODEL, qat=spec, seg=SEG, sets={})

    def run(ids, pos, doc):
        ids_t, pos_t, doc_t = (torch.from_numpy(x)[None].cuda() for x in (ids, pos, doc))
        with torch.no_grad():
            return model.hidden(ids_t, pos_t, model.make_mask(doc_t, len(ids), pos_t))[0]

    for name in SETS:
        t0 = time.time()
        segs, nbytes = QD.segments(name, tok, SEG, "ev", pd)
        ev = np.concatenate(segs)
        present = np.unique(ev[ev != MARKER]).astype(np.int32)
        assert present.max() < NH and not ((present >= PAD0) & (present < PAD1)).any()
        pick = np.unique(np.linspace(0, len(segs) - 1, min(MAXSEG, len(segs)) if name in ("pairlogs", "enwik8") else len(segs)).round().astype(int))
        hs, ys = [], []
        bits_check = 0.0
        for i in pick:  # as quality_diag.bits_of: [EOS] first, position = event index, markers inputs only
            e = segs[i]; n = len(e)
            Tp = -(-(n + 1) // 128) * 128
            ids = np.full(Tp, eos, np.int64); ids[1:n + 1] = e
            doc = np.zeros(Tp, np.int32); doc[n + 1:] = 1
            h = run(ids, np.arange(Tp, dtype=np.int64), doc)[:n]
            ok = e != MARKER
            hs.append(h[torch.from_numpy(ok).cuda()].half().cpu()); ys.append(e[ok].astype(np.int32))
            with torch.no_grad():  # event_bits' rule (bf16 GEMM, full head) on this segment: the check against quality_diag
                hh = h[torch.from_numpy(ok).cuda()]; yy = torch.from_numpy(e[ok]).cuda()
                for c in range(0, len(yy), 4096):
                    lg = (hh[c:c + 4096] @ Wb.t()).float()
                    bits_check += float((torch.logsumexp(lg, -1) - lg.gather(1, yy[c:c + 4096, None])[:, 0]).double().sum()) / LN2
        h = torch.cat(hs).numpy(); y = np.concatenate(ys)
        np.save(CACHE / f"{name}_h.f16.npy", h); np.save(CACHE / f"{name}_y.i32.npy", y)
        np.save(CACHE / f"{name}_present.i32.npy", present)
        meta["sets"][name] = dict(positions=len(y), segments=len(pick), of_segments=len(segs), set_events=int((ev != MARKER).sum()),
                                  present=len(present), present_pairs=int((present >= PAD1).sum()), bytes=nbytes,
                                  bits_full_head_bf16=round(bits_check, 1), seconds=round(time.time() - t0))
        print(name, meta["sets"][name], flush=True)
    pdict = PP.PairDict(QD.DICT)
    c = pickle.loads(Path(DCACHE).read_bytes())
    corpus, units = FileCorpus(c["files"], c["counts"]), c["units"]
    allrows = [r for _, rs in c["batches"] for r in rs if int(units[r, 2].sum()) + len(r) <= T]
    rows = [allrows[i] for i in np.linspace(0, len(allrows) - 1, ROWS).round().astype(int)]  # spread over the cache
    hs, ys = [], []
    for r in rows:
        ids_s, pos, doc, lab, *_ = PP.make_rows(corpus, units, r, T, eos, pdict, max_events=SEG)
        h = run(ids_s, pos, doc)
        ok = (lab != -100) & (lab != MARKER)
        hs.append(h[torch.from_numpy(ok).cuda()].half().cpu()); ys.append(lab[ok].astype(np.int32))
    h = torch.cat(hs).numpy(); y = np.concatenate(ys)
    assert y.max() < NH and not ((y >= PAD0) & (y < PAD1)).any()
    np.save(CACHE / "train_h.f16.npy", h); np.save(CACHE / "train_y.i32.npy", y)
    meta["sets"]["train"] = dict(positions=len(y), rows=len(rows), cache=DCACHE, present=int(len(np.unique(y))), pairs=int((y >= PAD1).sum()))
    (CACHE / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print("train", meta["sets"]["train"], flush=True)


# ---------------------------------------------------------------- masked two-level head
class Data:
    def __init__(self, dev="cuda"):
        self.W = torch.from_numpy(np.load(CACHE / "head.f32.npy")).to(dev)
        self.sets, self.present = {}, {}
        for name in ("train",) + SETS:
            self.sets[name] = (torch.from_numpy(np.load(CACHE / f"{name}_h.f16.npy")).to(dev),
                               torch.from_numpy(np.load(CACHE / f"{name}_y.i32.npy").astype(np.int64)).to(dev))
        self.count = torch.bincount(self.sets["train"][1], minlength=NH).double()
        self.present["train"] = torch.nonzero(self.count > 0)[:, 0]
        for name in SETS:
            self.present[name] = torch.from_numpy(np.load(CACHE / f"{name}_present.i32.npy").astype(np.int64)).to(dev)
        self.meta = json.loads((CACHE / "meta.json").read_text())


class Mask:
    """One archive's present ids -> packed columns, compact non-empty clusters and their present sizes."""
    def __init__(self, d, cols, cmap, C):
        self.cols = cols
        cm = cmap[cols]
        assert (cm >= 0).all()
        self.uniq, self.cc = torch.unique(cm, return_inverse=True)  # C' non-empty clusters; packed column -> compact cluster
        self.C = len(self.uniq)
        self.size = torch.bincount(self.cc, minlength=self.C)
        self.inv = torch.full((NH,), -1, dtype=torch.long, device=cols.device); self.inv[cols] = torch.arange(len(cols), device=cols.device)
        self.Wp = d.W[cols].contiguous()
        w = d.count.float() + 0.5  # --corr: log of the count-weighted present share of each cluster
        tot = torch.zeros(C, device=cols.device).index_add_(0, cmap.clamp(min=0), torch.where(cmap >= 0, w, 0))
        self.logf = (torch.zeros(C, device=cols.device).index_add_(0, cm, w[cols]) / tot).log()[self.uniq]


def step(head, hb, yb, m, k, corr):
    """-> (lP [n, C'], lq [n, C'] log q, cy [n], lse full-masked, l_y, S)."""
    with torch.no_grad():
        l = hb.float() @ m.Wp.T
        lse = torch.logsumexp(l, 1, keepdim=True)
        P = torch.zeros(len(l), m.C, device=l.device).index_add_(1, m.cc, (l - lse).exp())
        lP = P.clamp(min=1e-30).log()
        yi = m.inv[yb]
        ly = l.gather(1, yi[:, None])[:, 0]
        cy = m.cc[yi]
    z = head(hb)[:, m.uniq] + (m.logf if corr else 0)
    S = None
    if k:
        S = z.detach().topk(k, 1).indices
        z = z.scatter(1, S, lP.gather(1, S) + lse)
    return lP, torch.log_softmax(z, 1), cy, lse[:, 0], ly, S


def fit_head(d, cmap, C, epochs=4, lr=3e-3, k=0, corr=True, log=None):
    import head2 as H2
    h, _ = d.sets["train"]
    m = Mask(d, d.present["train"], cmap, C)
    cd = cmap >= 0  # init on the coded rows only (head2.Head: count-weighted centroid, bias log size; singletons keep their row)
    head = H2.Head(d.W[cd], cmap[cd], C, 1, d.count.float()[cd] + 0.5)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    n = len(h); steps = epochs * (n // B)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    g = torch.Generator(device=h.device).manual_seed(0)
    for ep in range(epochs):
        perm = torch.randperm(n, device=h.device, generator=g)
        tot = 0.0
        for i in range(0, n - B + 1, B):
            idx = perm[i:i + B]
            lP, lq, *_ = step(head, h[idx], d.sets["train"][1][idx], m, k, corr)
            loss = (lP.exp() * (lP - lq)).sum(1).mean()  # KL(P || q), nats
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tot += loss.item()
        if log is not None:
            log.append(dict(epoch=ep, kl_bits=tot / (n // B) / LN2))
    return head


@torch.no_grad()
def evaluate(d, cmap, C, head, k, corr, wide=False):
    """wide: the mask is the set's present ids united with the training ids (~71K columns, the column count of a ~1 GB archive;
    the held-out sets are 6-35 MB, 11-69K present ids). Any superset of the coded ids is a valid mask, so this is still exact."""
    out = {}
    for name in SETS:
        h, y = d.sets[name]
        m = Mask(d, torch.unique(torch.cat([d.present[name], d.present["train"]])) if wide else d.present[name], cmap, C)
        full = extra = rows = 0.0
        hit = 0
        for i in range(0, len(h), B):
            lP, lq, cy, lse, ly, S = step(head, h[i:i + B], y[i:i + B], m, k, corr)
            full += float((lse - ly).double().sum())
            extra += float((lP.gather(1, cy[:, None]) - lq.gather(1, cy[:, None])).double().sum())
            inS = (S == cy[:, None]).any(1)
            hit += int(inS.sum())
            rows += float((m.size[S].sum(1) + torch.where(inS, 0, m.size[cy])).double().sum())
        n = len(y)
        out[name] = dict(positions=n, present_cols=len(m.cols), clusters_nonempty=m.C, bits_full_masked=full / LN2, extra_bits=extra / LN2,
                         pct=round(100 * extra / full, 4), rows_per_token=round(m.C + rows / n, 1), member_rows=round(rows / n, 1),
                         reduction=round(len(m.cols) / (m.C + rows / n), 3), target_in_S=round(hit / n, 4))
    pl, en = out["pairlogs"]["pct"] / 100, out["enwik8"]["pct"] / 100
    out["fig2a"] = dict(pct=round(100 * (math.exp(0.75 * math.log1p(pl) + 0.25 * math.log1p(en)) - 1), 4),
                        reduction=round(math.exp(0.75 * math.log(out["pairlogs"]["reduction"]) + 0.25 * math.log(out["enwik8"]["reduction"])), 3))
    return out


def base_map(d, kind, C):
    """cluster id per head row (-1: never coded). km: balanced spherical k-means of the coded rows; s<F>: the F most frequent
    training ids as singletons + k-means of the rest into C - F groups."""
    import head2 as H2
    coded = torch.nonzero(coded_mask(d.W.device))[:, 0]
    cmap = torch.full((NH,), -1, dtype=torch.long, device=d.W.device)
    if kind == "km":
        cmap[coded] = H2.balanced(d.W[coded], C)
        return cmap
    if kind[:1] == "s" and kind[1:].isdigit():
        ns = int(kind[1:])
        order = coded[torch.argsort(d.count[coded], descending=True, stable=True)]
        cmap[order[:ns]] = torch.arange(ns, device=d.W.device)
        cmap[order[ns:]] = ns + H2.balanced(d.W[order[ns:]], C - ns)
        return cmap
    raise ValueError(kind)


def fit(kind, C, k, epochs=4):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(0)
    d = Data()
    t0 = time.time()
    tag = f"{kind}_C{C}_k{k}"
    OUT.mkdir(parents=True, exist_ok=True); (CACHE / "maps").mkdir(exist_ok=True)
    mp = CACHE / "maps" / f"map_{kind}_C{C}.pt"
    if mp.exists():
        cmap = torch.load(mp).long().cuda()
    else:
        cmap = base_map(d, kind, C); torch.save(cmap.int().cpu(), mp)
    tk = time.time() - t0
    log = []
    head = fit_head(d, cmap, C, epochs, k=k, corr=True, log=log)
    res = dict(map=kind, C=C, k=k, NH=NH, epochs=epochs, train_positions=len(d.sets["train"][1]), train_present=len(d.present["train"]),
               train=log, kmeans_seconds=round(tk),
               eval_corr=evaluate(d, cmap, C, head, k, True), eval_nocorr=evaluate(d, cmap, C, head, k, False),
               eval_wide=evaluate(d, cmap, C, head, k, True, wide=True))
    res["seconds"] = round(time.time() - t0)
    torch.save(dict(cmap=cmap.int().cpu(), U=head.U.detach().cpu(), b=head.b.detach().cpu(), C=C, k=k), CACHE / "maps" / f"{tag}.pt")
    (OUT / f"{tag}.json").write_text(json.dumps(res, indent=1) + "\n")
    for e in ("eval_corr", "eval_nocorr", "eval_wide"):
        print(tag, e, {s: (v["pct"], v.get("rows_per_token"), v["reduction"]) for s, v in res[e].items()}, flush=True)
    print(tag, res["seconds"], "s", flush=True)


def domain():
    """Why the held-out loss is high (km C8192 K256, plain bias): (1) fit on half the heal rows, eval on the other half (train B)
    for three (epochs, lr); (2) the extra bits on pair targets; (3) fit on 64 + 64 OTHER pairlogs / enwik8 segments (not the
    evaluated ones; 2.1M events), alone and mixed 1:1 with heal rows. Diagnostic only: the eval corpora are never fitting data
    for a real head. Writes results/head2_v19/domain.json."""
    import head2 as H2, quality_diag as QD
    from ilogs_research.finetune.splice import MARKER
    torch.backends.cuda.matmul.allow_tf32 = False
    d = Data(); C, k = 8192, 256
    cmap = torch.load(CACHE / "maps" / f"map_km_C{C}.pt").long().cuda()
    res = {}

    def ev(head, hh, yy, mask, lim=None):
        m = Mask(d, mask, cmap, C); full = ex = exp_ = 0.0
        with torch.no_grad():
            for i in range(0, min(len(hh), lim or len(hh)), B):
                yb = yy[i:i + B]
                lP, lq, cy, lse, ly, S = step(head, hh[i:i + B], yb, m, k, False)
                e = lP.gather(1, cy[:, None])[:, 0] - lq.gather(1, cy[:, None])[:, 0]
                full += float((lse - ly).sum()); ex += float(e.sum()); exp_ += float(e[yb >= PAD1].sum())
        return dict(pct=round(100 * ex / full, 3), pair_share_of_extra=round(exp_ / ex, 3))

    def held(head):
        return {s: ev(head, *d.sets[s], d.present[s])["pct"] for s in SETS}
    tr = d.sets["train"]; n = len(tr[1]) // 2
    res["split"] = []
    for ep, lr in ((4, 3e-3), (1, 3e-3), (4, 3e-4)):
        d.sets["train"] = (tr[0][:n], tr[1][:n])
        head = fit_head(d, cmap, C, ep, lr=lr, k=k, corr=False)
        res["split"].append(dict(epochs=ep, lr=lr, in_sample=ev(head, tr[0][:n], tr[1][:n], d.present["train"], 400000)["pct"],
                                 train_B=ev(head, tr[0][n:], tr[1][n:], d.present["train"], 400000)["pct"], heldout=held(head)))
        print(res["split"][-1], flush=True)
    d.sets["train"] = tr
    z = torch.load(CACHE / "maps" / f"km_C{C}_k{k}.pt"); cd = cmap >= 0
    head = H2.Head(d.W[cd], cmap[cd], C, 1, d.count.float()[cd] + 0.5); head.U.data.copy_(z["U"]); head.b.data.copy_(z["b"])
    res["pair_targets"] = {s: ev(head, *d.sets[s], d.present[s]) for s in SETS}
    model, tok, pd, spec, cfg, _ = QD.load_model(argparse.Namespace(model=MODEL, qat=None, master=None)); eos = tok.eos_token_id
    hs, ys = [], []
    for name in ("pairlogs", "enwik8"):
        segs, _ = QD.segments(name, tok, SEG, "ev", pd)
        used = set(np.unique(np.linspace(0, len(segs) - 1, MAXSEG).round().astype(int)).tolist())
        for i in [i for i in range(len(segs)) if i not in used][::5][:64]:
            e = segs[i]; n_ = len(e); Tp = -(-(n_ + 1) // 128) * 128
            ids = np.full(Tp, eos, np.int64); ids[1:n_ + 1] = e; doc = np.zeros(Tp, np.int32); doc[n_ + 1:] = 1
            it, pt, dt = (torch.from_numpy(x)[None].cuda() for x in (ids, np.arange(Tp, dtype=np.int64), doc))
            with torch.no_grad():
                h = model.hidden(it, pt, model.make_mask(dt, Tp, pt))[0][:n_]
            hs.append(h[torch.from_numpy(e != MARKER).cuda()].half()); ys.append(torch.from_numpy(e[e != MARKER]).cuda())
    del model; torch.cuda.empty_cache()
    hD, yD = torch.cat(hs), torch.cat(ys).long()
    res["domain_positions"] = len(yD)
    idx = torch.randperm(len(tr[1]), device="cuda", generator=torch.Generator(device="cuda").manual_seed(0))[:len(yD)]
    for nm, (hh, yy) in (("mixed_1to1", (torch.cat([tr[0][idx], hD]), torch.cat([tr[1][idx], yD]))), ("domain_only", (hD, yD))):
        d.sets["train"] = (hh, yy); d.count = torch.bincount(yy, minlength=NH).double(); d.present["train"] = torch.nonzero(d.count > 0)[:, 0]
        res[nm] = held(fit_head(d, cmap, C, 4, k=k, corr=False))
        print(nm, res[nm], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "domain.json").write_text(json.dumps(res, indent=1) + "\n")


def table():
    meta = json.loads((CACHE / "meta.json").read_text())
    rows = []
    for f in sorted(OUT.glob("*_C*_k*.json")):
        r = json.loads(f.read_text())
        for e in ("eval_corr", "eval_nocorr", "eval_wide"):
            v = r[e]
            rows.append(dict(tag=f.stem, bias=dict(eval_corr="corr", eval_nocorr="plain", eval_wide="wide")[e], C=r["C"], K=r["k"], fig2a_pct=v["fig2a"]["pct"],
                             **{f"{s}_pct": v[s]["pct"] for s in SETS}, **{f"{s}_rows": v[s]["rows_per_token"] for s in SETS},
                             **{f"{s}_present": v[s]["present_cols"] for s in SETS}, **{f"{s}_x": v[s]["reduction"] for s in SETS},
                             fig2a_x=v["fig2a"]["reduction"], min_x=min(v[s]["reduction"] for s in SETS),
                             passes=v["fig2a"]["pct"] <= 0.4 and min(v[s]["reduction"] for s in SETS) >= 4))
    # check: the cached segments' bf16 full-head bits vs quality_diag kvw16_B ev16384 (agent, syslog: every segment)
    qd = ROOT / "data/benchmarks/results/quality_diag/score/kvw16_B"
    check = {s: dict(cache=meta["sets"][s]["bits_full_head_bf16"], quality_diag=json.loads((qd / f"{s}_ev16384.json").read_text())["bits"])
             for s in ("agent", "syslog") if meta["sets"][s]["segments"] == meta["sets"][s]["of_segments"]}
    (OUT / "summary.json").write_text(json.dumps(dict(bar="fig2a <= +0.4% bits at >= 4x fewer head rows than present columns (every set)",
                                                      cache=meta["sets"], check=check, rows=rows), indent=1) + "\n")
    print("check", check)
    print(f"{'tag':18s} {'bias':5s} {'fig2a%':>7s} " + " ".join(f"{s[:6]+'%':>8s}" for s in SETS) + " " + " ".join(f"{s[:6]+'_r':>8s}" for s in SETS) + "  min_x  pass")
    for x in rows:
        print(f"{x['tag']:18s} {x['bias']:5s} {x['fig2a_pct']:+7.3f} " + " ".join(f"{x[s + '_pct']:+8.3f}" for s in SETS) + " "
              + " ".join(f"{x[s + '_rows']:8.0f}" for s in SETS) + f"  {x['min_x']:5.2f}  {x['passes']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cache", "fit", "table", "domain"])
    ap.add_argument("args", nargs="*", help="fit: MAP C K [MAP C K ...]")
    ap.add_argument("--epochs", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "cache":
        cache()
    elif a.cmd == "table":
        table()
    elif a.cmd == "domain":
        domain()
    else:
        for i in range(0, len(a.args), 3):
            tag = f"{a.args[i]}_C{a.args[i + 1]}_k{a.args[i + 2]}"
            if (OUT / f"{tag}.json").exists():
                print("skip", tag); continue
            fit(a.args[i], int(a.args[i + 1]), int(a.args[i + 2]), a.epochs)
