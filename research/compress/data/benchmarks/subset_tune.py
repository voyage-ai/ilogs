"""Which parameter subset is the best per-archive adapter? Screens candidates against the v16+ norm-gain tuning
(research/compress/ilogs_research/finetune/archive_gains.py, read-only) on the same 16 MB sample and the same held-out guard, all scored int-exact.

Setup (as gb_archive_bench.py with GB_GSPLIT=1 and the version's gains): x = gb_header_probe.docs(SET, 64 MB); the tune half
x[0::2] is strided as gb_archive.tune_gains does and cut to 16 MB -> GB residual stream with markers -> token-pair events
(the int file's dictionary) -> 8192-event segments; 10% of the segments, evenly spaced, are the held-out guard (as Tuner).
A disjoint test (TEST_MB of the other half x[1::2]) is scored too.

Candidates (each scored int-exact with engine_intv3.IntV3Fast, the archive's integers):
  gains        Tuner.tune as the version runs it (81 RMSNorm gain vectors, Adam lr 1.2e-2, 1 epoch)
  gains@4e-3   the same at lr 4e-3 (the channel scales' lr)
  bias         a per-column logit bias (Q.10 nats, int add to the head's int32 logits before the CDF), fitted on the int
               engine's own logits of the train segments (cached final residuals, no backprop): iterative proportional
               fitting b += log((c + a) / (E + a)) (c = counts, E = expected counts under softmax(l / 1024 + b)), then
               rounded to a step of BSTEP Q.10 units (a = 4, 4 iterations: smoke grid, job 2677928). bias_seen: only columns seen in the train segments
  sc_*         per-output-channel scales s of the linear groups (qkv, o, gate_up, down), tuned like the gains (float QAT
               forward with y * s on each group's output, same loop and lr) and folded exactly into the int file's per-column
               requant multipliers: k = round((s - 1) 2^10) int16, m' = (m (2^10 + k) + 2^9) >> 10, if m' > 32703 then
               m' = (m' + 1) >> 1, sh' = sh - 1 (pure integer rule a decoder can apply at load, like the G deltas)
               sc_all, sc_attn (qkv + o), sc_mlp (gate_up + down), sc_last4 (last 4 layers, all groups)
  gains+bias   bias fitted on the gains-tuned int model's logits
  gains+sc     gains and all channel scales tuned jointly
Run: .venv/bin/python data/benchmarks/subset_tune.py SET [--smoke] -> data/benchmarks/results/subset_tune/SET.json
Env: SUBTUNE_VERSION (ilogs-gpu-v18.11-short-window-model), SUBTUNE_CANDS (comma list), TEST_MB (4)."""
import json
import lzma
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as GP  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs_research.finetune import archive_gains as AG  # noqa: E402

if sys.argv[1] == "--table":  # summary of the result files: held-out / test % vs untuned and vs gains, tune s, header KB, net @ 1 GB
    od = ROOT / "data/benchmarks/results/subset_tune"
    rows = []
    for f in sorted(od.glob("*.json")):
        if f.stem.endswith("_smoke") and "--smoke" not in sys.argv:
            continue
        r = json.loads(f.read_text()); g = r["cands"].get("gains", {})
        for n, c in r["cands"].items():
            vg = lambda k: c[k] - g[k] if g else float("nan")  # noqa: E731  (pct points vs the gains arm)
            rows.append(f"| {r['set']} | {n} | {c['heldout_pct']:+.2f} | {vg('heldout_pct'):+.2f} | {c['test_pct']:+.2f} | {vg('test_pct'):+.2f} | "
                        f"{c['tune_s']:.0f} | {c['header_bytes'] / 1000:.1f} | {c['net_1gb_pct']:+.2f} | {c['net_1gb_test_pct']:+.2f} |")
    print("| set | candidate | held % | vs gains (pt) | test % | vs gains (pt) | tune s | header KB | net@1GB held % | net@1GB test % |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    print("\n".join(rows))
    sys.exit()
SET = sys.argv[1]
SMOKE = "--smoke" in sys.argv
VER = os.environ.get("SUBTUNE_VERSION", "ilogs-gpu-v18.11-short-window-model")
V = versions.VERSIONS[VER]
GA = V["archive"]["gains"]
S, MB, SAMPLE = 8192, 64, int(GA["sample_bytes"])
TEST_MB = float(os.environ.get("TEST_MB", "4"))
BIAS_A, BIAS_IT = float(os.environ.get("BIAS_A", "4")), int(os.environ.get("BIAS_IT", "4"))
BSTEP = int(os.environ.get("BSTEP", "16"))  # bias step in Q.10 units (16 = 1/64 nat)
OUT = ROOT / "data/benchmarks/results/subset_tune"; OUT.mkdir(parents=True, exist_ok=True)
TMP = os.environ.get("SUBTUNE_TMP") or tempfile.gettempdir()
DEFAULT = "gains,gains@4e-3,bias,bias_seen,sc_all,sc_attn,sc_mlp,sc_last4,gains+bias,gains+sc"
CANDS = os.environ.get("SUBTUNE_CANDS", "gains,bias,sc_all" if SMOKE else DEFAULT).split(",")
MARKER, BASE_PAIR = 151669, 151936
R = {"set": SET, "version": VER, "job": os.environ.get("SLURM_JOB_ID"), "smoke": SMOKE, "S": S, "mb": MB, "sample_bytes": SAMPLE,
     "test_mb": TEST_MB, "bias_step": BSTEP, "cands": {}, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
OUTF = OUT / (f"{SET}_smoke.json" if SMOKE else f"{SET}.json")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def save():
    OUTF.write_text(json.dumps(R, indent=1))


def sync():
    torch.cuda.synchronize()


# ------------------------------------------------------------------ data (gb_archive_bench GB_GSPLIT=1 + tune_gains' stride)
x = [d.decode("utf-8", "replace") for d in GP.docs(SET, MB << 20)]
xtune, xtest = x[0::2], x[1::2]
nb = [len(t.encode()) for t in xtune]
src = xtune
if sum(nb) > SAMPLE:
    k = max(1, int(sum(nb) // SAMPLE))
    src = [xtune[i] for o in range(k) for i in range(o, len(xtune), k)]
log(f"{SET}: {len(x)} texts, {sum(len(t.encode()) for t in x) / 2**20:.1f} MB")

T = AG.Tuner(V["coder"]["int_model"])  # head windows from the int file's meta, as the coder
assert T.pair_opt, "expected a pair file"
st, sbytes, sinfo = T.stream(AG.cut_texts(src, SAMPLE), S)
allsegs, T.pairs = AG.pair_segments(st, S, T.pair_opt, T.meta, sinfo.pop("text_starts"))
T._float_pairs(T.pairs, T.pair_opt.get("rule", "file"))
segs, held = AG.split_segments(allsegs, 0.1, "spread")
ev = sum(len(s_) for s_ in allsegs)
TB = int(TEST_MB * 2**20)
kt = max(1, sum(len(t.encode()) for t in xtest) // TB)  # the test spread over the other half too (strided passes, as the sample)
xtest_s = [xtest[i] for o in range(kt) for i in range(o, len(xtest), kt)]
tst, _, tinfo = T.stream(AG.cut_texts(xtest_s, TB), S)
tsegs, _ = AG.pair_segments(tst, S, T.pair_opt, T.meta, tinfo.pop("text_starts"))
R.update(sample_bytes_real=sbytes, sample_tokens=int(len(st)), sample_events=ev, train_segments=len(segs), heldout_segments=len(held),
         heldout_events=int(sum(len(s_) for s_ in held)), test_tokens=int(len(tst)), test_events=int(sum(len(s_) for s_ in tsegs)),
         tokens_per_byte=len(st) / sbytes)
R["heldout_tokens"] = int(round(R["heldout_events"] * len(st) / ev))
R["test_tokens_scaled"] = int(len(tst))
log(f"sample {sbytes / 1e6:.1f} MB, {len(st)} tokens, {ev} events, {len(segs)}+{len(held)} segments; test {len(tst)} tokens")


# ------------------------------------------------------------------ int-exact scoring
def engine(tensors):
    fd, path = tempfile.mkstemp(suffix=".safetensors", dir=TMP); os.close(fd)
    try:
        AG.save_int(tensors, T.raw_meta, path)
        m = T._fast(path, S)
    finally:
        os.remove(path)
    T._pair_engine(m)
    return m


def run(m, sgs, bias=None, keep=False):
    """Int-exact bits of segments sgs under engine m (as Tuner._bits), the logit bias (int64 [VL] Q.10) added to the head's
    logits before the CDF. keep: also return the final residuals (int32 [n, 1024]) and packed target columns (-1 = marker)."""
    from ilogs.engine.intv2 import tiles_for
    from ilogs.engine.intv2_ref import IntV2
    n_all = sum(len(s_) for s_ in sgs)
    Xs = torch.empty(n_all, 1024, dtype=torch.int32, device="cuda") if keep else None
    Ys = torch.empty(n_all, dtype=torch.int64, device="cuda") if keep else None
    tot, o = 0.0, 0
    with torch.no_grad():
        for seg in sgs:
            n = len(seg)
            ids = torch.from_numpy(np.concatenate([[T.eos], seg])).cuda()
            X = torch.empty(n, 1024, dtype=torch.int64, device="cuda")
            for a in range(0, n, 2048):
                k = min(2048, n - a)
                rs, rp, tl_ = tiles_for([0], [a], [k], 16)
                X[a:a + k] = m.forward_rows(ids[a:a + k], rs, rp, tl_, 16)
            y = ids[1:]
            ok = y != MARKER
            t = torch.where(ok, y, 0)
            t = torch.where(t >= BASE_PAIR, m._pair_base[0] + t - BASE_PAIR, t)
            if keep:
                Xs[o:o + n] = X.clamp(-(2**31 - 1), 2**31 - 1).to(torch.int32)
                Ys[o:o + n] = torch.where(ok, t, -1)
            b = torch.zeros(n, dtype=torch.float64, device="cuda")
            for a in range(0, n, 512):
                lg = m.head_logits(X[a:a + 512]).to(torch.int64)
                if bias is not None:
                    lg = (lg + bias).clamp(-(1 << 30), 1 << 30)
                lo, hi = IntV2.bounds(m, lg, t[a:a + 512])
                b[a:a + 512] = -(torch.log2((hi - lo).double()) - 30) * ok[a:a + 512]
            tot += float(b.sum()); o += n
    return (tot, Xs, Ys) if keep else tot


def bits_of_bias(m, X, Y, bias):
    """Int-exact bits of cached residual rows X / targets Y with bias (same integers as run(..., bias))."""
    from ilogs.engine.intv2_ref import IntV2
    tot = 0.0
    with torch.no_grad():
        for a in range(0, len(X), 512):
            lg = m.head_logits(X[a:a + 512]).to(torch.int64)
            if bias is not None:
                lg = (lg + bias).clamp(-(1 << 30), 1 << 30)
            y = Y[a:a + 512]; ok = y >= 0
            lo, hi = IntV2.bounds(m, lg, y.clamp(min=0))
            tot += float((-(torch.log2((hi - lo).double()) - 30) * ok).sum())
    return tot


# ------------------------------------------------------------------ logit bias (no backprop: cached int logits)
def fit_bias(m, X, Y, a=1.0, iters=4, seen_only=False, clampn=8.0, R_=4096, snaps=None):
    """IPF on the engine's int logits of the train rows: b (float64, nats) with sum_rows softmax(l / 1024 + b) ~ counts.
    Returns float64 nats per packed column (fixed chunk order: deterministic); snaps: {iteration: b} at those iterations."""
    out = {}
    VL = m.VL
    ok = Y >= 0
    c = torch.bincount(Y[ok], minlength=VL).double()
    b = torch.zeros(VL, dtype=torch.float64, device="cuda")
    with torch.no_grad():
        for _ in range(iters):
            E = torch.zeros(VL, dtype=torch.float64, device="cuda")
            bf = b.float()
            for s0 in range(0, len(X), R_):
                lg = m.head_logits(X[s0:s0 + R_]).float().mul_(1 / 1024).add_(bf)
                p = torch.softmax(lg, -1)
                p = p[ok[s0:s0 + R_]]
                E += p.sum(0, dtype=torch.float64)
                del lg, p
            step = torch.log((c + a) / (E + a))
            if seen_only:
                step = torch.where(c > 0, step, torch.zeros_like(step))
            b = (b + step).clamp(-clampn, clampn)
            if snaps and _ + 1 in snaps:
                out[_ + 1] = b.clone()
    return out if snaps else b


def bias_int(b, step=BSTEP):
    q = torch.round(b * 1024 / step).to(torch.int64)
    return q * step, q


def pack_ints(arrs):
    """Header bytes: each int array as int8 (if it fits) or int16, LZMA (raw LZMA2 9e, as archive_gains.serialize)."""
    body = bytearray()
    for v in arrs:
        v = np.asarray(v, np.int64).reshape(-1)
        a = int(np.abs(v).max(initial=0))
        body += bytes([0 if a <= 127 else 1]) + v.astype("i1" if a <= 127 else "<i2").tobytes()
    return len(lzma.compress(bytes(body), format=lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME}])) + 4


# ------------------------------------------------------------------ channel scales (float QAT tuning, exact fold into .m / .sh)
GROUPS = (("qkv", "qkv"), ("o", "o"), ("gate_up", "gu"), ("down", "down"))
_hooks, SC = [], {}


def install_scales():
    for i, layer in enumerate(T.m.layers):
        for fn, iname in GROUPS:
            mod = getattr(layer, fn)
            p = torch.nn.Parameter(torch.ones(mod.weight.shape[0], device="cuda"))
            SC[f"l{i}.{iname}"] = p
            _hooks.append(mod.register_forward_hook(lambda _m, _i, y, p=p: y * p.to(y.dtype)))


def sc_names(kind):
    L = len(T.m.layers)
    if kind == "sc_all" or kind == "gains+sc":
        return [f"l{i}.{g}" for i in range(L) for _, g in GROUPS]
    if kind == "sc_attn":
        return [f"l{i}.{g}" for i in range(L) for g in ("qkv", "o")]
    if kind == "sc_mlp":
        return [f"l{i}.{g}" for i in range(L) for g in ("gu", "down")]
    if kind == "sc_last4":
        return [f"l{i}.{g}" for i in range(L - 4, L) for _, g in GROUPS]
    raise ValueError(kind)


def fold_scales(tensors, ks):
    """k int16 per column -> patched .m / .sh (the integer rule in the docstring)."""
    out = dict(tensors)
    for n, k in ks.items():
        m0, sh0 = tensors[n + ".m"].to(torch.int64), tensors[n + ".sh"].to(torch.int64)
        k = torch.as_tensor(k, dtype=torch.int64)
        m1 = (m0 * (1024 + k) + 512) >> 10
        big = m1 > 32703
        out[n + ".m"] = torch.where(big, (m1 + 1) >> 1, m1).to(tensors[n + ".m"].dtype)
        out[n + ".sh"] = torch.where(big, sh0 - 1, sh0).to(tensors[n + ".sh"].dtype)
        assert int(out[n + ".m"].min()) >= 1
    return out


def train(params, lr, seed=0, warmup=20):
    """Tuner.tune's loop (Adam (0.9, 0.99), warmup 20, cosine to 0.1, clip 1, 1 epoch, seeded order) over params."""
    Q, m = T.Q, T.m
    torch.manual_seed(seed)
    opt = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.99))
    total = max(1, len(segs))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s_: min(1, (s_ + 1) / warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s_ / total)))))
    rng = np.random.default_rng(seed)
    sync(); t0 = time.time(); tot = n = 0.0
    for i in rng.permutation(len(segs)):
        ids, pos, doc, lab = AG._rows(segs[i], T.eos, S, T.dev)
        h = m.hidden(ids, pos, m.make_mask(doc, ids.shape[1], pos))
        cnt = int((lab >= 0).sum())
        loss = Q.fused_ce(h, m.head_weight(), lab) / cnt
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        tot += float(loss) * cnt; n += cnt
    sync()
    return time.time() - t0, tot / max(n, 1) / math.log(2)


def gains_params(on):
    T.reset()
    for p in T.params:
        p.requires_grad_(on)
    return T.params if on else []


def gains_deltas():
    tuned = {n: mod.weight.detach().to(torch.bfloat16).to(torch.float64).cpu() for n, mod in T.mods.items()}
    return AG.deltas_of(AG.quantize(tuned, T.base), T.tensors)


# ------------------------------------------------------------------ run
def net_pct(b0, b1, hdr, tok_eval, tokens):
    """net_gain_pct-style: held-out bits per stream token scaled to `tokens`, header added."""
    return round(100 * ((b1 - b0) / tok_eval * tokens + 8 * hdr) / (b0 / tok_eval * tokens), 4)


GB_TOKENS = R["tokens_per_byte"] * 1e9  # stream tokens of a 1 GB archive at the sample's rate (16 MB-scale dedup; flagged)
sync(); t0 = time.time()
m0 = engine(T.tensors)
base_held = run(m0, held)
base_test = run(m0, tsegs)
R["base"] = dict(heldout_bits=base_held, test_bits=base_test, heldout_bpt=base_held / R["heldout_tokens"], test_bpt=base_test / len(tst),
                 seconds=round(time.time() - t0, 1))
log(f"base held {base_held:.0f} bits ({base_held / R['heldout_tokens']:.4f}/tok), test {base_test:.0f} ({base_test / len(tst):.4f}/tok)")
save()
cache = {}


def record(name, held_bits, test_bits, hdr, tune_s, extra=None):
    r = dict(heldout_bits=held_bits, test_bits=test_bits, heldout_pct=round(100 * (held_bits - base_held) / base_held, 4),
             test_pct=round(100 * (test_bits - base_test) / base_test, 4), header_bytes=hdr, tune_s=round(tune_s, 1),
             net_1gb_pct=net_pct(base_held, held_bits, hdr, R["heldout_tokens"], GB_TOKENS),
             net_1gb_test_pct=net_pct(base_test, test_bits, hdr, len(tst), GB_TOKENS), int_exact=True, **(extra or {}))
    R["cands"][name] = r
    log(f"{name}: held {r['heldout_pct']:+.3f}%  test {r['test_pct']:+.3f}%  hdr {hdr} B  tune {tune_s:.0f}s  net@1GB {r['net_1gb_pct']:+.3f}%")
    save()


def do_bias(name, m, base_tensors_note, seen_only=False, grid=False, prior_s=0.0, gd=None):
    sync(); t0 = time.time()
    if "X" not in cache.get(base_tensors_note, {}):
        _, X, Y = run(m, segs, keep=True)
        cache[base_tensors_note] = dict(X=X, Y=Y)
    X, Y = cache[base_tensors_note]["X"], cache[base_tensors_note]["Y"]
    sync(); t_x = time.time() - t0
    t1 = time.time()
    b = fit_bias(m, X, Y, a=BIAS_A, iters=BIAS_IT, seen_only=seen_only)
    sync(); t_fit = time.time() - t1
    bi, q = bias_int(b)
    hb = run(m, held, bias=bi)
    tb = run(m, tsegs, bias=bi)
    hdr = pack_ints([q.cpu().numpy()]) + (len(AG.serialize(gd)) if gd else 0)
    ex = dict(cache_s=round(t_x, 1), fit_s=round(t_fit, 1), nonzero=int((q != 0).sum()), columns=int(m.VL),
              bias_absmax_nats=round(float(b.abs().max()), 3), fp64_fit=True)
    if grid:  # a small sweep of the fit's settings on the held-out guard (selection on held-out; informational)
        _, Xh, Yh = run(m, held, keep=True)
        g = []
        for a in (0.25, 1.0, 4.0):
            for so in (False, True):
                for it, bsn in fit_bias(m, X, Y, a=a, iters=8, seen_only=so, snaps=(1, 2, 4, 8)).items():
                    bb, qq = bias_int(bsn)
                    hb_ = bits_of_bias(m, Xh, Yh, bb)
                    g.append(dict(a=a, iters=it, seen_only=so, heldout_pct=round(100 * (hb_ - base_held) / base_held, 4), header_bytes=pack_ints([qq.cpu().numpy()])))
                    log("bias grid", g[-1])
        for st_ in (4, 64, 256):
            bb, qq = bias_int(b, st_)
            hb_ = bits_of_bias(m, Xh, Yh, bb)
            g.append(dict(a=1.0, iters=4, step=st_, heldout_pct=round(100 * (hb_ - base_held) / base_held, 4), header_bytes=pack_ints([qq.cpu().numpy()])))
            log("bias step", g[-1])
        ex["grid"] = g
        del Xh, Yh
    record(name, hb, tb, hdr, prior_s + t_x + t_fit, ex)


for cand in CANDS:
    torch.cuda.empty_cache()
    if cand == "gains" or cand.startswith("gains@"):  # gains@LR: the same at another lr
        glr = float(cand.split("@")[1]) if "@" in cand else GA["lr"]
        sync(); t0 = time.time()
        d, info = T.tune(AG.cut_texts(src, SAMPLE), sample_bytes=SAMPLE, epochs=1, lr=glr, seed=0, S=S)  # the version's call
        ts = time.time() - t0
        mg = engine(AG.apply(T.tensors, d))
        record(cand, run(mg, held), run(mg, tsegs), info["header_bytes"], info["tune_seconds"],
               dict(tuner_heldout_gain_pct=info["heldout_gain_pct"], tuner_header_bytes=info["header_bytes"], tuner_net_1gb_pct=AG.net_gain_pct(info, GB_TOKENS),
                    call_s=round(ts, 1), values=sum(int(v.numel()) for v in T.base.values())))
        if cand == "gains":
            cache["gains_d"] = d
        del mg
    elif cand in ("bias", "bias_seen"):
        do_bias(cand, m0, "base", seen_only=cand == "bias_seen", grid=SMOKE and cand == "bias")
    elif cand == "gains+bias":
        d = cache.get("gains_d")
        if d is None:
            continue
        mg = engine(AG.apply(T.tensors, d))
        do_bias(cand, mg, "gains", prior_s=R["cands"]["gains"]["tune_s"], gd=d)
        cache.pop("gains", None); del mg
    elif cand.startswith("sc_") or cand == "gains+sc":
        if not SC:
            install_scales()
        names = sc_names(cand)
        lr = float(os.environ.get("SC_LR", "4e-3"))  # smoke (job 2677928): 1.2e-2 overfits (test +2.2% vs -0.1% at 4e-3, same held-out)
        for lr_ in ([lr, lr / 3] if SMOKE and cand == "sc_all" else [lr]):
            with torch.no_grad():
                for p in SC.values():
                    p.fill_(1.0); p.requires_grad_(False)
            ps = [SC[n] for n in names]
            for p in ps:
                p.requires_grad_(True)
            ps = ps + gains_params(cand == "gains+sc")
            sec, tb_float = train(ps, lr_)
            ks = {n: torch.round((SC[n].detach().double().cpu() - 1) * 1024).clamp(-512, 1023).to(torch.int64) for n in names}
            tensors = fold_scales(T.tensors, ks)
            hdr = pack_ints([ks[n].numpy() for n in names])
            if cand == "gains+sc":
                gd = gains_deltas(); tensors = AG.apply(tensors, gd); hdr += len(AG.serialize(gd))
            gains_params(False)
            ms = engine(tensors)
            nm = cand if lr_ == lr else f"{cand}@lr{lr_:.1e}"
            record(nm, run(ms, held), run(ms, tsegs), hdr, sec,
                   dict(values=int(sum(SC[n].numel() for n in names)), lr=lr_, train_bits_per_token_float=round(tb_float, 4),
                        k_absmax=int(max(int(k.abs().max()) for k in ks.values())), k_clipped=int(sum(int(((k == -512) | (k == 1023)).sum()) for k in ks.values())),
                        scale_absdev_mean=round(float(np.mean([float((SC[n].detach() - 1).abs().mean()) for n in names])), 5)))
            del ms
        with torch.no_grad():
            for p in SC.values():
                p.fill_(1.0); p.requires_grad_(False)
R["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
R["max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
save()
log("done", OUTF)
