"""v16 zip-time guard for per-archive norm gains (research/compress/ilogs_research/finetune/archive_gains.py), integer-exact.

Guard (ilogs-main proposal): hold back a strided slice of the chunk (not in the tune sample), score it with the untuned and
the tuned int model, keep the gains only if the slice improves (else write no gains). Variant: pick the lr in {2e-3, 4e-3}
with the best slice score (still off if neither improves the slice).

Per chunk (a list of held-out engine texts, see CHUNKS):
  units  = each file cut into line-aligned pieces of <= 128 KB (so small single-source chunks still split into many units),
           in name order;
  slice  = strided units, target min(1.5 MB, 10% of the chunk): stride k = round(total / target), offset k // 2;
  rest   = the other units; tune sample = gb_archive.tune_gains' rule on the rest (strided passes, k = total // 16 MB,
           then the first 16 MB, cut_texts); test = the rest units not in the tune sample (the cut unit is dropped).
           If the rest is <= 16 MB (the sample would take all of it) or the test is < 1 MB: ALT split, tune on rest[0::2]
           (same rule), test on rest[1::2]; recorded as split="alt".
  For lr in {2e-3, 4e-3}, 1 epoch, seed 0: tune, patch the int file, score slice and test with engine_intv3.IntV3Fast
  (bits = -log2((hi - lo) / 2^30) of the int CDF over the GB-dedup residual stream, marker fed and not coded), and the
  same for the untuned file. Slice and test are each their own stream (own GB parse).
Cost: GPU-seconds of the slice forwards (int engine, model already loaded) vs the tune seconds; model load time apart.
PYTHONPATH=<repo> python -P v16_guard_eval.py <out_dir> <chunk> [<chunk> ...]      (chunk names: CHUNKS keys)"""
import cProfile, json, os, sys, time, hashlib  # noqa: F401,E401  cProfile first: data/agent_logs has a profile.py
import numpy as np
import torch
from ilogs_research.finetune import qwen3  # noqa: F401  (before prepare)
from ilogs_research.finetune import archive_gains as AG
from ilogs_research.finetune.splice import MARKER
from ilogs.engine.intv2 import tiles_for
from ilogs.engine.intv3 import IntV3Fast

INT = "/data20/chandan.singh/models/ilogs-int-v3-v15b-l20h-full/model.safetensors"
HO = "/data20/chandan.singh/data/heldout_engine"
S, MB = 8192, 1 << 20
LRS = tuple(float(x) for x in os.environ.get("LRS", "2e-3,4e-3").split(","))  # env LRS adds arms; existing chunk JSONs are merged
PIECE = 128 * 1024
SAMPLE = 16_000_000  # gb_archive.tune_gains default
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)  # noqa: E731


def files_of(s):
    return sorted(f for f in os.listdir(f"{HO}/{s}") if f.endswith(".txt"))


def src_of(f):
    return f[5:-4]


SYS_SMALL = ("cowrie_honeypot", "logdx_ci", "otrf_security", "elastic_examples_logs")
AG_SMALL = ("toucan", "openhands_feedback", "researcharena", "distdebug", "yasha_cc", "tau2_results")
TINY = {"syslog": ("cowrie_honeypot", "logdx_ci"), "agent": ("researcharena", "distdebug", "yasha_cc", "tau2_results")}


def chunk_spec(name):
    """-> list of (set, file, cap_bytes or None); cap = per-source byte cap (files in order, last one cut)."""
    if name in ("syslog", "agent"):
        return [(name, f, None) for f in files_of(name)]
    if name.startswith("src:"):
        st, s = name[4:].split("/")
        return [(st, f, None) for f in files_of(st) if src_of(f) == s]
    if "_cap" in name and name.split("_")[0] in ("syslog", "agent", "both") and name.split("_cap")[0] in ("syslog", "agent", "both"):
        st, c = name.split("_cap")
        return [(s, f, int(c) * MB) for s in (("syslog", "agent") if st == "both" else (st,)) for f in files_of(s)]
    if name == "syslog_small":
        return [("syslog", f, None) for f in files_of("syslog") if src_of(f) in SYS_SMALL]
    if name == "syslog_small_cap1":
        return [("syslog", f, MB) for f in files_of("syslog") if src_of(f) in SYS_SMALL]
    if name == "agent_small":
        return [("agent", f, None) for f in files_of("agent") if src_of(f) in AG_SMALL]
    if name in ("tiny_syslog", "tiny_agent"):
        st = name[5:]
        return [(st, f, None) for f in files_of(st) if src_of(f) in TINY[st]]
    if name == "tiny_both":
        return [(st, f, None) for st in ("syslog", "agent") for f in files_of(st) if src_of(f) in TINY[st]]
    raise KeyError(name)


def load_chunk(name):
    """-> units: list of (label, text); label = set/source."""
    used, units = {}, []
    for st, f, cap in chunk_spec(name):
        lab = f"{st}/{src_of(f)}"
        t = open(f"{HO}/{st}/{f}", encoding="utf-8", errors="replace").read()
        if cap is not None:
            left = cap - used.get(lab, 0)
            if left <= 0:
                continue
            b = t.encode("utf-8")
            if len(b) > left:
                t = b[:left].decode("utf-8", errors="ignore")
            used[lab] = used.get(lab, 0) + len(t.encode("utf-8"))
        # line-aligned pieces of <= PIECE bytes
        cur, n = [], 0
        for ln in t.splitlines(keepends=True):
            lb = len(ln.encode("utf-8"))
            if cur and n + lb > PIECE:
                units.append((lab, "".join(cur))); cur, n = [], 0
            cur.append(ln); n += lb
        if cur:
            units.append((lab, "".join(cur)))
    return units


def nbytes(t):
    return len(t.encode("utf-8"))


def tune_pick(idx, sizes, sample=SAMPLE):
    """gb_archive.tune_gains' rule on the unit indices idx: strided passes, then the first `sample` bytes.
    -> (ordered indices, fully used indices set, cut index or None)."""
    tot = sum(sizes[i] for i in idx)
    order = list(idx)
    if tot > sample:
        k = max(1, int(tot // sample))
        order = [idx[j] for o in range(k) for j in range(o, len(idx), k)]
    left, full, cut = sample, [], None
    for i in order:
        if sizes[i] <= left:
            full.append(i); left -= sizes[i]
        else:
            if left > 0:
                cut = i
            break
    return order, full, cut


def split(units):
    sizes = [nbytes(t) for _, t in units]
    n, tot = len(units), sum(sizes)
    target = min(1.5 * MB, 0.1 * tot)
    k = max(2, round(tot / target))
    sl = list(range(k // 2, n, k))
    rest = [i for i in range(n) if i not in set(sl)]
    rest_b = sum(sizes[i] for i in rest)
    _, full, cut = tune_pick(rest, sizes)
    used = set(full) | ({cut} if cut is not None else set())
    test = [i for i in rest if i not in used]
    mode = "rule"
    if rest_b <= SAMPLE or sum(sizes[i] for i in test) < MB:
        mode = "alt"
        tr, test = rest[0::2], rest[1::2]
        _, full, cut = tune_pick(tr, sizes)
    tune_ord, _, _ = tune_pick(rest if mode == "rule" else rest[0::2], sizes)
    return dict(slice=sl, tune_order=tune_ord, tune_full=full, tune_cut=cut, test=test, mode=mode, stride=k, sizes=sizes)


def int_bits(m, segs, eos):
    """bits of the residual stream (segments) under a loaded IntV3Fast (as v16_gains_sweep.int_bits)."""
    tot = 0.0
    for seg in segs:
        n = len(seg)
        ids = torch.from_numpy(np.concatenate([[eos], seg])).cuda()
        X = torch.empty(n, 1024, dtype=torch.int64, device="cuda")
        for a in range(0, n, 2048):
            k = min(2048, n - a)
            rs, rp, tl_ = tiles_for([0], [a], [k], 16)
            X[a:a + k] = m.forward_rows(ids[a:a + k], rs, rp, tl_, 16)
        b = torch.zeros(n, dtype=torch.float64, device="cuda")
        y = ids[1:]
        ok = y != MARKER
        for a in range(0, n, 512):
            lg = m.head_logits(X[a:a + 512]).to(torch.int64)
            lo, hi = m.bounds(lg, torch.where(ok[a:a + 512], y[a:a + 512], 0))
            b[a:a + 512] = -(torch.log2((hi - lo).double()) - 30) * ok[a:a + 512]
        tot += float(b.sum())
    return tot


def score(path, streams, eos):
    torch.cuda.synchronize(); t = time.time()
    m = IntV3Fast(path, 1, S + 8)
    torch.cuda.synchronize(); load = time.time() - t
    out = dict(load_seconds=round(load, 2))
    for k, segs in streams.items():
        torch.cuda.synchronize(); t = time.time()
        out[k] = int_bits(m, segs, eos)
        torch.cuda.synchronize(); out[k + "_seconds"] = round(time.time() - t, 2)
    del m; torch.cuda.empty_cache()
    return out


def run_chunk(tn, name, out_dir, tmp):
    units = load_chunk(name)
    sp = split(units)
    sizes = sp["sizes"]
    texts = [t for _, t in units]
    labs = [lab for lab, _ in units]
    tune_src = [texts[i] for i in sp["tune_order"]]
    streams, info = {}, {}
    for part in ("slice", "test"):
        st, b, inf = AG.stream_of_texts(tn.tok, [texts[i] for i in sp[part]], S)
        streams[part] = AG.segments(st, S)
        info[part] = dict(units=len(sp[part]), bytes=b, segments=len(streams[part]), **inf,
                          sources=sorted({labs[i] for i in sp[part]}))
    tb = sum(sizes[i] for i in sp["tune_full"]) + (min(SAMPLE - sum(sizes[i] for i in sp["tune_full"]), sizes[sp["tune_cut"]]) if sp["tune_cut"] is not None else 0)
    src_bytes = {}
    for lab, s in zip(labs, sizes):
        src_bytes[lab] = src_bytes.get(lab, 0) + s
    res = dict(chunk=name, bytes=sum(sizes), units=len(units), sources=src_bytes, split=sp["mode"], slice_stride=sp["stride"],
               slice=info["slice"], test=info["test"], tune=dict(units=len(sp["tune_full"]) + (sp["tune_cut"] is not None), bytes=tb),
               units_sha256=hashlib.sha256("".join(texts).encode()).hexdigest()[:16], lrs={})
    assert not (set(sp["slice"]) & set(sp["test"])) and not (set(sp["slice"]) & set(sp["tune_full"]))
    log(name, dict(bytes=res["bytes"], split=res["split"], slice_MB=round(info["slice"]["bytes"] / MB, 3),
                   tune_MB=round(tb / MB, 3), test_MB=round(info["test"]["bytes"] / MB, 3)))
    outp = f"{out_dir}/{name.replace('/', '__').replace(':', '_')}.json"
    if os.path.exists(outp):  # merge: keep earlier lr arms (same units and split, checked by hash)
        old = json.load(open(outp))
        assert old["units_sha256"] == res["units_sha256"] and old["slice"]["bytes"] == info["slice"]["bytes"], name
        res["lrs"] = old["lrs"]
    base = score(INT, streams, tn.eos)
    if os.path.exists(outp):
        assert abs(base["slice"] - old["untuned"]["slice"]) < 1e-6 * base["slice"], name
    res["untuned"] = base
    for lr in LRS:
        d, ti = tn.tune(tune_src, sample_bytes=SAMPLE, epochs=1, lr=lr)
        p = f"{tmp}/{name.replace('/', '_').replace(':', '_')}_{lr}.safetensors"
        AG.save_int(AG.apply(tn.tensors, d), AG.load_int(INT)[1], p)
        sc = score(p, streams, tn.eos)
        os.remove(p)
        r = dict(tune_seconds=ti["tune_seconds"], sample_bytes=ti["sample_bytes"], sample_tokens=ti["sample_tokens"],
                 delta_sha256=hashlib.sha256(AG.serialize(d)).hexdigest()[:16], **sc,
                 slice_pct=round(100 * (sc["slice"] / base["slice"] - 1), 4), test_pct=round(100 * (sc["test"] / base["test"] - 1), 4))
        res["lrs"][str(lr)] = r
        log(name, lr, {k: r[k] for k in ("slice_pct", "test_pct", "tune_seconds", "slice_seconds", "test_seconds")})
    json.dump(res, open(outp, "w"), indent=1)
    return res


if __name__ == "__main__":
    out_dir, names = sys.argv[1], sys.argv[2:]
    os.makedirs(out_dir, exist_ok=True)
    tmp = f"/data20/chandan.singh/runs/v16_gains/guard_tmp_{os.environ.get('SLURM_JOB_ID', 'x')}"
    os.makedirs(tmp, exist_ok=True)
    tn = AG.Tuner(INT)
    for nm in names:
        run_chunk(tn, nm, out_dir, tmp)
    os.rmdir(tmp)
