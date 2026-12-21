"""v16 per-archive norm gains, integer-exact (research/compress/ilogs_research/finetune/archive_gains.py): tune the 47,104 RMSNorm gains of v15b on
the first N MB of the tune half of a held-out engine set (probe D's split: files in name order, "tune" = the first files
up to half the bytes, "test" = the rest), round them into the int-v3 file's G tensors (base scales), and score the test
half with the INT model (engine_intv3.IntV3Fast, the integers of intv3_ref.IntV3; checked against the reference on the
first test segment of the first arm). bits = -log2((hi - lo) / 2^30) of the int CDF over the GB-dedup residual tokens of
the test half (marker fed, not coded; copies not charged), bpb = bits / bytes of the test half.
Per arm: bpb change vs the untuned int file, header bytes (int deltas, serialize: int8 when lossless else int16, LZMA),
a lossy int8 variant (coarsen: per-tensor power-of-two step) and its bpb, tuning GPU-seconds per sample MB, by-source %.
PYTHONPATH=<repo> python -P v16_gains_sweep.py <set> <out.json> <MB:epochs> [<MB:epochs> ...]     (MB "all" = the tune half)"""
import cProfile, json, math, os, sys, time, hashlib  # cProfile first (as probe D): a later import shadows "profile" otherwise
import numpy as np
import torch
from ilogs_research.finetune import archive_gains as AG
from ilogs_research.finetune.splice import MARKER
from ilogs.engine.intv2 import tiles_for
from ilogs.engine.intv3 import IntV3Fast
from ilogs.engine.intv3_ref import IntV3

name, out = sys.argv[1:3]
arms = [a.split(":") for a in sys.argv[3:]]
INT = "/data20/chandan.singh/models/ilogs-int-v3-v15b-l20h-full/model.safetensors"
ROOT = f"/data20/chandan.singh/data/heldout_engine/{name}"
TMP = f"/data20/chandan.singh/runs/v16_gains/tmp_{os.environ.get('SLURM_JOB_ID', 'x')}"
os.makedirs(TMP, exist_ok=True)
S, MB = 8192, 1 << 20
files = sorted(f for f in os.listdir(ROOT) if f.endswith(".txt"))
sizes = [os.path.getsize(f"{ROOT}/{f}") for f in files]
SPLIT = os.environ.get("SPLIT", "half")  # half: probe D's split; alt: alternate files (tune and test share sources), as GB_GSPLIT=1
if SPLIT == "alt":
    halves = dict(tune=files[0::2], test=files[1::2])
else:
    cut = int(np.searchsorted(np.cumsum(sizes), sum(sizes) / 2)) + 1
    halves = dict(tune=files[:cut], test=files[cut:])
read = lambda fs: [open(f"{ROOT}/{f}", encoding="utf-8", errors="replace").read() for f in fs]  # noqa: E731
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)  # noqa: E731

tn = AG.Tuner(INT)
tensors, meta = tn.tensors, AG.load_int(INT)[1]
tune_texts = read(halves["tune"])
tune_bytes = sum(len(t.encode("utf-8")) for t in tune_texts)
st_test, test_bytes, tinfo = AG.stream_of_texts(tn.tok, read(halves["test"]), S, sources=[f[5:-4] for f in halves["test"]])
tsegs = AG.segments(st_test, S)
src_bytes = {n: sum(len(t.encode("utf-8")) for f, t in zip(halves["test"], read(halves["test"])) if f[5:-4] == n) for n in tinfo["names"]}
tune_sources = sorted({f[5:-4] for f in halves["tune"]})
log("test", dict(bytes=test_bytes, segments=len(tsegs), **{k: v for k, v in tinfo.items() if k not in ("src", "names")}))


def int_bits(path, per_tok=False, segs=None, ref_check=False):
    """bits of the test stream under the int file at path; per-token bits (float64, 0 at markers) if per_tok."""
    segs = tsegs if segs is None else segs
    m = IntV3Fast(path, 1, S + 8)
    tot, pt = 0.0, []
    chk = None
    for si, seg in enumerate(segs):
        n = len(seg)
        ids = torch.from_numpy(np.concatenate([[tn.eos], seg])).cuda()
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
            if ref_check and si == 0 and a == 0:
                chk = (lo.cpu(), hi.cpu())
        tot += float(b.sum())
        if per_tok:
            pt.append(b.cpu().numpy())
    del m
    torch.cuda.empty_cache()
    if ref_check:  # the reference (int64 torch) on the first 512 positions of the first segment
        r = IntV3(path, "cuda")
        ids = torch.from_numpy(np.concatenate([[tn.eos], segs[0][:512]])).cuda()
        x = r.forward(ids[None, :512])[0]
        y = ids[1:513]; ok = y != MARKER
        lo, hi = r.bounds(r.logits(x), torch.where(ok, y, 0))
        same = bool(torch.equal(lo.cpu()[ok.cpu()], chk[0][:len(lo)][ok.cpu()]) and torch.equal(hi.cpu()[ok.cpu()], chk[1][:len(hi)][ok.cpu()]))
        del r; torch.cuda.empty_cache()
        return tot, (np.concatenate(pt) if per_tok else None), same
    return tot, (np.concatenate(pt) if per_tok else None)


def by_src(pt):
    return {n: float(pt[tinfo["src"] == i].sum()) for i, n in enumerate(tinfo["names"])}


res = dict(set=name, int_model=INT, int_sha256=open(INT + ".sha256").read().split()[0], source=tn.src, qat=tn.spec, S=S,
           params=int(sum(tensors[n].numel() for n in AG.gain_names(meta and json.loads(meta["ilogs"])["layers"]))),
           gain_names_pattern="l{i}.G1, l{i}.G2, l{i}.Gq, l{i}.Gk (i < 20), Gf",
           split=dict(tune=dict(files=len(halves["tune"]), bytes=tune_bytes), test=dict(files=len(halves["test"]), bytes=test_bytes, segments=len(tsegs),
                      **{k: v for k, v in tinfo.items() if k not in ("src", "names")})),
           note="bpb = int-CDF bits of the GB-dedup residual test stream (marker fed, copies not charged) / test bytes; sample = first MB of the tune half "
                "(files in order, last file cut), MB = 2^20 bytes; GPU-seconds = tuning only (H100, 1 GPU)", arms={})
torch.cuda.synchronize(); t0 = time.time()
b0, pt0 = int_bits(INT, per_tok=True)
res["untuned"] = dict(bpb=round(b0 / test_bytes, 6), bits=b0, score_seconds=round(time.time() - t0, 1),
                      bpb_by_source={n: round(v / src_bytes[n], 5) for n, v in by_src(pt0).items()})
res["test_sources"] = dict(bytes=src_bytes, in_tune={n: n in tune_sources for n in src_bytes})
src0 = by_src(pt0)
log("untuned", res["untuned"])
first = True
for arm in arms:  # MB:epochs[:lr]
    mb, ep = arm[0], arm[1]
    lr = float(arm[2]) if len(arm) > 2 else 1e-3
    nb = tune_bytes if mb == "all" else min(int(float(mb) * MB), tune_bytes)
    key = f"{mb}MB_ep{ep}" + (f"_lr{arm[2]}" if len(arm) > 2 else "")
    src = tune_texts
    if SPLIT == "alt" and nb < tune_bytes:  # gb_archive.tune_gains' rule: strided passes over the files, then the first nb bytes
        k = max(1, tune_bytes // nb)
        src = [tune_texts[i] for o in range(k) for i in range(o, len(tune_texts), k)]
    d, info = tn.tune(src, sample_bytes=nb, epochs=int(ep), lr=lr, log=log)
    sat_names = {n: int((np.abs(tensors[n].cpu().numpy().astype(np.int64) + d[n]) >= AG.G_MAX).sum()) for n in d}
    sat_names = {n: c for n, c in sat_names.items() if c}
    blob = AG.serialize(d)
    assert all(np.array_equal(v, d[n]) for n, v in AG.deserialize(blob, {n: tensors[n].numel() for n in d}).items())
    d8, sh = AG.coarsen(d, 8)
    for n in d8:  # coarse rounding can push base + delta past G_MAX: clip there (the zip side would store the clipped delta)
        b = tensors[n].cpu().numpy().astype(np.int64)
        d8[n] = (np.clip(b + d8[n], -AG.G_MAX, AG.G_MAX) - b).astype(np.int32)
    blob8 = AG.serialize(d8)
    a = dict(requested_MB=mb, sample_MB=round(nb / MB, 3), capped=mb != "all" and float(mb) * MB > tune_bytes, **{k: v for k, v in info.items() if k != "src"},
             gpu_seconds_per_MB=round(info["tune_seconds"] / (nb / MB), 2),
             delta_absmax=int(max(np.abs(v).max() for v in d.values())), delta_nonzero=int(sum((v != 0).sum() for v in d.values())),
             delta_sha256=hashlib.sha256(blob).hexdigest()[:16],
             header_bytes=len(blob), header_int8_lossless=bool(all(s == 0 for s in sh.values())), header_bytes_int8_coarse=len(blob8),
             int8_coarse_shift_max=int(max(sh.values())), saturated_tensors=sat_names)
    for tag, dd in (("", d), ("_int8", d8)):
        if tag and a["header_int8_lossless"]:
            continue
        p = f"{TMP}/{key}{tag}.safetensors"
        AG.save_int(AG.apply(tensors, dd), meta, p)
        t1 = time.time()
        r = int_bits(p, per_tok=True, ref_check=first and not tag)
        if first and not tag:
            a["engine_equals_reference_first_512"] = r[2]
            first = False
        bt, pt = r[0], r[1]
        a["bpb" + tag] = round(bt / test_bytes, 6)
        a["pct_vs_untuned" + tag] = round(100 * (bt / b0 - 1), 3)
        a["score_seconds" + tag] = round(time.time() - t1, 1)
        if not tag:
            a["pct_by_source"] = {n: round(100 * (v / src0[n] - 1), 3) for n, v in by_src(pt).items()}
        os.remove(p)
    np.savez_compressed(f"/data20/chandan.singh/runs/v16_gains/{name}_{key}_deltas.npz", **{n: v for n, v in d.items()})
    res["arms"][key] = a
    log(key, {k: a[k] for k in ("sample_MB", "pct_vs_untuned", "header_bytes", "header_bytes_int8_coarse", "gpu_seconds_per_MB") if k in a}, a.get("pct_vs_untuned_int8"))
    json.dump(res, open(out, "w"), indent=1)
os.rmdir(TMP)
