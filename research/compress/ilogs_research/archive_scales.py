"""Per-archive channel scales + norm gains ("gains+sc"; data/benchmarks/subset_tune.py, jobs 2677965-68: 2-4 points more bits
saved than the norm gains alone, held-out and on a disjoint test half, same tuning time).

At zip time the 81 RMSNorm gain vectors (archive_gains.py) and one scale per output column of every linear group (qkv, o,
gate_up, down: 172,032 values on the 14-layer int files) are tuned jointly on the archive's sample, in float under the
checkpoint's QAT forward (y * s on each group's output). The gains are quantized as archive_gains does (int deltas of G); a
scale s becomes k = round((s - 1) 2^10), an int16 per column, clamped to [K_MIN, K_MAX]. The int file already has a
per-column requant multiplier for each group (l{i}.{qkv,o,gu,down}.m, .sh: y = requant(acc m, sh)), so the scales fold in
exactly with a pure integer rule the decoder applies at load, before graph capture:
    m' = (m (2^10 + k) + 2^9) >> 10;  if m' > M_CAP: m' = (m' + 1) >> 1, sh' = sh - 1;  else sh' = sh
M_CAP = 32703 keeps the engine's int32 gu epilogue bound true ((2^16 + 1) m + 2^22 < 2^31, engine_intv3 p["epi3"]); q / k
norm multipliers (qkr32) do not involve .m. No kernel changes: the engine reads the same tensors.

Header blob: b"IS" | version u8 | layers u8 | LZMA2 raw (preset 9e) of, per group name in names(L) order: u8 0 (all zero,
nothing stored) | 1 (int8 values) | 2 (int16 values), then the column count u32 and the values.

API
    names(L); fold(m, sh, k); serialize(ks, L) / deserialize(blob); apply_tensors(tensors, ks) (an int file's state dict)
    set_scales(eng, ks, sign)    fold into a loaded engine_intv3.IntV3Fast / intv3_ref.IntV3 in place (sign 1) or restore (-1)
    ScaleTuner(int_model).tune(texts, ...) -> (gain deltas, ks, info) with the held-out guard of archive_gains.Tuner
"""
import lzma
import math
import struct
import time

import numpy as np
import torch

GROUPS = (("qkv", "qkv"), ("o", "o"), ("gate_up", "gu"), ("down", "down"))  # (float module, int name)
K_BITS, K_MIN, K_MAX = 10, -512, 1023
M_CAP = 32703  # (2^16 + 1) M_CAP + 2^22 < 2^31: engine_intv3's _rq32 (epi3) bound for the gu GEMM
MAGIC, VERSION = b"IS", 1
_FILT = [{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME}]


def names(L):
    return [f"l{i}.{g}" for i in range(L) for _, g in GROUPS]


def fold(m, sh, k):
    """(m, sh) int tensors of one group and k int [out] -> (m', sh') int64 by the rule in the module docstring."""
    m, sh = m.to(torch.int64), sh.to(torch.int64)
    k = torch.as_tensor(np.asarray(k), dtype=torch.int64, device=m.device) if not torch.is_tensor(k) else k.to(m.device, torch.int64)
    assert int(k.min()) >= K_MIN and int(k.max()) <= K_MAX, "scale k out of range"
    m1 = (m * ((1 << K_BITS) + k) + (1 << (K_BITS - 1))) >> K_BITS
    big = m1 > M_CAP
    m2 = torch.where(big, (m1 + 1) >> 1, m1)
    sh2 = torch.where(big, sh - 1, sh)
    assert int(m2.min()) >= 1 and int(m2.max()) <= M_CAP, "folded multiplier out of range"
    return m2, sh2


def serialize(ks, L):
    body = bytearray()
    for n in names(L):
        v = np.asarray(ks.get(n, 0), np.int64).reshape(-1)
        if not v.any():
            body += bytes([0])
            continue
        a = int(np.abs(v).max())
        w = 1 if a <= 127 else 2
        body += bytes([w]) + struct.pack("<I", v.size) + v.astype("i1" if w == 1 else "<i2").tobytes()
    return MAGIC + bytes([VERSION, L]) + lzma.compress(bytes(body), format=lzma.FORMAT_RAW, filters=_FILT)


def deserialize(blob):
    """-> {name: int16 array} of the groups with a nonzero k."""
    assert blob[:2] == MAGIC and blob[2] == VERSION, "not an archive-scales blob"
    L = blob[3]
    body = lzma.decompress(blob[4:], format=lzma.FORMAT_RAW, filters=_FILT)
    out, o = {}, 0
    for n in names(L):
        w = body[o]; o += 1
        if w == 0:
            continue
        cnt = struct.unpack_from("<I", body, o)[0]; o += 4
        dt = np.dtype("i1" if w == 1 else "<i2")
        out[n] = np.frombuffer(body, dt, cnt, o).astype(np.int16); o += cnt * dt.itemsize
    assert o == len(body)
    return out


def apply_tensors(tensors, ks):
    """An int file's state dict -> a copy with l{i}.{g}.m / .sh folded (same dtypes); every other entry the same object."""
    out = dict(tensors)
    for n, k in ks.items():
        m2, sh2 = fold(tensors[n + ".m"], tensors[n + ".sh"], k)
        out[n + ".m"], out[n + ".sh"] = m2.to(tensors[n + ".m"].dtype), sh2.to(tensors[n + ".sh"].dtype)
    return out


def _epi3_ok(w_, m_, sh_):
    """engine_intv3.IntV3Fast's p["epi3"] condition (same expression)."""
    mmax = int(m_.max())
    return bool(w_.shape[1] * 128 * 128 <= (1 << 24) and int(m_.min()) >= 0 and int(sh_.min()) >= 8 and int(sh_.max()) <= 30
                and (1 << 16) * mmax + mmax + (1 << 22) < (1 << 31))


def set_scales(eng, ks, sign):
    """Fold ks into a loaded int model in place (sign 1), keeping tensor addresses: the engine's int32 copies p[g + "8"] (w, m, sh)
    and, when present, the reference's int64 Lin p[g].m / .sh; sign -1 restores the saved originals. Asserts that a gu group
    whose int32 epilogue was on (p["epi3"]) still meets its bound. No-op for empty ks."""
    if not ks:
        return
    if sign < 0:
        for (i, g), saved in getattr(eng, "_scale_orig", {}).items():
            p = eng.layers[i]
            for t, v in zip(saved[0], saved[1]):
                t.copy_(v)
        eng._scale_orig = {}
        return
    assert not getattr(eng, "_scale_orig", None), "scales already applied"
    eng._scale_orig = {}
    for n, k in ks.items():
        i, g = n[1:].split(".")
        p = eng.layers[int(i)]
        ts = []
        if g + "8" in p:
            ts += [p[g + "8"][1], p[g + "8"][2]]
        lin = p.get(g)
        if lin is not None and hasattr(lin, "m"):
            ts += [lin.m, lin.sh]
        assert ts, n
        m0, sh0 = ts[0], ts[1]
        m2, sh2 = fold(m0, sh0, k)
        eng._scale_orig[(int(i), g)] = (ts, [t.clone() for t in ts])
        for j in range(0, len(ts), 2):
            ts[j].copy_(m2.to(ts[j].dtype)); ts[j + 1].copy_(sh2.to(ts[j + 1].dtype))
        if g == "gu" and p.get("epi3"):
            assert _epi3_ok(*p["gu8"]), f"{n}: folded gu multipliers break the int32 epilogue bound"


def engine_flags(eng):
    """(gu groups with the int32 epilogue on, layers with qkr32 on, layers): to report that the fold kept them."""
    L = len(eng.layers)
    return dict(epi3=int(sum(bool(p.get("epi3")) for p in eng.layers)), qkr32=int(sum(bool(p.get("qkr32")) for p in eng.layers)), layers=L)


class ScaleTuner:
    """archive_gains.Tuner (its float QAT model, sample, pairs, guard) plus a scale on every linear group's output."""

    def __init__(self, int_model, head_windows=None):
        from ilogs_research.finetune import archive_gains as AG
        self.AG = AG
        self.T = T = AG.Tuner(int_model, head_windows=head_windows)
        self.L = len(T.m.layers)
        self.sc = {}
        for i, layer in enumerate(T.m.layers):
            for fn, g in GROUPS:
                mod = getattr(layer, fn)
                p = torch.nn.Parameter(torch.ones(mod.weight.shape[0], device=T.dev))
                self.sc[f"l{i}.{g}"] = p
                mod.register_forward_hook(lambda _m, _i, y, p=p: y * p.to(y.dtype))

    def tune(self, data, sample_bytes=16_000_000, lr=4e-3, gains_lr=None, seed=0, S=8192, warmup=20, heldout_frac=0.1,
             heldout_mode="spread", tmp_dir="/tmp", log=None, train_gains=True):
        """train_gains False: the scales alone (gain deltas returned empty). Joint 1-epoch tuning (archive_gains.Tuner.tune's loop: Adam (0.9, 0.99), warmup, cosine to 0.1, clip 1); gains at
        gains_lr (None: lr, as measured), scales at lr. -> (gain deltas {name: int32}, ks {name: int16}, info) with
        heldout_gain_pct / heldout_bits_* of both applied together and header_bytes = gains blob + scales blob."""
        AG, T = self.AG, self.T
        Q, m = T.Q, T.m
        texts = AG.cut_texts(data, sample_bytes) if sample_bytes else list(data)
        st, nb, sinfo = T.stream(texts, S)
        starts = sinfo.pop("text_starts", None)
        if T.pair_opt:
            allsegs, T.pairs = AG.pair_segments(st, S, T.pair_opt, T.meta, starts)
            T._float_pairs(T.pairs, T.pair_opt.get("rule", "file"))
            segs, held = AG.split_segments(allsegs, heldout_frac, heldout_mode)
            sinfo.update(pair_events=int(sum(len(x) for x in allsegs)), pair_n=len(T.pairs))
        else:
            segs, held = AG.heldout_split(st, S, heldout_frac, heldout_mode)
        torch.manual_seed(seed)
        T.reset()
        for p in T.params:
            p.requires_grad_(train_gains)
        with torch.no_grad():
            for p in self.sc.values():
                p.fill_(1.0); p.requires_grad_(True)
        sps = list(self.sc.values())
        gps = T.params if train_gains else []
        opt = torch.optim.Adam(([dict(params=gps, lr=gains_lr or lr)] if gps else []) + [dict(params=sps, lr=lr)], betas=(0.9, 0.99))
        total = max(1, len(segs))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / total)))))
        rng = np.random.default_rng(seed)
        allp = gps + sps
        torch.cuda.synchronize(); t0 = time.time()
        tot = n = 0.0
        for i in rng.permutation(len(segs)):
            ids, pos, doc, lab = AG._rows(segs[i], T.eos, S, T.dev)
            h = m.hidden(ids, pos, m.make_mask(doc, ids.shape[1], pos))
            cnt = int((lab >= 0).sum())
            loss = Q.fused_ce(h, m.head_weight() if T.pairs is not None else m.embed, lab) / cnt
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(allp, 1.0)
            opt.step(); sched.step()
            tot += float(loss.detach()) * cnt; n += cnt
        torch.cuda.synchronize()
        sec = time.time() - t0
        tuned = {nm: mod.weight.detach().to(torch.bfloat16).to(torch.float64).cpu() for nm, mod in T.mods.items()}
        gd = AG.deltas_of(AG.quantize(tuned, T.base), T.tensors)
        gd = {k: v for k, v in gd.items() if np.any(v)} if train_gains else {}
        ks = {}
        for nm, p in self.sc.items():
            k = torch.round((p.detach().double().cpu() - 1) * (1 << K_BITS)).clamp(K_MIN, K_MAX).to(torch.int64)
            if bool(k.any()):
                ks[nm] = k.numpy().astype(np.int16)
        T.reset()
        with torch.no_grad():
            for p in sps:
                p.fill_(1.0); p.requires_grad_(False)
        hdr = (len(AG.serialize(gd)) if train_gains else 0) + len(serialize(ks, self.L))
        info = dict(train_gains=bool(train_gains), sample_bytes=nb, sample_tokens=int(len(st)), train_segments=len(segs), heldout_segments=len(held), lr=lr,
                    gains_lr=gains_lr or lr, seed=seed, S=S, tune_seconds=round(sec, 2), train_bits_per_token=round(tot / max(n, 1) / math.log(2), 4),
                    header_bytes=hdr, scale_columns=int(sum(p.numel() for p in sps)), heldout_gain_pct=None, heldout_bits_base=None,
                    heldout_bits_tuned=None, heldout_tokens=int(sum(len(x) for x in held)), guard_seconds=0.0, **sinfo)
        if T.pairs is not None and sinfo.get("pair_events"):  # held-out events -> stream tokens (archive_gains.net_gain_pct scale)
            info.update(heldout_events=info["heldout_tokens"], heldout_tokens=int(round(info["heldout_tokens"] * len(st) / sinfo["pair_events"])))
        if held:
            from ilogs.archive.gb import _set_gains
            torch.cuda.synchronize(); t0 = time.time()
            e = T._engine(S, tmp_dir)
            b0 = T._bits(e, held, S)
            _set_gains(e, gd, 1)
            set_scales(e, ks, 1)
            info["engine_flags"] = engine_flags(e)
            b1 = T._bits(e, held, S)
            del e
            torch.cuda.empty_cache()
            info.update(heldout_bits_base=b0, heldout_bits_tuned=b1, heldout_gain_pct=round(100 * (b1 - b0) / b0, 4) if b0 > 0 else 0.0,
                        guard_seconds=round(time.time() - t0, 2))
            if log:
                log(f"held-out {len(held)} segments: {b0:.0f} -> {b1:.0f} bits ({info['heldout_gain_pct']:+.3f}%)")
        return gd, ks, info


def tune_scales(coder, texts, sample_bytes=16_000_000, lr=4e-3, gains_lr=None, seed=0, sample_texts=None, epochs=1, gains=False):
    """gb_archive zip side (as gb_archive.tune_gains: the sample spread over the chunk by strided passes; one ScaleTuner per
    coder). -> (gain deltas, ks, info)."""
    assert epochs == 1, "one epoch (as measured)"
    if getattr(coder, "_stuner", None) is None:
        coder._stuner = ScaleTuner(coder.int_model, head_windows=getattr(getattr(coder, "eng", None), "head_windows", None) or None)
    src = list(sample_texts or texts)
    nb = [len(t.encode()) for t in src]
    if sample_bytes and sum(nb) > sample_bytes:
        k = max(1, int(sum(nb) // sample_bytes))
        src = [src[i] for o in range(k) for i in range(o, len(src), k)]
    return coder._stuner.tune(src, sample_bytes=sample_bytes, lr=lr, gains_lr=gains_lr, seed=seed, train_gains=gains)
