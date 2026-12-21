"""Per-archive gain tuning on the Mac (MPS): main's own archive_gains.Tuner (code from a HEAD snapshot of main) with its
CUDA-only pieces replaced, so the v16 zip stage "gains" can run and be timed on Apple silicon (report 03 Sec. 7.7).

Replaced (everything else is main's code, unchanged):
  - attention: qwen3's attn="fa4" layers call ilogs.finetune.kernels.fa4_varlen / fa4_window (FlashAttention 4, CUDA).
    A stand-in kernels module gives the same rule (kernels.window_visible: key k visible from query p of the same unit iff
    k <= p and (k >= p - W + 1 or k < SINKS); global layers causal) with torch's scaled_dot_product_attention on MPS, in
    query chunks of IV_GAINS_QCHUNK rows, each under activation checkpointing (a dense 8K x 8K score matrix per layer
    would not fit); windowed layers read only their window and the sinks. Per-KV-head windows go through qwen3's own
    head_window_attn, which calls fa4_window per window group.
  - cross entropy: ILOGS_CE=torch (qwen3.FusedCE instead of quack's CUDA kernel), with torch.compile off
    (TORCHDYNAMO_DISABLE=1: _ce_chunk runs eagerly).
  - the held-out guard: Tuner.heldout_check scores the held-out segments int-exactly with IntV3Fast (triton); here the Mac
    int model on the Metal rows engine (teacher_bounds: the same lo / hi as the H100's, bits -log2((hi - lo) / 2^30) per
    coded token, markers fed and not coded, summed per segment in float64), with the deltas added by gb_expand.apply_gains.
  - torch.cuda.synchronize / empty_cache -> the MPS ones; paths of the pair dictionary (Linux dirs in the int file's meta
    and the merged config) -> the Mac copies (sha256 checked).
The tuned gains are float training results: not bit-identical to the H100's (nor across H100 runs in general); the archive
stores the deltas, so any deltas decode correctly.
"""
import os, re, sys, time, types

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

QCHUNK = int(os.environ.get("IV_GAINS_QCHUNK", "1024"))


def teacher_bounds(m, segs, start, present=None, slots=384, rows=4, log=None):
    """[(lo, hi) int64 per segment]: row p of segment [start] + seg gives the interval of seg[p] (engine_coder._zip_bounds),
    teacher-forced on the Metal rows engine (xplat/iv2_metal.py): each step feeds up to `rows` known positions of every live
    segment (step_rows) and head_cdf mode 1 gives (lo, hi) of the known next token. present: the packed vocabulary
    (set_vpack); None keeps the engine's default (with pairs: set_full_pack, every id < V and every pair)."""
    import iv2_metal
    t0 = time.time()
    e = iv2_metal.IV2Metal(m)
    if present is not None:
        e.set_vpack(present)
    lens = [len(s) for s in segs]
    out = [None] * len(segs)
    order = sorted(range(len(segs)), key=lambda i: -lens[i])
    E, S = rows, slots
    c = e.new_rcache(S, max(lens + [1]) + E + 1, E)
    free, act, q, steps, nrows = list(range(S))[::-1], {}, 0, 0, 0
    while q < len(order) or act:
        new = []
        while free and q < len(order):
            i = order[q]; q += 1
            if lens[i] == 0:
                out[i] = (np.zeros(0, np.int64), np.zeros(0, np.int64)); continue
            sl = free.pop()
            sq = np.asarray(segs[i], dtype=np.int64)
            act[i] = dict(slot=sl, inp=np.concatenate([[start], sq[:-1]]), tg=sq, p=0,
                          lo=np.empty(len(sq), np.int64), hi=np.empty(len(sq), np.int64))
            new.append(sl)
        if new:
            c.reset(new)
        if not act:
            break
        rt, rsl, rp, own = [], [], [], []
        for i, s in act.items():
            n = min(E, lens[i] - s["p"])
            rt.append(s["inp"][s["p"]:s["p"] + n]); rsl.append(np.full(n, s["slot"])); rp.append(np.arange(s["p"], s["p"] + n))
            own.append((i, n))
        rt, rsl, rp = (torch.from_numpy(np.concatenate(x).astype(np.int64)) for x in (rt, rsl, rp))
        key = torch.from_numpy(np.concatenate([act[i]["tg"][act[i]["p"]:act[i]["p"] + n] for i, n in own]))
        Xh = e.step_rows(rt, rsl, rp, c)
        r = e.head_cdf(Xh, key, 1, rows=torch.arange(len(key))).cpu().numpy()
        k = 0
        for i, n in own:
            s = act[i]
            s["lo"][s["p"]:s["p"] + n], s["hi"][s["p"]:s["p"] + n] = r[k:k + n, 1], r[k:k + n, 2]
            s["p"] += n; k += n
            if s["p"] == lens[i]:
                out[i] = (s["lo"], s["hi"]); free.append(s["slot"]); del act[i]
        steps += 1; nrows += len(key)
    if log is not None:
        log.append(dict(segments=len(segs), tokens=int(sum(lens)), steps=steps, rows=nrows, s=round(time.time() - t0, 2)))
    return out


def _kernels_module(snap):
    """Stand-in for ilogs.finetune.kernels: WINDOW / SINKS / window_visible as in the snapshot's kernels.py (checked), and
    fa4_varlen / fa4_window by chunked, checkpointed SDPA on any device."""
    src = open(os.path.join(snap, "ilogs", "finetune", "kernels.py")).read()
    W, SK = (int(x) for x in re.search(r"^WINDOW, SINKS = (\d+), (\d+)", src, re.M).groups())
    K = types.ModuleType("ilogs.finetune.kernels")
    K.WINDOW, K.SINKS = W, SK

    def window_visible(p, k, window=W, sinks=SK):
        return (k <= p) & ((k >= p - (window - 1)) | (k < sinks))

    def _sdpa(q, k, v, vis, scale):
        # q [C, Hq, D], k / v [K, Hkv, D], vis [C, K] bool -> [C, Hq, D]
        o = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None],
                                           attn_mask=vis[None, None], scale=scale, enable_gqa=True)
        return o[0].transpose(0, 1)

    def _unit(q, k, v, scale, window):
        L = q.shape[0]
        dev = q.device
        outs = []
        for t0 in range(0, L, QCHUNK):
            t1 = min(L, t0 + QCHUNK)
            if window is None:
                idx = torch.arange(0, t1, device=dev)
            else:
                lo = max(0, t0 - window + 1)
                idx = torch.cat([torch.arange(0, min(SK, lo), device=dev), torch.arange(lo, t1, device=dev)])
            p = torch.arange(t0, t1, device=dev)[:, None]
            vis = (idx[None, :] <= p) if window is None else window_visible(p, idx[None, :], window, SK)
            outs.append(checkpoint(_sdpa, q[t0:t1], k.index_select(0, idx), v.index_select(0, idx), vis, scale, use_reentrant=False))
        return torch.cat(outs, 0)

    def _varlen(q, k, v, cu, scale, window):
        cu = [int(x) for x in cu.tolist()]
        outs = [_unit(q[a:b], k[a:b], v[a:b], scale, window) for a, b in zip(cu[:-1], cu[1:]) if b > a]
        out = torch.cat(outs, 0)
        assert out.shape[0] == q.shape[0], (out.shape, q.shape, cu)
        return out

    K.window_visible = window_visible
    K.fa4_varlen = lambda q, k, v, cu, max_len, scale: _varlen(q, k, v, cu, scale, None)
    K.fa4_window = lambda q, k, v, cu, max_len, scale, window=W: _varlen(q, k, v, cu, scale, int(window))
    return K


def install(snap, path_map):
    """Before importing ilogs.finetune.qwen3 / archive_gains: the kernels stand-in, eager CE, MPS sync, path remaps.
    path_map {Linux dir: Mac dir} for the pair dictionary (pairs.load_shared)."""
    os.environ.setdefault("ILOGS_CE", "torch")
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
    import ilogs.finetune  # noqa: F401  (the package, so the stand-in is its submodule)
    sys.modules["ilogs.finetune.kernels"] = K = _kernels_module(snap)
    import ilogs.finetune as F_
    F_.kernels = K
    torch.cuda.synchronize = torch.mps.synchronize
    torch.cuda.empty_cache = torch.mps.empty_cache
    from ilogs import pairs as P
    orig = P.load_shared

    def load_shared(path, n=None):
        p = str(path).rstrip("/")
        return orig(path_map.get(p, p), n) if n is not None else orig(path_map.get(p, p))
    P.load_shared = load_shared


def mac_tuner_class(m_int, gains_log):
    """archive_gains.Tuner with the held-out guard on the Metal int model m_int (a loaded iv2 / iv3 model, gains off)."""
    from ilogs.finetune import archive_gains as AG
    import gb_expand

    import inspect, textwrap
    src = textwrap.dedent(inspect.getsource(AG.Tuner.tune))   # main's tune(), one line changed: MPS has no float64, so the
    old = ".to(torch.bfloat16).to(torch.float64).cpu()"          # bf16 gains go to the CPU first (bf16 -> float64 is exact)
    assert src.count(old) == 1, "archive_gains.Tuner.tune changed: re-check the MPS port"
    ns = dict(vars(AG))
    exec(compile(src.replace(old, ".to(torch.bfloat16).cpu().to(torch.float64)"), AG.__file__, "exec"), ns)

    class MacTuner(AG.Tuner):
        tune = ns["tune"]

        def heldout_check(self, segs, deltas, S, tmp_dir="/tmp"):
            from ilogs.finetune.splice import MARKER
            t0 = time.time()
            base = self._mac_bits(segs)
            gb_expand.apply_gains(m_int, deltas, 1)
            try:
                tuned = self._mac_bits(segs)
            finally:
                gb_expand.apply_gains(m_int, deltas, -1)
            gains_log.append(dict(stage="heldout_check", segments=len(segs), s=round(time.time() - t0, 2)))
            return base, tuned

        def _mac_bits(self, segs):
            from ilogs.finetune.splice import MARKER
            tot = 0.0
            for seg, (lo, hi) in zip(segs, teacher_bounds(m_int, [np.asarray(s, np.int64) for s in segs], self.eos, log=gains_log)):
                ok = np.asarray(seg) != MARKER
                w = (hi - lo)[ok].astype(np.float64)   # markers are fed, not coded (their interval may be empty: -inf * 0 = nan)
                assert (w > 0).all(), "empty interval on a coded held-out token"
                tot += float((30 - np.log2(w)).sum())
            return tot

    return MacTuner
