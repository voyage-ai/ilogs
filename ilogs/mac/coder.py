"""MacCoder: the GB-archive coder on Apple silicon (Metal), a drop-in for ilogs.engine.coder.EngineCoder under
ilogs.archive.gb.compress_archive / decompress_archive, for the portable int-v3 coders (ilogs-gpu-v21.1, v21-long-window).

Everything but the model passes is main's code: gb.py (tokenize, copies, markers, pairs, fields, vocabulary, tiers, compact
layout, mixture wrapper), framing.ZipFraming (segments, markers, range coding) and VllmCoder (container parsing). The model
passes run the integer model on the Metal rows engine (ilogs/mac/metal.py):
  - zip: teacher-forced (each step feeds up to `zip_rows` known positions of every live segment; head_cdf mode 1 gives the
    (lo, hi) of the known next token), the same intervals as EngineCoder._zip_bounds;
  - unzip: decode.decode_spec (n-gram drafts verified per step; the bytes do not depend on the drafts);
  - the n-gram mixture (v20+): zip derives the mixed bounds from the plain ones on the CPU with main's ngram_mix.zip_rows /
    mixed_bounds_np (as EngineCoder._zip_nmix_choice); unzip mixes in head_cdf (nmix.Tracker).
Archives are byte-identical to the H100's (same fingerprint: the config dict is EngineCoder's for portable int files).
"""
import hashlib
import json
import os
import time

import numpy as np
import torch

from ilogs.engine import vllm_coder as vc
from ilogs.engine.framing import ZipFraming
from ilogs.engine.vllm_coder import _varint

from . import decode as D
from . import selfcheck

TOTAL = 1 << 30
SPEC = 3            # drafts per unzip step (Mac sweeps: 3 best with the Metal engine; the bytes do not depend on it)
ZIP_ROWS = 4        # known positions per segment per zip step


def layer_windows(cfg, windows=None, nsink=4):
    """ilogs.engine.qwen3._layer_windows (that module needs triton): per-layer window (0 = global) and sinks."""
    L = cfg["num_hidden_layers"]
    if windows is not None:
        return [int(x) for x in windows], nsink
    w = cfg.get("ilogs_window")
    if w:
        wl = set(int(i) for i in w["windowed_layers"])
        return [int(w["window"]) if i in wl else 0 for i in range(L)], int(w.get("sinks", nsink))
    w = cfg.get("ilogs_windows")
    return ([int(x) for x in w] if w else [0] * L), nsink


def teacher_bounds(e, segs, start, slots, rows=ZIP_ROWS):
    """[(lo, hi) int64 per segment]: row p of segment [start] + seg gives the interval of seg[p] (EngineCoder._zip_bounds),
    teacher-forced on the Metal rows engine e under its current vocabulary."""
    lens = [len(s) for s in segs]
    out = [None] * len(segs)
    order = sorted(range(len(segs)), key=lambda i: -lens[i])
    E, S = rows, slots
    c = e.new_rcache(S, max(lens + [1]) + E + 1, E)
    free, act, q = list(range(S))[::-1], {}, 0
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
    return out


class MacEng:
    """What gb.py and pairs.py ask of coder.eng: V, meta, set_pack, set_pairs (pairs.set_engine), head_windows, vmask."""
    head_logits = True

    def __init__(self, m):
        self.m, self.meta, self.V = m, m.meta, m.V
        self.vmask = self._hg_key = None
        self.present = None
        self.head_windows = sorted([int(v) for v in e] for e in (m.meta.get("head_windows") or []))
        self._metal = None

    def set_pack(self, present):
        self.present = None if present is None else np.asarray(present, dtype=bool).copy()

    def set_pairs(self, pairs, rule, int_path=None):
        """pairs.set_engine for this model: the int file's trained rows are loaded with it (iv3.IntV3M); only V moves."""
        from ilogs.archive import pairs as P
        if pairs is None:
            self.V = self.m.V
            return
        if rule != "file" or len(pairs) != self.m.NP or P.sha8(np.asarray(pairs)) != P.sha8(self.m.pair_dict[:len(pairs)]):
            raise ValueError("Mac backend: only the int file's own pair dictionary with its trained rows (rule file)")
        self.V = P.BASE + len(pairs)

    @property
    def layers(self):  # gb._set_gains: per-archive norm gains (v16-v19) are not ported; no released coder writes them
        raise NotImplementedError("per-archive gains: not supported by the Mac backend")

    def engine(self):
        """The Metal engine under the current vocabulary: the packed present ids, else (token pairs) every id and pair, else
        the full vocabulary, as EngineCoder's engine for the same archive."""
        if self._metal is None:
            self._metal = selfcheck.engine_for(self.m)          # Metal on mps, the CPU engine (cpu.py) on cpu
        e = self._metal
        if self.present is not None:
            e.set_vpack(self.present)
        elif getattr(self.m, "pairs", None):
            e.set_full_pack()
        else:
            e.set_vpack(None)
        return e


class MacCoder(ZipFraming, vc.VllmCoder):
    """EngineCoder's interface for gb.py on the Mac. model: the model dir (config.json, tokenizer); int_model: the int-v3 file.
    The coder options are the version's (ilogs.versions VERSIONS[name]["coder"]); options that change the bytes and are not
    ported raise. zip_slots / unzip_slots: segments in flight (KV memory; None: sized from the GPU's working set)."""

    def __init__(self, model, segment=2048, dedup=0, dedup_near=None, dedup_min=0.05, dedup_window=0, hoist=0, dedup_cols=False,
                 frame2=False, spec=0, windows=None, int_model=None, portable=False, head_windows=None, k4=False, n3=0.0,
                 zip_slots=None, unzip_slots=None, log=None, device="mps", **unused):
        bad = {k: v for k, v in unused.items() if k in ("vocab", "attn_split", "fuse", "split_gemm", "cdf_tile", "prime", "kv") and v not in (None, 0, False, "bf16")}
        if not (int_model and portable) or k4 or n3 or bad:
            raise ValueError(f"Mac backend: portable int-v3 coders only (not ported: {dict(bad, k4=k4, n3=n3) if (k4 or n3 or bad) else 'not portable'})")
        from ilogs.tok import light as tok_light
        self.tok = tok_light.load(model)
        fast = getattr(self.tok, "_tokenizer", None)
        if fast is not None and fast.normalizer is not None and os.environ.get("ILOGS_TOK_NORM", "0") != "1":
            fast.normalizer = None                              # as EngineCoder (v17)
        self.start = self.tok.convert_tokens_to_ids("<|endoftext|>")
        self.device = device
        self.m, self.selfcheck_s = selfcheck.load(int_model, log=log, device=device)
        self.eng = MacEng(self.m)
        cfg = json.load(open(os.path.join(model, "config.json")))
        win, nsink = layer_windows(cfg, windows, 4)
        mw = [w[0] if w else 0 for w in self.m.win]
        if mw != list(win):
            raise ValueError(f"layer windows: config {win} != int file {mw}")
        if head_windows is not None and sorted([int(v) for v in e] for e in head_windows) != self.eng.head_windows:
            raise ValueError("Mac backend: head_windows other than the int file's are not ported")
        self.segment, self.spec, self.n3, self.prime = segment, SPEC, 0.0, 0
        self.int_model = int_model
        # the fingerprint: EngineCoder.config for a portable int file (ilogs/engine/coder.py), field for field
        self.config = dict(model=os.path.basename(os.path.normpath(model)), segment=segment, start=self.start)
        self.config["int"] = "v3:" + os.path.basename(os.path.dirname(os.path.abspath(int_model)))
        self.config["int_sha"] = selfcheck.file_sha256(int_model)[:16]
        if any(win):
            self.config["windows"] = ",".join(map(str, win)) + f"/s{nsink}"
        if self.eng.head_windows:
            self.config["head_windows"] = ";".join(",".join(map(str, e)) for e in self.eng.head_windows)
        if dedup == "auto":
            dedup, dedup_near = (24, 24) if segment <= 2048 else (32, 128)
        if dedup:
            dedup = int(dedup); dedup_near = int(dedup_near or dedup)
            self.config["dedup"] = (dedup, dedup_near)
        self.dedup, self.dedup_near, self.dedup_min, self.dedup_window = dedup, dedup_near, dedup_min, int(dedup_window)
        self.dedup_cols, self.frame2 = bool(dedup and dedup_cols), bool(frame2)
        if self.dedup_cols:
            self.config["copies"] = "cols"
        if self.frame2:
            self.config["frame"] = 2
        self.hoist, self._hflags = int(hoist), None
        if hoist:
            self.config["hoist"] = 1
        self.fp = hashlib.sha256(repr(sorted(self.config.items())).encode()).digest()[:8]
        self.marker, self._mk, self._cuts, self._nmix = None, None, None, None
        self._zip_stream = self._zip_up32 = False               # the Metal pass returns the bounds list
        self._graphs, self.stats, self.archive_stats = {}, {}, {}
        self._np_log, self._stream, self._probe_mixed = False, None, None
        self.zip_slots, self.unzip_slots = zip_slots, unzip_slots
        self.progress = None

    # ------------------------------------------------------------ memory
    def _teams(self, e, lens, fn, kind):
        """fn(k, segment indices) over all segments: k = 1 team, or (CPU, two sockets) k teams, each a share (cpu_team)"""
        if self.device == "cpu":
            from . import cpu_team
            r = cpu_team.run(e, lens, fn, kind)
            if r is not None:
                return r
        return fn(1, range(len(lens)))

    def _slots(self, want, T, E, cap, teams=1):
        """Segments in flight: `want`, else as many as fit in ILOGS_MAC_KV_GB (default 40% of the GPU's recommended working
        set) at this segment length, at most cap. teams: processes that share the CPU's KV budget."""
        if want:
            return int(want)
        e = self.eng.engine()
        per = e.new_rcache(1, T, E).bytes_per_slot()
        if self.device == "cpu":
            from . import cpu
            return max(1, min(cap, int(cpu.mem_gb() / teams * 2**30 // per)))
        gb = float(os.environ.get("ILOGS_MAC_KV_GB") or 0.4 * torch.mps.recommended_max_memory() / 2**30)
        return max(8, min(cap, int(gb * 2**30 // per)))

    # ------------------------------------------------------------ zip
    def _zip_bounds(self, segs, sink=None):
        """[(lo, hi) int64 per segment] (sink: sink(k, lo, hi) per segment instead), teacher-forced on Metal; with the n-gram
        mixture (self._nmix) the mixed bounds, derived from the plain ones."""
        t0 = time.time()
        e = self.eng.engine()
        rows = getattr(e, "zip_rows", ZIP_ROWS)
        T = max([len(s) for s in segs] + [1]) + rows + 1
        cap = getattr(e, "zip_slots_cap", 768)
        lohi = self._teams(e, [len(s) for s in segs],
                           lambda k, ix: teacher_bounds(e, [segs[i] for i in ix], self.start, self._slots(self.zip_slots, T, rows, cap, k), rows), "zip")
        self.stats["zip_metal_s"] = self.stats.get("zip_metal_s", 0.0) + time.time() - t0
        if self._nmix is not None:
            mixed = self._mixed(e, segs, lohi)
            if self._probe_mixed is not None:                   # _zip_nmix_choice: keep both, return the plain ones
                self._probe_mixed.append(list(zip(segs, mixed)))
            else:
                lohi = mixed
        if sink is None:
            return lohi
        for k, (lo, hi) in enumerate(lohi):
            sink(k, lo, hi)

    def _mixed(self, e, segs, lohi):
        """The mixture's bounds from the plain ones (EngineCoder._zip_nmix_choice's mixed(), row for row; segments may hold
        markers, which get no draft and whose rows the caller drops)."""
        from ilogs.engine import ngram_mix as NM
        lam = np.asarray(self._nmix, np.int64)
        pk = e._pk
        if pk is not None:
            inv, okv, P = pk["inv"].cpu().numpy().astype(np.int64), pk["ok"].cpu().numpy().astype(bool), pk["P"]
        else:
            inv = okv = None
            P = int(self.eng.V)
        Bq = TOTAL - 2 * int(P)
        V = int(self.eng.V)

        def col(ids):
            if inv is None:
                return ids, (ids >= 0) & (ids < V)
            ic = np.clip(ids, 0, len(inv) - 1)
            return inv[ic], (ids >= 0) & okv[ic]
        out = []
        for seg, (lo, hi) in zip(segs, lohi):
            rows = np.asarray(seg, np.int64)
            DR, LL = NM.zip_rows([rows], self.marker, self.segment, lam)
            x, _ = col(rows)
            d, okd = col(DR)
            okd &= LL > 0
            out.append(NM.mixed_bounds_np(lo, hi, x, np.where(okd, d, -1), np.where(okd, LL, 0), Bq))
        return out

    def _zip_nmix_choice(self, heads, segs, segm, owner, uniform):
        """v20.3 per-archive mixture choice (EngineCoder._zip_nmix_choice; the batched v21.1 probe writes the same bytes): one
        Metal pass gives the plain bounds, the mixed ones come from them; both are range-coded and the mixture is kept only if
        its bytes plus the 2-byte wrapper are fewer, else self._nmix = None (plain archive)."""
        self._nmix_probe = False
        t0 = time.time()
        self._probe_mixed = []
        try:
            plain = self._zip_bounds(segs) if self._mk is None else self._zip_bounds_mk(segs, segm)
            mixed = [mx if self._mk is None else (mx[0][np.asarray(q) != self.marker], mx[1][np.asarray(q) != self.marker])
                     for part in self._probe_mixed for q, mx in part]
        finally:
            self._probe_mixed = None
        assert len(mixed) == len(plain) == len(segs), (len(mixed), len(plain), len(segs))
        self.stats["zip_gpu_s"] = time.time() - t0

        def enc(lo, hi):
            en = vc.Encoder()
            vc._native.encode_bounds(en._state, np.ascontiguousarray(lo), np.ascontiguousarray(hi))
            return en.finish()
        enc_p = [enc(lo, hi) for lo, hi in plain]
        enc_m = [enc(lo, hi) for lo, hi in mixed]
        bp, bm = sum(len(d) for d, _ in enc_p), sum(len(d) for d, _ in enc_m)
        keep = bm + 2 < bp
        if not keep:
            self._nmix = None
        self.stats["nmix_probe"] = dict(segs=len(segs), bytes_plain=bp, bytes_mixed=bm, keep=bool(keep), s=round(time.time() - t0, 3))
        out = [bytearray(h) for h in heads]
        for k, (i, seg) in enumerate(zip(owner, segs)):
            data, padding = (enc_m if keep else enc_p)[k]
            out[i] += (b"" if uniform else _varint(len(seg))) + _varint(8 * len(data) + padding) + data
        return [bytes(b) for b in out]

    def _n3_cuts(self, token_lists):
        raise NotImplementedError("n3 cuts: not supported by the Mac backend")

    # ------------------------------------------------------------ unzip
    def _decode(self, jobs):
        """jobs: [(text index, context (empty), (n, data, padding), ...)] -> {text index: [segment tokens, in job order]}."""
        out = {}
        if not jobs:
            return out
        t0 = time.time()
        e = self.eng.engine()
        segs = [x for _, _, x, *_ in jobs]
        mks = None
        if self._mk is not None:                                # per job: its markers (segment indices), as EngineCoder._decode_spec
            mks, done = [], {}
            for (i, _c, (n, _d, _p), *_r) in jobs:
                a = done.get(i, 0); done[i] = a + n
                m = np.asarray(self._mk[i], dtype=np.int64)
                mks.append(m[(m >= a) & (m < a + n)] - a)
        nm = dict(lam=self._nmix, segment=self.segment) if self._nmix is not None else None
        sp = getattr(e, "spec", SPEC)                           # drafts per step: the engine's (CPU: 2), else SPEC
        T = max(n + (len(mks[k]) if mks is not None else 0) for k, (n, _, _) in enumerate(segs)) + sp + 2
        log = []
        parts = self._teams(e, [n for n, _, _ in segs], lambda k, ix: D.decode_spec(
            e, vc._native, [segs[i] for i in ix], self.start, self._slots(self.unzip_slots, T, sp + 1, getattr(e, "unzip_slots_cap", 1024), k),
            sp, log, True, [mks[i] for i in ix] if mks is not None else None, self.marker if mks is not None else None, None, None, nm), "unzip")
        for (i, *_r), p in zip(jobs, parts):
            out.setdefault(i, []).append(np.asarray(p, dtype=np.int64) if self._np_log else list(p))
        self.stats.update(unzip_gpu_s=time.time() - t0, unzip_log=log)
        return out
