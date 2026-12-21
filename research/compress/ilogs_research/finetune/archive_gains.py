"""Per-archive norm-gain adapter for ilogs-int-v3 models (ilogs-gpu-v16 candidate).

At zip time the RMSNorm gains of the model (every layer's input / post-attention norm, q / k norm, and the final norm:
20 x (1024 + 1024 + 128 + 128) + 1024 = 47,104 values for v15b) are tuned on a sample from the start of the chunk, in
float under the checkpoint's QAT forward, then rounded into the int file's gain tensors. The archive header carries the
integer deltas against the base file; the decoder applies them before graph capture, so decode stays bit-exact.

Tensors touched (GAIN_NAMES; nothing else changes, no multiplier is re-derived):
    l{i}.G1, l{i}.G2  int32 [1024]   input / post-attention norm gain, Q1.14 of g / max|g_base|
    l{i}.Gq, l{i}.Gk  int32 [128]    q / k norm gain: Gq = q gain * c / max|q gain_base * c|, Gk = k gain / c
    Gf                int32 [1024]   final norm gain, Q1.14 of g / max|g_base|
The builder (intv3_ref.build) folds max|g| (and the k-norm pair gain c) of the BASE gains into other tensors: l{i}.qkv.m,
l{i}.gu.m (row-max norm8 sites), l{i}.n1 / n2 (static norm8 sites), l{i}.qk (mq), head.q. The adapter keeps all of them
(the scales of the base model), so a tuned gain g becomes G = round(g / scale_base * 2^14) with the builder's own rounding
(torch.round of float64) and its own scale, and the patched file is a valid int-v3 file whose only differences are the
G tensors. Tuned values may exceed the base max (|G| > 2^14); |G| is capped at G_MAX = 2^15 - 1 (int64 products in
every reference / engine site; y * G < 2^45 in norm8s, x' * G < 2^33 in norm8, l2n * G < 2^29 in qk). The QAT forward
during tuning uses the base pair gain c too (k=c8), as the int file does.

API
    tune(data, int_model, sample_bytes=None, epochs=1, lr=1e-3, seed=0, ...) -> {name: int32 delta array}
    Tuner(int_model).tune(...) -> (deltas, info); held-out guard on ~10% of the sample's segments (heldout_frac, evenly spaced):
        info["heldout_gain_pct"] (tuned vs base int-exact bits, header excluded), heldout_bits_base / _tuned, header_bytes;
        net_gain_pct(info, tokens) adds the header for an archive of that many residual-stream tokens
    apply(tensors, deltas) -> tensors          (the int file's state dict -> patched copy; zero deltas: bit-identical)
    apply_ref(m, deltas)                        (patch a loaded intv3_ref.IntV3 / engine object in place, for tests)
    serialize(deltas) -> bytes, deserialize(bytes) -> deltas     (exact round trip)
    quantize(float_gains, base_float) -> {name: int32 G}; base_float_gains(src); load_int(path)
"""
import json
import lzma
import math
import os
import struct
import time
from pathlib import Path

import numpy as np
import torch

KINDS = ("G1", "G2", "Gq", "Gk")
G_MAX = (1 << 15) - 1
HD = 128


def gain_names(layers=20):
    return [f"l{i}.{k}" for i in range(layers) for k in KINDS] + ["Gf"]


GAIN_NAMES = gain_names(20)  # v15b (int-v3, 20 layers); other depths: gain_names(meta["layers"])


# ------------------------------------------------------------------ int file
def load_int(path):
    """-> (tensors dict exactly as stored, metadata dict) of an int-v3 model.safetensors."""
    from safetensors import safe_open
    with safe_open(str(path), "pt") as f:
        return {k: f.get_tensor(k) for k in f.keys()}, f.metadata()


def save_int(tensors, metadata, path):
    from safetensors.torch import save_file
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(path), metadata=metadata)


def _names(tensors):
    L = sum(1 for k in tensors if k.endswith(".G1"))
    return gain_names(L)


def apply(tensors, deltas):
    """tensors: the int file's state dict (names / dtypes of intv3_ref.build). Returns a new dict where each G tensor named
    in deltas is base + delta (int32); every other entry is the same object. Missing names = zero delta."""
    out = dict(tensors)
    for n, d in deltas.items():
        base = tensors[n]
        assert base.dtype == torch.int32, (n, base.dtype)
        d = torch.as_tensor(np.asarray(d), dtype=torch.int64)
        assert d.shape == base.shape, (n, d.shape, base.shape)
        if not bool(d.any()):
            continue
        g = base.to(torch.int64) + d
        assert int(g.abs().max()) <= G_MAX, f"{n}: |G| > {G_MAX}"
        out[n] = g.to(torch.int32)
    return out


def apply_ref(m, deltas):
    """Patch a loaded intv3_ref.IntV3 (or engine_intv3.IntV3Fast) in place: the int64 G of the reference and, when present,
    the engine's int32 copies (G132 ...). Same integers as IntV3(apply(...) saved to a file)."""
    for n, d in deltas.items():
        d = torch.as_tensor(np.asarray(d), dtype=torch.int64)
        if n == "Gf":
            m.Gf = (m.Gf.to(torch.int64) + d.to(m.Gf.device))
            assert int(m.Gf.abs().max()) <= G_MAX
            if hasattr(m, "Gf32"):
                m.Gf32 = m.Gf.to(torch.int32).contiguous()
            continue
        i, k = n[1:].split(".")
        p = m.layers[int(i)]
        p[k] = p[k] + d.to(p[k].device)
        assert int(p[k].abs().max()) <= G_MAX
        if k + "32" in p:
            p[k + "32"] = p[k].to(torch.int32).contiguous()
    return m


# ------------------------------------------------------------------ header blob
MAGIC = b"IG"
VERSION = 1


def serialize(deltas, names=None):
    """deltas {name: int array} -> bytes. Layout: b"IG", version u8, layers u8, then LZMA (raw LZMA2, preset 9e) of:
    per tensor in gain_names order: shift u8 (deltas stored as d >> shift; shift = the common power-of-two factor, 255 =
    all zero, nothing stored), then the shifted values as int8 when they all fit, else int16 (flag in bit 7 of a u8
    after the shift: 0 = int8, 1 = int16, 2 = int32). Lossless for any delta."""
    L = max([int(n[1:].split(".")[0]) + 1 for n in deltas if n != "Gf"] + [20]) if names is None else (len(names) - 1) // 4
    names = names or gain_names(L)
    body = bytearray()
    for n in names:
        d = np.asarray(deltas.get(n, 0), dtype=np.int64).reshape(-1)
        nz = d[d != 0]
        if nz.size == 0:
            body += bytes([255])
            continue
        s = int(min(((x & -x).bit_length() - 1) for x in np.abs(nz).tolist()))
        v = d >> s
        a = int(np.abs(v).max())
        wide = 0 if a <= 127 else 1 if a <= 32767 else 2  # 2 (int32): a sign flip of G can move it by up to 2 * G_MAX
        body += bytes([s, wide]) + struct.pack("<I", d.size)
        body += v.astype(("i1", "<i2", "<i4")[wide]).tobytes()
    comp = lzma.compress(bytes(body), format=lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME}])
    return MAGIC + bytes([VERSION, L]) + comp


def deserialize(blob, sizes=None):
    """bytes -> {name: int32 array} (all-zero tensors are returned as zeros when sizes {name: n} is given, else omitted)."""
    assert blob[:2] == MAGIC and blob[2] == VERSION, "not an archive-gains blob"
    L = blob[3]
    body = lzma.decompress(blob[4:], format=lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME}])
    out, o = {}, 0
    for n in gain_names(L):
        s = body[o]; o += 1
        if s == 255:
            if sizes:
                out[n] = np.zeros(sizes[n], np.int32)
            continue
        wide, cnt = body[o], struct.unpack_from("<I", body, o + 1)[0]; o += 5
        dt = np.dtype(("i1", "<i2", "<i4")[wide])
        v = np.frombuffer(body, dt, cnt, o).astype(np.int64); o += cnt * dt.itemsize
        out[n] = (v << s).astype(np.int32)
    assert o == len(body)
    return out


def coarsen(deltas, bits=8):
    """Lossy: each tensor's deltas rounded to a power-of-two step 2^s, the smallest s with all |round(d / 2^s)| <= 2^(bits-1)-1,
    so serialize stores them as int8. Returns (deltas, {name: s})."""
    out, sh = {}, {}
    lim = (1 << (bits - 1)) - 1
    for n, d in deltas.items():
        d = np.asarray(d, np.int64)
        s = 0
        while int(np.abs(d).max(initial=0)) > lim << s:
            s += 1
        q = np.clip(np.floor(d / (1 << s) + 0.5), -lim, lim).astype(np.int64) << s if s else d
        out[n], sh[n] = q.astype(np.int32), s
    return out, sh


# ------------------------------------------------------------------ float <-> int gains (the builder's rounding)
def base_float_gains(src):
    """{kind: float64 tensor} of the merged float checkpoint's norm gains, per int name: (g1, g2, gq, gk, gf)."""
    from safetensors import safe_open
    out = {}
    with safe_open(str(Path(src) / "model.safetensors"), "pt") as f:
        L = json.loads((Path(src) / "config.json").read_text())["num_hidden_layers"]
        for i in range(L):
            p = f"model.layers.{i}."
            out[f"l{i}.G1"] = f.get_tensor(p + "input_layernorm.weight").to(torch.float64)
            out[f"l{i}.G2"] = f.get_tensor(p + "post_attention_layernorm.weight").to(torch.float64)
            out[f"l{i}.Gq"] = f.get_tensor(p + "self_attn.q_norm.weight").to(torch.float64)
            out[f"l{i}.Gk"] = f.get_tensor(p + "self_attn.k_norm.weight").to(torch.float64)
        out["Gf"] = f.get_tensor("model.norm.weight").to(torch.float64)
    return out


def pair_c(gk):
    """k=c8 pair gain of intv3_ref.build: c[d] = max(|gk[d]|, |gk[d + 64]|) clamped at 1e-6, repeated for both halves."""
    return torch.maximum(gk[:HD // 2].abs(), gk[HD // 2:].abs()).clamp(min=1e-6).repeat(2)


def quantize(gains, base):
    """gains / base: {int name: float64 tensor} (tuned / base float gains) -> {int name: int32 G} with the builder's scales
    of the BASE gains (intv3_ref.build lines G1 / G2 / Gq / Gk / Gf)."""
    out = {}
    for n, g in gains.items():
        g = g.to(torch.float64).cpu()
        k = n.split(".")[-1]
        if k in ("G1", "G2", "Gf"):
            b = base[n]
            v = g / b.abs().max() * (1 << 14)
        elif k == "Gq":
            c = pair_c(base[n[:-1] + "k"])
            v = g * c / (base[n] * c).abs().max() * (1 << 14)
        else:
            v = g / pair_c(base[n]) * (1 << 14)
        out[n] = torch.round(v).clamp(-G_MAX, G_MAX).to(torch.int32)
    return out


def deltas_of(G, tensors):
    return {n: (G[n].to(torch.int64) - tensors[n].to(torch.int64)).numpy().astype(np.int32) for n in G}


# ------------------------------------------------------------------ the archive stream (as ilogs v15.3 GB archive codes a chunk)
def stream_of_texts(tok, texts, S=8192, m_far=64, m_near=192, sources=None):
    """texts -> residual stream with one MARKER after each hole (GB dedup parse over the whole list), as in probe D
    (data/agent_logs/results/v11/v14_probes/v15_transductive.py). Returns (stream int64, bytes, info dict);
    sources (one label per text) adds info["src"] (label index of every stream token) and info["names"]."""
    from ilogs_research.finetune.prepare_zip import zip_tokens
    from ilogs_research.finetune.splice import MARKER
    from ilogs.archive.gb import parse
    toks = [np.asarray(zip_tokens(tok, t, S, 0, 0)[0], np.int64) for t in texts]
    G = np.concatenate(toks) if toks else np.zeros(0, np.int64)
    keep, _ = parse(G.astype(np.int32), S, m_far, m_near)
    first = np.zeros(len(G), bool); first[1:] = keep[1:] & ~keep[:-1]
    res = G[keep]
    at = np.flatnonzero(first[np.flatnonzero(keep)])
    st = np.insert(res, at, MARKER)
    rk = np.concatenate([[0], np.cumsum(keep)])[np.concatenate([[0], np.cumsum([len(t) for t in toks])])[:-1]] if toks else np.zeros(0, np.int64)
    info = dict(residual_tokens=int(len(res)), holes=int(len(at)), tokens=int(len(G)),
                text_starts=(rk + np.searchsorted(at, rk, "left")).astype(np.int64))  # stream position where each text begins (pairs never cross it)
    if sources is not None:
        names = sorted(set(sources))
        src = np.concatenate([np.full(len(t), names.index(s), np.int32) for s, t in zip(sources, toks)])
        info.update(names=names, src=np.insert(src[keep], at, src[keep][at]))
    return st, sum(len(t.encode("utf-8")) for t in texts), info


def cut_texts(texts, nbytes):
    """The first nbytes (UTF-8) of the concatenation of texts, in order; the last text cut at a character boundary."""
    out, left = [], int(nbytes)
    for t in texts:
        b = t.encode("utf-8")
        if len(b) <= left:
            out.append(t); left -= len(b)
        else:
            if left > 0:
                out.append(b[:left].decode("utf-8", errors="ignore"))
            break
    return out


def segments(stream, S=8192):
    return [stream[a:a + S] for a in range(0, len(stream), S)]


def pair_option(meta):
    """The token-pair archive option the tuner mirrors for an int file (ILOGS_GAINS_PAIRS=0: none): a file with trained pair
    rows (meta "pairs", rule "file") codes with its own dictionary, as research/compress/ilogs_research/versions.py's pair versions (dict "model", seg
    "events"); a compositional one (meta pair_rule c1) with the archive's own top pairs. None for a file without pairs."""
    import os
    if os.environ.get("ILOGS_GAINS_PAIRS", "1") == "0" or not meta.get("pairs"):
        return None
    if (meta.get("pair_rule") or {}).get("rule") == "c1":
        return dict(dict="archive", n=int(meta["pairs"]["n"]), seg="events", rule="c1")
    return dict(dict="model", n=int(meta["pairs"]["n"]), seg="events", rule="file")


def pair_segments(st, S, opt, meta, starts=None):
    """Residual stream with markers -> (segments of events, pairs int32 [N, 2]) as the archive packs it (ilogs/archive/pairs.py,
    canonical rule): regions start at the texts' starts (and, seg "tokens", at every S-token cut); dictionary: the int file's
    ("model"), a shared pairs.npy (path) or the stream's own top n ("archive")."""
    from ilogs.archive import pairs as P
    st = np.asarray(st, np.int64)
    n = int(opt.get("n", 4096))
    cuts = [np.zeros(1, np.int64)] + ([np.asarray(starts, np.int64)] if starts is not None else [])
    if opt.get("seg", "tokens") == "tokens":
        cuts.append(np.arange(0, len(st), S, dtype=np.int64))
    ok = P.packable(st, np.unique(np.concatenate(cuts)))
    d = opt.get("dict", "archive")
    pairs = P.top_pairs(st, ok, n) if d == "archive" else P.load_shared(meta["pairs"]["dict_path"] if d == "model" else d, n)
    pairs = np.asarray(pairs, np.int32)
    ev, pick = P.pack(st, ok, pairs)
    if opt.get("seg", "tokens") == "tokens":
        cp = np.concatenate([[0], np.cumsum(pick)])
        b = [a - cp[a] for a in range(0, len(st), S)] + [len(ev)]
        return [ev[b[i]:b[i + 1]] for i in range(len(b) - 1)], pairs
    return segments(ev, S), pairs


def split_segments(segs, heldout_frac=0.1, mode="spread"):
    """heldout_split on a list of segments."""
    n = len(segs)
    k = max(1, int(round(heldout_frac * n))) if heldout_frac and n >= 2 else 0
    if mode == "tail":
        idx = set(range(n - k, n))
    elif mode == "spread":
        idx = {int((j + 0.5) * n / k) for j in range(k)} if k else set()
    else:
        raise ValueError(mode)
    return [x for i, x in enumerate(segs) if i not in idx], [x for i, x in enumerate(segs) if i in idx]


# ------------------------------------------------------------------ tuning (float QAT forward of the source checkpoint)
def _rows(seg, eos, S, dev):
    from ilogs_research.finetune.splice import MARKER
    n = len(seg)
    T = -(-(S + 1) // 128) * 128
    ids = np.full(T, eos, np.int64); ids[1:n + 1] = seg
    lab = np.full(T, -100, np.int64); lab[:n] = seg
    lab[:n][seg == MARKER] = -100
    doc = np.zeros(T, np.int32); doc[n + 1:] = 1
    return tuple(torch.from_numpy(x)[None].to(dev) for x in (ids, np.arange(T, dtype=np.int64), doc, lab))


class Tuner:
    """Holds the float QAT model of the int file's source checkpoint; tune() can be called repeatedly (gains reset each time)."""

    def __init__(self, int_model, src=None, device="cuda", head_windows=None):
        from ilogs_research.finetune import qwen3 as Q  # noqa: I001  (before prepare: prepare puts data/agent_logs, which has a profile.py, on sys.path)
        from ilogs_research.finetune import prepare as P
        self.Q = Q
        self.int_path = str(int_model) if isinstance(int_model, (str, Path)) else None
        if isinstance(int_model, (str, Path)):
            self.tensors, meta = load_int(int_model)
        else:
            self.tensors, meta = int_model
        self.raw_meta = meta
        self.meta = json.loads(meta["ilogs"]) if "ilogs" in meta else meta
        self.src = src or self.meta["source"]
        self.dev = torch.device(device)
        self.tok = P.tokenizer(self.src)
        self.eos = self.tok.eos_token_id
        cfg = json.loads((Path(self.src) / "config.json").read_text())
        self.spec = ",".join(f"{k}={v}" for k, v in cfg["ilogs_qat"].items())
        self.base = base_float_gains(self.src)
        G0 = quantize(self.base, self.base)
        bad = [n for n in G0 if not torch.equal(G0[n], self.tensors[n])]
        assert not bad, f"base gains do not round to the int file's G (wrong source?): {bad[:4]}"
        self.m = m = Q.load(self.src, 0, 0, self.dev, attn="fa4")
        Q.set_qat(self.spec)
        self.pair_opt = pair_option(self.meta)  # token pairs: tune and score on the event stream the archive codes
        # per-KV-head windows [[layer, kv_head, window, sinks], ...] as the coder codes (engine_coder: env ILOGS_HEAD_WINDOWS
        # over the coder option over the int file's meta "head_windows"): the int engines and the float tuning model use them,
        # so gains are tuned under the masks the archive codes with. None anywhere: nothing changes (default path as before).
        if os.environ.get("ILOGS_HEAD_WINDOWS"):
            head_windows = [[int(v) for v in e.split(",")] for e in os.environ["ILOGS_HEAD_WINDOWS"].split(";") if e]
        elif head_windows is None:
            head_windows = self.meta.get("head_windows")
        self.head_windows = sorted([int(v) for v in e] for e in (head_windows or []))
        if self.head_windows and self.head_windows != sorted(m.config.get("ilogs_head_windows") or []):
            Q.set_head_windows(m, self.head_windows)
        self.pairs = None
        self.mods = {}
        for i, layer in enumerate(m.layers):
            for k, mod in zip(KINDS, (layer.input_layernorm, layer.post_attention_layernorm, layer.q_norm, layer.k_norm)):
                self.mods[f"l{i}.{k}"] = mod
        self.mods["Gf"] = m.norm
        self.params = []
        for mod in self.mods.values():
            mod.weight = torch.nn.Parameter(mod.weight.data.float())
            self.params.append(mod.weight)
        # k=c8 with the BASE pair gain c (the int file's), not the tuned k gain's: qwen3.pair_gain is looked up per weight
        cmap = {id(layer.k_norm.weight): pair_c(self.base[f"l{i}.Gk"]).float().to(self.dev) for i, layer in enumerate(m.layers)}
        orig = getattr(Q.pair_gain, "_orig", Q.pair_gain)
        Q.pair_gain = lambda g: cmap[id(g)] if id(g) in cmap else orig(g)  # noqa: E731
        Q.pair_gain._orig = orig

    def reset(self):
        with torch.no_grad():
            for n, mod in self.mods.items():
                mod.weight.data.copy_(self.base[n].float().to(self.dev))
                mod.weight.requires_grad_(True)

    def stream(self, texts, S=8192):
        return stream_of_texts(self.tok, texts, S)

    def _fast(self, path, S):
        """engine_intv3.IntV3Fast of path (1 slot, S + 8 rows) with self.head_windows applied (none: as before)."""
        from ilogs.engine.intv3 import IntV3Fast
        m = IntV3Fast(path, 1, S + 8)
        if self.head_windows:
            m.set_head_windows(self.head_windows)
        return m

    def _engine(self, S, tmp_dir="/tmp"):
        """An engine_intv3.IntV3Fast of the BASE int file (1 slot, S + 8 rows): the int file's own path when the Tuner was
        given one, else a temporary copy of self.tensors."""
        import os
        import tempfile
        if self.int_path is not None:
            return self._fast(self.int_path, S)
        fd, path = tempfile.mkstemp(suffix=".safetensors", dir=tmp_dir); os.close(fd)
        try:
            save_int(self.tensors, self.raw_meta, path)
            return self._fast(path, S)
        finally:
            os.remove(path)

    def _pair_engine(self, m):
        """Point engine m at self.pairs (ilogs/pairs.set_engine, rule of self.pair_opt) with every token id < V and every pair
        present (packed columns: ids < V in order, then the pairs), as pairs.full_pack; no-op without pairs."""
        if self.pairs is None:
            return
        from ilogs.archive import pairs as P
        P.set_engine(m, self.pairs, self.pair_opt.get("rule", "file"), self.int_path)
        present = np.zeros(m.V, dtype=bool); present[:m._pair_base[0]] = True; present[P.BASE:] = True
        m.set_pack(present)

    def _float_pairs(self, pairs, rule):
        """The float tuning model's pair rows for dictionary pairs: rule "file" = the merge's trained rows (the int file's
        dictionary, first len(pairs)); "c1" = the composer's exact integer rows (research/compress/ilogs_research/finetune/pairs.c1_rows); "mean" /
        "a" = the untrained inits (qwen3.enable_pairs "untied" / "tied_first")."""
        m = self.m
        n = len(pairs)
        with torch.no_grad():
            if rule == "file":
                pin, pout = getattr(m, "_pair_rows0", None) or (m.pair_in.data.clone(), m.pair_out.data.clone())
                m._pair_rows0 = (pin, pout)
                assert len(pin) >= n, "the merge has fewer pair rows than the dictionary"
                m.enable_pairs(pairs, "untied", rows=(pin[:n].float(), pout[:n].float()))
            elif rule == "c1":
                from ilogs_research.finetune import pairs as PP
                from safetensors import safe_open
                cw = {}
                with safe_open(self.int_path, "pt") as f:
                    for k in ("F1", "F2", "G1", "G2"):
                        cw[k] = f.get_tensor(f"pair.c1.{k}").to(self.dev).long()
                pr = self.meta["pair_rule"]; cw.update(s1=int(pr["s1"]), t1=int(pr["t1"]))
                hw, hm = self.tensors["head.w"].to(self.dev).long(), self.tensors["head.m"].to(self.dev).long()
                E = int(self.meta["emb_log2step"])
                p = torch.as_tensor(np.asarray(pairs, np.int64), device=self.dev)
                u = lambda t: hw[t] * hm[t][:, None]  # noqa: E731
                x, w, mm = PP.c1_rows(cw, u(p[:, 0]), u(p[:, 1]), 16 + E)
                m.enable_pairs(pairs, "untied", rows=((x.double() / 2 ** 16).float(), (w * mm[:, None]).double().mul(2.0 ** E).float()))
                m.pair_exact = True
            else:
                m.enable_pairs(pairs, {"mean": "untied", "a": "tied_first"}[rule])
            for prm in (m.pair_in, m.pair_out):
                prm.requires_grad_(False)

    def _bits(self, m, segs, S):
        """Int-exact bits of residual-stream segments under engine m (each segment its own row from position 0, fed after
        EOS; MARKER positions fed, not coded): -log2((hi - lo) / 2^30) per token, summed per segment in float64."""
        from ilogs.engine.intv2 import tiles_for
        from ilogs.engine.intv2_ref import IntV2
        from ilogs_research.finetune.splice import MARKER
        BASE_PAIR = 151936
        self._pair_engine(m)
        tot = 0.0
        with torch.no_grad():
            for seg in segs:
                n = len(seg)
                ids = torch.from_numpy(np.concatenate([[self.eos], seg])).cuda()
                X = torch.empty(n, 1024, dtype=torch.int64, device="cuda")  # hidden size of the 0.6B trunk
                for a in range(0, n, 2048):
                    k = min(2048, n - a)
                    rs, rp, tl_ = tiles_for([0], [a], [k], 16)
                    X[a:a + k] = m.forward_rows(ids[a:a + k], rs, rp, tl_, 16)
                b = torch.zeros(n, dtype=torch.float64, device="cuda")  # summed per segment, as the sweep / guard
                y = ids[1:]
                ok = y != MARKER
                for a in range(0, n, 512):
                    lg = m.head_logits(X[a:a + 512]).to(torch.int64)
                    t = torch.where(ok[a:a + 512], y[a:a + 512], 0)
                    if self.pairs is not None:  # packed columns (_pair_engine): ids < V, then pair r at V + r
                        t = torch.where(t >= BASE_PAIR, m._pair_base[0] + t - BASE_PAIR, t)
                    lo, hi = IntV2.bounds(m, lg, t)  # over lg's columns (IntV3.bounds asserts the reference's [V + n] layout)
                    b[a:a + 512] = -(torch.log2((hi - lo).double()) - 30) * ok[a:a + 512]
                tot += float(b.sum())
        return tot

    def score(self, data, deltas=None, S=8192, tmp_dir="/tmp"):
        """Int-exact bits of data (texts -> GB residual stream with markers, or such a stream as an int array; marker positions
        excluded) under the int model with deltas applied (None = untuned); the zip-time slice check of v16.2. Uses the
        engine (engine_intv3.IntV3Fast) via a temporary int file (apply + save, independent of the in-place patch the
        held-out guard of tune() uses); same scoring as v16_gains_sweep / the guard study."""
        import os
        import tempfile
        starts = None
        if isinstance(data, (list, tuple)) and data and isinstance(data[0], str):
            st, _, si = stream_of_texts(self.tok, data, S)
            starts = si["text_starts"]
        else:
            st = np.asarray(data, np.int64)
        if self.pair_opt:
            segs, self.pairs = pair_segments(st, S, self.pair_opt, self.meta, starts)
        else:
            segs = segments(st, S)
        fd, path = tempfile.mkstemp(suffix=".safetensors", dir=tmp_dir); os.close(fd)
        try:
            save_int(apply(self.tensors, deltas) if deltas else self.tensors, self.raw_meta, path)
            m = self._fast(path, S)
        finally:
            os.remove(path)
        tot = self._bits(m, segs, S)
        del m
        torch.cuda.empty_cache()
        return tot

    def heldout_check(self, segs, deltas, S, tmp_dir="/tmp"):
        """The held-out guard: int-exact bits of segs with the base gains and with deltas added in place to the engine's G
        tensors (gb_archive._set_gains, as the archive codes). -> (bits_base, bits_tuned)."""
        from ilogs.archive.gb import _set_gains
        m = self._engine(S, tmp_dir)
        base = self._bits(m, segs, S)
        _set_gains(m, deltas, 1)
        tuned = self._bits(m, segs, S)
        del m
        torch.cuda.empty_cache()
        return base, tuned

    def tune(self, data, sample_bytes=None, sample_tokens=None, epochs=1, lr=1e-3, seed=0, S=8192, warmup=20, log=None,
             heldout_frac=0.1, heldout_mode="spread", tmp_dir="/tmp"):
        """data: list of texts (cut to sample_bytes, then hoist / tokenize / GB parse / markers) or a residual stream
        (int array with markers, cut to sample_tokens). -> (deltas {name: int32 array}, info).

        Held-out guard (heldout_frac > 0 and at least 2 segments): k = max(1, round(heldout_frac * n)) of the sample's n
        segments are held out (heldout_split: heldout_mode "tail" = the last k, "spread" = k segments evenly spaced over the
        sample; the default: the tail of a strided sample is the last files of one pass, often one source, e.g. 0.47 vs
        1.02 bits/token on heldout_syslog, so it misjudges the archive), the gains are tuned on the other n - k, and the
        held-out ones are scored forward-only, int-exact, with the base and the tuned gains (heldout_check). info gets heldout_gain_pct = 100 * (bits_tuned - bits_base) / bits_base (negative:
        the gains help; header not counted), heldout_bits_base / _tuned, heldout_segments / _tokens (stream tokens, markers
        included), train_segments, header_bytes (len(serialize(deltas))), guard_seconds. With heldout_frac=0 the gains are
        tuned on every segment and heldout_gain_pct is None (as before the guard). net_gain_pct(info, tokens) adds the header."""
        Q, m = self.Q, self.m
        if isinstance(data, (list, tuple)) and data and isinstance(data[0], str):
            texts = cut_texts(data, sample_bytes) if sample_bytes else list(data)
            st, nb, sinfo = self.stream(texts, S)
        else:
            st = np.asarray(data, np.int64)[:sample_tokens]
            nb, sinfo = None, {}
        starts = sinfo.pop("text_starts", None)
        if self.pair_opt:  # token pairs: tune, guard and estimate on the event stream (dictionary as the archive's)
            allsegs, self.pairs = pair_segments(st, S, self.pair_opt, self.meta, starts)
            self._float_pairs(self.pairs, self.pair_opt.get("rule", "file"))
            segs, held = split_segments(allsegs, heldout_frac, heldout_mode)
            sinfo.update(pair_events=int(sum(len(x) for x in allsegs)), pair_n=len(self.pairs), pair_opt=dict(self.pair_opt))
        else:
            segs, held = heldout_split(st, S, heldout_frac, heldout_mode)
        k = len(held)
        torch.manual_seed(seed)
        self.reset()
        opt = torch.optim.Adam(self.params, lr=lr, betas=(0.9, 0.99))
        total = max(1, epochs * len(segs))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / total)))))
        rng = np.random.default_rng(seed)
        torch.cuda.synchronize(); t0 = time.time()
        hist = []
        for ep in range(epochs):
            tot = n = 0.0
            for i in rng.permutation(len(segs)):
                ids, pos, doc, lab = _rows(segs[i], self.eos, S, self.dev)
                h = m.hidden(ids, pos, m.make_mask(doc, ids.shape[1], pos))
                cnt = int((lab >= 0).sum())
                loss = Q.fused_ce(h, m.head_weight() if self.pairs is not None else m.embed, lab) / cnt
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.params, 1.0)
                opt.step(); sched.step()
                tot += float(loss) * cnt; n += cnt
            hist.append(round(tot / max(n, 1) / math.log(2), 4))
            if log:
                log(f"epoch {ep + 1}: train bits/token {hist[-1]}  {time.time() - t0:.0f}s")
        torch.cuda.synchronize()
        sec = time.time() - t0
        tuned = {n: mod.weight.detach().to(torch.bfloat16).to(torch.float64).cpu() for n, mod in self.mods.items()}  # the forward's bf16 gain
        G = quantize(tuned, self.base)
        d = deltas_of(G, self.tensors)
        self.reset()
        info = dict(sample_bytes=nb, sample_tokens=int(len(st)), segments=len(segs) + k, train_segments=len(segs), heldout_mode=heldout_mode, epochs=epochs, lr=lr,
                    seed=seed, S=S, tune_seconds=round(sec, 2), train_bits_per_token=hist,
                    saturated=int(sum(int((g.abs() >= G_MAX).sum()) for g in G.values())), header_bytes=len(serialize(d)),
                    heldout_gain_pct=None, heldout_bits_base=None, heldout_bits_tuned=None, heldout_segments=k,
                    heldout_tokens=int(sum(len(x) for x in held)), guard_seconds=0.0, **sinfo)
        if self.pairs is not None and sinfo.get("pair_events"):  # net_gain_pct scales per stream TOKEN: held-out events -> tokens
            info.update(heldout_events=info["heldout_tokens"], heldout_tokens=int(round(info["heldout_tokens"] * len(st) / sinfo["pair_events"])))
        if k:
            torch.cuda.synchronize(); t0 = time.time()
            b0, b1 = self.heldout_check(held, d, S, tmp_dir)
            torch.cuda.synchronize()
            info.update(heldout_bits_base=b0, heldout_bits_tuned=b1, heldout_gain_pct=round(100 * (b1 - b0) / b0, 4) if b0 > 0 else 0.0,
                        guard_seconds=round(time.time() - t0, 2))
            if log:
                log(f"held-out {k} segments: {b0:.0f} -> {b1:.0f} bits ({info['heldout_gain_pct']:+.3f}%)  {info['guard_seconds']}s")
        return d, info


def heldout_split(stream, S=8192, heldout_frac=0.1, mode="spread"):
    """(train segments, held-out segments) of a residual stream, as Tuner.tune splits it: k = max(1, round(heldout_frac * n))
    of the n segments (none if heldout_frac is 0 or n < 2); mode "tail" = the last k, "spread" = segments
    floor((j + 0.5) * n / k), j < k (evenly spaced, so the held-out mix of sources follows the sample's)."""
    segs = segments(np.asarray(stream, np.int64), S)
    n = len(segs)
    k = max(1, int(round(heldout_frac * n))) if heldout_frac and n >= 2 else 0
    if mode == "tail":
        idx = set(range(n - k, n))
    elif mode == "spread":
        idx = {int((j + 0.5) * n / k) for j in range(k)}
    else:
        raise ValueError(mode)
    return [x for i, x in enumerate(segs) if i not in idx], [x for i, x in enumerate(segs) if i in idx]


def net_gain_pct(info, tokens):
    """Estimated % change of an archive's coded bytes from keeping the gains, header included: the held-out bits per stream
    token (base and tuned) scaled to the archive's tokens (its residual stream length), plus 8 * header_bytes. None without
    a held-out check. The gains pay off only when this is negative."""
    if info.get("heldout_gain_pct") is None or not info.get("heldout_tokens"):
        return None
    b0 = info["heldout_bits_base"] / info["heldout_tokens"] * tokens
    b1 = info["heldout_bits_tuned"] / info["heldout_tokens"] * tokens
    return round(100 * (b1 + 8 * info["header_bytes"] - b0) / b0, 4)


def tune(data, int_model, sample_bytes=None, epochs=1, lr=1e-3, seed=0, src=None, sample_tokens=None, S=8192, device="cuda"):
    """One-shot: tune the norm gains of int_model (path or (tensors, metadata)) on data (texts or residual stream with
    markers) and return {name: int32 delta array} against the int file's G tensors. Deterministic given seed up to the
    GPU's float reductions in the backward pass (see the v16_gains results for a repeat check)."""
    return Tuner(int_model, src, device).tune(data, sample_bytes=sample_bytes, sample_tokens=sample_tokens, epochs=epochs, lr=lr, seed=seed, S=S)[0]
