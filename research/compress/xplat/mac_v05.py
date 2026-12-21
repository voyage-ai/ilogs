"""ilogs-v0.5 (= ilogs-gpu-v1's recipe: stock Qwen3-0.6B-Base, no fine-tuning, every input cut into independent segments of
--segment tokens, segments batched, no speculation) on the Mac GPU in PyTorch (MPS, bf16 weights and activations; vLLM has no
Metal backend). Report 01 Fig. 1 Mac panels (ilogs-main request 2026-12-12).

Inputs: the Fig. 1 1 MB inputs (long_bench.inputs(part, "1m"), exported to <inputs>/<part>/ with _order.json); PairLogs is coded
minified (ilogs.minify.minify_exact from main's snapshot, as vllm_long_bench --minify), enwik8 as is.
Coder: per position the model's distribution is quantized to integer frequencies (freq = floor(p (T - V) 0.999) + 1, T = 2^24,
the rounding remainder added to the most likely token, so every row sums to exactly T) and range-coded with an LZMA-style
range coder (32-bit range, carry propagation; pure Python). Each segment is its own stream (first input token: <|endoftext|>);
archive bytes = sum of streams + 4 bytes per segment (its token count).
Batching: the Mac's memory holds the KV cache of about --kv-tokens tokens (bf16: 114 KB per token), so segments run in groups
of G = kv_tokens // segment, all segments of a group in lockstep (finished ones keep stepping a pad token, so every step has
the same shape).
  zip, "forward": one batched forward per group (the v1 zip; ratio and zip time from it).
  unzip: token by token, the whole group batched with a KV cache; each step: logits -> frequencies -> the range decoder's
         target per row (CPU) -> search on the GPU -> (symbol, low, size) back to the CPU.
  round trip: stock MPS gives no batch-invariance guarantee (vLLM's batch-invariant mode on the H100), so the one-forward
         logits can differ from the step-by-step logits in the last bits. The run therefore also zips each measured group by
         the unzip's own path ("decode" zip: the same kernels, shapes and order as the unzip) and unzips that archive: exact by
         construction. The forward-zip archive is also unzipped (--check-forward) and its exactness reported.
Per GB (as Fig. 1's v1 row): model load once + measured seconds per byte x 1e9; only --groups groups per part are measured
(every group has the same shape, so time per byte is the group's).
Run (Mac): python xplat/mac_v05.py --inputs ~/ilogs-xplat/mac_classical_inputs --snap ~/ilogs-xplat/snap_v197 --segment 2048 --out DIR"""
import argparse, json, os, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--inputs", required=True)
ap.add_argument("--snap", required=True, help="main's snapshot (ilogs.minify)")
ap.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
ap.add_argument("--segment", type=int, required=True)
ap.add_argument("--parts", default="enwik8,pairlogs")
ap.add_argument("--kv-tokens", type=int, default=131072, help="tokens of KV cache per group")
ap.add_argument("--groups", type=int, default=1, help="groups measured per part (0: all)")
ap.add_argument("--dtype", default="bfloat16")
ap.add_argument("--check-forward", type=int, default=1)
ap.add_argument("--ratio-all", type=int, default=1, help="also forward-zip every other group: whole-set ratio and zip time")
ap.add_argument("--ratio-only", type=int, default=0, help="only the forward zip of every group (no decode passes)")
ap.add_argument("--fwd-tokens", type=int, default=16384, help="tokens per forward sub-batch of the zip")
ap.add_argument("--device", default="mps")
ap.add_argument("--limit-inputs", type=int, default=0, help="first N inputs per part (tests)")
ap.add_argument("--out", required=True)
a = ap.parse_args()
sys.path.insert(0, a.snap)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache  # noqa: E402
from ilogs.minify import minify_exact, unminify  # noqa: E402

DEV = a.device
T = 1 << 24
TOP = 1 << 24


def sync():
    if DEV == "mps":
        torch.mps.synchronize()


class Enc:
    def __init__(self):
        self.low, self.range, self.cache, self.csize, self.out = 0, 0xFFFFFFFF, 0, 1, bytearray()

    def _shift(self):
        if self.low < 0xFF000000 or self.low > 0xFFFFFFFF:
            carry, temp = self.low >> 32, self.cache
            while True:
                self.out.append((temp + carry) & 0xFF)
                temp = 0xFF
                self.csize -= 1
                if self.csize == 0:
                    break
            self.cache = (self.low >> 24) & 0xFF
        self.csize += 1
        self.low = (self.low & 0x00FFFFFF) << 8

    def encode(self, lo, size):
        r = self.range // T
        self.low += r * lo
        self.range = r * size
        while self.range < TOP:
            self.range <<= 8
            self._shift()

    def finish(self):
        for _ in range(5):
            self._shift()
        return bytes(self.out)


class Dec:
    def __init__(self, data):
        self.d, self.p, self.range, self.code = data, 0, 0xFFFFFFFF, 0
        for _ in range(5):
            self.code = ((self.code << 8) | self._byte()) & 0xFFFFFFFFFF

    def _byte(self):
        b = self.d[self.p] if self.p < len(self.d) else 0
        self.p += 1
        return b

    def target(self):
        self.r = self.range // T
        return min(self.code // self.r, T - 1)

    def update(self, lo, size):
        self.code -= lo * self.r
        self.range = self.r * size
        while self.range < TOP:
            self.code = ((self.code << 8) | self._byte()) & 0xFFFFFFFF
            self.range <<= 8


V = None
BITS = []     # zip_forward: ideal bits per segment of the last call


def vlen(x):
    n = 1
    while x >= 128:
        x >>= 7; n += 1
    return n


def v1_bytes(bits):
    """main's vllm_coder container per segment: varint(8 * bytes + padding) + bit-padded range-coder bytes (+2 bits of
    coder tail): an estimate of the v1 layout's size from the ideal code length."""
    nb = -(-(int(bits) + 2) // 8)
    return nb + vlen(8 * nb)


def freqs(logits):
    """[n, V] logits -> int32 cumulative frequencies [n, V] (row sums exactly T)."""
    p = torch.softmax(logits.float(), -1)
    f = torch.floor(p * ((T - V) * 0.999)).to(torch.int32) + 1
    rem = T - f.sum(-1)
    f.scatter_add_(1, p.argmax(-1, keepdim=True), rem[:, None].to(torch.int32))
    return torch.cumsum(f, -1, dtype=torch.int32)


def bounds(cdf, tok):
    """(low, size) of tok per row of cdf [n, V]."""
    hi = cdf.gather(1, tok[:, None])[:, 0]
    lo = torch.where(tok > 0, cdf.gather(1, (tok - 1).clamp(min=0)[:, None])[:, 0], torch.zeros_like(hi))
    return lo, hi - lo


@torch.no_grad()
def zip_forward(model, segs, start):
    """One batched forward over the group (right-padded): -> per segment bytes."""
    G, S = len(segs), max(len(s) for s in segs)
    x = torch.full((G, S), start, dtype=torch.long)
    for i, s in enumerate(segs):
        x[i, 1:len(s)] = torch.tensor(s[:-1], dtype=torch.long)
    x = x.to(DEV)
    sb = max(1, a.fwd_tokens // S)                                        # segments per forward sub-batch
    h = torch.cat([model.model(input_ids=x[i:i + sb]).last_hidden_state for i in range(0, G, sb)])   # [G, S, d]
    los, sizes = [], []
    tgt = torch.zeros((G, S), dtype=torch.long)
    for i, s in enumerate(segs):
        tgt[i, :len(s)] = torch.tensor(s, dtype=torch.long)
    tgt = tgt.to(DEV)
    for g in range(G):
        L = len(segs[g])
        lo_g, sz_g = [], []
        for c in range(0, L, 1024):
            cdf = freqs(model.lm_head(h[g, c:min(L, c + 1024)]))
            lo, sz = bounds(cdf, tgt[g, c:min(L, c + 1024)])
            lo_g.append(lo); sz_g.append(sz)
        los.append(torch.cat(lo_g)); sizes.append(torch.cat(sz_g))
    sync()
    BITS.clear()
    BITS.extend(float((24.0 - torch.log2(sz.cpu().double())).sum()) for sz in sizes)   # ideal code length per segment (bits)
    out = []
    for lo, sz in zip(los, sizes):
        e = Enc()
        for l_, z_ in zip(lo.cpu().tolist(), sz.cpu().tolist()):
            e.encode(l_, z_)
        out.append(e.finish())
    return out


@torch.no_grad()
def step_path(model, n, start, pad, segs=None, blobs=None):
    """The token-by-token path for a group of segments of lengths n: with segs (the tokens), encode (decode-path zip) ->
    bytes; with blobs, decode -> token lists. Same model calls, shapes and order either way."""
    G, S = len(n), max(n)
    cache = StaticCache(config=model.config, max_cache_len=S, max_batch_size=G, device=DEV, dtype=model.dtype)
    cur = torch.full((G, 1), start, dtype=torch.long, device=DEV)
    encs = [Enc() for _ in range(G)] if segs is not None else None
    decs = [Dec(b) for b in blobs] if blobs is not None else None
    out = [[] for _ in range(G)]
    for t in range(S):
        o = model(input_ids=cur, past_key_values=cache, use_cache=True, cache_position=torch.tensor([t], device=DEV))
        cdf = freqs(o.logits[:, -1])                                     # [G, V]
        if segs is not None:
            tok = torch.tensor([segs[g][t] if t < n[g] else pad for g in range(G)], dtype=torch.long, device=DEV)
            lo, sz = bounds(cdf, tok)
            lo, sz = lo.cpu().tolist(), sz.cpu().tolist()
            for g in range(G):
                if t < n[g]:
                    encs[g].encode(lo[g], sz[g])
        else:
            tg = torch.tensor([decs[g].target() if t < n[g] else 0 for g in range(G)], dtype=torch.int32, device=DEV)
            tok = torch.searchsorted(cdf, tg[:, None], right=True)[:, 0].clamp(max=V - 1)
            lo, sz = bounds(cdf, tok)
            r = torch.stack([tok, lo.long(), sz.long()], 1).cpu().tolist()
            tk = []
            for g in range(G):
                if t < n[g]:
                    decs[g].update(r[g][1], r[g][2]); out[g].append(r[g][0]); tk.append(r[g][0])
                else:
                    tk.append(pad)
            tok = torch.tensor(tk, dtype=torch.long, device=DEV)
        cur = tok[:, None]
    if segs is not None:
        return [e.finish() for e in encs]
    return out


def main():
    global V
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype)).to(DEV).eval()
    V = model.config.vocab_size
    start = tok.convert_tokens_to_ids("<|endoftext|>")
    pad = start
    zip_forward(model, [[1, 2, 3, 4]], start); step_path(model, [3], start, pad, segs=[[5, 6, 7]]); sync()
    load_s = time.time() - t0
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for part in a.parts.split(","):
        d = Path(a.inputs, part)
        names = json.load(open(d / "_order.json"))[:a.limit_inputs or None]
        raw = {k: (d / k).read_bytes() for k in names}
        coded = {k: (minify_exact(v) if part == "pairlogs" else (v, False)) for k, v in raw.items()}
        segs, owner = [], []
        for k in names:
            ids = tok(coded[k][0].decode("utf-8"), add_special_tokens=False)["input_ids"]
            assert tok.decode(ids) == coded[k][0].decode("utf-8")
            for c in range(0, len(ids), a.segment):
                segs.append(ids[c:c + a.segment]); owner.append(k)
        G = max(1, a.kv_tokens // a.segment)
        groups = [list(range(i, min(i + G, len(segs)))) for i in range(0, len(segs), G)]
        meas = [] if a.ratio_only else groups if a.groups == 0 else groups[:a.groups]
        rows = []
        for gi, idx in enumerate(meas):
            gs = [segs[i] for i in idx]; n = [len(s) for s in gs]
            nbytes = sum(len(tok.decode(s).encode()) for s in gs)      # coded (minified) bytes of the group's text
            sync(); t = time.time(); bf = zip_forward(model, gs, start); sync(); zf = time.time() - t
            t = time.time(); bd = step_path(model, n, start, pad, segs=gs); sync(); zd = time.time() - t
            t = time.time(); back = step_path(model, n, start, pad, blobs=bd); sync(); u = time.time() - t
            exact_d = back == gs
            exact_f = None
            if a.check_forward:
                bf_back = step_path(model, n, start, pad, blobs=bf); sync()
                exact_f = sum(x == y for x, y in zip(bf_back, gs))
            r = dict(group=gi, segments=len(gs), tokens=sum(n), coded_bytes=nbytes, zip_forward_s=zf, zip_decodepath_s=zd, unzip_s=u,
                     archive_forward_bytes=sum(len(b) + 4 for b in bf), archive_decodepath_bytes=sum(len(b) + 4 for b in bd),
                     roundtrip_decodepath=exact_d, forward_archive_segments_exact=exact_f)
            rows.append(r); print(part, a.segment, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        fa_bytes = fa_s = 0.0
        fa_cb = 0
        fa_v1, fa_ideal = 0, 0.0
        if a.ratio_all or a.ratio_only:              # whole set, forward zip only (the unzip-path archive is within a few bytes)
            for gi, idx in enumerate(groups):
                gs = [segs[i] for i in idx]
                sync(); t = time.time(); bf = zip_forward(model, gs, start); sync(); fa_s += time.time() - t
                fa_bytes += sum(len(b) + 4 for b in bf)
                fa_v1 += sum(v1_bytes(b) for b in BITS); fa_ideal += sum(BITS) / 8
                fa_cb += sum(len(tok.decode(s).encode()) for s in gs)
            print(part, a.segment, "all groups: forward archive", int(fa_bytes), "v1 layout", fa_v1, "ideal", int(fa_ideal), "coded bytes", fa_cb, "s", round(fa_s, 2), flush=True)
        # bytes of the original input per coded byte (minified PairLogs is shorter): ratios on original bytes
        orig, cod = sum(len(v) for v in raw.values()), sum(len(c[0]) for c in coded.values())
        cb = sum(r["coded_bytes"] for r in rows) or 1; ob = cb * orig / cod
        res = dict(version="ilogs-v0.5 (ilogs-gpu-v1 recipe) in PyTorch", model=a.model, dtype=a.dtype, device=DEV, part=part, segment=a.segment,
                   inputs=len(names), segments_total=len(segs), group_segments=G, kv_tokens=a.kv_tokens, groups_total=len(groups),
                   groups_measured=len(rows), load_s=load_s, minified=part == "pairlogs", orig_bytes=orig, coded_bytes=cod,
                   ratio_forward_all=orig / fa_bytes if fa_bytes else None,
                   ratio_forward_all_v1layout=orig / (fa_v1 + sum(12 + vlen(n) for n in [1] * len(names))) if fa_bytes else None,
                   ratio_forward_all_ideal=orig / fa_ideal if fa_bytes else None, zip_forward_all_s=fa_s or None,
                   zip_forward_all_s_per_GB=load_s + fa_s / orig * 1e9 if fa_bytes else None, all_groups_coded_bytes=fa_cb or None,
                   ratio_forward=ob / sum(r["archive_forward_bytes"] for r in rows) if rows else None,
                   ratio_decodepath=ob / sum(r["archive_decodepath_bytes"] for r in rows) if rows else None,
                   zip_s_per_GB=load_s + sum(r["zip_forward_s"] for r in rows) / ob * 1e9,
                   unzip_s_per_GB=load_s + sum(r["unzip_s"] for r in rows) / ob * 1e9,
                   zip_decodepath_s_per_GB=load_s + sum(r["zip_decodepath_s"] for r in rows) / ob * 1e9,
                   roundtrip=all(r["roundtrip_decodepath"] for r in rows) if rows else None,
                   forward_archive_exact_segments=None if not a.check_forward else f"{sum(r['forward_archive_segments_exact'] for r in rows)}/{sum(r['segments'] for r in rows)}",
                   torch=torch.__version__, rows=rows)
        json.dump(res, open(Path(a.out, f"{part}_{a.segment}{'_ratio' if a.ratio_only else ''}.json"), "w"), indent=1)
        print("V05", json.dumps({k: v for k, v in res.items() if k != "rows"}), flush=True)


if __name__ == "__main__":
    main()
