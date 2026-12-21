"""Far-attention mass of Qwen3-0.6B-Base at 32K context, per layer and query head, with no training.

Decides which layers stay global in a local/global hybrid (window 1,024 plus 4 sink tokens). For each input (one 32,768-token
segment from position 0, JSONL minified with ilogs_research.minify.minify_exact where exact), a custom attention function sees q and k
after RoPE in every layer and computes the causal softmax in fp32, 1,024 queries at a time (the 32K x 32K matrix is never
stored). For queries at position >= 2,048 it accumulates, per layer and query head:
  mass_far   probability on keys at distance > 1,024, excluding positions 0-3
  mass_sink  probability on positions 0-3
averaged over queries in buckets [2K,4K) [4K,8K) [8K,16K) [16K,32K), then over inputs of a data type.

Cross-check (--ablate): on 1 input per type, NLL (nats/token, positions >= 8K) when ONE layer at a time uses window 1,024 + 4
sinks (flex_attention block mask) and all others stay global, plus a few all-but-K-global hybrids.
Writes data/agent_logs/results/attn_mass.json (numbers only, no text). Run: slurm_scripts/il02_attnmass.sbatch

--windows 512 1024 2048 (windows mode): for each window W and global set G, NLL (nats/token, by position bucket) when every layer
not in G uses exactly the training/engine rule (k <= p and (k >= p - (W - 1) or k < 4)), minus full attention; plus per-layer
far mass beyond 512 / 1024 / 2048. ARGS="--windows 512 1024 2048 --per-type 2 --out data/agent_logs/results/attn_windows.json"
"""
import argparse, glob, hashlib, json, os, time

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, AttentionInterface

from ilogs_research.minify import minify_exact

MODEL = glob.glob("/data20/chandan.singh/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/")[0]
D = "/data20/chandan.singh/data"
T, W, NS, QB = 32768, 1024, 4, 1024
BUCKETS = [(2048, 4096), (4096, 8192), (8192, 16384), (16384, 32768)]
OUT = "/data/chandan.singh/misc/ilogs/research/compress/data/agent_logs/results/attn_mass.json"


# ---------------------------------------------------------------- data
def prefix_lines(path, nbytes):
    with open(path, "rb") as f:
        raw = f.read(nbytes)
    return raw[: raw.rfind(b"\n") + 1]


def mini(raw):
    return minify_exact(raw)


def to_ids(tok, text):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    return ids[:T] if len(ids) >= T else None


def split_of(text):
    h = hashlib.sha1(text.encode("utf-8", "replace")).digest()  # same rule as research/compress/ilogs_research/finetune/prepare.py
    return 1 if int.from_bytes(h[8:12], "little") % 1000 < 5 else 0


def parquet_texts(src, max_rows=None):
    for f in sorted(glob.glob(f"{D}/agent_logs/sessions/{src}/part-*.parquet")):
        for b in pq.ParquetFile(f).iter_batches(batch_size=1 if max_rows else 256, columns=["text"]):
            for t in b.column("text").to_pylist():
                yield t


def concat_to_T(tok, texts, chars=800_000):
    buf, n = [], 0
    for t in texts:
        buf.append(t); n += len(t)
        if n >= chars:
            break
    return to_ids(tok, "\n".join(buf))


def inputs(tok, per_type):
    out = {}
    # (1) agent logs: largest PairLogsLong sessions, minified
    files = sorted(glob.glob(f"{D}/pairlogs/sessions/entire-*.jsonl"), key=os.path.getsize, reverse=True)
    out["agent_logs"] = []
    for p in files:
        raw, m = mini(prefix_lines(p, 600_000))
        ids = to_ids(tok, raw.decode("utf-8", "replace"))
        if ids:
            out["agent_logs"].append(dict(name=os.path.basename(p), minified=m, ids=ids))
        if len(out["agent_logs"]) == per_type:
            break
    # (2) prose: FineWeb-Edu validation pages (split 1 of the sha1 rule), concatenated; no Wikipedia hosts
    pages = []
    for f in sorted(glob.glob(f"{D}/agent_logs/sessions/fineweb_edu/part-*.parquet")):
        t = pq.read_table(f, columns=["text", "meta"])
        for text, meta in zip(t.column("text").to_pylist(), t.column("meta").to_pylist()):
            if "wikipedia" in (meta or "").lower() or "wiki" in json.loads(meta or "{}").get("url", "").lower():
                continue
            if split_of(minify_exact(text.encode())[0].decode("utf-8", "replace")) == 1:
                pages.append(text)
        if sum(map(len, pages)) > per_type * 220_000:
            break
    out["prose"], i = [], 0
    while len(out["prose"]) < per_type and i < len(pages):
        buf, n, j = [], 0, i
        while j < len(pages) and n < 200_000:
            buf.append(pages[j]); n += len(pages[j]); j += 1
        ids = to_ids(tok, "\n\n".join(buf))
        if ids:
            out["prose"].append(dict(name=f"fineweb_edu_val_pages_{i}_{j}", minified=False, ids=ids))
        i = j
    # (3) code
    out["code"] = []
    for p in sorted(glob.glob(f"{D}/heldout/code_*.py.txt"))[:per_type]:
        ids = to_ids(tok, open(p, encoding="utf-8", errors="replace").read(400_000))
        if ids:
            out["code"].append(dict(name=os.path.basename(p), minified=False, ids=ids))
    # (4) JSON documents: largest MongoDB sample collections, minified
    files = sorted(glob.glob(f"{D}/mongodb_sample/collections/*.jsonl"), key=os.path.getsize, reverse=True)
    out["json_docs"] = []
    for p in files:
        raw, m = mini(prefix_lines(p, 400_000))
        ids = to_ids(tok, raw.decode("utf-8", "replace"))
        if ids:
            out["json_docs"].append(dict(name=os.path.basename(p), minified=m, ids=ids))
        if len(out["json_docs"]) == per_type:
            break
    # (5) system logs: one segment per source, docs concatenated, each doc prefix minified where exact
    out["system_logs"] = []
    for src in ["clp_postgresql", "clp_hive", "cowrie_honeypot", "otrf_security", "clp_spark_events"]:
        if not glob.glob(f"{D}/agent_logs/sessions/{src}/part-*.parquet"):
            continue
        texts, flags = [], []
        for t in parquet_texts(src, max_rows=True):
            raw = t[:800_000].encode("utf-8", "replace")
            raw = raw[: raw.rfind(b"\n") + 1] or raw
            c, m = mini(raw); texts.append(c.decode("utf-8", "replace")); flags.append(m)
            if sum(map(len, texts)) >= 800_000:
                break
        ids = concat_to_T(tok, texts)
        if ids:
            out["system_logs"].append(dict(name=src, minified=bool(all(flags)), ids=ids))
        if len(out["system_logs"]) == per_type:
            break
    return out


# ---------------------------------------------------------------- attention with measurement / windowing
class State:
    measure = False
    acc = None          # [L, H, nbuckets, 2] sums (far, sink)
    accw = None         # [L, H, nbuckets, len(FAR_AT)] sums of mass at distance > d (excluding sinks), d in FAR_AT
    cnt = None          # [nbuckets] queries per bucket
    windowed = set()
    block_mask = None


FAR_AT = (512, 1024, 2048)


S = State()


@torch.no_grad()
def measure(layer, q, k):
    """q [1,H,T,d], k [1,KV,T,d] after RoPE; accumulate far/sink mass for queries >= 2048 in blocks of QB."""
    H, KV, n = q.shape[1], k.shape[1], q.shape[2]
    kk = k[0].float().repeat_interleave(H // KV, 0)          # [H,T,d]
    scale = q.shape[-1] ** -0.5
    for s in range(2048, n, QB):
        e = min(s + QB, n)
        qq = q[0, :, s:e].float()                             # [H,B,d]
        lg = torch.matmul(qq, kk[:, :e].transpose(1, 2)) * scale   # [H,B,e]
        qi = torch.arange(s, e, device=q.device)[:, None]
        kj = torch.arange(e, device=q.device)[None, :]
        lg.masked_fill_(kj > qi, float("-inf"))
        p = torch.softmax(lg, -1)
        sink = p[:, :, :NS].sum(-1)                            # [H,B]
        farm = ((qi - kj > W) & (kj >= NS)).float()            # [B,e]
        far = (p * farm).sum(-1)
        b = [i for i, (lo, hi) in enumerate(BUCKETS) if lo <= s < hi][0]  # blocks never straddle buckets
        S.acc[layer, :, b, 0] += far.sum(-1).double()
        S.acc[layer, :, b, 1] += sink.sum(-1).double()
        if S.accw is not None:
            for i, dd in enumerate(FAR_AT):
                S.accw[layer, :, b, i] += (p * ((qi - kj > dd) & (kj >= NS)).float()).sum(-1).sum(-1).double()
        if layer == 0:
            S.cnt[b] += e - s


_flex = None


def mixed_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    global _flex
    L = module.layer_idx
    if S.measure:
        measure(L, query, key)
    if L in S.windowed:
        if _flex is None:
            from torch.nn.attention.flex_attention import flex_attention
            _flex = torch.compile(flex_attention, dynamic=False)
        o = _flex(query, key, value, block_mask=S.block_mask, scale=scaling, enable_gqa=True)
    else:
        o = F.scaled_dot_product_attention(query, key, value, is_causal=True, scale=scaling, enable_gqa=True)
    return o.transpose(1, 2).contiguous(), None


AttentionInterface.register("ilogs_mixed", mixed_attention)


def make_block_mask(n, dev, window=None):
    """window=None: the original cross-check mask (distance <= W, i.e. W + 1 keys incl. the query).
    window=w: exactly the training / engine rule of research/compress/ilogs_research/finetune/kernels.window_visible: k <= p and (k >= p - (w - 1) or k < 4)."""
    from torch.nn.attention.flex_attention import create_block_mask

    if window is None:
        def mm(b, h, qi, kj):
            return (kj <= qi) & ((qi - kj <= W) | (kj < NS))
    else:
        def mm(b, h, qi, kj):
            return (kj <= qi) & ((kj >= qi - (window - 1)) | (kj < NS))
    return create_block_mask(mm, None, None, n, n, device=dev)


NLL_BUCKETS = [(0, 1024), (1024, 4096), (4096, 8192), (8192, 16384), (16384, 32768)]


@torch.no_grad()
def nll_buckets(model, ids):
    """Summed NLL (nats) and token counts per NLL_BUCKETS position bucket (position of the predicted token's context end)."""
    x = torch.tensor([ids], device="cuda")
    h = model.model(input_ids=x, use_cache=False).last_hidden_state[0]
    tot, cnt = np.zeros(len(NLL_BUCKETS)), np.zeros(len(NLL_BUCKETS))
    for s in range(0, len(ids) - 1, 1024):  # 1024-blocks never straddle a bucket edge
        e = min(s + 1024, len(ids) - 1)
        lg = model.lm_head(h[s:e]).float()
        b = [i for i, (lo, hi) in enumerate(NLL_BUCKETS) if lo <= s < hi][0]
        tot[b] += F.cross_entropy(lg, x[0, s + 1:e + 1], reduction="sum").item(); cnt[b] += e - s
    return tot, cnt


def windows_mode(a, model, data):
    """NLL cost of hybrids (all layers windowed except a global set) at several windows, by type and position bucket,
    plus per-layer far mass beyond each distance in FAR_AT. Untrained base, no healing."""
    t0 = time.time()
    L, H = model.config.num_hidden_layers, model.config.num_attention_heads
    gsets = {"g" + "_".join(map(str, g)): set(g) for g in (tuple(int(x) for x in s.split(",")) for s in a.global_sets)}
    res = dict(model="Qwen3-0.6B-Base", T=T, sinks=NS, windows=a.windows, global_sets={k: sorted(v) for k, v in gsets.items()},
               far_at=list(FAR_AT), buckets=BUCKETS, nll_buckets=NLL_BUCKETS,
               rule="windowed layer: query p sees key k iff k <= p and (k >= p - (W - 1) or k < 4) (kernels.window_visible)",
               note="nll in nats/token; delta = hybrid - full attention; far mass excludes positions 0-3; types weighted equally in 'overall'",
               types={})
    masks = {w: make_block_mask(T, "cuda", w) for w in a.windows}
    for typ, items in data.items():
        items = items[:a.per_type]
        accw = []
        sums = {"full": [np.zeros(len(NLL_BUCKETS)), np.zeros(len(NLL_BUCKETS))]}
        for d in items:
            S.acc = torch.zeros(L, H, len(BUCKETS), 2, dtype=torch.float64, device="cuda")
            S.accw = torch.zeros(L, H, len(BUCKETS), len(FAR_AT), dtype=torch.float64, device="cuda")
            S.cnt = torch.zeros(len(BUCKETS), dtype=torch.float64, device="cuda")
            S.measure, S.windowed = True, set()
            tot, cnt = nll_buckets(model, d["ids"])  # full attention; measures mass in the same forward
            S.measure = False
            accw.append((S.accw / S.cnt[None, None, :, None]).cpu().numpy())
            sums["full"][0] += tot; sums["full"][1] += cnt
            for w in a.windows:
                S.block_mask = masks[w]
                for gn, g in gsets.items():
                    S.windowed = set(range(L)) - g
                    t, c = nll_buckets(model, d["ids"])
                    k = f"W{w}_{gn}"
                    sums.setdefault(k, [np.zeros(len(NLL_BUCKETS)), np.zeros(len(NLL_BUCKETS))])
                    sums[k][0] += t; sums[k][1] += c
            S.windowed = set()
            print(typ, d["name"], f"{time.time() - t0:.0f}s", flush=True)
        S.accw = None
        full = sums["full"][0] / sums["full"][1]
        row = dict(inputs=[d["name"] for d in items], nll_full=full.round(5).tolist(),
                   nll_full_all=round(float(sums["full"][0].sum() / sums["full"][1].sum()), 5), delta={}, delta_all={},
                   far_layer_by_bucket={str(dd): np.mean(accw, 0)[..., i].mean(1).round(5).tolist() for i, dd in enumerate(FAR_AT)})
        for k, (t, c) in sums.items():
            if k != "full":
                row["delta"][k] = (t / c - full).round(5).tolist()
                row["delta_all"][k] = round(float(t.sum() / c.sum() - sums["full"][0].sum() / sums["full"][1].sum()), 5)
        res["types"][typ] = row
        json.dump(res, open(a.out, "w"), indent=1)
    ty = list(res["types"].values())
    keys = list(ty[0]["delta"])
    res["overall"] = dict(
        delta_by_bucket={k: np.mean([r["delta"][k] for r in ty], 0).round(5).tolist() for k in keys},
        delta_all={k: round(float(np.mean([r["delta_all"][k] for r in ty])), 5) for k in keys},
        far_layer_16_32k={str(dd): np.mean([np.array(r["far_layer_by_bucket"][str(dd)])[:, 3] for r in ty], 0).round(5).tolist() for dd in FAR_AT},
        far_layer_allbuckets={str(dd): np.mean([np.array(r["far_layer_by_bucket"][str(dd)]).mean(1) for r in ty], 0).round(5).tolist() for dd in FAR_AT})
    res["elapsed_s"] = round(time.time() - t0, 1)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res["overall"]["delta_all"]), f"done {time.time() - t0:.0f}s", flush=True)


@torch.no_grad()
def nll(model, ids, start=8192):
    x = torch.tensor([ids], device="cuda")
    h = model.model(input_ids=x, use_cache=False).last_hidden_state[0]
    tot, n = 0.0, 0
    for s in range(start, len(ids) - 1, 2048):
        e = min(s + 2048, len(ids) - 1)
        lg = model.lm_head(h[s:e]).float()
        tot += F.cross_entropy(lg, x[0, s + 1:e + 1], reduction="sum").item(); n += e - s
    return tot / n


def check():
    """Exactness checks: flex window mask vs a dense fp32 reference; measure() vs eager attention probabilities."""
    from torch.nn.attention.flex_attention import flex_attention
    n = T; torch.manual_seed(0)
    q = torch.randn(1, 16, n, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 8, n, 128, device="cuda", dtype=torch.bfloat16) * 3
    v = torch.randn(1, 8, n, 128, device="cuda", dtype=torch.bfloat16)
    o = torch.compile(flex_attention, dynamic=False)(q, k, v, block_mask=make_block_mask(n, "cuda"), scale=128 ** -.5, enable_gqa=True)
    kk, vv = k[0].float().repeat_interleave(2, 0), v[0].float().repeat_interleave(2, 0)
    for s in (0, 5000, 31000):
        i = torch.arange(s, s + 256, device="cuda")[:, None]; j = torch.arange(n, device="cuda")[None]
        lg = (q[0, :, s:s + 256].float() @ kk.transpose(1, 2)) * 128 ** -.5
        lg[:, ~((j <= i) & ((i - j <= W) | (j < NS)))] = float("-inf")
        print("flex max abs err at", s, (o[0, :, s:s + 256].float() - torch.softmax(lg, -1) @ vv).abs().max().item())
    q, k = q[:, :, :4096], k[:, :, :4096]
    S.acc = torch.zeros(1, 16, len(BUCKETS), 2, dtype=torch.float64, device="cuda"); S.cnt = torch.zeros(len(BUCKETS), dtype=torch.float64, device="cuda")
    measure(0, q, k)
    p = torch.softmax(((q[0].float() @ k[0].float().repeat_interleave(2, 0).transpose(1, 2)) * 128 ** -.5).masked_fill(
        torch.ones(4096, 4096, device="cuda", dtype=torch.bool).triu(1), float("-inf")), -1)[:, 2048:]
    i = torch.arange(2048, 4096, device="cuda")[:, None]; j = torch.arange(4096, device="cuda")[None]
    far = (p * ((i - j > W) & (j >= NS))).sum(-1).mean(-1); sink = p[:, :, :NS].sum(-1).mean(-1)
    print("measure far err", (S.acc[0, :, 0, 0] / S.cnt[0] - far).abs().max().item(), "sink err", (S.acc[0, :, 0, 1] / S.cnt[0] - sink).abs().max().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-type", type=int, default=4)
    ap.add_argument("--ablate", type=int, default=1, help="inputs per type for the windowing NLL cross-check (0: skip)")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--abl-layers", type=int, default=0, help="smoke test: ablate only the first N layers (0: all)")
    ap.add_argument("--check", action="store_true", help="exactness checks of the flex mask and of measure(), then exit")
    ap.add_argument("--windows", type=int, nargs="*", default=None,
                    help="windows mode: NLL cost of hybrids at these windows (e.g. 512 1024 2048) instead of the mass/ablation run")
    ap.add_argument("--global-sets", nargs="*", default=["1,11,16,21", "1,6,11,16,21,24"],
                    help="windows mode: global layer sets (base layer ids, comma-separated)")
    a = ap.parse_args()
    if a.check:
        return check()
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    data = inputs(tok, a.per_type)
    print({k: [d["name"] for d in v] for k, v in data.items()}, f"{time.time() - t0:.0f}s data", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="ilogs_mixed").cuda().eval()
    if a.windows:
        return windows_mode(a, model, data)
    cfg = model.config
    L, H = cfg.num_hidden_layers, cfg.num_attention_heads
    res = dict(model="Qwen3-0.6B-Base", T=T, window=W, sinks=NS, query_block=QB, buckets=BUCKETS,
               note="mass_far: prob on keys at distance > window excluding positions 0..sinks-1; mass_sink: prob on 0..sinks-1; "
                    "per [layer][head][bucket]; NLL in nats/token over positions >= 8192",
               types={})
    for typ, items in data.items():
        accs, per_input = [], []
        for d in items:
            S.acc = torch.zeros(L, H, len(BUCKETS), 2, dtype=torch.float64, device="cuda")
            S.cnt = torch.zeros(len(BUCKETS), dtype=torch.float64, device="cuda")
            S.measure, S.windowed = True, set()
            t1 = time.time()
            with torch.no_grad():
                model.model(input_ids=torch.tensor([d["ids"]], device="cuda"), use_cache=False)
            S.measure = False
            m = (S.acc / S.cnt[None, None, :, None]).cpu().numpy()       # [L,H,B,2]
            accs.append(m)
            per_input.append(dict(name=d["name"], minified=d["minified"], ntok=len(d["ids"]),
                                  far_layer_16_32k=m[:, :, 3, 0].mean(1).round(5).tolist()))
            print(typ, d["name"], f"{time.time() - t1:.1f}s", flush=True)
        m = np.mean(accs, 0)
        res["types"][typ] = dict(inputs=per_input, mass_far=m[..., 0].round(5).tolist(), mass_sink=m[..., 1].round(5).tolist())
    allm = np.mean([np.array(v["mass_far"]) for v in res["types"].values()], 0)   # [L,H,B], types weighted equally
    alls = np.mean([np.array(v["mass_sink"]) for v in res["types"].values()], 0)
    res["overall"] = dict(far_layer_by_bucket=allm.mean(1).round(5).tolist(), sink_layer_by_bucket=alls.mean(1).round(5).tolist(),
                          far_layer_allbuckets=allm.mean((1, 2)).round(5).tolist())
    far16 = allm[:, :, 3]
    top = np.dstack(np.unravel_index(np.argsort(-far16, axis=None)[:24], far16.shape))[0]
    res["overall"]["top_heads_16_32k"] = [dict(layer=int(l), head=int(h), far=round(float(far16[l, h]), 5),
                                               per_type={t: round(float(np.array(v["mass_far"])[l, h, 3]), 5) for t, v in res["types"].items()})
                                          for l, h in top]
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"mass done {time.time() - t0:.0f}s", flush=True)

    if a.ablate:
        S.block_mask = make_block_mask(T, "cuda")
        by_far = list(np.argsort(-far16.mean(1)))
        abl = dict(per_type={}, configs={})
        hybrids = {f"global_top{k}_far": set(int(x) for x in by_far[:k]) for k in (2, 3, 4, 6, 8)}
        hybrids["all_local"] = set()
        for typ, items in data.items():
            d = items[0]
            S.windowed = set(); base = nll(model, d["ids"])
            row = dict(name=d["name"], base=round(base, 5), layer_delta=[], hybrid_delta={})
            for l in range(a.abl_layers or L):
                S.windowed = {l}; row["layer_delta"].append(round(nll(model, d["ids"]) - base, 5))
            for nm, keep in hybrids.items():
                S.windowed = set(range(L)) - keep; row["hybrid_delta"][nm] = round(nll(model, d["ids"]) - base, 5)
            abl["per_type"][typ] = row
            print(typ, "ablate", row["layer_delta"], row["hybrid_delta"], f"{time.time() - t0:.0f}s", flush=True)
            res["ablation"] = abl; json.dump(res, open(a.out, "w"), indent=1)
        # hybrids keeping the layers with the largest mean single-layer NLL cost global
        cost = np.mean([r["layer_delta"] for r in abl["per_type"].values()], 0)
        by_cost = list(np.argsort(-cost))
        abl["configs"] = dict(by_far=[int(x) for x in by_far], by_nll_cost=[int(x) for x in by_cost],
                              hybrids_far={k: sorted(v) for k, v in hybrids.items()})
        abl["hybrid_cost_delta"] = {}
        for k in (2, 3, 4, 6, 8):
            keep = set(int(x) for x in by_cost[:k]); abl["configs"][f"global_top{k}_cost"] = sorted(keep)
            for typ, items in data.items():
                d = items[0]; S.windowed = set(); base = abl["per_type"][typ]["base"]
                S.windowed = set(range(L)) - keep
                abl["per_type"][typ]["hybrid_delta"][f"global_top{k}_cost"] = round(nll(model, d["ids"]) - base, 5)
        S.windowed = set()
        res["ablation"] = abl
    res["elapsed_s"] = round(time.time() - t0, 1)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
