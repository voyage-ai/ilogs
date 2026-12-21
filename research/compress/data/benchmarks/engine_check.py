"""Check and time ilogs/engine.Qwen3Engine (v8 work: the coder without vLLM).

1) Exactness: B segments of a minified PairLogsLong session ([start] + T tokens each) through
   a) zip layout: every row of every segment in one forward;
   b) plain decode: one row per segment per call (positions 0, 1, ...), other slots;
   c) verify layout: a random 1..QPT rows per segment per call (as speculative unzip), other slots;
   and the logits rows of b) and c) must equal a) bit for bit.
2) Sanity: max |logit - HF logit| and argmax agreement against transformers on segment 0 (not exact; bf16 kernels differ).
3) Speed (CUDA events, median of 20): one step = forward + logits for S slots at context P, eager and as a CUDA graph,
   with 1 row per slot (plain) and QPT rows per slot (verify).
Writes data/benchmarks/results/v8_engine/engine_check_<model>.json.
    python data/benchmarks/engine_check.py [--model /data20/chandan.singh/models/ilogs-lm-0.02]
"""
import argparse, json, random, sys, time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
FILE = "/data20/chandan.singh/data/pairlogs/sessions/entire-97a8457ea218b225.jsonl"
START = 151643


def timed(fn, n=20):
    for _ in range(3):
        fn()
    ts = []
    for _ in range(n):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); fn(); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1))
    ts.sort()
    return round(ts[n // 2], 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data20/chandan.singh/models/ilogs-lm-0.02")
    ap.add_argument("--B", type=int, default=4)
    ap.add_argument("--T", type=int, default=600)
    ap.add_argument("--kv", default="bf16", choices=["bf16", "fp8", "fp8v4"])
    ap.add_argument("--fuse", action="store_true")
    ap.add_argument("--split-gemm", action="store_true")
    ap.add_argument("--window", type=int, default=0, help="sliding window W (plus 4 sinks) on every layer but --global-layers")
    ap.add_argument("--global-layers", default="", help="comma-separated layer indices that stay global with --window")
    ap.add_argument("--ring-rows", type=int, default=0, help="ring cache for windowed layers (Qwen3Engine ring_rows); zip layout a) then runs in chunks of this many positions")
    ap.add_argument("--zip-qt", type=int, default=0, help="positions per attention tile in the zip layout a) (0: the engine's qzip)")
    ap.add_argument("--attn-split", type=int, default=0, help="split-K attention of global layers over chunks of this many keys")
    a = ap.parse_args()
    from ilogs.engine.qwen3 import Qwen3Engine, tiles_for, QPT
    from ilogs_research.minify import minify_exact
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    raw, _ = minify_exact(Path(FILE).read_bytes())
    ids = tok(raw.decode("utf-8", "ignore"), add_special_tokens=False)["input_ids"]
    B, T = a.B, a.T
    segs = [[START] + ids[b * T:(b + 1) * T] for b in range(B)]
    n = T + 1
    KV = torch.bfloat16 if a.kv == "bf16" else torch.float8_e4m3fn
    import json as _j
    L = _j.load(open(Path(a.model) / "config.json"))["num_hidden_layers"]
    gl = {int(x) for x in a.global_layers.split(",") if x}
    WIN = [0 if (not a.window or l in gl) else a.window for l in range(L)]
    EXTRA = dict(v4=a.kv == "fp8v4", windows=WIN, ring_rows=a.ring_rows, attn_split=a.attn_split)
    eng = Qwen3Engine(a.model, slots=3 * B, max_len=n + 16, kv_dtype=KV, fuse=a.fuse, split_gemm=a.split_gemm, **EXTRA)
    a.zip_qt = a.zip_qt or eng.qzip
    vq = max(eng.qdec, 4)  # verify tiles as in the coder with 3 drafts
    res = dict(model=Path(a.model).name, B=B, T=T, QPT=QPT, qdec=eng.qdec, verify_qt=vq, attn_split=a.attn_split, zip_qt=a.zip_qt, kv=a.kv, fuse=a.fuse, window=a.window, global_layers=sorted(gl), ring_rows=a.ring_rows,
               ring=eng.ring)
    dev = "cuda"
    # a) zip layout
    C = a.ring_rows or n
    parts = []
    for c0 in range(0, n, C):
        c1 = min(n, c0 + C)
        toks = torch.tensor([t for s in segs for t in s[c0:c1]], device=dev)
        rs, rp, tl_ = tiles_for(list(range(B)), [c0] * B, [c1 - c0] * B, qt=a.zip_qt)
        with torch.no_grad():
            parts.append(eng.logits(eng.forward(toks, rs, rp, tl_, qt=a.zip_qt)).view(B, c1 - c0, -1))
    ref = torch.cat(parts, 1)
    # b) plain decode in slots B..2B-1
    bad_b = 0
    for j in range(n):
        tk = torch.tensor([s[j] for s in segs], device=dev)
        rs, rp, tl_ = tiles_for(list(range(B, 2 * B)), [j] * B, [1] * B, qt=eng.qdec)
        lg = eng.logits(eng.forward(tk, rs, rp, tl_, qt=eng.qdec))
        bad_b += int((lg != ref[:, j]).any(-1).sum())
    res["plain_rows_differing"] = bad_b
    # c) verify layout in slots 2B..3B-1
    rng = random.Random(0)
    done = [0] * B
    bad_c = 0; calls = 0
    while min(done) < n:
        cnt = [min(rng.randint(1, vq), n - d) for d in done]
        sl = [2 * B + b for b in range(B) if cnt[b] > 0]
        st = [done[b] for b in range(B) if cnt[b] > 0]
        ct = [cnt[b] for b in range(B) if cnt[b] > 0]
        tk = torch.tensor([segs[b][done[b] + i] for b in range(B) if cnt[b] > 0 for i in range(cnt[b])], device=dev)
        rs, rp, tl_ = tiles_for(sl, st, ct, qt=vq)
        lg = eng.logits(eng.forward(tk, rs, rp, tl_, qt=vq))
        r = 0
        for b in range(B):
            for i in range(cnt[b]):
                bad_c += int((lg[r] != ref[b, done[b] + i]).any()); r += 1
            done[b] += cnt[b]
        calls += 1
    res["verify_rows_differing"] = bad_c
    res["verify_calls"] = calls
    res["rows_checked"] = B * n
    print(json.dumps(res), flush=True)
    # 2) HF sanity
    from transformers import AutoModelForCausalLM
    hf = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
    with torch.no_grad():
        hl = hf(torch.tensor([segs[0]], device=dev)).logits[0].float()
    e = ref[0].float()
    res["hf_max_abs_diff"] = round(float((hl - e).abs().max()), 4)
    res["hf_argmax_agree"] = round(float((hl.argmax(-1) == e.argmax(-1)).float().mean()), 4)
    nll = lambda L: float(torch.nn.functional.cross_entropy(L[:-1], torch.tensor(segs[0][1:], device=dev)))  # noqa: E731
    res["nll_engine"], res["nll_hf"] = round(nll(e), 5), round(nll(hl), 5)
    res["nll_engine_all_segments"] = round(sum(float(torch.nn.functional.cross_entropy(ref[b, :-1].float(), torch.tensor(segs[b][1:], device=dev))) for b in range(B)) / B, 5)
    del hf; torch.cuda.empty_cache()
    print(json.dumps(res), flush=True)
    # 3) speed
    del eng; torch.cuda.empty_cache()
    sp = []
    for S, P, ML in ((170, 1024, 2112), (170, 256, 2112), (64, 4096, 8224), (32, 16384, 16448)):
        e2 = Qwen3Engine(a.model, slots=S, max_len=ML, kv_dtype=KV, fuse=a.fuse, split_gemm=a.split_gemm, **EXTRA)
        for c in e2.kc + e2.vc:
            c.copy_((torch.randn(c.shape, device=dev) * (40 if c.dtype == torch.uint8 else 1)).abs().to(c.dtype) if c.dtype == torch.uint8 else torch.randn(c.shape, device=dev).to(c.dtype))
        for c in (e2.vs or []):
            c.fill_(0.05)
        for rows in (1, QPT):
            M = S * rows
            tk = torch.randint(0, 30000, (M,), device=dev)
            rs, rp, tl_ = tiles_for(list(range(S)), [P] * S, [rows] * S)
            lg = torch.empty(M, e2.V, dtype=torch.bfloat16, device=dev)
            step = lambda: e2.logits(e2.forward(tk, rs, rp, tl_), out=lg)  # noqa: E731
            eager = timed(step)
            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                step()
            torch.cuda.current_stream().wait_stream(s)
            with torch.cuda.graph(g):
                step()
            graph = timed(g.replay)
            # parts: attention only, gemms only (rough)
            sp.append(dict(S=S, P=P, rows_per_slot=rows, M=M, eager_ms=eager, graph_ms=graph,
                           kv_read_gb=round(2 * e2.L * S * (P + rows) * e2.NKV * e2.D * e2.kc[0].element_size() / 1e9, 2),
                           kv_mb_per_slot=round(e2.kv_bytes() / S / 1e6, 1)))
            print(json.dumps(sp[-1]), flush=True)
            del g
        del e2; torch.cuda.empty_cache()
    res["speed"] = sp
    # checks of v9's decode tiles (qdec) and split-K attention go to v9_split; earlier ones stay in v8_engine
    new = eng.qdec != QPT or a.attn_split
    out = ROOT / "data/benchmarks/results" / ("v9_split" if new else "v8_engine"); out.mkdir(parents=True, exist_ok=True)
    (out / f"engine_check_{res['model']}_{a.kv}{'_fuse' if a.fuse else ''}{'_split' if a.split_gemm else ''}{f'_zq{a.zip_qt}' if a.zip_qt != 8 else ''}{f'_w{a.window}' if a.window else ''}{f'_ring{a.ring_rows}' if a.ring_rows else ''}{f'_qd{eng.qdec}' if eng.qdec != QPT else ''}{f'_as{a.attn_split}' if a.attn_split else ''}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
