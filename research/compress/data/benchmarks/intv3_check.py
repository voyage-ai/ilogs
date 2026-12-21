"""ilogs/engine/intv3.py against the ilogs-int-v3 test vector (data/agent_logs/results/v11/int_v3_test_vector.json):
the short rows prefilled half and decoded one token per call; the long row (crossing the window) prefilled in calls of 256
positions with ring caches for the windowed layers (as EngineCoder zip) and its tail decoded one token per call. Hashes of
the embedding, logits and CDF bounds must equal the reference's. Also times the int8 head against v2's int16 head.
Writes data/benchmarks/results/v14_int/intv3_check.json."""
import json, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs.engine.qwen3 import ring_sizes  # noqa: E402
from ilogs.engine.intv2 import tiles_for  # noqa: E402
from ilogs.engine.intv3 import IntV3Fast  # noqa: E402
from ilogs.engine.intv2_ref import sha  # noqa: E402

K4 = "--k4" in sys.argv  # the v15 draft: global layers with K4 keys (research/compress/ilogs_research/finetune/intv4_k4_draft.py)
R11 = ROOT / "data/agent_logs/results/v11"
VEC = R11 / "int_v4_k4_test_vector.json" if K4 else next(R11 / f for f in ("int_v3_test_vector.json", "int_v3_provisional_test_vector.json") if (R11 / f).exists())
if "--vec" in sys.argv:
    VEC = Path(sys.argv[sys.argv.index("--vec") + 1])
V = json.load(open(VEC))
res = dict(model=V["model"], model_sha256=V["model_sha256"], vector=str(VEC.name))


def run(name, chunk, decode_from, ring_rows):
    ref = V[name].get("cuda") or V[name]["cpu"]
    toks = torch.tensor(V[name]["tokens"], device="cuda")
    B, T = toks.shape
    m0 = IntV3Fast(V["model"], 1, 8)  # windows from the file
    win = [w[0] if w else 0 for w in m0.win]
    del m0
    rings = ring_sizes(win, ring_rows, T + 8) if ring_rows else None
    m = IntV3Fast(V["model"], B, T + 8, ring=rings, k4=K4)
    emb_ok = sha(m.emb32[toks].to(torch.int64)) == ref["embedding"]
    X = torch.zeros(B, T, 1024, dtype=torch.int64, device="cuda")
    for a in range(0, decode_from, chunk):
        n = min(chunk, decode_from - a)
        rs, rp, tl_ = tiles_for(list(range(B)), [a] * B, [n] * B, 16)
        X[:, a:a + n] = m.forward_rows(toks[:, a:a + n].reshape(-1), rs, rp, tl_, 16).view(B, n, -1)
    for t in range(decode_from, T):
        rs, rp, tl_ = tiles_for(list(range(B)), [t] * B, [1] * B, 8)
        X[:, t] = m.forward_rows(toks[:, t], rs, rp, tl_, 8)
    lg = m.head_logits(X.reshape(-1, 1024))
    lo, hi = m.bounds(lg.to(torch.int64), torch.roll(toks, -1, 1).reshape(-1))
    r = dict(rows=B, T=T, prefill_chunk=chunk, decoded=T - decode_from, ring_rows=ring_rows,
             embedding=emb_ok, logits=sha(lg, "<i4") == ref["logits"], bounds=sha(torch.stack([lo, hi])) == ref["bounds"])
    print(name, r, flush=True)
    return r, m, X


res["short"], m, X = run("short", 16, V["short"]["tokens"] and len(V["short"]["tokens"][0]) // 2, 0)
LC = [tuple(int(v) for v in x.split(",")) for x in sys.argv[sys.argv.index("--long") + 1].split(";")] if "--long" in sys.argv else [(256, 256, 64)]
for k, (ch, rr, dec) in enumerate(LC):  # --long "chunk,ring_rows,decoded;...": the long row under several zip/unzip shapes
    res["long" if k == 0 else f"long_{ch}_{rr}_{dec}"], _, _ = run("long", ch, len(V["long"]["tokens"][0]) - dec, rr)
if "wrap" in V:  # 8,192 tokens (2026-12-10): prefill in calls of 256 with ring caches, the last 64 decoded; many window wraps
    res["wrap"], _, _ = run("wrap", 256, len(V["wrap"]["tokens"][0]) - 64, 256)
if "sat" in V:  # 2026-12-10: a row whose residual saturates (+-(2^31 - 1)); its token ids live in a side file (tokens_file)
    import numpy as _np
    V["sat"]["tokens"] = _np.load(V["sat"]["tokens_file"]).tolist()
    res["sat"], _, _ = run("sat", 16, len(V["sat"]["tokens"][0]) - 16, 256)
if "split" in V:  # 16,384 tokens: its decode steps use split-K attention on the global layers (>= 8,192 keys)
    res["split"], _, _ = run("split", 1024, len(V["split"]["tokens"][0]) - 64, 1024)  # ring rows >= rows per call
# head time: int8 head of v3 for 130 and 2,048 rows
x = X.reshape(-1, 1024)
for R in (130, 520, 2048):
    xs = x[torch.randint(0, x.shape[0], (R,), device="cuda")]
    for _ in range(3): m.head_logits(xs, tmax=True)
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(20): m.head_logits(xs, tmax=True)
    torch.cuda.synchronize()
    res[f"head_ms_{R}"] = (time.time() - t0) / 20 * 1000
    print("int8 head", R, "rows", round(res[f"head_ms_{R}"], 3), "ms", flush=True)
out = ROOT / "data/benchmarks/results/v14_int"; out.mkdir(parents=True, exist_ok=True)
name = "intv4_k4_check.json" if K4 else "intv3_check.json"
if "full" in VEC.name:  # v14.1 full-vocabulary vector: its own result file
    name = name.replace("_check", "_full_check")
dst = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else out / name  # --out: e.g. a per-model check file
json.dump(res, open(dst, "w"), indent=1)
