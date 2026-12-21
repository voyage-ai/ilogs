"""Estimated step-time factors from report 01b Table 9 kernel shares (measured) under structural changes (estimates)."""
# shares of GPU kernel time: linear, lmhead, attn, norm, coder, other; host = share of wall not on GPU
P = {"unzip 8192 spec8": dict(lin=.12, head=.025, attn=.725, norm=.065, coder=.01, other=.06, host=0.06),
     "unzip 2048 spec8": dict(lin=.285, head=.05, attn=.355, norm=.15, coder=.025, other=.14, host=0.18),
     "unzip 512 spec8": dict(lin=.355, head=.07, attn=.185, norm=.185, coder=.03, other=.18, host=0.32),
     "zip 8192": dict(lin=.50, head=.09, attn=.22, norm=.04, coder=.03, other=.13, host=0.03),
     "zip 512": dict(lin=.60, head=.10, attn=.07, norm=.04, coder=.03, other=.15, host=0.04)}
MEANCTX = {"unzip 8192 spec8": 4096, "unzip 2048 spec8": 1024, "unzip 512 spec8": 256, "zip 8192": 4096, "zip 512": 256}
def f(p, layers=1.0, vocab=1.0, kv=1.0, tokens=1.0):
    g = (p["lin"] + p["norm"]) * layers + p["attn"] * layers * kv + (p["head"] + p["coder"] + 0.8 * p["other"]) * vocab + 0.2 * p["other"]
    return 1 / ((p["host"] + (1 - p["host"]) * g))
def kv_local(ctx, frac_local, W, sink=4):
    return (1 - frac_local) + frac_local * min(1.0, (W + sink) / ctx)
rows = []
for name, p in P.items():
    c = MEANCTX[name]
    rows.append((name, dict(
        drop4=f(p, layers=24 / 28), drop8=f(p, layers=20 / 28), drop14=f(p, layers=14 / 28),
        vocab32k=f(p, vocab=(32768 + 0.028 * 119168) / 151936), vocab64k=f(p, vocab=(65536 + 0.0077 * 86400) / 151936),
        local_odd_W512=f(p, kv=kv_local(c, 0.5, 512)), local_3of4_W512=f(p, kv=kv_local(c, 0.75, 512)),
        kvheads4=f(p, kv=0.5), bpe4096_ctx=f(p, kv=0.716),
        combo=f(p, vocab=(32768 + 0.028 * 119168) / 151936, kv=kv_local(c * 0.716, 0.5, 512) * 0.716))))
import json
for n, r in rows: print(n, {k: round(v, 2) for k, v in r.items()})
json.dump(dict(rows), open("data/agent_logs/results/spec/out/profile_est.json", "w"), indent=1)
