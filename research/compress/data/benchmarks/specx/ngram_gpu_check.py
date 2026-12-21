"""Check the GPU index chain (research/compress/ilogs_research/specx/ngram_gpu._ixmix) against the CPU reference (ngram_index.lookup_ctx, greedy), and
time it. Rows: R slots of the held-out PairLogs / enwik8 4K streams at random decoded lengths; in-archive chain empty
(index-only path) and, for a second check, a random in-archive chain (the kernel must keep gd where the index has no answer).
Run: .venv/bin/python -P data/benchmarks/specx/ngram_gpu_check.py <index dir> [R]
Writes data/benchmarks/results/ngram_index/gpu_check_<name>.json
"""
import json, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from ilogs_research.specx import ngram_index as NI, ngram_gpu as NG, sim  # noqa: E402
from ilogs_research.specx import data as SD  # noqa: E402

PAD = 151643


def main():
    path = Path(sys.argv[1]); R = int(sys.argv[2]) if len(sys.argv) > 2 else 1536
    table, meta = NI.load_table(path)
    orders = np.array(meta["orders"], np.int64); nb_ = np.array(meta["nb"], np.int64); off_ = np.array(meta["off"], np.int64)
    rng = np.random.default_rng(0)
    out = dict(index=meta["name"], R=R, sets={})
    DM = 7
    for name in ("pairlogs", "enwik8"):
        st = SD.stream(name, S=4096)
        tok, holes, nexth, offs = sim.prep(st["y"], st["seg"])
        segs = rng.choice(len(offs) - 1, R)
        logs, ns = [], []
        for s in segs:
            a, b = offs[s], offs[s + 1]
            n = int(rng.integers(0, b - a))
            logs.append(tok[a:a + n].astype(np.int32)); ns.append(n)
        off = np.concatenate([[0], np.cumsum([len(x) + 1 for x in logs])[:-1]]).astype(np.int64)
        flat = np.zeros(int(off[-1] + len(logs[-1]) + 1), np.int32)
        for o, x in zip(off, logs):
            flat[o:o + len(x)] = x
        # CPU reference: greedy chain with re-lookup
        ref = np.full((R, DM), -1, np.int64); reff = np.zeros((R, DM), np.int64)
        for r in range(R):
            ctx = np.concatenate([logs[r], np.zeros(DM, np.int32)]).astype(np.int64)
            n = ns[r]
            for d in range(DM):
                t, o, code = NI.lookup_ctx(table, orders, nb_, off_, ctx, n + d, meta["bw"])
                if t < 0:
                    break
                ref[r, d] = t; reff[r, d] = (o * meta["nsb"] * meta["ncb"] + code + 1)
                ctx[n + d] = t
        dev = "cuda"
        mx = NG.IxMix(path, DM, dev=dev)

        class G:
            pass
        g = G(); g.tok = torch.from_numpy(flat).to(dev); g.off = torch.from_numpy(off).to(dev); g.n = torch.tensor(ns, dtype=torch.int64, device=dev)
        mx.bind(g)
        s = torch.arange(R, device=dev)
        full = torch.full((R, DM), PAD, dtype=torch.int64, device=dev)
        src = torch.zeros(R, dtype=torch.int64, device=dev)
        o_t, o_p = mx.chain(s, full, torch.zeros(R, DM, device=dev), src, PAD)
        xt, xf, gt, gc = mx.last
        got = torch.where(o_t == PAD, -1, o_t).cpu().numpy()
        agree_tok = float((got == ref).mean()); agree_f = float((xf.cpu().numpy() == np.where(ref >= 0, reff, xf.cpu().numpy())).mean())
        # with a random in-archive chain: where the index has no answer at depth 0, the chain's token must be kept
        full2 = torch.randint(0, 1000, (R, DM), device=dev)
        prv2 = torch.full((R, DM), 0.5, device=dev)
        o2, _ = mx.chain(s, full2, prv2, src, PAD)
        noans = ref[:, 0] < 0
        keep_ok = float((o2[:, 0].cpu().numpy()[noans] == full2[:, 0].cpu().numpy()[noans]).mean()) if noans.any() else 1.0
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(50):
            mx.chain(s, full2, prv2, src, PAD)
        torch.cuda.synchronize()
        us = (time.time() - t0) / 50 * 1e6
        out["sets"][name] = dict(match_tokens=round(agree_tok, 5), match_features=round(agree_f, 5), keep_chain_when_no_answer=keep_ok,
                                 answer_depth0=round(float((ref[:, 0] >= 0).mean()), 4), kernel_us=round(us, 1),
                                 lookups_per_s=round(R * DM / us * 1e6))
        print(name, out["sets"][name], flush=True)
    res = ROOT / "data/benchmarks/results/ngram_index"
    res.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(res / f"gpu_check_{meta['name']}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
