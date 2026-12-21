"""specx task 2: acceptance of CPU draft trees vs rows per slot on held-out GB residual streams (CPU only, research/compress/ilogs_research/specx/sim.py).

Per set (agent, syslog: the GB bench's held-out sets; enwik8, pairlogs: 32 MB of the rate sets), 8K segments, 776 slots:
  gpu_chain     today's drafter (GpuDrafter rule, fresh), chain of B - 1 drafts                         (cpu off, tau 0)
  tree          CPU trie (16 occurrences, all segments) + fresh GPU chain (3), fixed B rows per slot, context-keyed, lag 0..16
  chain_cpu     the same sources on today's chain-only engine: one path (GPU chain first, then the trie's best path)
  anchored      the CPU proposal anchored at the slot's position k steps ago, walked along the tokens decoded since (lag 1..16)
  tau           adaptive rows: every node with calibrated score >= tau, at most 15 drafts per slot (tree, chain, GPU-chain-only)
  own           tree with the trie on the slot's own segment only
  oracle        the int model's argmax chain (B - 1 rows) and a static tree over model ranks (B - 1 nodes; Sequoia-style greedy
                over P(rank)); both from the dump of data/benchmarks/specx/dump.py (a perfect head = the model's own top-k)
Writes data/benchmarks/results/specx/accept/<set>.json (one file per set; rows are appended and kept by config name).
Run: .venv/bin/python -P data/benchmarks/specx/accept.py [sets...]   (CPU, 32 processes)
"""
import json, os, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from ilogs_research.specx import sim, data as D  # noqa: E402

OUT = ROOT / "data/benchmarks/results/specx/accept"
BS = [2, 4, 8, 16, 32, 64]
TAUS = [0.1, 0.15, 0.2, 0.3, 0.4, 0.5]


def configs():
    c = []
    for B in BS:
        c.append((f"gpu_chain B{B}", "keyed", dict(Bmax=B, cpu=False, Dg=B - 1)))
    for B in BS[1:]:
        c.append((f"tree B{B} lag0", "keyed", dict(Bmax=B)))
        c.append((f"chain_cpu B{B} lag0", "keyed", dict(Bmax=B, chain=True)))
    for lag in (1, 4, 16):
        for B in (8, 16, 32):
            c.append((f"tree B{B} lag{lag}", "keyed", dict(Bmax=B, lag=lag)))
        for B in (8, 16):
            c.append((f"anchored B{B} lag{lag}", "anchored", dict(B=B, lag=lag)))
    for tau in TAUS:
        for lag in (0, 4, 16):
            c.append((f"tau{tau} tree lag{lag}", "keyed", dict(Bmax=16, tau=tau, lag=lag)))
        for lag in (0, 4):
            c.append((f"tau{tau} chain_cpu lag{lag}", "keyed", dict(Bmax=16, tau=tau, lag=lag, chain=True)))
        c.append((f"tau{tau} gpu_chain", "keyed", dict(Bmax=16, tau=tau, cpu=False, Dg=15)))
    if os.environ.get("SPECX_OWN"):  # slow (walks every occurrence chain to find the slot's own): agent only
        c.append(("tree B8 lag0 own", "keyed", dict(Bmax=8, scope="own")))
    for tau in TAUS:  # one attention tile per slot (<= 8 rows)
        for lag in (0, 4, 16):
            c.append((f"tau{tau} tree B8 lag{lag}", "keyed", dict(Bmax=8, tau=tau, lag=lag)))
            c.append((f"tau{tau} chain_cpu B8 lag{lag}", "keyed", dict(Bmax=8, tau=tau, lag=lag, chain=True)))
        c.append((f"tau{tau} gpu_chain B8", "keyed", dict(Bmax=8, tau=tau, cpu=False, Dg=7)))
    return c


_DATA = {}


def work(job):
    name, cfg, kind, kw = job
    if name not in _DATA:
        _DATA[name] = sim.load(name)
    t0 = time.time()
    r = sim.simulate_keyed(_DATA[name], **kw) if kind == "keyed" else sim.simulate(_DATA[name], **kw)
    r.update(config=cfg, set=name, sim_s=round(time.time() - t0, 1))
    return r


def oracle(name):
    st = D.stream(name)
    y, seg = st["y"], st["seg"]
    z = np.load(D.RUN / "model" / f"{name}.npz")
    tok, holes, nexth, offs = sim.prep(y, seg)
    top = z["top"][y != sim.MARKER]
    rank = np.full(len(tok), -1, np.int64)
    hit = top == tok[:, None]
    has = hit.any(1)
    rank[has] = hit[has].argmax(1)
    pk = np.array([(rank == k).mean() for k in range(top.shape[1])])
    out = []
    for B in BS:
        ch = -np.ones((B, top.shape[1]), np.int64)
        for d in range(B - 1):
            ch[d, 0] = d + 1
        t, s = sim.oracle_steps(rank, holes, nexth, offs, ch, True)
        out.append(dict(config=f"oracle_chain B{B}", tokens_per_slot_step=round(t / s, 4), Bmax=B))
        t, s = sim.oracle_steps(rank, holes, nexth, offs, sim.rank_tree(pk, B - 1), False)
        out.append(dict(config=f"oracle_tree B{B}", tokens_per_slot_step=round(t / s, 4), Bmax=B))
    return out, dict(top1=float(pk[0]), rank_probs=[round(float(x), 4) for x in pk], topk_recall=round(float(has.mean()), 4))


def main():
    sets = sys.argv[1:] or ["agent", "syslog", "enwik8", "pairlogs"]
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for n in sets:
        f = OUT / f"{n}.json"
        res[n] = json.load(open(f)) if f.exists() else dict(doc=__doc__, set=n, rows={})
    jobs = [(n, cfg, kind, kw) for n in sets for cfg, kind, kw in configs() if cfg not in res[n]["rows"]]
    jobs.sort(key=lambda j: (j[0] != "syslog", -j[3].get("Bmax", j[3].get("B", 0))))
    for n in sets:
        if (D.RUN / "model" / f"{n}.npz").exists() and "oracle_chain B4" not in res[n]["rows"]:
            rows, info = oracle(n)
            for r in rows:
                res[n]["rows"][r["config"]] = r
            res[n]["model"] = info
            json.dump(res[n], open(OUT / f"{n}.json", "w"), indent=1)
    print(len(jobs), "jobs", flush=True)
    with Pool(int(os.environ.get("SPECX_PROCS", 32))) as p:
        for r in p.imap_unordered(work, jobs):
            n = r["set"]
            res[n]["rows"][r["config"]] = r
            json.dump(res[n], open(OUT / f"{n}.json", "w"), indent=1)
            print(n, r["config"], r["tokens_per_slot_step"], r.get("rows_per_slot_step", r.get("rows_used_per_slot_step")), r["sim_s"], flush=True)


if __name__ == "__main__":
    main()
