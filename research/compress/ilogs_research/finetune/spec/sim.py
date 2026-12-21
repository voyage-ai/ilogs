"""CPU simulation of speculative unzip policies from the probe arrays (probe.py). See design.md Sec. 3-4.
Target index g within a flat array; segment boundaries from seglen. A round at decoded count i (segment-local) verifies
drafts for targets i, i+1, ..., i+k-1 (draft j = target i+j-1, head depth j, state from the hidden that predicted target
i-1) and decodes one more token (bonus) from the main model."""
import json, sys, math
from pathlib import Path
import numpy as np
import os
OUT = Path(os.environ.get("OUT", "data/agent_logs/results/spec/out"))
LN2 = math.log(2)
ORDERS = (32, 16, 8, 4, 2, 1)
Bh = np.uint64(1000003)


def ngram(tok, seglen):
    """Teacher-forced n-gram prediction per target, lockstep batch scope: at position i every segment has decoded i
    tokens; tables hold windows whose continuation token is decoded; longest order first, latest insertion wins."""
    starts = np.concatenate([[0], np.cumsum(seglen)])
    segs = [tok[starts[s]:starts[s + 1]] for s in range(len(seglen))]
    HH = []
    with np.errstate(over="ignore"):
        for t in segs:
            x = (t + 1).astype(np.uint64); d = {}
            for n in ORDERS:
                if len(x) < n: d[n] = None; continue
                # hash of window [e-n, e) for e = n..len
                h = np.zeros(len(x) - n + 1, np.uint64)
                for j in range(n): h = h * Bh + x[j:len(x) - n + 1 + j]
                d[n] = h.tolist()
            HH.append(d)
    tabs = {n: {} for n in ORDERS}
    pred = np.full(len(tok), -1, np.int64); order = np.zeros(len(tok), np.int16); src = np.full(len(tok), -1, np.int64)
    L = int(seglen.max()); segl = [t.tolist() for t in segs]
    for i in range(L):
        act = [s for s in range(len(segs)) if seglen[s] > i]
        if i >= 1:
            for s in act:  # insert windows ending at q = i-1 (continuation token i-1 is decoded)
                for n in ORDERS:
                    if i - 1 >= n: tabs[n][HH[s][n][i - 1 - n]] = (s, i - 1)
        for s in act:
            for n in ORDERS:
                if i >= n:
                    v = tabs[n].get(HH[s][n][i - n])
                    if v is not None:
                        pred[starts[s] + i] = segl[v[0]][v[1]]; order[starts[s] + i] = n; src[starts[s] + i] = starts[v[0]] + v[1]; break
    return pred, order, src


def calib(conf, ok, valid, nb=20):
    """Binned empirical P(correct | conf) -> per-element calibrated probability (clipped)."""
    b = np.minimum((conf * nb).astype(int), nb - 1)
    p = np.zeros(nb)
    for k in range(nb):
        m = valid & (b == k)
        p[k] = (ok[m].sum() + 1) / (m.sum() + 2)
    return np.clip(p[b], 1e-4, 1 - 1e-4)


def run(name):
    A = np.load(OUT / f"arrays_{name}.npz")
    tok, seglen = A["tok"], A["seglen"]
    N = len(tok); starts = np.concatenate([[0], np.cumsum(seglen)])
    P = A["pilot"]; lp_p = P[:, 0] / LN2; p_ok = P[:, 1] > 0.5
    q_lp = A["q_lp"] / LN2; q_ok = A["q_ok"]; q_conf = A["q_conf"]; q_top = A["q_top"]; K = q_ok.shape[0]
    qv = ~np.isnan(q_lp)
    total_bits = -lp_p.sum()
    ng_pred, ng_ord, _ = ngram(tok, seglen)
    ng_ok = ng_pred == tok
    res = {"tokens": int(N), "bits_per_token_p": float(total_bits / N), "p_top1": float(p_ok.mean()),
           "ngram_top1_all": float(ng_ok.mean()), "ngram_cover": float((ng_ord > 0).mean()),
           "ngram_top1_by_order": {str(n): [float(ng_ok[ng_ord == n].mean()) if (ng_ord == n).any() else None, float((ng_ord == n).mean())] for n in ORDERS},
           "head_top1_by_depth": [float(q_ok[j][qv[j]].mean()) for j in range(K)],
           "head_bits_by_depth": [float(-q_lp[j][qv[j]].mean()) for j in range(K)],
           "p_bits_same_positions": [float(-lp_p[qv[j]].mean()) for j in range(K)],
           "head_agree_p_top1_depth1": float((q_top[0][qv[0]] == A["pilot_top1"][qv[0]]).mean())}
    # misses of p: how much of the stream and how "intrinsic"
    miss = ~p_ok
    res["p_miss_share_of_bits"] = float(-lp_p[miss].sum() / total_bits)
    d1 = qv[0] & miss
    res["delta_bits_at_p_miss_depth1"] = {"mean_p_bits": float(-lp_p[d1].mean()), "mean_q_bits": float(-q_lp[0][d1].mean()),
                                          "median_excess": float(np.median(lp_p[d1] - q_lp[0][d1])),
                                          "share_excess_lt_1bit": float(((lp_p[d1] - q_lp[0][d1]) < 1).mean())}
    cq = np.stack([calib(q_conf[j], q_ok[j], qv[j]) for j in range(K)])
    cng = np.zeros(N); 
    for n in ORDERS:
        mm = ng_ord == n
        if mm.any(): cng[mm] = np.clip(ng_ok[mm].mean(), 1e-4, 1 - 1e-4)
    p_conf = P[:, 3]; p_top1 = A["pilot_top1"]
    # ECE-ish
    res["head_conf_mean_vs_acc_depth1"] = [float(q_conf[0][qv[0]].mean()), float(q_ok[0][qv[0]].mean())]

    def sim(k, drafter, tau_stop=0.0, bridge=None, tau_b=0.0, lam=0.0, T=8, flagcost=None, stride=None, cum_stop=0.0):
        """drafter: 'ngram' | 'head' | 'hybrid' | 'ptop1'. bridge: None | 'rule' (head conf < tau_b -> q-code) |
        'flag' (zip bridges a miss when excess + flag cost <= lam) | 'stride' (fixed: q-code k-1 tokens every round).
        Returns dict of rounds, rows, excess bits, hint entropy, flag stats."""
        rounds = rows = 0; excess = 0.0; hint = 0.0; nbridge = 0; hsave = 0.0; waste = 0
        fl = []  # (bucket, flag) for flag entropy
        alen = np.zeros(k + 2, np.int64)
        for s in range(len(seglen)):
            b0, n = int(starts[s]), int(seglen[s]); i = 0
            while i < n:
                rounds += 1
                if i == 0:
                    rows += 1; i += 1; alen[0] += 1; continue
                a = 0; r = 1; stopped = False; cum = 1.0
                for j in range(1, k + 1):
                    g = b0 + i + j - 1
                    if i + j - 1 >= n - 0:  # no target left to draft (bonus needs a target too)
                        break
                    hv = j <= K and qv[j - 1][g]
                    use_ng = drafter in ("ngram", "ngramcal") or (drafter == "hybrid" and ng_ord[g] >= T) or (drafter == "hybridcal" and ng_ord[g] > 0 and (not hv or cng[g] >= cq[j - 1][g]))
                    if drafter == "ptop1":
                        ok, c, have = p_ok[g], 0.9, True
                    elif drafter == "union":
                        ok, c, have = bool(p_ok[g] or ng_ok[g]), 0.9, True
                    elif drafter == "union_head":
                        ok, c, have = bool((j <= K and q_ok[j - 1][g]) or ng_ok[g]), 0.9, True
                    elif use_ng:
                        ok, have = ng_ok[g], ng_ord[g] > 0
                        c = cng[g]
                    else:
                        if not hv or drafter == "ngram": break
                        ok, c, have = q_ok[j - 1][g], cq[j - 1][g], True
                    if not have: break
                    if bridge == "stride":
                        if not hv: break
                        excess += lp_p[g] - q_lp[j - 1][g]; nbridge += 1; a += 1; r += 1; continue
                    if drafter in ("hybridcal", "ngramcal") and cum_stop > 0:
                        cum *= c
                        if cum < cum_stop: break
                    if bridge == "rule" and not use_ng and hv and q_conf[j - 1][g] < tau_b:
                        excess += lp_p[g] - q_lp[j - 1][g]; nbridge += 1; a += 1; r += 1; continue
                    if not use_ng and drafter in ("head", "hybrid", "hybridcal") and q_conf[j - 1][g] < tau_stop and bridge is None:
                        break
                    r += 1
                    if ok:
                        hint += -math.log2(c); hsave += -lp_p[g]; a += 1
                        if bridge == "flag" and hv: fl.append((j, int(q_conf[j - 1][g] * 10), 0))
                        continue
                    # miss
                    if bridge == "flag" and hv:
                        d = lp_p[g] - q_lp[j - 1][g]
                        fc = flagcost.get((j, int(q_conf[j - 1][g] * 10)), 1.0) if flagcost else 1.0
                        if d + fc <= lam:
                            excess += d; nbridge += 1; a += 1; fl.append((j, int(q_conf[j - 1][g] * 10), 1)); continue
                        fl.append((j, int(q_conf[j - 1][g] * 10), 0))
                    hint += -math.log2(1 - c); stopped = True
                    dtok = ng_pred[g] if use_ng else (q_top[j - 1][g] if drafter in ("head", "hybrid") else p_top1[g])
                    if dtok == p_top1[g]: hsave += -math.log2(max(1 - p_conf[g], 1e-6))
                    # rows the drafter still proposes after the miss (wasted): until k, no draft, or the confidence stop
                    for j2 in range(j + 1, k + 1):
                        g2 = b0 + i + j2 - 1
                        if i + j2 - 1 >= n: break
                        ung = drafter in ("ngram", "ngramcal") or (drafter == "hybrid" and ng_ord[g2] >= T) or (drafter == "hybridcal" and ng_ord[g2] > 0 and (not (j2 <= K and qv[j2 - 1][g2]) or cng[g2] >= cq[j2 - 1][g2]))
                        if drafter in ("hybridcal", "ngramcal") and cum_stop > 0:
                            cum *= (cng[g2] if ung else (cq[j2 - 1][g2] if (j2 <= K and qv[j2 - 1][g2]) else 0.0))
                            if cum < cum_stop: break
                        if ung:
                            if ng_ord[g2] <= 0: break
                        elif drafter not in ("ptop1", "union", "union_head"):
                            if not (j2 <= K and qv[j2 - 1][g2]) or drafter == "ngram": break
                            if q_conf[j2 - 1][g2] < max(tau_stop, tau_b if bridge == "rule" else 0.0) and bridge != "flag": break
                        waste += 1
                    break
                rows += r; alen[min(a, k + 1)] += 1
                i += a + 1
        out = dict(rounds=rounds, tok_per_round=N / rounds, rows_per_round=(rows + waste) / rounds, rows_oracle_per_round=rows / rounds, rel_time=(rounds + 0.05 * (rows + waste - rounds)) / N,
                   excess_pct=100 * excess / total_bits, bridged_pct=100 * nbridge / N,
                   hint_bits_per_round=hint / rounds, hint_pct_of_stream=100 * hint / total_bits, hint_net_pct=100 * (hint - hsave) / total_bits)
        pa = alen / alen.sum(); out["H_accept_len_uncond_bits"] = float(-(pa[pa > 0] * np.log2(pa[pa > 0])).sum())
        if bridge == "flag":
            st = {}
            for j, b, f in fl:
                x = st.setdefault((j, b), [0, 0]); x[f] += 1
            bits = 0.0; cost = {}
            for key, (n0, n1) in st.items():
                p1 = (n1 + 0.5) / (n0 + n1 + 1)
                bits += -(n0 * math.log2(1 - p1) + n1 * math.log2(p1)); cost[key] = -math.log2(p1)
            out["flag_pct_of_stream"] = 100 * bits / total_bits; out["_flagcost"] = cost
        return out

    R = {}
    if os.environ.get("ONLY") == "cal":
        for k in (8, 16):
            R[f"ngram k{k}"] = sim(k, "ngram")
            for cs in (0.0, 0.05, 0.15, 0.3):
                R[f"hybridcal k{k} cumstop{cs}"] = sim(k, "hybridcal", cum_stop=cs)
                if cs: R[f"ngramcal k{k} cumstop{cs}"] = sim(k, "ngramcal", cum_stop=cs)
        res["policies"] = R
        return res
    R["plain"] = dict(tok_per_round=1.0)
    for k in (8, 16):
        R[f"ngram k{k}"] = sim(k, "ngram")
        R[f"ptop1 k{k}"] = sim(k, "ptop1")
        R[f"oracle union(ptop1, ngram) k{k}"] = sim(k, "union")
        R[f"oracle union(head, ngram) k{k}"] = sim(k, "union_head")
    for k in (4, 8):
        R[f"head k{k}"] = sim(k, "head")
    for T in (4, 8, 16):
        R[f"hybrid T{T} k8"] = sim(8, "hybrid", T=T)
    R["hybrid T8 k16"] = sim(16, "hybrid", T=8)
    for ts in (0.3, 0.5, 0.7):
        R[f"hybrid T8 k8 stop<{ts}"] = sim(8, "hybrid", tau_stop=ts)
    for K_ in (2, 3, 4, 8):
        R[f"stride {K_}"] = sim(K_ - 1, "head", bridge="stride")
    for tb in (0.3, 0.5, 0.7, 0.9):
        R[f"hybrid T8 k8 bridge-rule<{tb}"] = sim(8, "hybrid", bridge="rule", tau_b=tb)
    for lam in (0.5, 1, 2, 4, 8, 100):
        o = sim(8, "hybrid", bridge="flag", lam=lam)
        o = sim(8, "hybrid", bridge="flag", lam=lam, flagcost=o["_flagcost"])
        o["total_side_pct"] = o["excess_pct"] + o["flag_pct_of_stream"]; o.pop("_flagcost")
        R[f"hybrid T8 k8 bridge-flag lam{lam}"] = o
    for lam in (2, 8):
        o = sim(16, "hybrid", bridge="flag", lam=lam)
        o = sim(16, "hybrid", bridge="flag", lam=lam, flagcost=o["_flagcost"])
        o["total_side_pct"] = o["excess_pct"] + o["flag_pct_of_stream"]; o.pop("_flagcost")
        R[f"hybrid T8 k16 bridge-flag lam{lam}"] = o
    res["policies"] = R
    return res


if __name__ == "__main__":
    allr = {}
    for name in sys.argv[1:] or ["pairlogs_long2", "enwik8_long2", "valmix"]:
        allr[name] = run(name)
        r = allr[name]
        print("==", name, json.dumps({k: v for k, v in r.items() if k != "policies"}, default=float))
        for k, v in r["policies"].items():
            print(f"  {k:36s}", " ".join(f"{a}={float(b):.3g}" for a, b in v.items()))
        (OUT / ("sim_cal.json" if os.environ.get("ONLY") else "sim.json")).write_text(json.dumps(allr, indent=1, default=float))
