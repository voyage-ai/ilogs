"""Optimistic coverage of skeleton commands (report 01c Sec. 3: a repeated passage coded once, later uses as one command plus
hole values) on the coded residual event streams dumped by skel_dump.py (after hoisting, typed fields, exact copies, the copy
hints' DP copies and pair packing).

Miner (CPU, numba). Per archive, left to right, each segment on its own (a command never crosses a segment): at event i, the
earlier positions with the same SEED-event hash (up to CAND most recent, anywhere earlier in the archive: a dictionary entry is
sent before the segments, so any earlier passage may serve) are extended as an exact anchor, then across up to MAXH holes: a
hole is the smallest (d1, d2) <= HOLE (events skipped on this side, on the reference side) after which SEED events match again;
each new anchor runs as long as it matches. The command ends after the anchor that maximizes removed events (anchor events - 1
command event); it is taken if it removes at least LMIN events and has at least one hole (0-hole matches are short exact
copies the copy list and the DP already priced; counted separately). Optimistic: the first use of a skeleton stays native (it is
the dictionary body), dictionary and command addressing cost no events, hole values keep their native events and bits, and no
follower-bit increase is charged.

Outputs per set: share of residual events in fixed spans, events left (native + holes + one per command), the matching upper
bound on zip GPU time and on steady unzip time (both taken proportional to coded events; unzip is optimistic, since repeated
text is often accepted many events per step), and the bits side: pass-1 bits of the fixed spans minus a command cost
(CMD_BITS + HOLE_BITS per hole) as a share of all event bits. Rules are chosen on the training-only dev archive and frozen.
Run: .venv/bin/python data/benchmarks/skel_cover.py [--grid] [SET ...]"""
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parents[2]
DUMP = Path("/data20/chandan.singh/runs/skel/ilogs-gpu-v18.12-short-window-model")
OUT = ROOT / "data/benchmarks/results/skel"
SETS = ("dev", "rate_pairlogs", "heldout_agent", "heldout_syslog", "rate_enwik8")
# frozen on the dev grid (grid_dev.json, 81 rules): "time" = most events removed by commands with holes while the optimistic
# bits stay >= 0; "bits" = a rule that keeps more ratio (+1.8% optimistic bits on dev) for fewer removed events
RULES = {"time": dict(seed=3, hole=32, maxh=3, lmin=4, cand=8), "bits": dict(seed=4, hole=32, maxh=3, lmin=8, cand=8)}
CMD_BITS, HOLE_BITS = 12.0, 3.0  # command id / address, and each hole's length (01c Sec. 3's break-even example: 12-bit command)
TB = 22


@njit(cache=True)
def _h(x, i, seed, mask):
    h = np.uint64(1469598103934665603)
    for k in range(seed):
        h = (h ^ np.uint64(x[i + k])) * np.uint64(1099511628211)
    return int((h ^ (h >> np.uint64(29))) & np.uint64(mask))


@njit(cache=True)
def _eq(x, a, b, n):
    for k in range(n):
        if x[a + k] != x[b + k]:
            return False
    return True


@njit(cache=True)
def mine(x, seg, seed, hole, maxh, lmin, cand, tb):
    """per event: 0 native, 1 fixed span of a command, 2 hole of a command; per command (start, end, holes, anchor events)."""
    n = len(x)
    lab = np.zeros(n, np.int8)
    head = np.full(1 << tb, -1, np.int64)
    prev = np.full(n, -1, np.int64)
    cmds = np.empty((n // 8 + 16, 4), np.int64)
    nc = 0
    mask = (1 << tb) - 1
    s0 = 0
    for si in range(len(seg)):
        s1 = s0 + seg[si]
        i = s0
        ins = s0  # next position to insert into the hash chains
        while i < s1:
            while ins <= i and ins + seed <= n:
                hh = _h(x, ins, seed, mask)
                prev[ins] = head[hh]
                head[hh] = ins
                ins += 1
            best_rm, best_end, best_h, best_cov, best_j = 0, -1, 0, 0, -1
            if i + seed <= s1:
                j = prev[i]
                tried = 0
                while j >= 0 and tried < cand:
                    tried += 1
                    if not _eq(x, i, j, seed):
                        j = prev[j]
                        continue
                    a, b, cov, holes = i, j, 0, 0
                    while True:
                        m = 0
                        while a + m < s1 and b + m < i and x[a + m] == x[b + m]:
                            m += 1
                        a += m
                        b += m
                        cov += m
                        rm = cov - 1
                        if rm > best_rm:
                            best_rm, best_end, best_h, best_cov, best_j = rm, a, holes, cov, j
                        if holes == maxh:
                            break
                        found = False
                        for t in range(1, 2 * hole + 1):  # smallest d1 + d2 first
                            for d1 in range(max(0, t - hole), min(t, hole) + 1):
                                d2 = t - d1
                                if a + d1 + seed <= s1 and b + d2 + seed <= i and _eq2(x, a + d1, b + d2, seed):
                                    a += d1
                                    b += d2
                                    found = True
                                    break
                            if found:
                                break
                        if not found:
                            break
                        holes += 1
                    j = prev[j]
            if best_end > 0 and best_rm >= lmin:
                cmds[nc, 0], cmds[nc, 1], cmds[nc, 2], cmds[nc, 3] = i, best_end, best_h, best_cov
                nc += 1
                # fixed spans vs holes: re-walk the chosen alignment
                a, b, holes = i, best_j, 0
                while a < best_end:
                    m = 0
                    while a + m < best_end and b + m < i and x[a + m] == x[b + m]:
                        m += 1
                    for k in range(m):
                        lab[a + k] = 1
                    a += m
                    b += m
                    if a >= best_end:
                        break
                    found = False
                    for t in range(1, 2 * hole + 1):
                        for d1 in range(max(0, t - hole), min(t, hole) + 1):
                            d2 = t - d1
                            if a + d1 + seed <= s1 and b + d2 + seed <= i and _eq2(x, a + d1, b + d2, seed):
                                for k in range(d1):
                                    lab[a + k] = 2
                                a += d1
                                b += d2
                                found = True
                                break
                        if found:
                            break
                    if not found:
                        break
                i = best_end
            else:
                i += 1
        s0 = s1
    return lab, cmds[:nc]


@njit(cache=True)
def _eq2(x, a, b, n):
    for k in range(n):
        if x[a + k] != x[b + k]:
            return False
    return True


def measure(d, r):
    x, seg, bits = d["ev"], d["seg"], d["bits"].astype(np.float64)
    t = time.time()
    lab, cmds = mine(x, seg, r["seed"], r["hole"], r["maxh"], r["lmin"], r["cand"], TB)
    el = time.time() - t
    n = len(x)
    h1 = cmds[:, 2] > 0
    fixed = int((lab == 1).sum())
    holes = int((lab == 2).sum())
    ncmd = int(len(cmds))
    # 0-hole commands: short exact copies (already priced by the copy list / DP); separate
    lab0 = np.zeros(n, bool)
    for s, e in cmds[~h1, :2]:
        lab0[s:e] = True
    fixed_h = int(((lab == 1) & ~lab0).sum())
    ncmd_h = int(h1.sum())
    left = n - fixed + ncmd
    left_h = n - fixed_h + ncmd_h
    tb = bits.sum()
    cost = CMD_BITS * ncmd + HOLE_BITS * cmds[:, 2].sum()
    cost_h = CMD_BITS * ncmd_h + HOLE_BITS * cmds[h1, 2].sum()
    ab = 8.0 * float(d["out_bytes"])  # the whole archive (event bits are only part of it: headers, copies, typed fields)
    sv, svh = float(bits[lab == 1].sum() - cost), float(bits[(lab == 1) & ~lab0].sum() - cost_h)
    return dict(events=n, event_bits_share_of_archive=round(float(tb / ab), 4),
                ratio_gain_bound=round(ab / (ab - sv) - 1, 4), ratio_gain_bound_holes=round(ab / (ab - svh) - 1, 4), mine_s=round(el, 1), commands=ncmd, commands_holes=ncmd_h,
                fixed_share=round(fixed / n, 4), fixed_share_holes=round(fixed_h / n, 4), hole_events=holes,
                events_left_share=round(left / n, 4), events_left_share_holes=round(left_h / n, 4),
                zip_gpu_cut_bound=round(1 - left / n, 4), zip_gpu_cut_bound_holes=round(1 - left_h / n, 4),
                bits_fixed_share=round(float(bits[lab == 1].sum() / tb), 4),
                bits_fixed_share_holes=round(float(bits[(lab == 1) & ~lab0].sum() / tb), 4),
                bits_saved_share=round(float((bits[lab == 1].sum() - cost) / tb), 4),
                bits_saved_share_holes=round(float((bits[(lab == 1) & ~lab0].sum() - cost_h) / tb), 4),
                bits_per_fixed_event=round(float(bits[lab == 1].mean()), 3) if fixed else None,
                bits_per_event=round(float(tb / n), 3),
                mean_fixed_per_cmd=round(fixed / max(1, ncmd), 1), mean_holes_per_cmd=round(float(cmds[:, 2].mean()), 2) if ncmd else 0)


def load(s):
    z = np.load(DUMP / f"{s}.npz")
    return {k: z[k] for k in ("ev", "seg", "bits", "out_bytes")}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--grid" in sys.argv:  # rule choice on the training-only archive: most removed events, then most saved bits
        d = load("dev")
        rows = []
        for seed, hole, maxh, lmin in itertools.product((3, 4, 6), (8, 16, 32), (1, 2, 3), (4, 8, 16)):
            r = dict(seed=seed, hole=hole, maxh=maxh, lmin=lmin, cand=8)
            m = measure(d, r)
            rows.append(dict(rule=r, **m))
            print(json.dumps(rows[-1]), flush=True)
        (OUT / "grid_dev.json").write_text(json.dumps(rows, indent=1))
        return
    res = {}
    for s in args or SETS:
        if not (DUMP / f"{s}.npz").exists():
            continue
        d = load(s)
        res[s] = {k: measure(d, r) for k, r in RULES.items()}
        print(s, json.dumps(res[s]), flush=True)
    (OUT / "cover.json").write_text(json.dumps(dict(rules=RULES, cmd_bits=CMD_BITS, hole_bits=HOLE_BITS, sets=res), indent=1))


if __name__ == "__main__":
    main()
