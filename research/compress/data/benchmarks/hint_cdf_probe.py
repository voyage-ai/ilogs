"""Test range-window drafting on v18 integer probabilities and the original production gate's visited starts."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "data/benchmarks")]
from selector_hint_probe import local_matches
from ilogs import gb_archive, versions, _native
from ilogs._range import Encoder, Decoder
from ilogs.engine_coder import EngineCoder, tiles_for, vc
from gb_header_probe import docs

TOTAL = 1 << 30


def candidates(seq, marks):
    n = len(seq)
    cand = np.full((n, 2), -1, np.int64)
    key = np.zeros(n, np.int64)
    cuts = np.unique(np.r_[0, marks, n]).astype(int)
    xx = np.arange(n)
    for a, b in zip(cuts, cuts[1:]):
        ev = seq[a:b]
        src = np.full((len(ev), 2), -1, np.int32)
        local_matches(ev, src, np.zeros_like(src, dtype=np.uint8))
        ids = np.arange(len(ev))
        for rank in range(2):
            p = src[:, rank]
            have = p >= 0
            cand[xx[a:b][have], rank] = ev[p[have]]
            order = np.zeros(len(ev), int)
            for k in range(1, 4):
                eq = (
                    (ids >= k)
                    & (p >= k)
                    & (ev[np.maximum(0, ids - k)] == ev[np.maximum(0, p - k)])
                    & (order == k - 1)
                )
                order[eq] = k
            distance = np.minimum(5, np.floor(np.log2(np.maximum(1, ids - p)) / 2).astype(int))
            key[a:b] = key[a:b] * 25 + np.where(have, 1 + (order - 1) * 6 + distance, 0)
    return cand, key


def packed_bounds(coder, sequences, targets):
    lens = list(map(len, sequences))
    offsets = np.r_[0, np.cumsum(lens)]
    inputs = torch.from_numpy(np.concatenate([np.r_[coder.start, s[:-1]] for s in sequences])).cuda()
    tg = torch.from_numpy(np.concatenate(targets)).cuda()
    result = torch.empty((len(inputs), 3, 2), device="cuda", dtype=torch.int64)
    for call in coder._zip_calls(lens, coder.slots):
        rs, rp, tiles = tiles_for(
            [k % coder.slots for k, _, _ in call],
            [a for _, a, _ in call],
            [n for _, _, n in call],
            "cuda",
            qt=coder.eng.qzip,
        )
        idx = torch.from_numpy(
            np.concatenate([np.arange(offsets[k] + a, offsets[k] + a + n) for k, a, n in call])
        ).cuda()
        hidden = coder.eng.forward(inputs[idx], rs, rp, tiles, qt=coder.eng.qzip)
        for j in range(0, len(idx), 2048):
            pos = idx[j : j + 2048]
            logits = coder.eng.logits(hidden[j : j + 2048])
            for col in range(3):
                l, h = vc.bounds_rows_block(logits, tg[pos, col].clamp(min=0))
                result[pos, col, 0] = l
                result[pos, col, 1] = h
    host = result.cpu().numpy()
    return [host[a:b] for a, b in zip(offsets, offsets[1:])]


def range_positions(bounds):
    lo = np.ascontiguousarray(bounds[:, 0], dtype=np.int64)
    hi = np.ascontiguousarray(bounds[:, 1], dtype=np.int64)
    enc = Encoder()
    _native.encode_bounds(enc._state, lo, hi)
    payload, pad = enc.finish()
    dec = Decoder(payload, pad)
    u = np.empty(len(lo))
    windows = np.empty((len(lo), 2), np.int64)
    cdf = np.array([0, 0, 0, TOTAL], np.uint32)
    for i in range(len(lo)):
        w, pos = dec.window()
        windows[i] = (w, pos)
        u[i] = pos / w
        cdf[1:3] = bounds[i]
        assert dec.decode(cdf) == 1
    return u, len(payload), windows


def measure(name, count):
    v = versions.VERSIONS["ilogs-gpu-v18"]
    c = EngineCoder(v["model"], **v["coder"])
    file = Path("/data20/chandan.singh/runs/selector") / f"{name}_log_2675077_0.npz"
    with np.load(file) as z:
        stream, nb = z["s"], z["nb"]
        legal = z["ok"].astype(bool) & (z["lim"] > 0)
        budget = legal & (z["d"] > z["mkl"])
        actual = z["truth"][..., 0]
        incumbent = z["full"][..., 0]
    texts = [d.decode("utf8", "replace") for d in docs(name, 64 << 20)]
    output = {}

    class Scored(Exception):
        pass

    @torch.no_grad()
    def score(segs, marks):
        owner = np.repeat(np.arange(len(c.seg_counts)), c.seg_counts)
        ids = np.unique(stream[legal])
        pick = ids[np.linspace(0, len(ids) - 1, min(count, len(ids)), dtype=int)]
        seqs = []
        inputs = []
        tables = []
        for k in pick:
            x = np.asarray(segs[k], np.int64)
            m = np.asarray(marks[k], int)
            cand, key = candidates(x, m)
            seqs.append(np.insert(x, m, c.marker))
            targets = np.column_stack((x, cand))
            inputs.append(np.insert(targets, m, c.marker, axis=0))
            tables.append((x, cand, key))
        bounds = packed_bounds(c, seqs, inputs)
        # Learn cheap widths on other documents; all streams in a document use the same fold.
        arrays = []
        old_bytes = new_bytes = 0
        for k, (x, ab, key), seq, b in zip(pick, tables, seqs, bounds):
            b = b[seq != c.marker]
            widths = b[..., 1] - b[..., 0]
            wa, wb = np.where(ab >= 0, widths[:, 1:], 0).T
            a_hit, b_hit = (ab == x[:, None]).T
            assert not np.any(a_hit & b_hit)
            l = (
                b[:, 0, 0]
                + wa
                - np.where((ab[:, 0] >= 0) & (ab[:, 0] < x), wa, 0)
                - np.where((ab[:, 1] >= 0) & (ab[:, 1] < x), wb, 0)
            )
            l = np.where(a_hit, 0, np.where(b_hit, TOTAL - wb, l))
            h = l + widths[:, 0]
            assert np.all((0 <= l) & (l < h) & (h <= TOTAL))
            u, bytes_new, windows = range_positions(np.column_stack((l, h)))
            _, bytes_old, _ = range_positions(b[:, 0])
            old_bytes += bytes_old
            new_bytes += bytes_new
            w, pos = windows.T
            low_edge = (wa / TOTAL * w).astype(np.int64)
            high_edge = ((TOTAL - wb) / TOTAL * w).astype(np.int64)
            exact = np.where(pos < low_edge, 1, np.where(pos >= high_edge, 2, 0))
            expected = np.where(a_hit, 1, np.where(b_hit, 2, 0))
            if np.any(exact != expected):
                j = int(np.flatnonzero(exact != expected)[0])
                raise ValueError(
                    f"class mismatch stream={k} at={j} ids={ab[j]} truth={x[j]} moved=({l[j]},{h[j]}) widths=({wa[j]},{wb[j]}) window={windows[j]}"
                )
            arrays.append(
                dict(k=k, doc=owner[k], key=key, x=x, ab=ab, u=u, w=np.column_stack((wa, wb)) / TOTAL)
            )
        # Fit a shrunken table of mean target interval widths by suffix order and distance of both sources.
        for fold in (0, 1):
            train = [v for v in arrays if v["doc"] % 2 != fold]
            key = np.concatenate([v["key"] for v in train])
            mass = np.concatenate([v["w"] for v in train])
            cnt = np.bincount(key, minlength=625)
            tab = (
                np.stack([np.bincount(key, weights=w, minlength=625) for w in mass.T], axis=1)
                + 30 * mass.mean(0)
            ) / (cnt[:, None] + 30)
            for part in arrays:
                if part["doc"] % 2 == fold:
                    part["q"] = np.where(part["ab"] >= 0, tab[part["key"]], 0)
        stats = {}
        for margin in (0, 0.05, 0.10):
            for scope in ("all", "allocated"):
                n = base = now = switched = gained = lost = b_wins = shuffled = 0
                rng = np.random.default_rng(491)
                for v in arrays:
                    at = (stream == v["k"]) & (budget if scope == "allocated" else legal) & (actual >= 0)
                    pos = nb[at]
                    y = actual[at]
                    old = incumbent[at]
                    assert np.array_equal(y, v["x"][pos])
                    u = v["u"][pos]
                    ab = v["ab"][pos]
                    q = v["q"][pos]

                    def vote(code):
                        return np.where(
                            code < q[:, 0] - margin,
                            ab[:, 0],
                            np.where(code >= 1 - q[:, 1] + margin, ab[:, 1], old),
                        )

                    out = vote(u)
                    gold = out == y
                    was = old == y
                    n += len(y)
                    base += int(was.sum())
                    now += int(gold.sum())
                    switched += int((out != old).sum())
                    gained += int((gold & ~was).sum())
                    lost += int((~gold & was).sum())
                    b_wins += int((gold & ~was & (out == ab[:, 1])).sum())
                    shuffled += int((vote(rng.permutation(u)) == y).sum())
                stats[f"{scope}_{margin:.2f}"] = dict(
                    n=n,
                    v18_hits=base,
                    new_hits=now,
                    flips=switched,
                    rescued=gained,
                    spoiled=lost,
                    runner_up_rescues=b_wins,
                    shuffled_code_hits=shuffled,
                )
        output.update(
            set=name,
            version="ilogs-gpu-v18",
            segments=len(pick),
            documents=len(set(owner[pick].tolist())),
            events=sum(len(v["x"]) for v in arrays),
            old_bytes=old_bytes,
            new_bytes=new_bytes,
            docs_per_fold=[len(set(owner[pick][owner[pick] % 2 == i].tolist())) for i in (0, 1)],
            stats=stats,
            job=os.environ.get("SLURM_JOB_ID"),
        )
        raise Scored

    c._zip_bounds_mk = score
    begin = time.monotonic()
    try:
        gb_archive.compress_archive(c, texts, **v["archive"])
    except Scored:
        pass
    assert output
    output["experiment_s"] = time.monotonic() - begin
    return output


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("set", choices=["rate_pairlogs", "rate_enwik8"])
    ap.add_argument("--segments", type=int, default=160)
    args = ap.parse_args()
    result = measure(args.set, args.segments)
    out = ROOT / "data/benchmarks/results/selector_hints" / ("cdf_" + args.set + ".json")
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
