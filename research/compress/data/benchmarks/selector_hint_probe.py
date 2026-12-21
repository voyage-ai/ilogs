"""CPU replay of encoder-written hints on v17.6 event streams. Run with python -P from the repo root."""

import argparse
import cProfile
import json
import struct
import sys
import time
import zlib
from pathlib import Path

import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "data/benchmarks")]
import event_bank_probe as bank
from selector_replay import prefix_len, topk_counts


def events(name):
    texts = [d.decode("utf-8", "replace") for d in bank.docs(name, 64 << 20)]
    body, _ = bank.gb_fields.extract([bank.hoist.hoist(t, 64)[0] for t in texts], ("auto",))
    coder = bank.VllmCoder.__new__(bank.VllmCoder)
    coder.tok = bank.AutoTokenizer.from_pretrained(bank.VERSIONS[bank.VERSION]["model"], local_files_only=True)
    coder.tok._tokenizer.normalizer = None
    docs = coder.encode_texts(body)
    offs = np.r_[0, np.cumsum([len(x) for x in docs])].astype(np.int64)
    ids = np.concatenate([np.asarray(x, dtype=np.int32) for x in docs])
    keep, _ = bank.gb_archive.parse(ids, bank.SEG, 48, 128)
    marks = bank.gb_archive.markers(keep, offs)
    roffs = np.r_[0, np.cumsum([keep[a:b].sum() for a, b in zip(offs, offs[1:])])]
    starts = np.unique(np.concatenate([roffs[:-1]] + [m + roffs[i] for i, m in enumerate(marks)]))
    res = ids[keep]
    book = bank.pairs.load_shared(str(Path(bank.pairs.PAIRS_DIR) / "p4096_a1bg"), bank.SMALL)
    ev, pick = bank.pairs.pack(res, bank.pairs.packable(res, starts), book)
    coder.segment = bank.SEG
    return ev, list(bank.event_segments(coder, ev, pick, marks, roffs))


@njit
def local_matches(ev, src, lengths):
    # A candidate is a past position found by suffix lookup. Both representatives
    # of a suffix have distinct first events. Search longer suffixes first.
    latest = {np.int64(-1): -1}
    second = {np.int64(-1): -1}
    history = 0
    for i in range(len(ev)):
        n = 0
        for order in range(min(i, 3), 0, -1):
            flag = 1 << (18 * order)
            key = flag | (history & (flag - 1))
            for p in (latest[key] if key in latest else -1, second[key] if key in second else -1):
                if p >= 0 and (n == 0 or ev[src[i, 0]] != ev[p]):
                    src[i, n] = p
                    limit = min(32, i - p, len(ev) - i)
                    k = 0
                    while k < limit and ev[i + k] == ev[p + k]:
                        k += 1
                    lengths[i, n] = k
                    n += 1
                    if n == 2:
                        break
            if n == 2:
                break
        for order in range(1, min(i, 3) + 1):
            flag = 1 << (18 * order)
            key = flag | (history & (flag - 1))
            p = latest[key] if key in latest else -1
            if p >= 0 and ev[p] != ev[i]:
                second[key] = p
            latest[key] = i
        history = ((history << 18) | ev[i]) & ((1 << 54) - 1)


def leb(buf, value):
    while value >= 128:
        buf.append(128 | (value & 127))
        value >>= 7
    buf.append(value)


def copy_map(ev, src, lengths, shortest, both):
    # Flat event offsets. Sources stay inside each marker-free part. Use the
    # first eligible start and the longer of the two candidates (ties to first).
    best = lengths.max(axis=1) if both else lengths[:, 0]
    buf = bytearray()
    end = commands = alternate = covered = alt_covered = 0
    for pos in np.flatnonzero(best >= shortest):
        pos = int(pos)
        if pos < end:
            continue
        rank = int(both and lengths[pos, 1] > lengths[pos, 0])
        n = int(best[pos])
        leb(buf, pos - end)
        buf.append((2 if both else 1) * (n - shortest) + rank)
        end = pos + n
        commands += 1
        covered += n
        alternate += rank
        alt_covered += rank * n
    wire = struct.pack("<4sB", b"HSC1" if both else b"HSP1", shortest) + zlib.compress(buf, 6)
    # Decode the whole side stream. Reference data here stands in for the already
    # decoded history; the inequality guarantees source availability at span start.
    sig, low = struct.unpack_from("<4sB", wire)
    assert sig in (b"HSC1", b"HSP1")
    reader = iter(zlib.decompress(wire[5:]))
    tail = np.zeros(len(ev) + 1, np.uint8)
    end = 0
    for byte in reader:
        gap, shift = byte & 127, 7
        while byte >= 128:
            byte = next(reader)
            gap |= (byte & 127) << shift
            shift += 7
        pos = end + gap
        label = next(reader)
        length_code, rank = divmod(label, 2 if sig == b"HSC1" else 1)
        n = low + length_code
        p = src[pos, rank]
        end = pos + n
        assert p >= 0 and p + n <= pos and np.array_equal(ev[p : p + n], ev[pos:end])
        tail[pos:end] = np.arange(n, 0, -1)
    assert np.count_nonzero(tail) == covered
    return (
        wire,
        tail,
        dict(commands=commands, alternate=alternate, covered=covered, alternate_covered=alt_covered),
    )


def probe(name):
    t0 = time.perf_counter()
    ev, segs = events(name)
    starts = np.asarray([a for a, _, _ in segs])
    sizes = np.asarray([b - a for a, b, _ in segs])
    row = next(
        r
        for r in map(json.loads, (ROOT / "data/benchmarks/results/v15_gb/bench.jsonl").read_text().splitlines())
        if str(r["job"]) == "2675077" and r["set"] == name and r["arm"].endswith("[log]")
    )
    assert row["stats"]["events"] == len(ev) and row["unzip_stats"]["n_jobs"] == len(segs)
    file = Path("/data20/chandan.singh/runs/selector") / f"{name}_log_2675077_0.npz"
    with np.load(file) as log:
        z = {
            k: log[k] for k in ("s", "nb", "ok", "mkl", "lim", "sco", "full", "truth", "step", "K", "d", "acc")
        }
    s, nb, ok, mk = z["s"], z["nb"], z["ok"].astype(bool), z["mkl"]
    t, r, depth = z["sco"].shape
    K = int(z["K"][0])
    assert np.all(z["K"] == K)
    absolute = starts[s] + nb
    left = sizes[s] - nb
    # Compare all valid positions with logged truth, not just totals or first IDs.
    for j in range(depth + 1):
        mask = ok & (left > j)
        assert np.all(ev[absolute[mask] + j] == z["truth"][:, :, j][mask])
    cap = np.where(ok, np.minimum(depth - mk, z["lim"]), 0).clip(0, depth)
    accepted = prefix_len(z["full"], z["truth"][..., :depth], cap)
    sc = z["sco"].astype(np.float64)
    columns = np.arange(depth)[None, None, :]
    draft = (columns >= mk[..., None]) & ok[..., None]
    methods = {}
    total = None

    def replay(label, score, success, extra_bytes, **kwargs):
        nonlocal total
        ds = np.stack([topk_counts(np.where(ok[i, :, None], score[i], -np.inf), K) for i in range(t)])
        assert np.all(ds.sum(axis=1) == K) and np.all(ds[ok] >= mk[ok])
        acc = np.minimum(success, np.maximum(ds - mk, 0))
        commits = int(np.minimum(left, acc + 1)[ok].sum())
        if total is None:
            total = commits
            assert abs(acc[ok].mean() - z["acc"][ok].mean()) < 0.0001
        ratio = row["bytes"] / (row["out_bytes"] + extra_bytes)
        methods[label] = dict(
            gain_pct=100 * (commits / total - 1),
            ratio=ratio,
            ratio_loss_pct=100 * (1 - ratio / row["ratio"]),
            side_bytes=extra_bytes,
            commits=commits,
            **kwargs,
        )

    replay("control", sc, accepted, 0)
    # Build a decoder-independent zip proxy once, using the full packed input.
    src = np.full((len(ev), 2), -1, np.int32)
    lengths = np.zeros((len(ev), 2), np.uint8)
    zip_clock = time.perf_counter()
    for a, b, marks in segs:
        cuts = np.unique(np.r_[a, a + marks, b])
        for lo, hi in zip(cuts, cuts[1:]):
            local_matches(ev[lo:hi], src[lo:hi], lengths[lo:hi])
            piece = src[lo:hi]
            np.add(piece, lo, out=piece, where=piece >= 0)
    match_s = time.perf_counter() - zip_clock
    for w in (32, 128):
        bounds = np.concatenate([np.arange(a, b, w) for a, b, _ in segs])
        n = np.diff(np.r_[bounds, len(ev)])
        # Count clipped first-source matches per event, including all positions zip
        # sees. Send the bit values, so this archive median need not be reproducible.
        quality = np.add.reduceat(np.minimum(lengths[:, 0], 7).astype(np.int32), bounds) / n
        hot = quality > np.median(quality)
        framed = struct.pack("<4sB", b"HSM1", w) + np.packbits(hot, bitorder="little").tobytes()
        hot = np.unpackbits(np.frombuffer(framed[5:], np.uint8), bitorder="little", count=len(hot)).astype(bool)
        block0 = np.cumsum(np.r_[0, (sizes[:-1] + w - 1) // w])
        group = np.minimum(block0[s] + nb // w, len(hot) - 1)

        def gate(bit):
            return np.where(draft, sc * np.where(bit[..., None], 2.0, 0.5), sc)

        replay(f"region{w}", gate(hot[group]), accepted, len(framed), blocks=len(hot))
        # A free causal comparator gets the same threshold (one frozen scalar
        # would need calibration). The first group of each segment is neutral.
        previous = np.where((nb // w > 0)[..., None], gate(hot[np.maximum(0, group - 1)]), sc)
        replay(f"previous{w}", previous, accepted, 0)
        if w == 128:
            # Deliberately optimistic sample diagnostic: each label uses the
            # mean observed true available prefix minus predicted accepted rows.
            expected = np.sum(
                np.where(draft & (columns < (cap + mk)[..., None]), ((z["sco"] // 64) / (1 << 20)), 0), -1
            )
            visits = np.bincount(group[ok], minlength=len(hot))
            residual = np.bincount(group[ok], weights=(accepted - expected)[ok], minlength=len(hot))
            oracle = residual / np.maximum(1, visits) > 0
            replay(
                "sample_truth128",
                gate(oracle[group]),
                accepted,
                len(framed),
                seen_groups=int((visits > 0).sum()),
                groups=len(hot),
            )
    for shortest, both in ((4, True), (8, True), (8, False), (12, True), (16, True), (24, True)):
        wire, tail, counts = copy_map(ev, src, lengths, shortest, both)
        m = np.minimum(tail[absolute], cap)
        verified = draft & (columns < (mk + m)[..., None])
        # Keep the incumbent chain's tail when its first m tokens agree with
        # all known tokens. Otherwise substitute the certified prefix and stop.
        compatible = accepted >= m
        score = np.where(
            verified, 1e10 - columns, np.where(draft & ~compatible[..., None], depth - columns, sc)
        )
        success = np.maximum(accepted, m)
        suffix = "" if both else "_first"
        replay(f"copy{shortest}{suffix}", score, success, len(wire), **counts)
    return dict(
        dataset=name,
        job=2675077,
        file=file.name,
        steps=t,
        slots=r,
        events=len(ev),
        archive_bytes=row["out_bytes"],
        input_bytes=row["bytes"],
        archived_ratio=row["ratio"],
        map_match_s=match_s,
        cpu_wall_s=time.perf_counter() - t0,
        policies=methods,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("rate_pairlogs", "rate_enwik8"))
    name = parser.parse_args().dataset
    result = probe(name)
    dest = ROOT / "data/benchmarks/results/selector_hints"
    dest.mkdir(exist_ok=True)
    (dest / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
