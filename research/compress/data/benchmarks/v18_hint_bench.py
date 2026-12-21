"""One-H100 comparison of v18 and a split payload with exact short backward copies.

Use the default v18 model/segment/archive. The in-memory candidate uses the same
scored integer intervals as the baseline. The decoder gets only an archive.
The optional graph patch is loaded into this benchmark process from a scratch file.
"""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import zlib

import numpy as np
import torch
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "data/benchmarks")]
from selector_hint_probe import local_matches
from gb_header_probe import docs
from ilogs import gb_archive, versions
from ilogs.engine_coder import EngineCoder
from ilogs.vllm_coder import _read_varint, _varint
from ilogs import _native
from ilogs._range import Encoder


@triton.jit
def _priority(
    MAP, G, OFF, S, NB, OK, F, C, SCO, MK, LIM, USE, R: tl.constexpr, DM: tl.constexpr, B: tl.constexpr
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    j = tl.arange(0, triton.next_power_of_2(DM))
    valid = (i < R) & (tl.load(OK + i, i < R, 0) != 0)
    s = tl.load(S + i, valid, 0)
    base = tl.load(OFF + s, valid, 0) + tl.load(NB + i, valid, 0)
    entry = tl.load(MAP + base, valid, 0)
    shift = tl.load(MK + i, valid, 0)
    n = tl.minimum(entry & 63, tl.minimum(DM - shift, tl.load(LIM + i, valid, 0)))
    src = base - (entry >> 6)
    ids = tl.load(G + src[:, None] + j[None, :], j[None, :] < n[:, None], 0)
    fpos = i[:, None] * DM + j[None, :]
    prev = tl.load(F + fpos, (j[None, :] < n[:, None]), 0)
    broken = tl.max(((j[None, :] < n[:, None]) & (ids != prev)).to(tl.int32), axis=1) != 0
    tl.store(F + fpos, ids, j[None, :] < n[:, None])
    k = j[None, :] - shift[:, None]
    match = (k >= 0) & (k < n[:, None]) & (j[None, :] < DM)
    hist = tl.load(G + src[:, None] + k, match, 0)
    tl.store(C + fpos, hist, match)
    tl.store(SCO + fpos, 100000000 - j[None, :], match)
    tl.store(SCO + fpos, DM - j[None, :], broken[:, None] & (k >= n[:, None]) & (j[None, :] < DM))
    tl.store(USE + i, 1, n > 0)


@triton.jit
def _override_bounds(
    MAP, G, OFF, S, NB, OK, D, MK, LIM, ST, DN, LO, HI, R: tl.constexpr, DM: tl.constexpr, B: tl.constexpr
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    j = tl.arange(0, triton.next_power_of_2(DM))
    live = (i < R) & (tl.load(OK + i, i < R, 0) != 0)
    s = tl.load(S + i, live, 0)
    base = tl.load(OFF + s, live, 0) + tl.load(NB + i, live, 0)
    n = tl.minimum(tl.load(D + i, live, 0) - tl.load(MK + i, live, 0), tl.load(LIM + i, live, 0))
    ok = live[:, None] & (j[None, :] < n[:, None])
    ix = base[:, None] + j[None, :]
    entry = tl.load(MAP + ix, ok, 0)
    known = ok & (entry != 0)
    x = tl.load(G + ix - (entry >> 6), known, 0)
    row = tl.load(ST + i, live, 0)[:, None] + j[None, :]
    d = tl.load(DN + row, known, 0)
    tl.store(LO + row, 0, known)
    tl.store(HI + row, tl.where(x == d, 1073741824, 0), known)


@triton.jit
def _override_literal(MAP, G, OFF, S, N, OK, T, LO, HI, R: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    live = (i < R) & (tl.load(OK + i, i < R, 0) != 0)
    s = tl.load(S + i, live, 0)
    ix = tl.load(OFF + s, live, 0) + tl.load(N + s, live, 0)
    entry = tl.load(MAP + ix, live, 0)
    known = live & (entry != 0)
    x = tl.load(G + ix - (entry >> 6), known, 0)
    tl.store(T + i, x, known)
    tl.store(LO + i, 0, known)
    tl.store(HI + i, 1073741824, known)


class RunMap:
    def __init__(self, data):
        self.data = torch.from_numpy(data).cuda()

    def prioritize(self, g, s, nb, ok, f, c, sc, mk, lim, use, r, d):
        assert self.data.numel() == g.tok.numel()
        _priority[(triton.cdiv(r, 64),)](self.data, g.tok, g.off, s, nb, ok, f, c, sc, mk, lim, use, r, d, 64)

    def bounds(self, g, s, nb, ok, take, mk, lim, st, dn, lo, hi, r, d):
        _override_bounds[(triton.cdiv(r, 64),)](
            self.data, g.tok, g.off, s, nb, ok, take, mk, lim, st, dn, lo, hi, r, d, 64
        )

    def literal(self, g, s, ok, t, lo, hi, r):
        _override_literal[(triton.cdiv(r, 128),)](self.data, g.tok, g.off, s, g.n, ok, t, lo, hi, r, 128)


def load_benchmark_gate(scratch):
    import ilogs

    source = ROOT / "ilogs/gate_fused.py"
    target = Path(scratch) / "gate_fused.py"
    with (ROOT / "data/benchmarks/hint_gate.patch").open("rb") as patch:
        subprocess.run(["patch", "--quiet", "-o", str(target), str(source)], stdin=patch, check=True)
    spec = importlib.util.spec_from_file_location("ilogs.gate_fused", target)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ilogs.gate_fused"] = mod
    spec.loader.exec_module(mod)
    ilogs.gate_fused = mod


def discover(record):
    segs, marks, bounds = record
    possibilities = []
    total = 1 + sum(len(seg) + 1 for seg in segs)
    pos = 0
    for seg, m, (lo, hi) in zip(segs, marks, bounds, strict=True):
        ev = np.asarray(seg, np.int64)
        src = np.full((len(ev), 2), -1, np.int32)
        lens = np.zeros_like(src, dtype=np.uint8)
        cuts = np.unique(np.r_[0, m, len(ev)]).astype(int)
        for a, b in zip(cuts, cuts[1:]):
            local_matches(ev[a:b], src[a:b], lens[a:b])
            src[a:b] += a
        both = lens.max(axis=1)
        bits = np.r_[0, np.cumsum(30 - np.log2(np.asarray(hi, np.int64) - np.asarray(lo, np.int64)))]
        for i in np.flatnonzero(both >= 8):
            n = int(both[i])
            rank = int(lens[i, 1] > lens[i, 0])
            dist = int(i - src[i, rank])
            assert dist >= n and np.array_equal(ev[i : i + n], ev[i - dist : i - dist + n])
            possibilities.append((pos + int(i), dist, n, float(bits[i + n] - bits[i])))
        pos += len(ev) + 1
    return total, possibilities


def make_map(total, possibilities, floor):
    # Columnar gap/length/distance streams, cheap random access after one inflate.
    ends = 0
    gaps = bytearray()
    lengths = bytearray()
    dist = bytearray()
    for i, d, n, bits in possibilities:
        if i < ends or bits < floor:
            continue
        gaps.extend(_varint(i - ends))
        lengths.append(n)
        dist.extend(_varint(d))
        ends = i + n
    cols = [zlib.compress(c, 4) for c in (gaps, lengths, dist)]
    return struct.pack("<4sIIII", b"IH18", total, *(len(c) for c in cols)) + b"".join(cols)


def read_map(wire):
    sig, size, g, l, d = struct.unpack_from("<4sIIII", wire)
    assert sig == b"IH18" and size > 0 and len(wire) >= 20 + g + l + d
    gaps = zlib.decompress(wire[20 : 20 + g])
    lengths = zlib.decompress(wire[20 + g : 20 + g + l])
    distances = zlib.decompress(wire[20 + g + l : 20 + g + l + d])
    data = np.zeros(size, np.int32)
    end = i = j = 0
    for n in lengths:
        gap, i = _read_varint(gaps, i)
        distance, j = _read_varint(distances, j)
        start = end + gap
        end = start + n
        assert 8 <= n <= 32 and n <= distance <= start and end < size
        data[start:end] = distance * 64 + np.arange(n, 0, -1, dtype=np.int32)
    assert i == len(gaps) and j == len(distances)
    return data, 20 + g + l + d


def reencode(base, header, inputs, data, record):
    segs, _, bounds = record
    out = bytearray(base[:header])
    pos = header
    s = flat = 0
    for _ in range(inputs):
        input_n, pos = _read_varint(base, pos)
        body_n, pos = _read_varint(base, pos)
        end = pos + body_n
        _, q = _read_varint(base, pos)
        q += 1  # v18 hoist flag
        uniform, q = _read_varint(base, q)
        assert uniform == 0
        body = bytearray(base[pos:q])
        while q < end:
            n, q = _read_varint(base, q)
            oldbits, q = _read_varint(base, q)
            q += oldbits // 8
            lo, hi = bounds[s]
            assert len(segs[s]) == len(lo) == n
            keep = data[flat : flat + n] == 0
            enc = Encoder()
            _native.encode_bounds(enc._state, np.ascontiguousarray(lo[keep]), np.ascontiguousarray(hi[keep]))
            buf, pad = enc.finish()
            body += _varint(n) + _varint(8 * len(buf) + pad) + buf
            flat += n + 1
            s += 1
        assert q == end
        pos = end
        out += _varint(input_n) + _varint(len(body)) + body
    assert pos == len(base) and s == len(segs) and flat + 1 == len(data)
    return bytes(out)


def elapsed():
    torch.cuda.synchronize()
    return time.perf_counter()


def bench(name, mb):
    v = versions.VERSIONS["ilogs-gpu-v18"]
    assert v == versions.VERSIONS["ilogs-gpu-v17.6-s4k"]
    coder = EngineCoder(v["model"], **v["coder"])
    corpus = [d.decode("utf-8", "replace") for d in docs(name, mb << 20)]
    nb = sum(len(t.encode()) for t in corpus)
    coder.decompress_many(coder.compress_many(["hello\n" * 50]))
    records = []
    original = coder._zip_bounds_mk

    def capture(segs, marks):
        bounds = original(segs, marks)
        records.append((segs, marks, bounds))
        return bounds

    coder._zip_bounds_mk = capture
    t = elapsed()
    base = gb_archive.compress_archive(coder, corpus, **v["archive"])
    z = elapsed() - t
    del coder._zip_bounds_mk
    record = records[-1]
    assert sum(map(len, record[0])) == coder.archive_stats["events"]
    trials = []
    archives = {}
    t = elapsed()
    size, possibilities = discover(record)
    discovery_s = elapsed() - t
    for floor in (0, 2, 4, 6, 8, 12, 20, 32):
        start_arm = elapsed()
        wire = make_map(size, possibilities, floor)
        values, wire_end = read_map(wire)
        assert wire_end == len(wire)
        alternate = wire + reencode(base, coder.archive_stats["hdr_bytes"], len(corpus), values, record)
        covered = int(np.count_nonzero(values))
        trials.append(
            dict(
                min_original_bits=floor,
                bytes=len(alternate),
                ratio=nb / len(alternate),
                covered=covered,
                map_bytes=len(wire),
                finish_s=elapsed() - start_arm,
            )
        )
        archives[floor] = alternate
    extra = elapsed() - t
    del records, record, possibilities
    selected = {"v18": None, "all": 0}
    for label, min_ratio in (("one_pct", 0.99), ("zero_loss", 1.0)):
        feasible = [x for x in trials if x["ratio"] >= min_ratio * nb / len(base) and x["covered"]]
        selected[label] = max(feasible, key=lambda x: x["covered"])["min_original_bits"] if feasible else None
    # Deduplicate physically identical arms, including fallback to ordinary v18.
    unique = list(dict.fromkeys(selected.values()))
    readings = []
    for floor in unique + unique[::-1]:
        arm = next(k for k, v in selected.items() if v == floor)
        blob = base if floor is None else archives[floor]
        t = elapsed()
        if floor is not None:
            values, pos = read_map(blob)
            coder._run_map = RunMap(values)
            payload = memoryview(blob)[pos:]
        else:
            coder._run_map = None
            payload = blob
        recovered = gb_archive.decompress_archive(coder, payload)
        wall = elapsed() - t
        assert recovered == corpus
        st = coder.stats
        readings.append(
            dict(
                arm=arm,
                unzip_s=wall,
                ratio=nb / len(blob),
                roundtrip=True,
                steady_s=st["steady_s"],
                steady_events=st["steady_tokens"],
                steps=st["unzip_steps"],
                drain_s=st["drain_s"],
                accepted=st["accepted_per_step"],
                sha=hashlib.sha256(blob).hexdigest(),
            )
        )
        print("HINT-LIVE", readings[-1], flush=True)
        coder._run_map = None
    return dict(
        version="ilogs-gpu-v18",
        dataset=name,
        mb=mb,
        job=os.environ.get("SLURM_JOB_ID"),
        input_bytes=nb,
        events=coder.archive_stats["events"],
        baseline_zip_s=z,
        screen_extra_zip_s=extra,
        discovery_s=discovery_s,
        selected=selected,
        base_bytes=len(base),
        trials=trials,
        decode=readings,
        hardware=torch.cuda.get_device_name(0),
        threads=len(os.sched_getaffinity(0)),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=["rate_pairlogs", "rate_enwik8"])
    ap.add_argument("--mb", type=int, default=64)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as scratch:
        load_benchmark_gate(scratch)
        result = bench(args.name, args.mb)
    dest = ROOT / "data/benchmarks/results/selector_hints" / f"live_{args.name}_{args.mb}.json"
    dest.write_text(json.dumps(result, indent=2) + "\n")
    print("HINT-DONE", dest, flush=True)
