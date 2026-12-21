"""Can cheap, train-calibrated literal prices replace the reference zip in the copy DP?"""
import cProfile
import gc
import hashlib
import json
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "data/benchmarks")]
from passdp_bench import VERSION, decode, tick, write
from passdp_data import CACHE, OUT, corpus
from passdp_parse import plan
from passdp_priced import record_costs
import passdp_source as codec
from ilogs import dedup, gb_archive as archive, versions
from ilogs.engine_coder import EngineCoder

BUCKETS = 24 * 4 * 3 * 5
VOCAB = 155_000
HASH_MASK = (1 << 17) - 1
WEIGHTS = CACHE / "literal-price-v1.npz"


@njit
def features(tokens, keep):
    count = np.zeros((4, HASH_MASK+1), np.int32)
    stamps = np.full((4, HASH_MASK+1), -1, np.int32)
    prev = np.zeros(4, np.int64)
    result = np.empty(np.count_nonzero(keep), np.int16)
    pos = history = 0
    for i, token in enumerate(tokens):
        if not keep[i]:
            history = 0
            continue
        epoch = pos >> 16
        local = pos & 65535
        depth = min(3, history)
        longest = 0
        # Read longest suffix first, while prev still holds the previous position's suffix hashes.
        probs = np.empty(4, np.float64)
        support = np.empty(4, np.float64)
        for d in range(depth, -1, -1):
            key = (((prev[d-1] + 1) * 1000003 if d else 0) ^ int(token)) & HASH_MASK
            seen = count[d, key] if stamps[d, key] == epoch else 0
            prev_key = prev[d-1]
            context = count[d-1, prev_key] if d and stamps[d-1, prev_key] == epoch else 0
            support[d] = context
            probs[d] = seen
            if d and context and seen:
                longest = max(longest, d)
            count[d, key] = seen + 1
            stamps[d, key] = epoch
            prev[d] = key
        p = (probs[0] + 0.1) / (local + 2000)
        for d in range(1, depth+1):
            p = min(1., (probs[d] + 5.*p) / (support[d] + 5.))
        bit_bin = min(23, max(0, int(-np.log2(p) * 1.5)))
        band = int(token >= 256) + int(token >= 1024) + int(token >= 8192) + int(token >= 32768)
        boundary = 0 if not history else 1 if history < 5 else 2
        result[pos] = ((bit_bin * 4 + longest) * 3 + boundary) * 5 + band
        history += 1
        pos += 1
    return result


def fit(cells, ids, y):
    # Shrink sparse estimates toward the mean. The token adjustment corrects systematic
    # differences between, for example, common formatting tokens and rare word pieces.
    mean = float(y.mean())
    counts = np.bincount(cells, minlength=BUCKETS)
    cell = (np.bincount(cells, weights=y, minlength=BUCKETS) + 32*mean) / (counts+32)
    n = np.bincount(ids, minlength=VOCAB)
    token = np.bincount(ids, weights=y-cell[cells], minlength=VOCAB) / (n+48)
    return cell.astype(np.float32), token.astype(np.float32)


def predict(cells, ids, model):
    cell, adjustment = model
    return np.maximum(0., cell[cells] + adjustment[ids])


def learn(x, keep, cut, y):
    ids, y = x[keep], y[keep]
    cells = features(x, keep)
    cut = int(keep[:cut].sum())
    halves = [slice(0, cut), slice(cut, None)]
    prediction = np.empty_like(y)
    cv = []
    for test, train in zip(halves, reversed(halves), strict=True):
        prediction[test] = predict(cells[test], ids[test], fit(cells[train], ids[train], y[train]))
        err = prediction[test] - y[test]
        cv.append(dict(n=len(err), mean_bits=float(y[test].mean()), bias=float(err.mean()),
                       r2=float(1-np.mean(err**2)/np.var(y[test]))))
    c, a = fit(cells, ids, y)
    np.savez_compressed(WEIGHTS, cell=c, adjustment=a)
    out = np.zeros(len(keep), np.float32)
    out[keep] = prediction
    return out, cv


def run(split):
    txt, manifest = corpus(split)
    conf = versions.VERSIONS[VERSION]
    start = tick()
    coder = EngineCoder(conf["model"], **conf["coder"])
    assert coder.decompress_many(coder.compress_many(["hello\n"*48])) == ["hello\n"*48]
    warm = np.arange(160, dtype=np.int32)
    flag = np.ones(160, np.bool_)
    p = np.ones(160, np.float32)
    features(warm, flag)
    plan(warm, flag.copy(), np.empty((0,3), np.int64), 0., 28., 21, p)
    synthetic = np.tile(np.arange(32, dtype=np.int32), 5)
    mock = np.array([[32,0,32]], dtype=np.int64)
    sample, _ = codec.pack(synthetic, mock)
    cp, modes, esc = codec.open_wire(sample)
    assert np.array_equal(codec.restore(np.r_[synthetic[:32], synthetic[64:]], cp, modes, esc, 160), synthetic)
    res = dict(input=manifest, job=os.environ.get("SLURM_JOB_ID"), host=os.uname().nodename,
               load_and_jit_s=tick()-start, arms={})
    path = OUT / ("fastprice_"+split+".json")
    base_parse = archive.parse
    base_fit = archive.tune_gains
    pack_old = dedup.encode_copies_cols
    native_decode = archive.decompress_archive
    model = None
    crossfit = None
    if split == "gb":
        with np.load(WEIGHTS) as saved:
            model = saved["cell"], saved["adjustment"]
        res["weight_sha"] = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()

    def arm(name):
        nonlocal crossfit
        extra = {}
        held = {}
        training = split=="dev" and name=="baseline"
        with ExitStack() as stack:
            def fit_native(*args, **kwargs):
                with patch.object(archive, "parse", base_parse):
                    return base_fit(*args, **kwargs)
            stack.enter_context(patch.object(archive, "tune_gains", fit_native))
            if training:
                state, parse_cost, bounds = record_costs(coder, base_parse)
                tokenize = coder.encode_texts
                def tokenize_and_count(items):
                    ids = tokenize(items)
                    if len(items) == len(txt):
                        held["cut"] = sum(map(len, ids[:manifest["sources"]["ccbench"]["documents"]]))
                    return ids
                def remember(x,*args):
                    mask, commands = parse_cost(x,*args)
                    held["x"], held["keep"] = x, mask
                    return mask, commands
                stack.enter_context(patch.object(coder,"encode_texts",tokenize_and_count))
                stack.enter_context(patch.object(archive,"parse",remember))
                stack.enter_context(patch.object(coder,"_zip_bounds_mk",bounds))
            elif name=="one_pass":
                def choose(x, *args):
                    mask, anchors = base_parse(x, *args)
                    t0 = time.perf_counter()
                    if split=="dev":
                        # Recompute cheap features inside the zip timer, applying the precomputed
                        # cross-fitted prices only for this development check.
                        features(x, mask)
                        prices = crossfit
                    else:
                        cell_ids = features(x, mask)
                        prices = np.zeros(len(mask), np.float32)
                        prices[mask] = predict(cell_ids, x[mask], model)
                    extra["pricing_s"] = time.perf_counter()-t0
                    t0 = time.perf_counter()
                    cp, n, _, _ = plan(x, mask, anchors, 0., 28., 21, prices)
                    held["x"] = x
                    extra.update(plan_s=time.perf_counter()-t0, extra_tokens=int(n))
                    return mask,cp
                def source_columns(cp):
                    std = pack_old(cp)
                    ranked, count = codec.pack(held.pop("x"), cp)
                    extra.update(rank_bytes=len(ranked), native_bytes=len(std), source_modes=count,
                                 rank_wire=len(ranked)<len(std))
                    return ranked if extra["rank_wire"] else std
                stack.enter_context(patch.object(archive, "parse", choose))
                stack.enter_context(patch.object(dedup, "encode_copies_cols", source_columns))
            t0 = tick()
            blob = archive.compress_archive(coder, txt, **conf["archive"])
            if extra.get("rank_wire"):
                blob = codec.MAGIC + blob[4:]
            secs = tick()-t0
        st = coder.archive_stats
        row = dict(bytes=len(blob), ratio=manifest["bytes"]/len(blob), zip_stage_s=secs,
                   sha=hashlib.sha256(blob).hexdigest(), parse=extra, decode=[],
                   zip_stats={k:st[k] for k in ("events","copies","copy_bytes","hdr_bytes","zip_gpu_s","residual")})
        res["arms"][name] = row
        write(path,res)
        print("ZIP",name,secs,len(blob),st["events"],flush=True)
        if training:
            crossfit,res["crossval"] = learn(held["x"],held["keep"],held["cut"],state["prices"])
            res["weight_sha"] = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
            held.clear();state.clear()
        with patch.object(archive, "decompress_archive", lambda c,b:codec.decompress(c,b,native_decode,archive)):
            decode(coder,txt,blob,row)
        write(path,res)
        gc.collect()

    for name in (("baseline","one_pass") if split=="dev" else ("one_pass","baseline")):
        arm(name)
    res["complete"] = True
    if split=="dev":
        base, fast = res["arms"]["baseline"],res["arms"]["one_pass"]
        res["proceed_gb"] = fast["ratio"] >= .995*base["ratio"] and fast["zip_stats"]["events"] <= .97*base["zip_stats"]["events"]
    write(path,res)


if __name__ == "__main__":
    run(sys.argv[1])
