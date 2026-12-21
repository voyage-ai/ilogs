"""H100 screening of model windows that fit one physical attention tile on unzip.

Run with one H100 from the repository: .venv/bin/python -P data/benchmarks/codesign_tiles.py profile|compare
"""
import cProfile
import hashlib
import json
import os
import runpy
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
import triton

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "data/benchmarks"
sys.path[:0] = [str(ROOT), str(BENCH)]
from passdp_bench import tick, write
from passdp_data import corpus
from ilogs import engine_int_attn as ia, gb_archive as archive, versions
from ilogs.engine_coder import EngineCoder
from fk_kernel_bench import _loc_p

VERSION = "ilogs-gpu-v18.5-short-window-model"
SET = "codesign_train96"
OUT = BENCH / "results/fk/codesign_tiles.json"
MASKS = {"native": {}, "locals": {64: 53, 128: 117},
         "short_globals": {64: 53, 128: 117, 512: 117, 1024: 181}}
original_local = ia.iattn_loc


def dataset():
    texts, manifest = corpus("gb")
    chosen, sources = [], {}
    offset = 0
    framed = hashlib.sha256()
    for source, meta in manifest["sources"].items():
        left = 24_000_000
        n = 0
        for text in texts[offset:offset+meta["documents"]]:
            raw = text.encode()
            if len(raw) > left:
                raw = raw[:left].decode("utf-8", "ignore").encode()
            if raw:
                framed.update(len(raw).to_bytes(4, "little"))
                framed.update(raw)
                chosen.append(raw.decode())
                n += 1
                left -= len(raw)
            if left == 0:
                break
        assert left == 0
        offset += meta["documents"]
        sources[source] = n
    return chosen, dict(bytes=96_000_000, sources=sources, sha256=framed.hexdigest())


def merged(qh, kc, vc, tiles, sh, osh, G, qt, W, nsink, ring, poly, qe,
           BN=64, warps=None, divm=None, hpp=None, oreq=None):
    if qt != 8 or W not in (53, 117, 181) or oreq is not None:
        return original_local(qh, kc, vc, tiles, sh, osh, G, qt, W, nsink, ring, poly, qe,
                              BN=BN, warps=warps, divm=divm, hpp=hpp, oreq=oreq)
    assert ia.LOC_DIV == 3 and nsink == 4 and BN == 64
    width = triton.next_power_of_2(W + qt - 1 + nsink)
    depth = vc.shape[-1]
    out = torch.zeros(qh.shape[0], qh.shape[1]*depth, dtype=torch.int32, device=qh.device)
    _loc_p[(tiles.shape[1], vc.shape[2])](
        qh, kc, vc, out, qe, tiles[0], tiles[1], tiles[2], tiles[3],
        W, sh, osh, *poly, qh.stride(0), qh.stride(1), vc.stride(0), vc.stride(1),
        vc.stride(2), kc.stride(0), kc.stride(1), kc.stride(2), out.stride(0), depth,
        G=G, QT=qt, D=depth, KB=width, NSINK=nsink, NHQ=qh.shape[1], BN=BN, RING=ring,
        STAGE=5, MERGE=1, num_warps=warps or ia.LOC_WARPS, num_stages=1)
    return out


def profile():
    import gb_header_probe as probe
    texts, _ = dataset()
    docs = [t.encode() for t in texts]
    argv = [str(BENCH / "fk_step_prof.py"), VERSION, SET, str(96_000_000/(1<<20))]
    with patch.object(probe, "docs", return_value=docs), patch.object(sys, "argv", argv):
        runpy.run_path(argv[0], run_name="__main__")


def compare():
    texts, info = dataset()
    config = versions.VERSIONS[VERSION]
    settings = dict(config["archive"])
    del settings["gains"]
    coder = EngineCoder(config["model"], **config["coder"])
    native_win, native_fp = list(coder.eng.win), coder.fp
    assert sorted({w for w, n in native_win}) == [64, 128, 512, 1024]
    result = dict(version=VERSION, input=info, job=os.environ["SLURM_JOB_ID"], node=os.uname().nodename,
                  slots=coder.slots, windows=[w for w,n in native_win], arms={})
    blobs = {}

    def select(name):
        mapping = MASKS[name]
        coder.eng.win = [(mapping.get(w,w), n) for w,n in native_win]
        coder.fp = hashlib.sha256(native_fp + repr(coder.eng.win).encode()).digest()[:8] if mapping else native_fp
        coder._graphs.clear()

    def run_decode(name, use_merged):
        select(name)
        with patch.object(ia, "iattn_loc", merged) if use_merged else nullcontext():
            t = tick()
            rebuilt = archive.decompress_archive(coder, blobs[name])
            seconds = tick()-t
        assert texts == rebuilt
        st = coder.stats
        row = dict(s=seconds, merged=use_merged, exact=True,
                   **{k:st[k] for k in ("unzip_steps","slot_steps","steady_tokens","steady_s","drain_s",
                                         "accepted_per_step","unzip_gpu_s","cap_slots")})
        result["arms"][name]["decode"].append(row)
        write(OUT, result)
        print("DECODE",name,row,flush=True)

    # Warm each distinct mask and the single-tile kernel outside the timed comparison.
    for name in MASKS:
        select(name)
        with patch.object(ia, "iattn_loc", merged) if name != "native" else nullcontext():
            warm = ["small window test " * 90]
            assert coder.decompress_many(coder.compress_many(warm)) == warm
    for name in MASKS:
        select(name)
        t = tick()
        blobs[name] = archive.compress_archive(coder,texts,**settings)
        seconds = tick()-t
        st = coder.archive_stats
        source_bodies = {}
        i = 0
        for source, count in info["sources"].items():
            source_bodies[source] = sum(st["body_bytes"][i:i+count])
            i += count
        result["arms"][name] = dict(ratio=info["bytes"]/len(blobs[name]), archive_bytes=len(blobs[name]),
            sha256=hashlib.sha256(blobs[name]).hexdigest(), header_bytes=st["hdr_bytes"], body=source_bodies,
            zip_s=seconds, zip_gpu_s=st["zip_gpu_s"], events=st["events"], decode=[])
        write(OUT, result)
        print("ZIP",name,seconds,len(blobs[name]),flush=True)
    # Reverse the order for the second observation. The extra reference uses the identical narrowed archive.
    for name in (*MASKS, *reversed(MASKS)):
        run_decode(name, name!="native")
    run_decode("locals", False)
    result["complete"] = True
    write(OUT, result)


if __name__ == "__main__":
    {"profile": profile, "compare": compare}[sys.argv[1]]()
