"""Dump the coded residual event streams of a version's GB archive zip (after hoisting, typed fields, exact copies, the copy
hints' DP copies and pair packing) with each event's pass-1 price, for the skeleton-coverage analysis (skel_cover.py; report
01c Sec. 3). Zip only, one GPU. Per set: /data20/chandan.singh/runs/skel/<VERSION>/<set>.npz with
  ev (int32, all segments' events concatenated), seg (int64 segment lengths), owner (input of each segment), bits (float32 per
  event: 30 - log2 of the integer interval width, from the final parse), mk (int64 marker positions, archive event coordinates),
  pr (pair table: event P.BASE + k = tokens pr[k]), base (P.BASE), bytes (input bytes), dp_changed.
Run: .venv/bin/python data/benchmarks/skel_dump.py SET[,SET...] MB   (SET = dev: split-0 ccbench + agent_waste, the training-only
archive of data/benchmarks/passdp_data.py; any other name goes through gb_header_probe.docs)."""
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as GH  # noqa: E402
from ilogs.archive import copy_dp
from ilogs.archive import gb as gb_archive
from ilogs.archive import pairs as P  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402

VER = os.environ.get("GB_VERSION", "ilogs-gpu-v18.12-short-window-model")
OUT = Path("/data20/chandan.singh/runs/skel") / VER
DEV = Path("/data20/chandan.singh/cache/ilogs-passdp-20261211/dev.bin")


def dev_docs(limit):
    raw, out, i, n = DEV.read_bytes(), [], 0, 0
    while i < len(raw) and n < limit:
        (k,) = struct.unpack_from("<I", raw, i); out.append(raw[i + 4:i + 4 + k]); i += 4 + k; n += k
    return out


CAP = {}
_score0, _run0 = copy_dp._score, copy_dp.run


def _score(coder, segs, segm):
    r = _score0(coder, segs, segm)
    if "p1" not in CAP:
        CAP["p1"] = (list(segs), list(segm), r[1], None)
    return r


def _run(coder, G, offs, keep1, copies1, res1, mk1, pr, prec1, present, flags, st, cb1=None):
    CAP.clear()
    out = _run0(coder, G, offs, keep1, copies1, res1, mk1, pr, prec1, present, flags, st, cb1)
    segs, segm, bits, _ = CAP["p1"]
    owner = None
    if out["changed"]:
        p = out["parse"]
        segs, segm, owner = p.segs, p.segm, p.owner
        _, bits, _ = _score0(coder, segs, segm)  # the final parse's prices (the engine state is still the archive's)
    CAP["final"] = (segs, segm, bits, owner, pr, out["changed"])
    return out


copy_dp._score, copy_dp.run = _score, _run


def main():
    sets, mb = sys.argv[1].split(","), float(sys.argv[2])
    V = versions.VERSIONS[VER]
    VM = {k: v for k, v in V["archive"].items() if k in ("vmask_min_tokens", "vmask_max_frac", "vpack", "pairs", "fields", "copy_dp_on")}
    A = V["archive"]
    c = EngineCoder(V["model"], **V["coder"])
    OUT.mkdir(parents=True, exist_ok=True)
    for s in sets:
        raw = dev_docs(int(mb * (1 << 20))) if s == "dev" else list(GH.docs(s, int(mb * (1 << 20))))
        x = [d.decode("utf-8", "replace") for d in raw]
        nb = sum(len(t.encode()) for t in x)
        t = time.time()
        a = gb_archive.compress_archive(c, x, A["m_far"], A["m_near"], None, vmask=True, marker=A["marker"], **VM,
                                        gains=dict(A["gains"]) if A.get("gains") else None)
        z = time.time() - t
        segs, segm, bits, owner, pr, changed = CAP["final"]
        lens = np.array([len(e) for e in segs], np.int64)
        st0 = np.concatenate([[0], np.cumsum(lens)[:-1]])
        mk = np.concatenate([np.asarray(m, np.int64) + o for m, o in zip(segm, st0)]) if segs else np.zeros(0, np.int64)
        np.savez(OUT / f"{s}.npz", ev=np.concatenate(segs).astype(np.int32), seg=lens,
                 owner=np.asarray(owner if owner is not None else [], np.int64),
                 bits=np.concatenate(bits).astype(np.float32), mk=mk, pr=np.asarray(pr) if pr is not None else np.zeros((0, 2), np.int32),
                 base=P.BASE, bytes=nb, out_bytes=len(a), dp_changed=changed)
        st = c.archive_stats
        print(json.dumps(dict(set=s, bytes=nb, ratio=round(nb / len(a), 4), zip_s=round(z, 1), events=int(lens.sum()), segments=len(lens),
                              bits=round(float(sum(b.sum() for b in bits)) / 8 / len(a), 4), dp_changed=bool(changed),
                              zip_gpu_s=st.get("zip_gpu_s"), dp_skipped=st.get("dp_skipped"))), flush=True)


if __name__ == "__main__":
    main()
