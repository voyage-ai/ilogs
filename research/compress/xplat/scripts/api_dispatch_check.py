"""API-level check of the backend dispatch (ilogs.compress / ilogs.decompress pick CUDA or the Mac's Metal backend): the
same script on the H100 (reference) and on the Mac (must match). Each input is the sorted concatenation of one
data/h100eval set. sha256_coded hashes the archive without the writer's machine string (api._env_text(), stored in every
frame after its varint length), which differs between any two machines; everything else must be identical. Archives are
saved next to OUT as <case>.<backend>.ilog so the other machine can decode them.
Usage: python api_dispatch_check.py DATA_DIR OUT.jsonl [case ...]   (cases: pl64 mix170 en64_long)
       python api_dispatch_check.py DATA_DIR OUT.jsonl --decode FILE.ilog ...   (cross-machine decode of saved archives)"""
import glob
import hashlib
import json
import os
import sys
import time

import ilogs
from ilogs import api

CASES = {"pl64": ("default", "rate_pairlogs_64"), "mix170": ("default", "mix_170"), "en64_long": ("long", "rate_enwik8_64")}
data, out = sys.argv[1], sys.argv[2]
names = sys.argv[3:] or list(CASES)
print("backend", api._backend(), flush=True)


def coded_sha(a):
    """sha256 of the archive without the writer's machine string: the header, then per frame (mode, raw length, crc32,
    payload with the string removed); the frame's payload-length field is left out, since the string's length changes it"""
    import io
    env = api._env_text().encode("ascii", "replace")
    f = io.BytesIO(a)
    h = hashlib.sha256(api._read_header(f).encode())
    for mode, n, crc, payload in api._frames(f):
        h.update(repr((mode, n, crc)).encode() + payload.replace(api._varint(len(env)) + env, b""))
    return h.hexdigest()


def text_of(s):
    return b"".join(open(f, "rb").read() for f in sorted(glob.glob(os.path.join(data, s, "*"))))


if names[0] == "--decode":  # decode archives written on the other machine and compare with the input
    for fn in names[1:]:
        case = os.path.basename(fn).split(".")[0]
        a = open(fn, "rb").read()
        t0 = time.time(); y = ilogs.decompress(a); tu = time.time() - t0
        r = dict(decode=fn, case=case, backend=api._backend(), written_by=ilogs.info(a).get("written_by"),
                 exact=y == text_of(CASES[case][1]), unzip_s=tu)
        print(json.dumps(r, default=str), flush=True)
        with open(out, "a") as f:
            f.write(json.dumps(r, default=str) + "\n")
    sys.exit(0)
for row in ilogs.doctor():
    print(" ", "ok  " if row[1] else "FAIL", row[0], row[2], flush=True)
for n in names:
    coder, s = CASES[n]
    x = text_of(s)
    t0 = time.time(); a = ilogs.compress(x, coder=coder); tz = time.time() - t0
    t0 = time.time(); y = ilogs.decompress(a); tu = time.time() - t0
    r = dict(case=n, coder=coder, set=s, backend=api._backend(), env=api._env_text(), mb=len(x) / 2**20, ratio=len(x) / len(a),
             zip_s=tz, unzip_s=tu, h_per_gb_zip=tz / 3600 / (len(x) / 2**30), h_per_gb_unzip=tu / 3600 / (len(x) / 2**30),
             roundtrip=y == x, sha256=hashlib.sha256(a).hexdigest(), sha256_coded=coded_sha(a), info=ilogs.info(a))
    open(os.path.join(os.path.dirname(os.path.abspath(out)), f"{n}.{api._backend()}.ilog"), "wb").write(a)
    print(json.dumps(r, default=str), flush=True)
    with open(out, "a") as f:
        f.write(json.dumps(r, default=str) + "\n")
