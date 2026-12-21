"""sha256 of decompress_many over a bench set's blobs (for A/B of decode paths) and the wall time.
    ILOGS_INT_MODEL=... python xplat/probes/unzip_sha.py SET S [TAG]"""
import hashlib, os, sys, time, torch
sys.path.insert(0, "xplat")
import xzip
from intmodel import IntModel
m = IntModel("mps", path=os.path.join(os.environ["ILOGS_INT_MODEL"], "model.safetensors"))
s, S = sys.argv[1], int(sys.argv[2]); tag = sys.argv[3] if len(sys.argv) > 3 else "mac_mps_v8"
d = f"xplat/results/bench/{tag}/ilx/{s}/S{S}"
blobs = [open(os.path.join(d, n), "rb").read() for n in sorted(os.listdir(d))]
xzip.decompress_many(blobs[:1], m)
torch.mps.synchronize(); t0 = time.time()
out = xzip.decompress_many(blobs, m)
torch.mps.synchronize(); dt = time.time() - t0
h = hashlib.sha256(b"".join(o if isinstance(o, bytes) else o.encode() for o in out)).hexdigest()[:16]
print(f"{s} S={S}: {len(blobs)} blobs, unzip {dt:.2f} s, sha {h}")
