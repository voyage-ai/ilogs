"""Empirical determinism / failure-mode checks on this machine (report 03b). Decodes real bench containers
(results/bench/mac_mps_v9/ilx/SET/S256) and records, as JSON:
  baseline      decode == original bytes; same container from a fresh zip (repeatability)
  batch         decode at unzip batch 1, 7, 512 -> identical bytes
  perturb_*     a one-integer change in the model (one multiplier in layer 13 qkv, one weight in layer 27 down, one
                exp_att entry): does decode raise, or give wrong bytes silently? where does output first differ?
  truncate/flip a container cut by 10 bytes / one bit flipped mid stream
  counter_leak  attn_decode_nh row counters left non-zero (as after an aborted launch)
    ILOGS_INT_MODEL=... python xplat/probes/determinism.py OUT.json [SET]"""
import hashlib, json, os, sys, time, torch
sys.path.insert(0, "xplat"); sys.path.insert(0, "data/benchmarks")
import xzip, datasets as D, mps_kernels as MK
from intmodel import IntModel
out_p, s = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "swe_chat-10k")
m = IntModel("mps", path=os.path.join(os.environ["ILOGS_INT_MODEL"], "model.safetensors"))
d = f"xplat/results/bench/mac_mps_v9/ilx/{s}/S256"
texts = D.texts(s)
names = sorted(f[:-4] for f in os.listdir(d))
blobs = [open(os.path.join(d, n + ".ilx"), "rb").read() for n in names]
orig = [texts[n] if isinstance(texts[n], bytes) else texts[n].encode() for n in names]
R = dict(set=s, S=256, files=len(blobs), bytes=sum(map(len, orig)), torch=torch.__version__)
h = lambda xs: hashlib.sha256(b"".join(xs)).hexdigest()[:16]

def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y: return i
    return None if len(a) == len(b) else min(len(a), len(b))

def attempt(name, blobs_, **kw):
    t0 = time.time()
    try:
        o = xzip.decompress_many(blobs_, m, **kw)
        ok = o == orig
        fd = [first_diff(x, y) for x, y in zip(o, orig)]
        R[name] = dict(raised=None, correct=ok, first_diff=fd, out_len=[len(x) for x in o], s=round(time.time() - t0, 2))
    except Exception as e:
        R[name] = dict(raised=f"{type(e).__name__}: {e}"[:200], correct=False, s=round(time.time() - t0, 2))
    print(name, R[name], flush=True)

attempt("baseline", blobs)
z = xzip.compress_many(orig, m, 256, 64)
R["rezip_identical"] = z == blobs; print("rezip identical", R["rezip_identical"], flush=True)
for b in (1, 7, 512):
    attempt(f"batch_{b}", blobs, batch=b)
# one-integer model perturbations (restored after each)
L = m.layers
for name, t, idx in (("perturb_qkv_mul_l13", L[13]["qkv"].m, 0), ("perturb_down_w_l27", L[27]["down"].w, (0, 0)),
                     ("perturb_exp_att", m.exp_att, 7)):
    old = t[idx].clone()
    t[idx] += 1
    for k in ("hl",):                                     # half copies of weights are derived at load: rebuild
        pass
    if name == "perturb_down_w_l27":
        L[27]["down"].hl = MK.HalfLin(L[27]["down"].w, ())
    attempt(name, blobs)
    t[idx] = old
    if name == "perturb_down_w_l27":
        L[27]["down"].hl = MK.HalfLin(L[27]["down"].w, ())
attempt("after_restore", blobs)
b0 = blobs[0]
attempt("truncate_10", [b0[:-10]] + blobs[1:])
fl = bytearray(b0); fl[len(fl) // 2] ^= 0x10
attempt("bitflip_mid", [bytes(fl)] + blobs[1:])
c = next(iter(MK._CNT.values()), None)
R["counter_keys"] = list(MK._CNT)
if c is not None:
    c.fill_(3)
    attempt("counter_leak", blobs)
    c.zero_()
attempt("final", blobs)
json.dump(R, open(out_p, "w"), indent=1)
