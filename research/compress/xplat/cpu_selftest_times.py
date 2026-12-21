"""Per-pass zip / unzip seconds of the API self-test (ilogs.api._selftest_hashes order: each size tier, the default path,
the same with the n-gram mixture forced on, then the xz text) through MacCoder(device="cpu"), with each archive's hash
checked against ilogs.api.SELFTEST. usage: python cpu_selftest_times.py CODER OUT.json"""
import hashlib, json, lzma, os, sys, time
import torch
from ilogs import api
from ilogs.archive import gb
from ilogs.mac.coder import MacCoder
name, out = sys.argv[1], sys.argv[2]
R = "/data20/chandan.singh/runs/cpucheck/m"
md, idir = {"ilogs-gpu-v21.1": ("v7s", "ilogs-lm"), "ilogs-gpu-v21-long-window": ("v7l", "ilogs-lm-long")}[name]
v = api._versions()[name]
c = MacCoder(os.path.join(R, md, "merged"), **dict(v["coder"], int_model=os.path.join(R, idir, "model.safetensors")), device="cpu")
opts = dict(v.get("archive", {}))
want = list(api.SELFTEST[name][1])
text = api._selftest_text()
base = {k: x for k, x in opts.items() if k != "size_tiers" and k not in api.API_OPTS}
tiers = sorted(opts.get("size_tiers") or [], key=lambda x: x[0])
variants = [(f"tier{i}", dict(base, size_tiers=[(1 << 62, t)])) for i, (_, t) in enumerate(tiers)] + [("default", base)]
if base.get("nmix_probe"):
    variants += [(n + "+nmix", dict(o, nmix_probe=False)) for n, o in list(variants)]
rows = []
for k, (n, o) in enumerate(variants):
    t = time.time(); blob = gb.compress_archive(c, [text], **o); z = time.time() - t
    t = time.time(); (back,) = gb.decompress_archive(c, blob); u = time.time() - t
    h = hashlib.sha256(blob).hexdigest()[:16]
    rows.append(dict(i=k, variant=n, chars=len(text), zip_s=round(z, 1), unzip_s=round(u, 1), hash=h, want=want[k], ok=back == text and h == want[k]))
    print(json.dumps(rows[-1]), flush=True)
if opts.get("xz_pick"):
    xt = api._selftest_xz_text()
    t = time.time(); blob = gb.compress_archive(c, [xt], **{k: x for k, x in opts.items() if k not in api.API_OPTS}); z = time.time() - t
    t = time.time(); (back,) = gb.decompress_archive(c, blob); u = time.time() - t
    x = lzma.compress(xt.encode(), format=lzma.FORMAT_RAW, filters=api._L2)
    h = hashlib.sha256(blob).hexdigest()[:16] + ("+xz" if len(x) < len(blob) else "")
    rows.append(dict(i=len(rows), variant="xz_text", chars=len(xt), zip_s=round(z, 1), unzip_s=round(u, 1), hash=h, want=want[-1], ok=back == xt and h == want[-1]))
    print(json.dumps(rows[-1]), flush=True)
json.dump(dict(name=name, threads=torch.get_num_threads(), rows=rows), open(out, "w"), indent=1)
print("CPU_TIMES", name, "OK" if all(r["ok"] for r in rows) else "FAIL", flush=True)
