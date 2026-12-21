"""Device-only MPS patch of tufazip's nn.py (Tufalabs/tufazip @ 51e3f68), applied to the Mac copy: run on "mps" when available,
keep the bf16 autocast there (the H100 run's precision), sync MPS before the final timer. Usage: python tufazip_mps.patch.py nn.py"""
import sys
p = sys.argv[1]; s = open(p).read()
reps = [('''        device = torch.device(
            "cpu" if args.cpu or not torch.cuda.is_available() else "cuda")''',
         '''        device = torch.device(
            "cpu" if args.cpu else "mps" if torch.backends.mps.is_available() else "cpu" if not torch.cuda.is_available() else "cuda")'''),
        ('''    amp_enabled = device.type == "cuda" and args.dtype == "bf16"''',
         '''    amp_enabled = device.type in ("cuda", "mps") and args.dtype == "bf16"'''),
        ('''        if device.type == "cuda":
            torch.cuda.synchronize()''',
         '''        if device.type == "cuda":
            torch.cuda.synchronize()
        if device.type == "mps":
            torch.mps.synchronize()''')]
for a, b in reps:
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)
open(p, "w").write(s)
print("patched", p)
