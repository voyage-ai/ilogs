"""Run on the Mac (ssh -p 2222 home@localhost, ~/ilogs-xplat/intv2 with intv2_ref.py, the test vector and the int-v2 model copied there):
int-v2 reference forward (CPU, float64 carrier) on the test vector's tokens; compare residual, logits and bounds hashes with
the H100 / Linux CPU ones. Usage: python intv2_mac_check.py <dir of intv2_ref.py> <test vector json> <model.safetensors>"""
import json, sys, time, torch
sys.path.insert(0, sys.argv[1])
import intv2_ref as R
V = json.load(open(sys.argv[2]))
torch.set_num_threads(16)
m = R.IntV2(sys.argv[3], "cpu")
out = {}
for name in ("short", "long"):
    t0 = time.time()
    got = R.one_vector(m, V[name]["tokens"])
    ref = V[name]["cpu"]
    out[name] = {k: got[k] == ref[k] for k in ("residual_after_layers", "logits", "bounds")}
    out[name]["s"] = round(time.time() - t0, 1)
    print(name, out[name], flush=True)
print("MAC_AGREES", all(all(v for k, v in o.items() if k != "s") for o in out.values()))
