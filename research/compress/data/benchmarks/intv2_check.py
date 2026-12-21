"""ilogs-int-v2 on the CUDA integer kernels (ilogs/engine/intv2.py) against the finetune session's test vector
(data/agent_logs/results/v11/int_v2_test_vector.json from ilogs/engine/intv2_ref.py): per-layer residual hashes, logits and
CDF bounds must be equal; also times the forward against the int64 reference on CUDA. Writes
data/benchmarks/results/v11_int/intv2_check.json."""
import json, os, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs.engine.intv2 import IntV2Cuda  # noqa: E402
from ilogs_research.finetune.intv2_tools import IntV2, one_vector# noqa: E402


VEC = Path(os.environ.get("ILOGS_INTV2_VECTOR", ROOT / "data/agent_logs/results/v11/int_v2_test_vector.json"))  # test vector to check

def main():
    V = json.load(open(VEC))
    m = IntV2Cuda(V["model"])
    res = {}
    for name in ("short", "long"):
        ref = V[name].get("cuda") or V[name]["cpu"]
        torch.cuda.synchronize(); t0 = time.time()
        got = one_vector(m, V[name]["tokens"])
        torch.cuda.synchronize(); t = time.time() - t0
        lay = [a == b for a, b in zip(got["residual_after_layers"], ref["residual_after_layers"])]
        r = dict(layers_equal=sum(lay), layers=len(lay), first_diff=lay.index(False) if False in lay else None,
                 logits_equal=got["logits"] == ref["logits"], bounds_equal=got["bounds"] == ref["bounds"], seconds=t)
        res[name] = r; print(name, r, flush=True)
    del m; torch.cuda.empty_cache()
    r0 = IntV2(V["model"], "cuda")
    for name in ("short", "long"):
        torch.cuda.synchronize(); t0 = time.time(); one_vector(r0, V[name]["tokens"]); torch.cuda.synchronize()
        res[name]["ref_seconds"] = time.time() - t0; print(name, "ref", res[name]["ref_seconds"], flush=True)
    o = ROOT / "data/benchmarks/results/v11_int"; o.mkdir(parents=True, exist_ok=True)
    (o / ("intv2_check.json" if VEC.name == "int_v2_test_vector.json" else f"intv2_check_{VEC.stem}.json")).write_text(json.dumps(res, indent=1))




def step_check(cls="step"):
    """IntV2Step: prefill the first half of each short row, decode the rest one token per call (rows of all slots in one
    call), then the logits of the assembled residuals must hash to the test vector's."""
    from ilogs.engine.intv2 import IntV2Step, tiles_for
    if cls == "fast":
        from ilogs.engine.intv2_fused import IntV2Fast as IntV2Step  # noqa: F811
    from ilogs.engine.intv2_ref import sha
    V = json.load(open(VEC))
    toks = torch.tensor(V["short"]["tokens"], device="cuda")
    B, T = toks.shape
    m = IntV2Step(V["model"], slots=B, max_len=T + 8)
    X = torch.zeros(B, T, 1024, dtype=torch.int64, device="cuda")
    h = T // 2
    rs, rp, tl_ = tiles_for(list(range(B)), [0] * B, [h] * B, 16)
    X[:, :h] = m.forward_rows(toks[:, :h].reshape(-1), rs, rp, tl_, 16).view(B, h, -1)
    for t in range(h, T):
        rs, rp, tl_ = tiles_for(list(range(B)), [t] * B, [1] * B, 8)
        X[:, t] = m.forward_rows(toks[:, t], rs, rp, tl_, 8)
    lg = m.logits(X.reshape(-1, 1024))
    ok = sha(lg, "<i4") == (V["short"].get("cuda") or V["short"]["cpu"])["logits"]
    print(cls, "step check: prefill", h, "+ decode", T - h, "logits equal:", ok, flush=True)
    return ok


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] in ("step", "fast"):
    step_check(sys.argv[1])


if __name__ == "__main__" and len(sys.argv) == 1:
    main()


def head_check():
    """The split-int8 LM head (engine_intv2_fused.head_logits) against the reference logits hash, and its time."""
    from ilogs.engine.intv2_fused import head_init, head_logits
    from ilogs.engine.intv2_ref import sha
    V = json.load(open(VEC))
    m = IntV2Cuda(V["model"])
    head_init(m)
    x = m.forward(torch.tensor(V["short"]["tokens"], device="cuda")).reshape(-1, 1024)
    lg = head_logits(m, x)
    ok = sha(lg, "<i4") == (V["short"].get("cuda") or V["short"]["cpu"])["logits"]
    xs = x[torch.randint(0, x.shape[0], (130,))]
    for _ in range(3): head_logits(m, xs)
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(20): head_logits(m, xs)
    torch.cuda.synchronize(); th = (time.time() - t0) / 20
    torch.cuda.synchronize(); t0 = time.time(); m.logits(xs); torch.cuda.synchronize(); tr = time.time() - t0
    print("head logits equal:", ok, "head ms (130 rows):", round(1000 * th, 3), "reference fp64 ms:", round(1000 * tr, 1), flush=True)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "head":
    head_check()
