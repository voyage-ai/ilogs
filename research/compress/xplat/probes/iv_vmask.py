"""Check the v15 active-vocabulary mask in the Metal head (iv2_metal.IV2Metal.set_vmask) against the CPU reference
(iv3 logits with absent ids set to -2^30 before the CDF, as engine_intv3 _ihead8 HASM): the token's interval (mode 1)
and the searched token for keys inside it (mode 0), on T positions of a random text, with a random 10% mask that keeps
every token of the text.
    python xplat/probes/iv_vmask.py <int-v3 model> [T]"""
import sys, torch, numpy as np
sys.path.insert(0, __file__.rsplit("/probes/", 1)[0])
import iv2, iv2_metal

path, T = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 48
mc = iv2.load_model(path, "cpu"); mm = iv2.load_model(path, "mps")
e = iv2_metal.IV2Metal(mm)
g = torch.Generator().manual_seed(0)
toks = torch.randint(0, 5000, (T,), generator=g)                  # low ids: a realistic narrow vocabulary
present = np.random.default_rng(0).random(mc.V) < 0.10
present[toks.numpy()] = True
ok = True
for masked in (False, True):
    e.set_vmask(present if masked else None)
    c = mc.new_cache(1, T)
    x = mc.forward(toks[None], c, 0).reshape(T, -1)
    lg = mc.logits(x)
    if masked:
        lg[:, torch.from_numpy(~present[:mc.V])] = -(1 << 30)
    nxt = torch.roll(toks, -1)
    lo, hi = mc.bounds(lg, nxt)
    rc = e.new_rcache(1, T + 8)
    xs, hr, hr0 = [], [], []
    for t in range(T):
        Xh = e.step_rows(toks[t:t + 1], torch.tensor([0]), torch.tensor([t]), rc)
        xs.append(Xh.clone()); hr.append(e._hrs[:1].clone()); hr0.append(e._hrs0[:1].clone())
        r1 = e.head_cdf(Xh, nxt[t:t + 1], 1).cpu()
        key = torch.tensor([int(lo[t] + hi[t]) // 2])
        r0 = e.head_cdf(None, key, 0, rows=torch.tensor([0])).cpu()
        good = int(r1[0, 1]) == int(lo[t]) and int(r1[0, 2]) == int(hi[t]) and int(r0[0, 0]) == int(nxt[t])
        ok &= good
        if not good:
            print("mismatch", masked, t, r1.tolist(), int(lo[t]), int(hi[t]), r0.tolist(), int(nxt[t]))
    e._hrs, e._hrs0 = torch.cat(hr), torch.cat(hr0)
    rb = e.head_cdf(torch.cat(xs), nxt, 1).cpu()                     # all T rows in one head call (tile GEMM when T > GEMV_MAX)
    gb = bool((rb[:, 1] == lo.cpu()).all() and (rb[:, 2] == hi.cpu()).all())
    ok &= gb
    print(f"batched head, {T} rows: {'match' if gb else 'MISMATCH'}")
    print(f"mask={masked}: {'match' if ok else 'MISMATCH'}; mean interval width {float((hi - lo).double().mean()):.0f}", flush=True)
print("IV_VMASK_OK" if ok else "IV_VMASK_FAIL")
