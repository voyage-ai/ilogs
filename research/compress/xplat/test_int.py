"""Tests and cross-machine checks of ilogs-int-v1 (intmodel.py, intcdf.py, intops.py).

  python xplat/test_int.py hash  [--device cpu|cuda|mps] [--attn f64|split|int] [--generic]   # compare across machines
  python xplat/test_int.py tests [--device ...]      # bounds, prefill == decode, batch invariance, attention paths, CDF
  python xplat/test_int.py ratio [--device ...] [--segments 10]   # bits/token through the CDF vs the HF float model
  pytest xplat/test_int.py                           # the same tests on CPU (ratio excluded)

`hash` prints sha256 over the int32 logits (little endian) of a fixed 3 x 96 token input, after checking that
token-by-token decoding gives the same logits; the value must be identical on every machine and device.
"""
import argparse, glob, hashlib, json, math, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import intops as O, intmodel as IM, intcdf as C  # noqa: E402

BOS = 151643
SAMPLES = os.environ.get("ILOGS_SAMPLES", "/data/chandan.singh/misc/ilogs/research/compress/data/sample_texts/")
HF = "/data20/chandan.singh/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/"
_M = {}


def model(device="cpu", **kw):
    key = (device, tuple(sorted(kw.items())))
    if key not in _M:
        _M[key] = IM.IntModel(device, **kw)
    return _M[key]


def fixed_tokens(B=3, T=96):
    i = torch.arange(B * T, dtype=torch.int64).reshape(B, T)
    tok = (i * 2654435761 + 12345) % 151000
    tok[:, 0] = BOS
    if B > 1:
        tok[1, 1:] = tok[1, 1:] % 1000 + 5000          # a repetitive row
    return tok


def all_logits(m, tok):
    hid, cache = m.prefill(tok.to(m.dev))
    return m.logits(hid.reshape(-1, IM.DM)), cache


def decode_logits(m, tok):
    cache = m.new_cache(tok.shape[0], tok.shape[1])
    return torch.stack([m.step(tok[:, t].to(m.dev), cache) for t in range(tok.shape[1])], 1).reshape(-1, IM.V)


def sha(t):
    return hashlib.sha256(t.to(torch.int32).cpu().contiguous().numpy().astype("<i4").tobytes()).hexdigest()


# ---------------------------------------------------------------------------------------------- tests
def test_selftest(device="cpu"):
    assert O.selftest(device)


def test_bounds(device="cpu"):
    """Every GEMM compared with fp64 and every accumulator bound asserted inside the model (check=True)."""
    m = model(device, check=True)
    tok = fixed_tokens(2, 160)
    lg, _ = all_logits(m, tok)
    s = m.stat
    assert s["max_acc"] <= 1 << 24 and s["max_qk"] < 1 << 30 and s["max_pv"] < 1 << 31
    assert s["res_sat"] == 0
    print("bounds", {k: (v, round(v / b, 3)) for (k, v), b in zip(list(s.items())[:3], (1 << 24, 1 << 30, 1 << 31))},
          "v_sat", s["v_sat"], "res_sat", s["res_sat"], "max |residual| / 2^31", round(s["max_res"] / 2 ** 31, 3))
    return lg


def test_prefill_equals_decode(device="cpu"):
    m = model(device)
    tok = fixed_tokens(3, 96)
    a, _ = all_logits(m, tok)
    b = decode_logits(m, tok)
    assert bool((a == b).all()), "prefill != decode"
    # prefill continued from a cache (prefill 40, then prefill 56) as well
    cache = m.new_cache(3, 96)
    h1 = m.forward(tok[:, :40].to(m.dev), cache)
    h2 = m.forward(tok[:, 40:].to(m.dev), cache)
    c = m.logits(torch.cat([h1, h2], 1).reshape(-1, IM.DM))
    assert bool((a == c).all()), "split prefill != prefill"


def test_batch_invariance(device="cpu"):
    m = model(device)
    tok = fixed_tokens(3, 96)
    a, _ = all_logits(m, tok)
    a = a.reshape(3, 96, -1)
    for b in range(3):
        one, _ = all_logits(m, tok[b:b + 1])
        assert bool((one == a[b]).all()), f"row {b} differs alone"
    m2 = model(device, attn_elems=1 << 16)          # attention in batch chunks of 1
    c, _ = all_logits(m2, tok[[2, 0, 1]])
    assert bool((c.reshape(3, 96, -1) == a[[2, 0, 1]]).all())
    old = torch.get_num_threads()
    torch.set_num_threads(3)
    d, _ = all_logits(m, tok)
    torch.set_num_threads(old)
    assert bool((d.reshape(3, 96, -1) == a).all()), "thread count changed the result"


def test_attention_paths(device="cpu"):
    """fp64, split-fp32 (the mps path), int64 matmul, and the generic division / sqrt path agree (T > 512 keys)."""
    tok = fixed_tokens(1, 700)
    ref, _ = all_logits(model(device), tok)
    ref = sha(ref[-64:]) + sha(ref[:64])
    for kw in (dict(attn="split"), dict(attn="split", generic=True), dict(attn="cf32"), dict(attn="int")) + \
            ((dict(attn="fused"),) if O.kernels(device) is not None else ()):
        if kw.get("attn") == "int" and device != "cpu":
            continue
        lg, _ = all_logits(model(device, **kw), tok)
        assert sha(lg[-64:]) + sha(lg[:64]) == ref, kw


def test_cdf(device="cpu"):
    m = model(device)
    lg, _ = all_logits(m, fixed_tokens(2, 12))
    tab = m.exp_cdf
    cdf = C.cdf_rows(lg, tab)
    Vn = lg.shape[1]
    assert bool((cdf[:, 0] == 0).all()) and bool((cdf[:, -1] == C.TOTAL).all())
    assert int((cdf[:, 1:] - cdf[:, :-1]).min()) >= 2
    for r in (0, 7, 23):
        assert cdf[r].tolist() == C.py_cdf(lg[r].tolist(), tab.tolist())
    assert bool((C.cdf_rows(lg, tab, generic=True) == cdf).all())
    g = torch.Generator().manual_seed(0)
    t = torch.randint(0, Vn, (lg.shape[0],), generator=g).to(lg.device)
    t[0], t[1] = 0, Vn - 1
    lo, hi = C.bounds_rows(lg, t, tab)
    assert bool((lo == cdf.gather(1, t[:, None])[:, 0]).all()) and bool((hi == cdf.gather(1, t[:, None] + 1)[:, 0]).all())
    lo2, hi2 = C.bounds_rows(lg, t, tab, generic=True)
    assert bool((lo2 == lo).all()) and bool((hi2 == hi).all())


def test_deferred_redo(device="cpu"):
    """The deferred-check path (one host sync per forward) and its redo after a failed check give the same logits as
    checking every division on the host; forced on every device through the generic division path."""
    m = IM.IntModel(device, generic=True)
    tok = fixed_tokens(2, 48)
    a, _ = all_logits(m, tok)                     # deferred checks
    real = O.failed
    O.failed = lambda: (real(), True)[1]          # every forward "fails" once and is redone with host checks
    try:
        b, _ = all_logits(m, tok)
    finally:
        O.failed = real
    assert m.stat.get("redo", 0) >= 1, "redo path not taken"
    O.defer(False)
    c = torch.cat([m.logits(h) for h in [m._forward(tok.to(m.dev), m.new_cache(*tok.shape)).reshape(-1, IM.DM)]])
    assert bool((a == b).all()) and bool((a == c).all()), "deferred / redo / host-checked logits differ"


TESTS = [test_selftest, test_bounds, test_prefill_equals_decode, test_batch_invariance, test_attention_paths, test_cdf,
         test_deferred_redo]


# ---------------------------------------------------------------------------------------------- hash
def cmd_hash(a):
    kw = {}
    if a.attn:
        kw["attn"] = a.attn
    if a.generic:
        kw["generic"] = True
    O.selftest(a.device)
    m = model(a.device, verify_sha=True, **kw)
    tok = fixed_tokens(3, 96)
    t = time.time()
    lg, _ = all_logits(m, tok)
    t1 = time.time() - t
    if not a.no_decode:
        assert bool((decode_logits(m, tok) == lg).all()), "prefill != decode"
    nxt = torch.cat([tok[:, 1:], tok[:, :1]], 1).reshape(-1).to(m.dev)
    lo, hi = C.bounds_rows(lg, nxt, m.exp_cdf)
    r = dict(device=a.device, attn=m.attn, generic=m.generic, torch=torch.__version__, prefill_s=t1,
             decode_equals_prefill=None if a.no_decode else True,
             model_sha256=open(os.path.join(IM.MODEL_DIR, "model.safetensors.sha256")).read().split()[0],
             logits_sha256=sha(lg),
             bounds_sha256=hashlib.sha256(torch.stack([lo, hi]).cpu().numpy().astype("<i8").tobytes()).hexdigest())
    print(f"device={a.device} attn={m.attn} generic={m.generic} torch={torch.__version__} prefill {t1:.1f}s"
          f"{'' if a.no_decode else ' (decode == prefill)'}")
    print("model  sha256", r["model_sha256"])
    print("logits sha256", r["logits_sha256"])
    print("bounds sha256", r["bounds_sha256"])
    return r


# ---------------------------------------------------------------------------------------------- ratio
def segments(files, n, T):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(glob.glob(HF)[0] + "tokenizer.json")
    out = []
    for fn in files:
        ids = tok.encode(open(SAMPLES + fn, encoding="utf-8", errors="replace").read()).ids
        out += [ids[i * T:(i + 1) * T] for i in range(len(ids) // T)]
    step = max(1, len(out) // n)
    return out[::step][:n]


def float_bits(lg, tgt):
    """The current ilogs rule on float logits: c = floor(exp(l - max) 2^24), q = floor(P B / C) + 2 idx (float64)."""
    lg = lg.double()
    Vn = lg.shape[1]
    cnt = torch.floor(torch.exp(lg - lg.amax(-1, keepdim=True)) * (1 << 24))
    P = torch.cumsum(cnt, -1)
    Bq = C.TOTAL - 2 * Vn
    hi = P.gather(1, tgt[:, None])[:, 0]
    lo = hi - cnt.gather(1, tgt[:, None])[:, 0]
    w = torch.floor(hi * Bq / P[:, -1]) - torch.floor(lo * Bq / P[:, -1]) + 2
    return -torch.log2(w / C.TOTAL)


def cmd_ratio(a):
    from transformers import AutoModelForCausalLM
    hf = AutoModelForCausalLM.from_pretrained(glob.glob(HF)[0], dtype=torch.float32).eval()
    m = model(a.device)
    sets = {"enwik8": ["enwik8_0.xml", "enwik8_3.xml", "enwik8_5.xml"],
            "agent_json": ["pairlogs_opencode.jsonl", "swe_chat_claude_code.jsonl", "pairlogs_cursor.jsonl"]}
    res = {}
    for name, files in sets.items():
        segs = segments(files, a.segments, a.T)
        bi = bf = kl = 0.0
        flips = n = 0
        t0 = time.time()
        for i in range(0, len(segs), a.batch):
            tgt = torch.tensor(segs[i:i + a.batch])
            inp = torch.cat([torch.full((tgt.shape[0], 1), BOS), tgt[:, :-1]], 1)
            hid, _ = m.prefill(inp.to(m.dev))
            with torch.no_grad():
                fl = hf(inp).logits
            for b in range(tgt.shape[0]):
                for r in range(0, a.T, 256):
                    tg = tgt[b, r:r + 256]
                    lg = m.logits(hid[b, r:r + 256])
                    lo, hi = C.bounds_rows(lg, tg.to(m.dev), m.exp_cdf)
                    bi += float(-torch.log2((hi - lo).double() / C.TOTAL).sum())
                    f = fl[b, r:r + 256]
                    bf += float(float_bits(f, tg).sum())
                    lpf = torch.log_softmax(f.double(), -1)
                    lpi = torch.log_softmax(lg.cpu().double() / 1024, -1)
                    kl += float((lpf.exp() * (lpf - lpi)).sum()) / math.log(2)
                    flips += int((lpf.argmax(-1) != lpi.argmax(-1)).sum())
                    n += len(tg)
            print(f"  {name}: {n} tokens, int {bi / n:.4f} float {bf / n:.4f} bits/token ({time.time() - t0:.0f}s)", flush=True)
        res[name] = dict(tokens=n, int_bits_per_token=bi / n, float_bits_per_token=bf / n,
                         cost_percent=100 * (bi / bf - 1), kl_bits_per_token=kl / n, argmax_flips=flips / n)
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["hash", "tests", "ratio"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--attn", default=None)
    ap.add_argument("--generic", action="store_true")
    ap.add_argument("--no-decode", action="store_true")
    ap.add_argument("--segments", type=int, default=10)
    ap.add_argument("--T", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "hash":
        cmd_hash(a)
    elif a.cmd == "ratio":
        cmd_ratio(a)
    else:
        for t in TESTS:
            t0 = time.time()
            t(a.device)
            print(f"ok {t.__name__} ({time.time() - t0:.1f}s)", flush=True)
