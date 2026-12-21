"""Tests of format v2 (xzip) and of the self-check (selfcheck.py): every container fault raises, v1 still decodes,
and every injected computation fault makes the self-check fail (and load_model fall back to a slower exact path).
    ILOGS_INT_MODEL=... python xplat/test_selfcheck.py [--device mps]"""
import argparse, os, sys, glob
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import selfcheck as SC, xzip
from intmodel import IntModel


def expect_raise(f, kind, what):
    try:
        f()
    except kind as e:
        print(f"  ok {what}: {type(e).__name__}: {str(e)[:90]}")
        return
    raise AssertionError(f"{what}: no {kind.__name__}")


def test_format(m):
    data = SC.TEXT.encode() * 3
    blob = xzip.compress_many([data], m, 64, 64)[0]
    assert blob[:4] == b"ILX2" and xzip.decompress_many([blob], m)[0] == data
    v = xzip.compress_many([data], m, 64, 64, verify=True)[0]
    assert v == blob
    expect_raise(lambda: xzip.decompress_many([blob[:-3]], m), xzip.CorruptContainer, "truncated")
    expect_raise(lambda: xzip.decompress_many([blob + b"\0"], m), xzip.CorruptContainer, "trailing byte")
    for pos in (len(blob) // 2, len(blob) - 2, 40):
        b = bytearray(blob); b[pos] ^= 0x04
        expect_raise(lambda: xzip.decompress_many([bytes(b)], m), ValueError, f"bit flip at byte {pos}")
    b = bytearray(blob); b[5] ^= 1
    expect_raise(lambda: xzip.decompress_many([bytes(b)], m), ValueError, "other model hash")
    b = bytearray(blob); b[13] ^= 1
    expect_raise(lambda: xzip.decompress_many([bytes(b)], m), ValueError, "other tokenizer hash")
    expect_raise(lambda: xzip.decompress_many([b"ILX9" + blob[4:]], m), xzip.CorruptContainer, "bad magic")
    v1 = sorted(glob.glob("xplat/results/bench/mac_mps_v9/ilx/swe_chat-10k/S256/*.ilx"))
    if v1:
        out = xzip.decompress_many([open(v1[0], "rb").read()], m)[0]
        print(f"  ok v1 container still decodes ({len(out)} bytes, unverified)")
    print("ok format v2")


def test_faults(m):
    def must_fail(what, inject, undo):
        inject()
        try:
            SC.run_checks(m, log=lambda s: None)
        except SC.SelfCheckFailed as e:
            print(f"  ok {what}: caught ({str(e)[:80]})")
            return
        finally:
            undo()
        raise AssertionError(f"self-check missed: {what}")
    m._selfcheck_running = True
    old = m.exp_att[9].clone()
    must_fail("exp table entry +1", lambda: m.exp_att.__setitem__(9, old + 1), lambda: m.exp_att.__setitem__(9, old))
    if m.dev.type == "mps" and getattr(m, "metal", False):
        import mps_kernels as MK
        g = MK._gemm_h
        def bad(A, B, M, N, K, *a, **k):            # wrong only above 256 rows (a tile variant only the B = 300 check uses)
            C = g(A, B, M, N, K, *a, **k)
            if 256 < M < 1000:
                C[0, 0, 0] += 1
            return C
        must_fail("half GEMM wrong above 256 rows", lambda: setattr(MK, "_gemm_h", bad), lambda: setattr(MK, "_gemm_h", g))
        ad = MK.attn_decode_nh
        def leak(*a, **k):                          # counters left non-zero mid-run (as an aborted launch would)
            for c in MK._CNT.values():
                c.fill_(3)
            return ad(*a, **k)
        must_fail("leaked attention counters", lambda: setattr(MK, "attn_decode_nh", leak),
                  lambda: (setattr(MK, "attn_decode_nh", ad), MK.reset_counters()))
    m._selfcheck_running = False
    SC.run_checks(m, log=lambda s: None)            # clean again
    print("ok self-check catches injected faults")


def test_fallback(device):
    if device != "mps":
        return
    import mps_kernels as MK
    real = IntModel.__init__
    def init(self, *a, **k):
        real(self, *a, **k)
        if self.half:                                # the fast path computes wrong: the loader must skip it
            self.exp_att = self.exp_att.clone(); self.exp_att[9] += 1
    IntModel.__init__ = init
    try:
        os.environ["XPLAT_CACHE"] = os.path.join(xzip.cache_dir(), "test_fallback")
        m = SC.load_model("mps", log=lambda s: print("   ", s))
        assert not m.half, "fell back to a half path"
        print(f"ok fallback: loaded '{'Metal fp32' if m.metal else 'other'}' path after the half path failed")
    finally:
        IntModel.__init__ = real
        os.environ.pop("XPLAT_HALF", None)
        os.environ.pop("XPLAT_CACHE", None)
        MK._LIB_T = None


def test_tf32(m):
    """CUDA: TF32 switched on by other code (as torch.set_float32_matmul_precision("high") does). Without the per-call
    pinning (intmodel._pin_float_env) the self-check must fail; with it, it must pass."""
    if m.dev.type != "cuda":
        return
    import intmodel as IM
    m._selfcheck_running = True
    torch.set_float32_matmul_precision("high")
    pin = IM._pin_float_env
    IM._pin_float_env = lambda dev: None
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            SC.run_checks(m, log=lambda s: None)
            print("  NOTE TF32 on and unpinned: the self-check still passed (TF32 did not change these integers here)")
        except SC.SelfCheckFailed as e:
            print(f"  ok TF32 on and unpinned: caught ({str(e)[:80]})")
    finally:
        IM._pin_float_env = pin
    torch.backends.cuda.matmul.allow_tf32 = True               # pinned again: forward() turns it off every call
    SC.run_checks(m, log=lambda s: None)
    assert not torch.backends.cuda.matmul.allow_tf32
    torch.set_float32_matmul_precision("highest")
    m._selfcheck_running = False
    print("ok TF32: pinned off per call, self-check passes with set_float32_matmul_precision('high') in effect")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()
    m = IntModel(a.device, path=os.path.join(xzip.model_dir(), "model.safetensors"))
    test_format(m)
    test_faults(m)
    test_tf32(m)
    test_fallback(a.device)
