"""research/compress/ilogs_research/finetune/archive_gains.py: zero deltas are bit-identical, the header blob round-trips, a patched FILE gives the
same int-reference logits as the patch applied in memory, and the patched reference agrees on CPU and CUDA."""
import os
import tempfile

import numpy as np
import pytest
import torch

from ilogs_research.finetune import archive_gains as AG

INT = "/data20/chandan.singh/models/ilogs-int-v3-v15b-l20h-full/model.safetensors"
pytestmark = pytest.mark.skipif(not os.path.exists(INT), reason="needs the v15b int-v3 file")


def _deltas(tensors, seed=0, amp=300):
    rng = np.random.default_rng(seed)
    return {n: rng.integers(-amp, amp + 1, tensors[n].numel()).astype(np.int32) for n in AG._names(tensors)}


def test_zero_deltas_bit_identical():
    t, _ = AG.load_int(INT)
    out = AG.apply(t, {n: np.zeros(t[n].numel(), np.int32) for n in AG.GAIN_NAMES})
    assert out.keys() == t.keys()
    for k in t:
        assert out[k].dtype == t[k].dtype and torch.equal(out[k], t[k]), k


def test_names_and_serialize_roundtrip():
    t, _ = AG.load_int(INT)
    assert AG._names(t) == AG.GAIN_NAMES and all(t[n].dtype == torch.int32 for n in AG.GAIN_NAMES)
    sizes = {n: t[n].numel() for n in AG.GAIN_NAMES}
    for amp in (0, 100, 3000):
        d = _deltas(t, amp=amp)
        back = AG.deserialize(AG.serialize(d), sizes)
        assert all(np.array_equal(back[n], d[n]) for n in d)
    d8, _ = AG.coarsen(_deltas(t, amp=3000))
    assert all(np.array_equal(v, d8[n]) for n, v in AG.deserialize(AG.serialize(d8), sizes).items())


def _logits(m, ids):
    x = m.forward(ids.to(m.dev))
    return m.logits(x.reshape(-1, x.shape[-1])).cpu()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_patched_file_equals_in_memory_and_cpu_equals_cuda():
    from ilogs.engine.intv3_ref import IntV3
    t, meta = AG.load_int(INT)
    d = _deltas(t, seed=1, amp=500)
    ids = torch.tensor([[151643] + list(range(1000, 1063)), [151643] + list(range(5000, 5063))])
    ids[1, 10] = 151669  # the input-only marker
    with tempfile.TemporaryDirectory(dir="/data20/chandan.singh/runs") as td:
        p = os.path.join(td, "model.safetensors")
        AG.save_int(AG.apply(t, d), meta, p)
        lf = {dev: _logits(IntV3(p, dev), ids) for dev in ("cpu", "cuda")}
    lm = _logits(AG.apply_ref(IntV3(INT, "cuda"), d), ids)
    l0 = _logits(IntV3(INT, "cuda"), ids)
    assert torch.equal(lf["cpu"], lf["cuda"])
    assert torch.equal(lf["cuda"], lm)
    assert not torch.equal(lm, l0)  # the patch does change the model


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_heldout_guard_bits_equal_score():
    """Tuner.tune's held-out guard: its base bits equal Tuner.score of the held-out segments with no deltas, and its tuned
    bits (deltas added in place to the engine) equal Tuner.score with the deltas (patched temporary file); the guard is
    deterministic in its split (~10% of the sample's segments: the last ones, or evenly spaced) and the reported gain
    matches the bits."""
    import glob
    fs = sorted(glob.glob("/data20/chandan.singh/data/heldout_engine/syslog/*elastic*.txt"))[:6]
    texts = [open(f, errors="replace").read() for f in fs]
    S = 2048
    tn = AG.Tuner(INT)
    d, info = tn.tune(texts, sample_bytes=1_000_000, epochs=1, lr=4e-3, S=S, heldout_mode="tail", tmp_dir="/data20/chandan.singh/runs")
    st, _, _ = tn.stream(AG.cut_texts(texts, 1_000_000), S)
    train, held = AG.heldout_split(st, S, mode="tail")
    assert info["heldout_segments"] == len(held) >= 1 and info["train_segments"] == len(train) and info["segments"] == len(train) + len(held)
    assert info["heldout_tokens"] == sum(len(x) for x in held)
    hs = np.concatenate(held)
    assert tn.score(hs, None, S=S, tmp_dir="/data20/chandan.singh/runs") == info["heldout_bits_base"]
    assert tn.score(hs, d, S=S, tmp_dir="/data20/chandan.singh/runs") == info["heldout_bits_tuned"]
    b0, b1 = info["heldout_bits_base"], info["heldout_bits_tuned"]
    assert info["heldout_gain_pct"] == round(100 * (b1 - b0) / b0, 4)
    assert info["header_bytes"] == len(AG.serialize(d))
    ds, isp = tn.tune(texts, sample_bytes=1_000_000, epochs=1, lr=4e-3, S=S, heldout_mode="spread", tmp_dir="/data20/chandan.singh/runs")
    _, hsp = AG.heldout_split(st, S, mode="spread")
    assert isp["heldout_segments"] == len(hsp) == len(held) and any(not np.array_equal(a, b) for a, b in zip(hsp, held))
    assert all(len(x) == S for x in hsp)  # full segments: the concatenation splits back into the same rows
    assert tn.score(np.concatenate(hsp), None, S=S, tmp_dir="/data20/chandan.singh/runs") == isp["heldout_bits_base"]
    _, i0 = tn.tune(texts, sample_bytes=1_000_000, epochs=1, lr=4e-3, S=S, heldout_frac=0)
    assert i0["heldout_gain_pct"] is None and i0["train_segments"] == len(train) + len(held)
