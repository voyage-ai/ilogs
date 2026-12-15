"""ilogs/mac on any machine: the Mac coder's archive fingerprint equals EngineCoder's (H100 release check values), with the
model on the CPU (the Metal self-check and passes need a Mac: research/compress_v1/xplat). Skips without the model files."""
import os

import pytest

FILES = [("ilogs-gpu-v21.1", "/data20/chandan.singh/runs/lp03_ft/v7s_lr12/merged", "/data20/chandan.singh/models/ilogs-lm/model.safetensors", "dd6162cd2b31436b"),
         ("ilogs-gpu-v21-long-window", "/data20/chandan.singh/runs/lp03_ft/v7l_lr6/merged", "/data20/chandan.singh/models/ilogs-lm-long/model.safetensors", "63fbbc8a3f2f1ef3")]


@pytest.mark.parametrize("ver,model,im,fp", FILES)
def test_fingerprint(ver, model, im, fp, monkeypatch):
    if not (os.path.exists(model) and os.path.exists(im)):
        pytest.skip("model files not here")
    from ilogs.mac import coder as MC, iv2
    from ilogs.versions import VERSIONS
    monkeypatch.setattr(MC.selfcheck, "load", lambda path, log=None, device="mps": (iv2.load_model(path, "cpu"), 0.0))
    c = MC.MacCoder(model, **dict(VERSIONS[ver]["coder"], int_model=im, segment=8192))
    assert c.fp.hex() == fp, c.config


def test_selfcheck_refs():
    import json
    from ilogs.mac import selfcheck
    refs = json.load(open(selfcheck.REF_FILE))
    assert {k[:8] for k in refs} == {"034f5cc8", "cd1a215b"} and all(r["steps"] and len(r["tokens"]) == selfcheck.ROWS for r in refs.values())
