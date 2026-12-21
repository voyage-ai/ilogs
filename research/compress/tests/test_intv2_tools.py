"""ilogs_research/finetune/intv2_tools.py: the int-v2 builder's multiplier rule (moved out of tests/test_intv2_ref.py with the builder)."""
import torch


def test_mult():
    from ilogs_research.finetune.intv2_tools import mult
    m, sh = mult(torch.tensor([0.0055, 3.0, 1e-9], dtype=torch.float64))
    assert torch.allclose(m.double() * 2.0 ** -sh.double(), torch.tensor([0.0055, 3.0, 1e-9], dtype=torch.float64), rtol=1e-4) and int(m.max()) <= 1 << 15
