"""ILOGS_DEVICE and the backend order (api._backend): CUDA, then the Mac's Metal GPU, then the CPU; a GPU machine never
falls to a slower engine unless asked."""
import pytest

from ilogs import api, mac


@pytest.fixture
def machine(monkeypatch):
    def set_(cuda, mps):
        import torch
        monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
        monkeypatch.setattr(mac, "available", lambda: mps)
    return set_


@pytest.mark.parametrize("cuda,mps,want", [(True, False, "cuda"), (False, True, "mps"), (False, False, "cpu"), (True, True, "cuda")])
def test_auto_order(machine, monkeypatch, cuda, mps, want):
    monkeypatch.delenv("ILOGS_DEVICE", raising=False)
    machine(cuda, mps)
    assert api._backend() == want


def test_explicit_device(machine, monkeypatch):
    machine(True, False)
    for dev, want in (("cpu", "cpu"), ("CUDA", "cuda"), ("mps", None), ("auto", "cuda"), ("", "cuda")):
        monkeypatch.setenv("ILOGS_DEVICE", dev)
        assert api._backend() == want, dev
    monkeypatch.setenv("ILOGS_DEVICE", "tpu")
    with pytest.raises(ValueError, match="ILOGS_DEVICE"):
        api._backend()


def test_device_env_is_allowed(monkeypatch):
    for k in ("ILOGS_DEVICE", "ILOGS_CPU_RAM_GB", "ILOGS_MAC_KV_GB", "ILOGS_MAC_CACHE"):
        monkeypatch.setenv(k, "1")
    api._check_env()  # byte-neutral settings: the API must not refuse them as research flags


def test_cpu_openmp_one_team():
    """CPU mode: importing ilogs leaves OMP_WAIT_POLICY to OpenMP, and the compiled kernels use torch's thread count (one
    OpenMP team: two team sizes with spinning threads made CPU steps 8-15x slower)"""
    import subprocess
    import sys
    code = ("import os; os.environ.pop('OMP_WAIT_POLICY', None); os.environ['ILOGS_DEVICE'] = 'cpu'; import ilogs, torch; "
            "from ilogs.mac import cpu_fused; torch.set_num_threads(3); "
            "print(os.environ.get('OMP_WAIT_POLICY'), cpu_fused.kernel_threads())")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert out[-2:] == ["None", "3"], out


def test_cpu_selftest_one_entry_matches_full_table(monkeypatch):
    """CPU mode makes one self-test archive (api.CPU_SELFTEST): it must be the same entry the full table holds."""
    from ilogs.archive import gb
    store = {}

    def comp(coder, texts, **o):
        blob = repr(sorted((k, repr(v)) for k, v in o.items())).encode() + texts[0][:16].encode()
        store[blob] = texts[0]
        return blob
    monkeypatch.setattr(gb, "compress_archive", comp)
    monkeypatch.setattr(gb, "decompress_archive", lambda coder, blob: [store[blob]])
    for name in api.SELFTEST:
        opts = dict(api._versions()[name].get("archive", {}))
        full = api._selftest_hashes(None, opts)
        assert len(full) == len(api.SELFTEST[name][1])
        for i in range(len(full)):
            assert api._selftest_hashes(None, opts, i) == [full[i]], (name, i)


def test_cpu_selftest_entries_match_identities():
    for name, (ident, h) in api.CPU_SELFTEST.items():
        assert ident == api.SELFTEST[name][0] and len(h) == 16
