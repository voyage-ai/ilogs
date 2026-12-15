"""ilogs: lossless text and log compression with a language model (one NVIDIA GPU).

    import ilogs
    blob = ilogs.compress(b"...")
    assert ilogs.decompress(blob) == b"..."
"""
__version__ = "0.1.0rc1"

import os as _os

# Triton 3.9 fuses float multiply-adds by default and warns that 3.10 will stop; pin today's behavior (the one the archives
# and self-test were made with) before any ilogs module imports triton. An explicit setting by the user still wins.
_os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")


def _cpu_mode_likely():
    """CPU mode ahead (checked before torch loads): ILOGS_DEVICE=cpu, or no NVIDIA device and not an Apple-silicon Mac"""
    import platform
    dev = _os.environ.get("ILOGS_DEVICE", "auto").strip().lower()
    if dev in ("cuda", "mps"):
        return False
    if dev == "cpu":
        return True
    mac_gpu = platform.system() == "Darwin" and platform.machine() == "arm64"
    return not mac_gpu and not _os.path.exists("/dev/nvidiactl")


# CPU mode: OpenMP threads that spin while waiting stall the engine on a shared or busy machine (a 300-character unzip took
# 367 s instead of 56 s); libgomp reads this once, when torch loads, so it is set here. GPU paths are left as they were,
# and a value set by the user wins.
if _cpu_mode_likely():
    _os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

from ilogs.api import DEFAULT_CODER, CoderMismatch, FormatError, compress, compress_file, decompress, decompress_file, doctor, info  # noqa: E402

__all__ = ["compress", "decompress", "compress_file", "decompress_file", "info", "doctor", "FormatError", "CoderMismatch", "DEFAULT_CODER"]


def __getattr__(name):  # the research CPU coder (ilogs/cpu/codec.py; not in the wheel), loaded on use so `import ilogs` stays light
    if name in ("ArithmeticCoder", "BatchCode", "Code"):
        from ilogs.cpu import codec
        return getattr(codec, name)
    raise AttributeError(f"module 'ilogs' has no attribute {name!r}")
