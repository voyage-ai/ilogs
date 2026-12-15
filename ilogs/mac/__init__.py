"""Apple-silicon (Metal) backend: the portable int-v3 coders (ilogs-gpu-v21.1, v21-long-window) zip and unzip on a Mac
GPU with archives byte-identical to the H100's. coder.MacCoder is EngineCoder's drop-in for ilogs.archive.gb; the Metal
engine (metal.py, mps_kernels.py) runs the integer model (iv2.py, iv3.py, intops.py) and selfcheck.py refuses a machine
whose GPU does not reproduce the reference steps. Ported from research/compress_v1/xplat (report 03)."""
import platform


def available():
    """True on Apple silicon with MPS and torch.mps.compile_shader (torch >= 2.6)."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return False
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"))


def cpu_available():
    """The CPU engine (cpu.py) runs wherever torch imports (Linux, Intel or Apple Mac); slow but exact."""
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True
