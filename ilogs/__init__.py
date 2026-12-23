"""ilogs: compress and classify text and logs.

    import ilogs
    blob = ilogs.compress(b"...")
    assert ilogs.decompress(blob) == b"..."
    ilogs.classify("some text")   # {"prompt_injection": 0.02, ...}
"""
__version__ = "0.2.0"

import os as _os

# Triton 3.9 fuses float multiply-adds by default and warns that 3.10 will stop; pin today's behavior (the one the archives
# and self-test were made with) before any ilogs module imports triton. An explicit setting by the user still wins.
_os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")


# CPU mode leaves OMP_WAIT_POLICY to OpenMP's default (threads spin briefly between parallel regions). The CPU engine runs
# its GEMMs and compiled kernels on one team of physical-core threads, and with one team spinning is 2.7-4.3x faster than
# PASSIVE (Xeon 8468V, 4 KB / 32 KB round trips, the same bytes); OMP_WAIT_POLICY=PASSIVE still helps on a machine whose
# cores are busy with other work.

from ilogs.api import DEFAULT_CODER, CoderMismatch, FormatError, compress, compress_file, decompress, decompress_file, doctor, info  # noqa: E402

from ilogs.classifier import CATEGORIES, Classifier, classify, load_classifier  # noqa: E402
from ilogs.classifier_train import train_classifier  # noqa: E402

__all__ = ["compress", "decompress", "compress_file", "decompress_file", "info", "doctor", "FormatError", "CoderMismatch", "DEFAULT_CODER",
           "classify", "load_classifier", "train_classifier", "Classifier", "CATEGORIES"]


def __getattr__(name):  # the research CPU coder (ilogs/cpu/codec.py; not in the wheel), loaded on use so `import ilogs` stays light
    if name in ("ArithmeticCoder", "BatchCode", "Code"):
        from ilogs.cpu import codec
        return getattr(codec, name)
    raise AttributeError(f"module 'ilogs' has no attribute {name!r}")
