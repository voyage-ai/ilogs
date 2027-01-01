"""Ephemeral contiguous input for offline tools which expect memory-mapped text."""

import contextlib
import os
import subprocess
import tempfile


@contextlib.contextmanager
def raw_input(folder):
    """Yield a directory with text.bin and doff.bin. Serving uses direct event lookup."""
    archive = os.path.isfile(os.path.join(folder, "text.eix"))
    starts = os.path.join(folder, "doff.bin")
    with open(starts, "rb") as f:
        offsets = f.read(8) == b"idxoffA1"
    if not archive and not offsets:
        yield folder
        return
    engine = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    binary = os.path.join(engine, os.getenv("ILOGS_BIN", "build"))
    with tempfile.TemporaryDirectory(prefix="ilogs-text-") as tmp:
        text = os.path.join(tmp, "text.bin")
        target = os.path.join(tmp, "doff.bin")
        if archive:
            subprocess.run([os.path.join(binary, "ilogs_ztext"), "unpack", folder, text], check=True)
        else:
            os.symlink(os.path.abspath(os.path.join(folder, "text.bin")), text)
        if offsets:
            subprocess.run([os.path.join(binary, "ilogs_open"), "offsets", folder, target], check=True)
        else:
            os.symlink(os.path.abspath(starts), target)
        yield tmp


def column_data(folder, which="cols"):
    """A read-only byte buffer. A packed segment uses one temporary mapping per file."""
    import numpy as np

    if which not in ("cols", "scores"):
        raise ValueError(which)
    base = os.path.join(folder, which)
    if not os.path.isfile(base + ".zcol"):
        return np.memmap(base + ".bin", np.uint8, "r") if os.path.getsize(base + ".bin") else b""
    engine = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    binary = os.path.join(engine, os.getenv("ILOGS_BIN", "build"), "ilogs_open")
    with tempfile.TemporaryFile() as tmp:
        subprocess.run([binary, "unpack-column", folder, which], check=True, stdout=tmp)
        return np.memmap(tmp, np.uint8, "r")
