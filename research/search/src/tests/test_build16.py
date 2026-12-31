"""Cross-check the v16 accelerators against Python and exercise staged checksum publication.

From src run python tests/test_build16.py. Uses only generated events in a temporary directory.
"""

from pathlib import Path
import json
import os
import random
import re
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parents[1]
ENGINE = HERE / "ilogs_search"
sys.path[:0] = [str(HERE), str(ENGINE / "builders")]
import add  # noqa: E402
from search import Search  # noqa: E402

CHECK = ENGINE / os.environ.get("ILOGS_BIN", "build") / "ilogs_check"


def build(root, docs):
    root.mkdir()
    file = root / "events.jsonl"
    with file.open("w") as out:
        for d in docs:
            print(json.dumps({"text": d, "source": "generated"}), file=out)
    index = root / "index"
    add.build([str(file)], str(index), 8, several=True)
    return index


def texts(s):
    assert s.ix.num_shards == 1
    return s.ix.text_slice(0, 0, s.ix.shard_n(0) - 1).split(b"\xff")[1:]


def classes(root):
    rng = random.Random(671092)
    docs = [
        "!" * a + char * n + ("!" if n % 2 else "")
        for a in (0, 1, 15, 31, 32, 33, 48, 60, 61, 62, 63, 64, 65, 67, 120, 122, 127, 128, 4095)
        for n in range(1, 34)
        for char in ("0", "z", "B", "~", "я", "ê", " ")
    ]
    docs.extend("".join(rng.choices("0123456789abcdefghijklmnABCD\n\x00♥à", k=rng.randrange(340))) for _ in range(900))
    docs.extend(["000000"] * 3 + ["0" * 100000, "Z" * 130000, "a" * 150000, "0" * 31, "0", "", "ß", "0123456789"])
    # Diverse byte frequencies exercise the direct path as well as the selective fallback.
    for _ in range(2600):
        docs.append("".join(rng.choices("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_ ", k=1250)))
    idx = build(root, docs)
    pats = []
    for cls in ("[0-9]", "[a-z]", "[A-Z]", "[0-9a-f]", "[ -~]", r"\w", r"[\x00-\x7f]"):
        for n in range(2, 33):
            pats.append((cls + "{" + str(n) + "}", n % 2 == 0))
            if n % 4 == 0:
                pats.append((cls + cls + "{" + str(n - 1) + "," + str(n + 2) + "}", n % 8 == 0))
    pats.extend(
        (expr, False)
        for expr in (
            "^[a-z]{3}",
            "[0-9]{8}$",
            "[0-9]{6}[0-8]{2}",
            "[0-9]{33}",
            "[0-9]{2,}",
            "a{3}",
            "[0-9]{2}|x",
            "[0-9]{6}x",
            "[^0-9]{2}",
            "[a-z]{9}.*",
            "[0-9]{2,3}[a-z]{2}",
            "[a-z]{2}[a-z]{1,4}",
        )
    )
    for ram in (True, False):
        s = Search(str(idx), ram=ram, threads=1)
        target = texts(s)
        assert len(target) == len(docs)
        fast = 0
        for i, (regex, ic) in enumerate(pats):
            rx = re.compile(regex.encode(), re.M | (re.I if ic else 0))
            matches = [j for j, d in enumerate(target) if rx.search(d)]
            q = dict(regex=regex, count=True, limit=0, ignore_case=ic)
            a = s.raw(**q)
            assert a["events"] == len(matches), (q, a["plan"])
            fast += "class runs" in str(a["plan"])
            if i % 11 == 0:
                all_threads = s.raw(**q, threads=4)
                assert all_threads["events"] == len(matches)
                filtered = s.raw(**q, where=["bytes", "Gt", 63])
                assert filtered["events"] == sum(len(target[j]) > 63 for j in matches)
                assert "class runs" not in str(filtered["plan"])
        print("classes", ram, len(pats), "correct,", fast, "direct scans", flush=True)
        if "avx512vbmi" in Path("/proc/cpuinfo").read_text() and not os.getenv("ILOGS_RX_WAY"):
            assert fast > 40, fast


def overlap(root):
    rng = random.Random(1)
    corpus = "".join(rng.choices("abcdefghijklmnopqrstuvwyz" * 3 + "      .,;:\n", k=10000))
    docs = []
    for _ in range(4000):
        n = rng.randrange(1000, 5000)
        a = rng.randrange(len(corpus) - n)
        docs.append(corpus[a : a + n])
    opt = add.LARGE
    try:
        add.LARGE = 1  # exercise staged checksums on a small build
        idx = build(root, docs)
    finally:
        add.LARGE = opt
    assert not (idx / "unfinished").exists() and not (idx / "sums.bin.tmp").exists()
    subprocess.run([CHECK, idx, "4"], check=True)
    path = idx / "paths.bin"
    assert path.exists()
    for ram in (True, False):
        s = Search(str(idx), ram=ram, threads=1)
        target = texts(s)
        assert target == [d.encode() for d in docs]
        for n in (8, 9, 12, 15, 16, 17, 24, 32, 47, 63, 64, 65, 66, 127, 256, 999, 2000, 4095, 4096, 4097):
            for j in range(7):
                a = rng.randrange(len(corpus) - n)
                token = corpus[a : a + n].encode()
                if j == 2:
                    token = token[:-1] + b"#"
                q = {"text": token}
                if j % 2:
                    q["where"] = ["bytes", "Gt", 2700]
                ids = [i for i, d in enumerate(target) if token in d and (not j % 2 or len(d) > 2700)]
                ans = s.raw(**q, limit=10, count=True)
                assert ans["events"] == len(ids) and list(ans["top"]) == ids[::-1][:10], (n, j, ans["plan"])
        del s
        print("overlapping windows", ram, "ok", flush=True)
    # Disable the outer manifest to exercise the path reader's own bounds checks.
    (idx / "sums.bin").rename(root / "original")
    data = path.read_bytes()
    _, cap, _, _, pages = struct.unpack_from("<5Q", data)
    table_end = 40 + cap * 16
    for off, payload in (
        (0, b"\x00" * 8),
        (8, b"\xff" * 8),
        (table_end, b"\xff" * 4),
        (table_end + 8 * pages + 4, b"\xff" * 4),
    ):
        path.write_bytes(data[:off] + payload + data[off + len(payload) :])
        try:
            Search(str(idx))
        except (RuntimeError, ValueError):
            continue
        raise AssertionError(("accepted damaged path data", off))
    path.write_bytes(data)
    # It is safe to compute a staged manifest only for an unfinished segment.
    assert subprocess.run([CHECK, "stage", idx, "4"], capture_output=True).returncode != 0
    (idx / "unfinished").touch()
    subprocess.run([CHECK, "stage", idx, "4"], check=True)
    assert (idx / "unfinished").exists() and (idx / "sums.bin.tmp").exists() and not (idx / "sums.bin").exists()
    try:
        Search(str(idx))
    except (RuntimeError, ValueError, FileNotFoundError):
        print("unpublished segment refused")
    else:
        raise AssertionError("opened a staged segment")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        classes(Path(work) / "classes")
        overlap(Path(work) / "paths")
