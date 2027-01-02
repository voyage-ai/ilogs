"""An index of another version of ilogs is refused with one message, which names both formats and says what to do: when
it is opened, before add and merge change anything, and by ilogs_check write.  python tests/test_format.py WORKDIR"""

import glob, json, os, re, shutil, struct, subprocess, sys, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "..", "ilogs_search")
sys.path[:0] = [os.path.join(HERE, ".."), CODE + "/builders"]
from add import build  # noqa: E402
from search import Search  # noqa: E402

CHECK = os.path.join(CODE, os.environ.get("ILOGS_BIN", "build"), "ilogs_check")
HDR = 31824 - 16  # where hdr.bin has the number (index/header.hpp)
# All magic numbers of files, as a checksum, and the format they belong to. If this fails, a file has changed: raise
# FORMAT in core/format.hpp and write both numbers here
KNOWN = {1: 1565627235, 2: 1536437269, 5: 1639775543, 6: 1632059856, 7: 2040276507, 8: 2677224964}


def magic_numbers():
    names = [f for x in ("hpp", "cpp") for f in glob.glob(f"{CODE}/**/*.{x}", recursive=True)]
    found = [re.findall(r"MAGIC\w* = (0x\w+)ULL", open(f, encoding="utf-8").read()) for f in names]
    return zlib.crc32(" ".join(sorted(x for v in found for x in v)).encode())


def set_number(segment, number):
    """as if another version had built it: in hdr.bin and, if it is there, in sums.bin"""
    for f, at in ((segment + "/hdr.bin", HDR), (segment + "/sums.bin", 8)):
        if os.path.exists(f):
            with open(f, "r+b") as x:
                x.seek(at)
                x.write(struct.pack("<I", number))


def refused(f, *words):
    try:
        f()
    except (RuntimeError, ValueError) as e:
        assert all(x in str(e) for x in ("another version of ilogs", "add.py", *words)), e
        return
    raise AssertionError("not refused")


def tree(d):
    return {f: os.stat(f).st_mtime_ns for f in glob.glob(d + "/**", recursive=True)}


def main():
    work = os.path.abspath(sys.argv[1])
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    now = int(re.search(r"FORMAT = (\d+)", open(f"{CODE}/core/format.hpp").read())[1])
    assert KNOWN.get(now) == magic_numbers(), f"format {now}: {magic_numbers()}"
    logs = []
    for i in range(3):
        logs.append(f"{work}/{i}.jsonl")
        with open(logs[-1], "w") as f:
            f.writelines(json.dumps({"text": f"event {j} of file {i}", "n": j}) + "\n" for j in range(300))
    index = work + "/index"
    build(logs[:1], index)
    s = Search(index)
    s.add(logs[1:2])
    s.add(logs[2:])
    assert s.count("event") == 900
    added = [d for d, _ in s.new]
    del s
    this = f"reads format {now}"
    for old in (index, added[1]):
        for number, words in (
            (2, "format 2,"),
            (3, "format 3,"),
            (4, "format 4,"),
            (5, "format 5,"),
            (6, "format 6,"),
            (now + 1, f"format {now + 1},"),
            (now + 700, f"format {now + 700},"),
            (0, "older format"),
        ):
            keep = work + "/keep"
            shutil.copytree(old, keep)
            for sums in (True, False):
                if not sums and os.path.exists(old + "/sums.bin"):
                    os.remove(old + "/sums.bin")
                set_number(old, number)
                before = tree(work)
                for ram in (True, False):
                    # add() and merge() are methods of a Search: there is none
                    refused(lambda: Search(index, ram=ram), old, words, this)
                p = subprocess.run([CHECK, "write", old], capture_output=True, text=True)
                assert p.returncode == 1 and "another version" in p.stderr and words in p.stderr, p
                assert tree(work) == before, "something was changed"
            shutil.rmtree(old)
            os.rename(keep, old)
    # prepared parts of another version, given to a build
    s = Search(index)
    parts = [p for _, v in s.new for p in v]
    prep = os.path.dirname(parts[0])
    with open(prep + "/sums.bin", "r+b") as f:
        f.seek(8)
        f.write(struct.pack("<I", now + 1))
    before = tree(work)
    refused(lambda: build(parts, work + "/merged"), prep, f"format {now + 1},", this)
    refused(lambda: s.merge(), prep, this)
    # a merge makes its folder in one that is there, and removes it: the time of that one may change
    files = lambda x: {f: t for f, t in x.items() if f in before and not os.path.isdir(f)}
    assert files(tree(work)) == files(before) and s.count("event") == 900
    assert Search(index).count("event") == 900
    shutil.rmtree(work)
    print("ok indexes of other versions")


if __name__ == "__main__":
    main()
