"""An index on a disk, damaged while it is open: a page that no search has read yet is found at once, and one that was
compared before and then left memory at most ILOGS_COMPARE_AGAIN seconds later (core/disk.hpp). Until then the damaged
text is given: that is the promise, and the test says for how long. python tests/test_again.py [SECONDS, default 8]"""

import ctypes, json, os, shutil, sys, tempfile, time

AGAIN = int((sys.argv[1:] or [8])[0])
os.environ["ILOGS_COMPARE_AGAIN"] = str(AGAIN)
H = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [H + "/..", H + "/../ilogs_search/builders", H + "/../ilogs_search/builders"]
from add import build
from search import Search

N = 20000
w = tempfile.mkdtemp(prefix="ilogs_again_")
try:
    texts = [json.dumps({"role": "user", "content": f"word{i} " + "common text " * 20}) for i in range(N)]
    with open(w + "/a.jsonl", "w") as f:
        f.writelines(json.dumps({"text": x, "source": "x"}) + "\n" for x in texts)
    build([w + "/a.jsonl"], w + "/seg", 1, 0, (), several=True)
    S = Search(w + "/seg", ram=False, threads=1)
    path = os.path.realpath(w + "/seg/text.bin")
    seen, never = range(100, N, 1000), range(600, N, 1000)  # 500 events of 270 bytes lie between them
    all_right = lambda i: S.ix.doc_text(i) == texts[i].encode()
    libc = ctypes.CDLL(None)
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    maps = [[int(y, 16) for y in x.split()[0].split("-")] for x in open("/proc/self/maps") if x.rstrip().endswith(path)]
    assert maps, "text.bin is not a mapped file"

    def forget():  # its pages leave memory
        for a, e in maps:
            assert not libc.madvise(a, e - a, 4)
        d = os.open(path, os.O_RDONLY)
        os.posix_fadvise(d, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(d)

    forget()  # building and opening may have read some
    t0 = time.monotonic()
    assert all(map(all_right, seen))
    with open(path, "r+b") as f:
        b = bytearray(f.read())
        for i in range(0, len(b), 100):  # every event
            b[i] ^= 1
        f.seek(0)
        f.write(b)
        f.flush()
        os.fsync(f.fileno())
    forget()

    def found(i):
        try:
            assert not all_right(i), "the damage is not in this event"
            return False
        except RuntimeError as e:
            assert "text.bin is damaged" in str(e), e
            return True

    assert all(map(found, never)), "a page that was read for the first time after the damage was not compared"
    left, last = set(seen), 0
    while left:
        now = time.monotonic() - t0
        some = {i for i in left if found(i)}
        left -= some
        last = now if some else last
        assert not left or now <= AGAIN + 1, f"after {now:.1f} s {len(left)} damaged pages are still believed"
        time.sleep(0.1)
    t = time.monotonic() + 1
    while time.monotonic() < t:
        assert all(map(found, seen)), "found once, and believed again"
    print(
        f"ok, compared again after {AGAIN} s: pages never read before: found at once; compared before: after {last:.1f} s"
    )
finally:
    shutil.rmtree(w)
