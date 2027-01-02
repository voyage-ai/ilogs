"""segments.py: a list of small segments built at once, and built with stops in the middle (SIGTERM, SIGKILL), gives the
same files, also from compressed logs, and nothing else is left. The logs stay as they are. python tests/test_segments.py CHUNK.jsonl FOLDER [SECONDS until the first stop:
a third of what a whole build takes]"""

import glob, gzip, hashlib, os, shutil, signal, subprocess, sys, time

import zstandard

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# tables whose order depends on the threads: sizes
FREE = ("counts.bin", "ev.bin", "ht.bin", "listed.bin", "q8.bin", "starts.bin", "sums.bin")


def start(d, out, names="list"):
    return subprocess.Popen([sys.executable, H + "/ilogs_search/builders/segments.py", f"{d}/{names}", out])


def logs(d):
    """what the input files are: nothing may write, move or remove them"""
    s = {f: os.stat(f) for f in sorted(glob.glob(d + "/c*.jsonl*"))}
    return {f: (x.st_ino, x.st_size, x.st_mtime_ns, x.st_nlink, hashlib.sha1(read(f)).digest()) for f, x in s.items()}


def under_way(p, out, n):
    """Waits until n segments are finished and p builds another one, however fast it is; False: p ended before"""
    while p.poll() is None:
        done = [f for f in glob.glob(out + "/s*.json") if not f.endswith(".part.json")]
        if len(done) >= n and glob.glob(out + "/s*.part/*"):
            return True
        time.sleep(0.002)
    return False


def files(out):
    r = {}
    for f in sorted(glob.glob(out + "/s*/*")):
        b = open(f, "rb").read()
        r[f[len(out) :]] = len(b) if f.endswith(FREE) else hashlib.sha1(b).hexdigest()
    return r


def left(out):
    """What a build has not removed, and builders that still run"""
    real = os.path.realpath(out)
    run = [p for p in glob.glob("/proc/[0-9]*/cmdline") if real.encode() + b"/" in read(p)]
    return glob.glob(out + "/*.part*") + glob.glob("/dev/shm/ilogs_da" + real.replace("/", "_") + "*") + run


def read(p):
    try:
        return open(p, "rb").read()
    except OSError:
        return b""


def main():
    lines, d = open(sys.argv[1]).readlines(), sys.argv[2]
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    n, k = 6, len(lines) // 6
    with open(d + "/list", "w") as names:
        for i in range(n):
            open(f"{d}/c{i}.jsonl", "w").writelines(lines[i * k : (i + 1) * k])
            names.write(f"s{i} {d}/c{i}.jsonl\n")
    with open(d + "/list_packed", "w") as names:
        for i in range(n):
            f = f"{d}/c{i}.jsonl"
            if i % 2:
                with open(f + ".zst", "wb") as g:
                    g.write(zstandard.compress(read(f)))
            else:
                with gzip.open(f + ".gz", "wb") as g:
                    g.write(read(f))
            names.write(f"s{i} {f}.*\n")
    before = logs(d)
    t = time.time()
    assert start(d, d + "/whole").wait() == 0
    wait = float(sys.argv[3]) if len(sys.argv) > 3 else (time.time() - t) / 3
    whole, stops = files(d + "/whole"), 0
    for sig, kind in ((signal.SIGTERM, "list"), (signal.SIGTERM, "list_packed"), (signal.SIGKILL, "list_packed")):
        out = f"{d}/{sig.name}_{kind}"
        for done in (1, 3):
            for _ in range(20):
                p = start(d, out, kind)
                if going := under_way(p, out, done):
                    break
                p.wait()  # on a busy machine it can end before this process sees it build: some of it again
                for f in glob.glob(f"{out}/s[2-5]*"):
                    shutil.rmtree(f) if os.path.isdir(f) else os.remove(f)
            assert going, "no build was stopped"
            stops += 1
            p.send_signal(sig)
            p.wait()
            time.sleep(2)
            end = time.monotonic() + 60  # on a busy machine a builder that was killed can take a while to end
            while sig == signal.SIGTERM and left(out) and time.monotonic() < end:
                time.sleep(0.1)
            if sig == signal.SIGTERM:
                assert not left(out), left(out)
        assert start(d, out, kind).wait() == 0
        assert not left(out), left(out)
        assert files(out) == whole, out
    assert logs(d) == before
    shutil.rmtree(d)
    print(f"{n} segments, {len(whole)} files, {stops} stops: the same files, nothing left")


main()
