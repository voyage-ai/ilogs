"""segments.py: a list of small segments built at once, and built with stops in the middle (SIGTERM, SIGKILL), gives the
same files, and nothing else is left. python tests/test_segments.py CHUNK.jsonl FOLDER [SECONDS until the first stop]"""

import glob, hashlib, os, shutil, signal, subprocess, sys, time

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# tables whose order depends on the threads: sizes
FREE = ("counts.bin", "ev.bin", "ht.bin", "listed.bin", "q8.bin", "starts.bin")


def start(d, out):
    return subprocess.Popen([sys.executable, H + "/ilogs_search/builders/segments.py", d + "/list", out])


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
    lines, d, wait = open(sys.argv[1]).readlines(), sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 3
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    n, k = 6, len(lines) // 6
    with open(d + "/list", "w") as names:
        for i in range(n):
            open(f"{d}/c{i}.jsonl", "w").writelines(lines[i * k : (i + 1) * k])
            names.write(f"s{i} {d}/c{i}.jsonl\n")
    assert start(d, d + "/whole").wait() == 0
    whole, stops = files(d + "/whole"), 0
    for sig in (signal.SIGTERM, signal.SIGKILL):
        out = f"{d}/{sig.name}"
        for t in (wait, wait * 1.5):
            p = start(d, out)
            time.sleep(t)
            stops += p.poll() is None
            p.send_signal(sig)
            p.wait()
            time.sleep(2)
            if sig == signal.SIGTERM:
                assert not left(out), left(out)
        assert start(d, out).wait() == 0
        assert not left(out), left(out)
        assert files(out) == whole, sig.name
    assert stops > 1, "too fast: no build was stopped"
    shutil.rmtree(d)
    print(f"{n} segments, {len(whole)} files, {stops} stops: the same files, nothing left")


main()
