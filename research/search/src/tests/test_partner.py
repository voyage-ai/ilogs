"""No process of a build waits for ever for another one, and nothing of a build can vanish while it runs: at random
moments one process of a build is killed (a builder, the one that holds the texts in memory, one of a pool, or the build
itself). The build then ends within seconds, with an error unless it needed that process no more; no process and no
file is left, and the next build works. The segments are built like large ones, with their texts only in memory, and
have no file in /dev/shm, where systemd may remove it. python tests/test_partner.py WORKDIR [N]; SEED"""

import collections, glob, json, os, random, shutil, signal, subprocess, sys, time

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, N = os.path.realpath(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 60
r = random.Random(int(os.environ.get("SEED", 1)))
shutil.rmtree(W, ignore_errors=True)
os.makedirs(W)
for k in range(3):
    with open(f"{W}/{k}.jsonl", "w") as f:
        for i in range(6000):
            words = " ".join(r.choice(("error", "ok", "file", "retry", str(r.randrange(10**6)))) for _ in range(60))
            f.write(json.dumps({"text": f"event {k}.{i} {words}", "metadata": {"session": f"s{i % 50}"}}) + "\n")
code = """import glob, sys; sys.path[:0] = sys.argv[1:2]
import add
add.LARGE = 0
if __name__ == "__main__":
    add.build(sorted(glob.glob(sys.argv[2] + "/*.jsonl")), sys.argv[2] + "/index", 8, 0, (), several=True)"""


def start():
    return subprocess.Popen([sys.executable, "-c", code, H + "/ilogs_search/builders", W], stderr=subprocess.PIPE, text=True,
                            start_new_session=True)  # fmt: skip


def processes(session):
    """pid -> name of those that run"""
    found = {}
    for p in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{p}/stat") as f:
                s = f.read().rsplit(")", 1)[1].split()
            if int(s[3]) == session and s[0] != "Z":
                with open(f"/proc/{p}/cmdline") as f:
                    a = f.read().split("\0")
                found[int(p)] = os.path.basename(a[1] if "python" in a[0] else a[0])
        except (OSError, IndexError):
            pass
    return found


def files():
    return {
        f: open(f"{W}/index/{f}", "rb").read()
        for f in ("text.bin", "wt.bin", "rows.bin", "words.bin", "typos.bin")
        if os.path.exists(f"{W}/index/{f}")
    }


t = time.monotonic()
p = start()
seen = set()
while p.poll() is None:
    seen.update(x for x in os.listdir("/dev/shm") if "ilogs" in x and W.replace("/", "_") in x)
    time.sleep(0.01)
assert p.returncode == 0, p.stderr.read()
whole, takes = files(), time.monotonic() - t
assert not seen and len(whole) > 3, (seen, len(whole))
ended, longest = collections.Counter(), 0
for i in range(N):
    shutil.rmtree(W + "/index", ignore_errors=True)
    p = start()
    time.sleep(r.random() * takes)
    there = processes(p.pid)
    # (each name as often as the others: most of the processes are those of a pool)
    name = r.choice(sorted(set(there.values()))) if there else ""
    one = r.choice([x for x in there if there[x] == name]) if there else 0
    if one:
        try:
            os.kill(one, signal.SIGKILL)
        except ProcessLookupError:
            pass
    t = time.monotonic()
    try:
        said = p.communicate(timeout=60)[1]
    except subprocess.TimeoutExpired:
        print("waits for ever after the end of", name, processes(p.pid), flush=True)
        os.killpg(p.pid, signal.SIGKILL)
        raise
    longest = max(longest, time.monotonic() - t)
    end = time.monotonic() + 20
    while (left := processes(p.pid)) and time.monotonic() < end:
        time.sleep(0.05)
    if left:
        os.killpg(p.pid, signal.SIGKILL)
    assert not left, (name, "still run", left)
    if p.returncode == 0:
        assert files() == whole, name
    elif one != p.pid:  # (what a build leaves that was killed itself is removed by the next one)
        assert not [x for x in glob.glob(W + "/index*") if x], (name, os.listdir(W), said[-300:])
        assert "Error" in said, said
    ended[name, "error" if p.returncode else "ok"] += 1
shutil.rmtree(W + "/index", ignore_errors=True)
p = start()
assert p.wait() == 0 and files() == whole
shutil.rmtree(W)
print(f"ok: {N} builds of {takes:.1f} s, the longest wait {longest:.1f} s;", dict(ended))
