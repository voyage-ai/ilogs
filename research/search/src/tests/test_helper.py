"""A step in Python whose process is ended while it has processes of its own (a pool, as fields.py makes one for several parts)
gives an error at once: these processes must not keep the pipe open on which its answer is awaited, and they end too.
python tests/test_helper.py WORKDIR"""

import os, shutil, signal, sys, threading, time

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, H + "/ilogs_search/builders", H + "/ilogs_search/builders"]
W = os.path.abspath(sys.argv[1])
shutil.rmtree(W, ignore_errors=True)
os.makedirs(W)
os.environ["PYTHONPATH"] = W
import add

with open(f"{W}/step_with_pool.py", "w") as f:
    f.write("""import multiprocessing as mp, os, time
def one(x):
    open(f"{x}.{os.getpid()}", "w").close()
    time.sleep(600)
def main(args):
    with mp.Pool(3) as pool:
        pool.map(one, [f"{args[0]}/worker{i}" for i in range(3)], chunksize=1)
""")
live, said = set(), []


def step():
    try:
        add.run_python(sys.executable, "step_with_pool", W, live=live, keep=True)
    except RuntimeError as e:
        said.append(str(e))


t = threading.Thread(target=step, daemon=True)
t.start()
end = time.monotonic() + 100
while len(v := [x for x in os.listdir(W) if x.startswith("worker")]) < 3:
    assert time.monotonic() < end, "no pool"
    time.sleep(0.05)
pids = [int(x.split(".")[1]) for x in v]
for p in list(live):  # as Steps does when another step has failed
    p.kill()
t.join(30)


def runs(p):
    try:
        return open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


end = time.monotonic() + 30
while (left := [p for p in pids if runs(p)]) and time.monotonic() < end:
    time.sleep(0.05)
for p in left:
    os.kill(p, signal.SIGKILL)
assert not t.is_alive(), "the step waits for ever for a process that has ended"
assert said == ["step_with_pool: ended with -9"], said
assert not left, "processes of a step that has ended still run"
shutil.rmtree(W)
print("ok")
