"""A disk that cannot write a file: the build must fail, not finish the segment (check.cpp write_sums, add.py write_early).
python test_sync.py CODE FOLDER      (CODE: a checkout with ilogs_search/build)"""

import os, shutil, subprocess, sys, threading, time

code, work = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
here = os.path.dirname(os.path.abspath(__file__))
shutil.rmtree(work, ignore_errors=True)
os.makedirs(work + "/seg")
shim = work + "/shim.so"
subprocess.run(["gcc", "-shared", "-fPIC", "-O1", "-o", shim, here + "/shim.c", "-ldl"], check=True)
for i in range(8):
    with open(f"{work}/seg/f{i}", "wb") as f:
        f.write(os.urandom(5000))
bad = 0
sums = work + "/seg/sums.bin"
for _ in range(40):
    p = subprocess.run(
        [code + "/ilogs_search/build/ilogs_check", "write", work + "/seg", "8"],
        capture_output=True,
        env={**os.environ, "LD_PRELOAD": shim, "SHIM_BAD": "/seg/f5"},
    )
    bad += p.returncode == 0 or os.path.exists(sums)
    if os.path.exists(sums):
        os.remove(sums)
print(f"fsync of a file always fails: {bad} of 40 segments finished all the same")

# a whole build in which the disk reports one error, once, to whoever asks first
logs = work + "/a.jsonl"
with open(logs, "w") as f:
    for i in range(20000):
        f.write(
            '{"type":"user","message":{"role":"user","content":"number %d of %d and more words of a long text"}}\n'
            % (i, i * 7919 % 10007)
        )
one = """import sys; sys.path.insert(0, sys.argv[1]); import add, time
wait = add.Steps.wait
add.Steps.wait = lambda s: (wait(s), time.sleep(4))  # as in a build that takes longer
add.build([sys.argv[2]], sys.argv[3], threads=2)"""
p = subprocess.run(
    [sys.executable, "-c", one, code + "/ilogs_search/builders", logs, work + "/new"],
    capture_output=True,
    text=True,
    env={
        **os.environ,
        "LD_PRELOAD": shim,
        "SHIM_BAD_ONCE": "/new/text.bin",
        "SHIM_MARK": work + "/mark",
        "SHIM_SLOW": "/new/none",
    },
)
told, done = os.path.exists(work + "/mark"), os.path.exists(work + "/new/sums.bin")
print(
    f"text.bin fails once: reported {told}, build ended with {p.returncode}, segment finished {done}", p.stderr[-200:]
)
sys.exit(bool(bad or not told or done))
