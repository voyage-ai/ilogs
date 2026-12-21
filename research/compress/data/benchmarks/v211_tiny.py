"""Tiny-input round trips through ilogs.api (probe agent, 2026-12-14): N (default 1,000) random inputs of 10-500 bytes
(printable ASCII words and digits, seed 0), each compressed and decompressed with the given coders in one process, in the order
given (e.g. v21 v21.1 v21.1 v21). Each record notes ILOGS_NMIX_FORK_AFTER_S (the encoder child's cut-off) if set. The first 20 inputs of each pass are warm-up and are not timed. Prints mean ms per round
trip and the sha of all archives per pass; appends to results/v15_gb/v211_tiny.json.
Run: .venv/bin/python data/benchmarks/v211_tiny.py CODER [CODER ...]"""
import hashlib, json, os, random, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs import api  # noqa: E402

N = int(os.environ.get("TINY_N", "1000"))
rng = random.Random(0)
words = "error warn info debug GET POST user id=42 ok failed retry 200 404 tool call result path /tmp/x".split()
inputs = []
for _ in range(N):
    n = rng.randint(10, 500)
    s = ""
    while len(s) < n:
        s += rng.choice(words) + (" " if rng.random() < 0.8 else "\n")
    inputs.append(s[:n].encode())
out = ROOT / "data/benchmarks/results/v15_gb/v211_tiny.json"
res = json.loads(out.read_text()) if out.exists() else []
if any(c not in api.CODERS for c in sys.argv[1:]):  # ilogs 1.0 ships v21.1 and v21-long-window only; others need ILOGS_RESEARCH=1
    os.environ["ILOGS_RESEARCH"] = "1"
for coder in sys.argv[1:]:
    h, ts, ok = hashlib.sha256(), [], True
    for i, x in enumerate(inputs):
        t = time.time()
        b = api.compress(x, coder=coder)
        ok &= api.decompress(b) == x
        if i >= 20:
            ts.append(time.time() - t)
        h.update(b[6 + (1 + b[6] if b[5] == 255 else 0):])  # frames only (v21 has a coder id, v21.1 is written by name)
    r = dict(coder=coder, n=N, timed=len(ts), mean_ms=round(1000 * sum(ts) / len(ts), 1), sha=h.hexdigest()[:16], roundtrip=ok,
             job=os.environ.get("SLURM_JOB_ID"), fork_after_s=os.environ.get("ILOGS_NMIX_FORK_AFTER_S"))
    print(json.dumps(r), flush=True)
    res.append(r)
    out.write_text(json.dumps(res, indent=1))
