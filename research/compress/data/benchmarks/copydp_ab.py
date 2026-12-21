"""ab.py submit for the zip-time copy hints (ilogs/archive/copy_dp.py, ILOGS_COPY_DP=1): same arms and snapshot, job name il01c-dp-NAME.
  .venv/bin/python data/benchmarks/copydp_ab.py NAME --arm base: --arm dp:ILOGS_COPY_DP=1 [ab.py submit options]
Summaries: .venv/bin/python data/benchmarks/ab.py show JOB."""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ab  # noqa: E402

_run = subprocess.run


def run(cmd, *a, **k):
    if cmd and cmd[0] == "sbatch":
        cmd = [x.replace("il01b-", "il01c-dp-") if isinstance(x, str) and x.startswith("il01b-") else x for x in cmd]
    return _run(cmd, *a, **k)


if __name__ == "__main__":
    subprocess.run = run
    sys.argv = [sys.argv[0], "submit"] + sys.argv[1:]
    if not any(a.startswith("--version") for a in sys.argv):
        sys.argv += ["--version", "ilogs-gpu-v18.5-short-window-model"]
    ab.main()
