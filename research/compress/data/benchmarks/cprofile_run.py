"""Host profile of unzip (v6 plan experiment 2): runs data/benchmarks/vllm_long_bench.py with the same arguments, with
cProfile enabled only inside VllmCoder._decode (the unzip batches; model load and zip excluded), and prints the top
functions by own time and by cumulative time. ILOGS_CPROF: optional path for the raw pstats file.
    python data/benchmarks/cprofile_run.py --model ... --segment 2048 --spec 8 ...   (same arguments as vllm_long_bench.py)
"""
import cProfile, os, pstats, runpy, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import ilogs.engine.vllm_coder as vc  # noqa: E402

pr = cProfile.Profile()
_dec = vc.VllmCoder._decode


def _decode(self, jobs):
    pr.enable()
    try:
        return _dec(self, jobs)
    finally:
        pr.disable()


vc.VllmCoder._decode = _decode
sys.argv = [str(HERE / "vllm_long_bench.py")] + sys.argv[1:]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
finally:
    if os.environ.get("ILOGS_CPROF"):
        pr.dump_stats(os.environ["ILOGS_CPROF"])
    st = pstats.Stats(pr)
    print("== cProfile of unzip: by own time")
    st.sort_stats("tottime").print_stats(35)
    print("== by cumulative time")
    st.sort_stats("cumulative").print_stats(45)
