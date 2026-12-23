"""Run a module with the data round set (SC_V2 / SC_V3 select paths at import): python -m sc.run_round v3 sc.augx_bench ..."""
import os
import runpy
import sys

rnd, mod = sys.argv[1], sys.argv[2]
os.environ["SC_V2"] = "1" if rnd == "v2" else ""
os.environ["SC_V3"] = "1" if rnd == "v3" else ""
os.environ["SC_V4"] = "1" if rnd == "v4" else ""
sys.argv = [mod] + sys.argv[3:]
runpy.run_module(mod, run_name="__main__")
