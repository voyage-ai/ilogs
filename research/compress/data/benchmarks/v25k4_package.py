"""v25k4 post-heal steps (2026-12-11): v24w healed with K4 keys on stored 3 and 10 (QAT g=k4, train.py --k4-layers 3,10).

  1. bits: splice_damage.py marker B at 4K on the merge (QAT spec from its config, K4 layers from config ilogs_k4_layers)
     -> data/benchmarks/results/v24_glob/damage_v25k4_s2500_B.json; glob_grid.py table adds it vs v24w unmodified (damage_ref_B)
  2. int: intv3_ref build (as v24w's: --vocab 151669 --input-rows 151669); meta "k4_layers" = [3, 10] from the config
  3. vector: intv3_ref vector, cpu + cuda (short 3 x 96, long 2,560, wrap 8,192 on cuda: the 2,048 ring of 3 and 10 wraps 3x);
     annotated with k4_layers, the K4 format and spec hashes (sha256 of intv3_ref.py, intv4_k4_draft.py, engine_intv3.py, git HEAD)
  4. ring check: intv3_check.py --vec (engine_intv3.IntV3Fast with the K4 ring caches) -> results/v14_int/intv3_check_v25k4.json;
     a failure is recorded, not fatal (the engine side is ilogs-main's, in progress)

  python data/benchmarks/v25k4_package.py --merged <run>/merged [--steps eval,build,vector,ring]
"""
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = str(ROOT.parents[1] / ".venv/bin/python")
INT = Path("/data20/chandan.singh/models/ilogs-int-v3-v25k4")
VEC = ROOT / "data/agent_logs/results/v11/int_v3_v25k4_test_vector.json"
CHECK = ROOT / "data/benchmarks/results/v14_int/intv3_check_v25k4.json"
GLOB = ROOT / "data/benchmarks/results/v24_glob"


def sh(*cmd):
    print("+", " ".join(cmd), flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=ROOT)
    print(f"  exit {r.returncode} after {round(time.time() - t0)} s", flush=True)
    return r.returncode


def fsha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True)
    ap.add_argument("--steps", default="eval,build,vector,ring")
    a = ap.parse_args()
    steps = a.steps.split(",")
    cfg = json.loads((Path(a.merged) / "config.json").read_text())
    assert cfg.get("ilogs_k4_layers") == [3, 10] and cfg["ilogs_qat"].get("g") == "k4", (cfg.get("ilogs_k4_layers"), cfg.get("ilogs_qat"))
    if "eval" in steps:
        sh(PY, "data/benchmarks/splice_damage.py", "--model", a.merged, "--name", "v25k4_s2500", "--marker", "B", "--S", "4096", "--out", str(GLOB))
        sh(PY, "data/benchmarks/glob_grid.py", "table")
    if "build" in steps:
        assert sh(PY, "-m", "ilogs.engine.intv3_ref", "build", "--src", a.merged, "--out", str(INT), "--vocab", "151669", "--input-rows", "151669",
                  "--note", "v25k4: v24w + 2.5K-step heal with K4 keys on stored 3, 10 (QAT g=k4, train.py --k4-layers; data/benchmarks/glob_grid.py)") == 0
    if "vector" in steps:
        assert sh(PY, "-m", "ilogs.engine.intv3_ref", "vector", "--model", str(INT / "model.safetensors"), "--out", str(VEC), "--devices", "cpu", "cuda") == 0
        v = json.loads(VEC.read_text())
        from safetensors import safe_open
        with safe_open(str(INT / "model.safetensors"), "pt") as f:
            meta = json.loads(f.metadata()["ilogs"])
        v["k4_layers"] = meta.get("k4_layers")
        v["k4_note"] = ("layers k4_layers keep K4 keys (research/compress/ilogs_research/finetune/intv4_k4_draft.py items 1-4: X = clamp(requant(R mk, shk - 8), +-(127 << 8)), "
                        "per (token, KV head) E and m per 32 channels, K4 in [-7, 7]; scores (sum_g m_g Q8_g . K4_g) << E, shift SH + 8) on their "
                        "windowed (2,048 + 4 sinks) ring caches; wrap (8,192 tokens) wraps that ring 3 times")
        v["spec_sha256"] = {p: fsha(ROOT / p) for p in ("ilogs/engine/intv3_ref.py", "research/compress/ilogs_research/finetune/intv4_k4_draft.py", "ilogs/engine/intv2_ref.py", "ilogs/engine/intv3.py")}
        v["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        v["rows_T"] = {k: len(v[k]["tokens"][0]) for k in ("short", "long", "wrap") if k in v}
        VEC.write_text(json.dumps(v, indent=1))
        print("vector", VEC, "k4_layers", v["k4_layers"], "devices_agree", v.get("devices_agree"), flush=True)
    if "ring" in steps:
        rc = sh(PY, "data/benchmarks/intv3_check.py", "--vec", str(VEC), "--out", str(CHECK))
        if rc:
            CHECK.write_text(json.dumps(dict(vector=VEC.name, error=f"intv3_check.py exit {rc} (engine K4 ring path, ilogs-main's work in progress)"), indent=1))


if __name__ == "__main__":
    main()
