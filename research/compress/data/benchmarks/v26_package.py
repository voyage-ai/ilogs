"""v26s10 post-heal steps (2026-12-11; K8 packaging since ilogs-main measured K4 keys 7.2% slower in the engine): v24w healed 5K steps on mix_s10's windows (data/benchmarks/v26_probe.py) with K4 keys on
stored 3 and 10 (QAT g=k4, K4_LAYERS=3,10). The flow of v25k4_package.py:

  0. K8 view: <run>/<merge>_k8, the merge's files symlinked and its config without ilogs_k4_layers and without g=k4 in ilogs_qat
     (the heal trained K4 keys on 3, 10; the shipped int uses K8 keys everywhere)
  1. bits at 4K, marker B, vs v24w unmodified (damage_ref_B in results/v26_probe): v26s10_s5000 (K4 QAT, the config as trained,
     if the driver's eval is missing) and v26s10_s5000_k8 (the K8 view); v26_probe.py table
  2. int: intv3_ref build of the K8 view (--vocab 151669 --input-rows 151669): no "k4_layers" in the meta, so K8 keys
  3. vector: intv3_ref vector, cpu + cuda (short, long, wrap 8,192 on cuda: the 64 / 128 / 1,024 / 2,048 rings wrap many times),
     annotated with k4_layers, windows, spec hashes and git HEAD
  4. ring check: intv3_check.py --vec (engine_intv3.IntV3Fast with the K4 ring caches) -> results/v14_int/intv3_check_v26s10.json;
     a failure is recorded, not fatal

  python data/benchmarks/v26_package.py --merged <run>/merged [--steps eval,build,vector,ring]
  python data/benchmarks/v26_package.py --merged <run>/merged_step2500 --k8-eval NAME   # K8 view + its 4K eval only
Job: slurm_scripts/il02_v26_post.sbatch (MERGED=...).
"""
import argparse, hashlib, json, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = str(ROOT.parents[1] / ".venv/bin/python")
TAG = "v26s10"
INT = Path(f"/data20/chandan.singh/models/ilogs-int-v3-{TAG}")
VEC = ROOT / f"data/agent_logs/results/v11/int_v3_{TAG}_test_vector.json"
CHECK = ROOT / f"data/benchmarks/results/v14_int/intv3_check_{TAG}.json"
OUT = ROOT / "data/benchmarks/results/v26_probe"
WINDOWS = [64, 128, 64, 1024, 64, 128, 64, 64, 64, 64, 2048, 64, 128, 64]


def sh(*cmd):
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=ROOT)
    print(f"  exit {r.returncode}", flush=True)
    return r.returncode


def fsha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def k8_view(merged):
    """<merged>_k8: symlinks to the merge's files, config without the K4 layers and without g=k4 (int meta then has no k4_layers)"""
    src = Path(merged)
    out = src.parent / (src.name + "_k8")
    out.mkdir(exist_ok=True)
    for p in src.iterdir():
        if p.name != "config.json" and not (out / p.name).exists():
            (out / p.name).symlink_to(p)
    cfg = json.loads((src / "config.json").read_text())
    cfg.pop("ilogs_k4_layers", None)
    cfg["ilogs_qat"] = {k: v for k, v in cfg["ilogs_qat"].items() if k != "g"}
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    return str(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True)
    ap.add_argument("--steps", default="eval,build,vector,ring")
    ap.add_argument("--k8-eval", default=None, help="only: the K8 view of --merged and its 4K eval under this name")
    a = ap.parse_args()
    if a.k8_eval:
        sh(PY, "data/benchmarks/splice_damage.py", "--model", k8_view(a.merged), "--name", a.k8_eval, "--marker", "B", "--S", "4096", "--out", str(OUT))
        return
    steps = a.steps.split(",")
    cfg = json.loads((Path(a.merged) / "config.json").read_text())
    assert cfg.get("ilogs_k4_layers") == [3, 10] and cfg["ilogs_qat"].get("g") == "k4", (cfg.get("ilogs_k4_layers"), cfg.get("ilogs_qat"))
    assert cfg.get("ilogs_windows") == WINDOWS, cfg.get("ilogs_windows")
    k8 = k8_view(a.merged)
    if "eval" in steps:
        if not (OUT / f"damage_{TAG}_s5000_B.json").exists():
            sh(PY, "data/benchmarks/splice_damage.py", "--model", a.merged, "--name", f"{TAG}_s5000", "--marker", "B", "--S", "4096", "--out", str(OUT))
        if not (OUT / f"damage_{TAG}_s5000_k8_B.json").exists():
            sh(PY, "data/benchmarks/splice_damage.py", "--model", k8, "--name", f"{TAG}_s5000_k8", "--marker", "B", "--S", "4096", "--out", str(OUT))
        sh(PY, "data/benchmarks/v26_probe.py", "table")
    if "build" in steps:
        assert sh(PY, "-m", "ilogs.engine.intv3_ref", "build", "--src", k8, "--out", str(INT), "--vocab", "151669", "--input-rows", "151669",
                  "--note", f"{TAG}: v24w + 5K-step heal on windows {WINDOWS} (mix_s10, data/benchmarks/v26_probe.py) (trained with K4 QAT on stored 3, 10; packaged with K8 keys everywhere)") == 0
    if "vector" in steps:
        assert sh(PY, "-m", "ilogs.engine.intv3_ref", "vector", "--model", str(INT / "model.safetensors"), "--out", str(VEC), "--devices", "cpu", "cuda") == 0
        v = json.loads(VEC.read_text())
        from safetensors import safe_open
        with safe_open(str(INT / "model.safetensors"), "pt") as f:
            meta = json.loads(f.metadata()["ilogs"])
        v["k4_layers"] = meta.get("k4_layers")
        assert not v["k4_layers"], v["k4_layers"]
        v["windows"] = WINDOWS
        v["k4_note"] = ("K8 keys everywhere (no k4_layers in the meta; the heal's K4 QAT on 3, 10 is not shipped: K4 keys measured 7.2% slower "
                        "in the engine); wrap (8,192 tokens) wraps every ring (64 / 128 / 1,024 / 2,048 + 4 sinks) several times")
        v["spec_sha256"] = {p: fsha(ROOT / p) for p in ("ilogs/engine/intv3_ref.py", "research/compress/ilogs_research/finetune/intv4_k4_draft.py", "ilogs/engine/intv2_ref.py", "ilogs/engine/intv3.py")}
        v["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        v["rows_T"] = {k: len(v[k]["tokens"][0]) for k in ("short", "long", "wrap") if k in v}
        VEC.write_text(json.dumps(v, indent=1))
        print("vector", VEC, "k4_layers", v["k4_layers"], "devices_agree", v.get("devices_agree"), flush=True)
    if "ring" in steps:
        rc = sh(PY, "data/benchmarks/intv3_check.py", "--vec", str(VEC), "--out", str(CHECK))
        if rc:
            CHECK.write_text(json.dumps(dict(vector=VEC.name, error=f"intv3_check.py exit {rc}"), indent=1))


if __name__ == "__main__":
    main()
