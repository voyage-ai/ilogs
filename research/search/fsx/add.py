"""New logs as a new segment: build(files, out) writes a segment that Search.add attaches to an open index. files: jsonl as for the main index ({"text", "metadata"} per line), or the
prepared parts of other segments (paths without extension), which merges them. The steps are those of scripts/run_f3.sbatch, with the fields and word lists.
  python fsx/add.py OUT FILE..."""
import glob, os, shutil, subprocess, sys, time

H = os.path.dirname(os.path.abspath(__file__)); BIN = os.environ.get("ILOGS_BIN", "build_g19")


def run(*a, **env):
    r = subprocess.run([str(x) for x in a], capture_output=True, text=True, env={**os.environ, "OMP_WAIT_POLICY": "passive", "FSX_ARITY": "1", "FSX_Q8_T": "4096", **env})
    if r.returncode: raise RuntimeError(f"{a[0]}: {r.stderr[-500:]}")


def build(files, out, threads=16, mean=0, scores=()):
    """mean: bytes per event of the index that the segment is added to, for the scores of words; scores: its classifiers. Without the ilogs package or its classifiers (ILOGS_PYTHON: a Python that has them) the new events get no such scores"""
    """returns the prepared parts of the segment (needed by the index: they hold the text) and the seconds of each step"""
    files = [files] if isinstance(files, str) else list(files); X = os.path.join(H, BIN); t0 = time.time(); took = {}
    def step(name, *a, **env): t = time.time(); run(*a, **env); took[name] = round(time.time() - t, 2)
    shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
    if files[0].endswith(".jsonl"):
        src = out + ".in"; shutil.rmtree(src, ignore_errors=True); os.makedirs(src)
        for i, f in enumerate(files): os.symlink(os.path.abspath(f), f"{src}/{i:06d}.jsonl")
        step("prepare", sys.executable, H + "/prepare.py", "--data_dir", src, "--out", out + ".prep", "--procs", threads, "--chunk_bytes", 250000000); shutil.rmtree(src); parts = sorted(p[:-5] for p in glob.glob(out + ".prep/*.moff"))
    else: parts = files
    open(out + ".plan", "w").write(" ".join([out] + parts) + "\n"); small = sum(os.path.getsize(p + ".text") for p in parts) < 5e8
    step("index", X + "/fsx_build2", "cpu", threads, 32, 1, out + ".plan", 1, FSX_DA_DIR="/dev/shm"); os.remove(out + ".plan")
    if not small: step("tables", X + "/fsx_qtab", out, threads)  # 270 MB whatever the size of the segment; saves the first steps of a search
    step("anchors", X + "/fsx_anchor", out, threads, 24, 24); step("tree", X + "/fsx_heavy", out, threads, 256, 4096, "write", FSX_DA_DIR="/dev/shm", FSX_DA_KEEP="1"); step("compact", X + "/fsx_compact", out, threads, 32)
    step("embed", X + "/fsx_embed", out, threads, 16); step("metadata", X + "/fsx_ztext", out, 9, 1024, 0 if small else 64, threads, "meta"); step("fields", sys.executable, H + "/fields.py", out, "--procs", threads); step("words", X + "/fsx_words", out, threads, WD_MEAN=repr(mean)); step("pieces", X + "/fsx_grams", out, threads)
    if scores:
        try: step("scores", os.environ.get("ILOGS_PYTHON", sys.executable), H + "/scores.py", out, "--classifiers", ",".join(scores), "--procs", threads, FSX_BUILD=BIN)
        except (RuntimeError, OSError) as e: import warnings; warnings.warn(f"the added events have no classifier scores: {str(e).strip().splitlines()[-1][:200]}")
    step("rows", X + "/fsx_rows", out, threads, FSX_DA_DIR="/dev/shm"); step("near", X + "/fsx_near", out, threads); step("starts", X + "/fsx_starts", out, threads); step("sets", X + "/fsx_sets", out, threads); step("counts", X + "/fsx_counts", out, threads); small or step("typos", X + "/fsx_typos", out, threads); step("samples", X + "/fsx_embed", out, threads, 1024)  # the event of every row, the newest events per field value, where backward search starts, the events of the most frequent strings, their numbers of events per class, what search with typos needs; then most samples of the places of rows go, which only the steps before needed
    took["all"] = round(time.time() - t0, 2); return parts, took


if __name__ == "__main__": print(build(sys.argv[2:], sys.argv[1]))
