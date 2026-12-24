"""New logs as a new segment: build(files, out) writes a segment that Search.add attaches to an open index.

files: jsonl as for the main index ({"text", "metadata"} per line), or the prepared parts of other segments (paths
without extension), which merges them. This is the whole recipe of a segment: every builder program, in order.
  python ilogs_search/add.py OUT FILE..."""

import glob, os, shutil, subprocess, sys, time, warnings

H = os.path.dirname(os.path.abspath(__file__))
BIN = os.environ.get("ILOGS_BIN", "build")
SHM = dict(ILOGS_DA_DIR="/dev/shm")  # the event of every row is kept in memory from the suffix array to the tree


def run(*a, **env):
    env = {**os.environ, "OMP_WAIT_POLICY": "passive", "ILOGS_Q8_T": "4096", **env}
    r = subprocess.run([str(x) for x in a], capture_output=True, text=True, env=env)
    if r.returncode:
        raise RuntimeError(f"{a[0]}: {r.stderr[-500:]}")


def prepare(files, out, threads, step):
    """jsonl files to the text, offsets and metadata of the segment (prepare.py); returns the parts"""
    src = out + ".in"
    shutil.rmtree(src, ignore_errors=True)
    os.makedirs(src)
    for i, f in enumerate(files):
        os.symlink(os.path.abspath(f), f"{src}/{i:06d}.jsonl")
    prep = out + ".prep"
    step("prepare", sys.executable, H + "/prepare.py", "--data_dir", src, "--out", prep, "--procs", threads,
         "--chunk_bytes", 250000000)  # fmt: skip
    shutil.rmtree(src)
    return sorted(p[:-5] for p in glob.glob(prep + "/*.moff"))


def keep_text(out):
    """The text of the segment into the segment itself (text.bin), so that it can be moved and no longer needs the
    prepared parts. Until here parts.txt named them, by their paths; the builders read them through it"""
    names = out + "/parts.txt"
    with open(out + "/text.bin", "wb") as to:
        for line in open(names):
            base, _, part = line.split(None, 2)
            to.seek(int(base))
            with open(part.strip() + ".text", "rb") as f:
                shutil.copyfileobj(f, to, 1 << 24)
    os.remove(names)  # the metadata is in meta.zix: nothing of the parts is read by a search any more


def build(files, out, threads=16, mean=0, scores=()):
    """Returns the prepared parts of the segment (only a merge reads them again) and the seconds of each step.

    mean: bytes per event of the index that the segment is added to, for the scores of words; scores: its classifiers.
    Without the ilogs package or its classifiers (ILOGS_PYTHON: a Python that has them) the new events get no such
    scores"""
    files = [files] if isinstance(files, str) else list(files)
    X = os.path.join(H, BIN)
    t0 = time.time()
    took = {}

    def step(name, *a, **env):
        t = time.time()
        run(*a, **env)
        took[name] = round(time.time() - t, 2)

    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    parts = prepare(files, out, threads, step) if files[0].endswith(".jsonl") else files
    with open(out + ".plan", "w") as f:
        f.write(" ".join([out] + parts) + "\n")
    small = sum(os.path.getsize(p + ".text") for p in parts) < 5e8

    step("index", X + "/ilogs_build2", "cpu", threads, 32, 1, out + ".plan", 1, **SHM)
    os.remove(out + ".plan")
    if not small:  # 270 MB whatever the size of the segment; saves the first steps of a search
        step("tables", X + "/ilogs_qtab", out, threads)
    step("anchors", X + "/ilogs_anchor", out, threads, 24, 24)
    step("tree", X + "/ilogs_heavy", out, threads, 256, 4096, "write", ILOGS_DA_KEEP="1", **SHM)
    step("compact", X + "/ilogs_compact", out, threads, 32)
    step("embed", X + "/ilogs_embed", out, threads, 16)
    step("metadata", X + "/ilogs_ztext", out, 9, 1024, 0 if small else 64, threads, "meta")
    step("fields", sys.executable, H + "/fields.py", out, "--procs", threads)
    step("patterns", X + "/ilogs_patterns", out, threads)  # the pattern of every event, for audits
    step("words", X + "/ilogs_words", out, threads, WD_MEAN=repr(mean))
    step("pieces", X + "/ilogs_grams", out, threads)
    if scores:
        python = os.environ.get("ILOGS_PYTHON", sys.executable)
        try:
            step("scores", python, H + "/scores.py", out, "--classifiers", ",".join(scores), "--procs", threads,
                 ILOGS_BUILD=BIN)  # fmt: skip
        except (RuntimeError, OSError) as e:
            why = str(e).strip().splitlines()[-1][:200]
            warnings.warn(f"the added events have no classifier scores: {why}")
    step("rows", X + "/ilogs_rows", out, threads, **SHM)  # the event of every row
    step("near", X + "/ilogs_near", out, threads)  # the newest events per value of a field
    step("starts", X + "/ilogs_starts", out, threads)  # where a backward search starts
    step("sets", X + "/ilogs_sets", out, threads)  # the events of the most frequent strings
    step("shapes", X + "/ilogs_shapes", out, threads)  # those of the shapes of words
    step("counts", X + "/ilogs_counts", out, threads)  # their numbers of events per class
    if not small:
        step("typos", X + "/ilogs_typos", out, threads)  # what search with typos needs
    # most stored places of rows go: only the steps before needed them
    step("samples", X + "/ilogs_embed", out, threads, 1024)
    t = time.time()
    keep_text(out)
    took["text"] = round(time.time() - t, 2)
    took["all"] = round(time.time() - t0, 2)
    return parts, took


if __name__ == "__main__":
    print(build(sys.argv[2:], sys.argv[1]))
