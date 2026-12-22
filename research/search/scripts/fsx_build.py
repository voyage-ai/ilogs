"""Build an fsx index for one dataset and record its cost in results/build/fsx<tag>_<set>.json.

Steps: fsx/prepare.py (jsonl -> per-chunk text/offsets/metadata, one process per chunk), then fsx_build per shard; a
shard is --shard_chunks consecutive ~1 GB chunks (0 = one shard for the whole set) or, with --shard_bytes, consecutive
chunks packed up to that many text bytes; --concurrent shards are built at the same time, each with threads/concurrent
threads. --builder v2 runs fsx_build2 (GPU or CPU suffix array, pipelined; one process per GPU). Wall times are end to end
(process start included).
"""
import argparse, glob, json, os, re, resource, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
FSX = os.path.join(HERE, "..", "fsx")
PY = sys.executable


def build_v2(a, groups, idx):
    """fsx_build2: shards dealt round-robin to P processes (gpu: one per GPU, CUDA_VISIBLE_DEVICES; cpu: --concurrent)."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    devs = vis.split(",") if vis else [str(i) for i in range(a.gpus)]  # the GPUs slurm gave this job
    P = min(a.gpus, len(devs)) if a.backend == "gpu" else a.concurrent
    th = max(1, a.threads // P)
    exe = os.path.join(FSX, a.fsx_build_dir, "fsx_build2_gpu" if a.backend == "gpu" else "fsx_build2")
    procs = []
    for j in range(P):
        mine = [(i, g) for i, g in enumerate(groups) if i % P == j]
        if not mine:
            continue
        plan = os.path.join(idx, f".plan{j}")
        with open(plan, "w") as f:
            for i, g in mine:
                out = os.path.join(idx, f"shard_{i:03d}") if len(groups) > 1 else idx
                f.write(" ".join([out] + g) + "\n")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=devs[j]) if a.backend == "gpu" else dict(os.environ)
        procs.append(subprocess.Popen([exe, a.backend, str(th), str(a.sample), str(a.mode), plan] + (["1"] if a.textref else []),
                                      stdout=subprocess.PIPE,
                                      text=True, env=env))
    logs = {}
    for j, p in enumerate(procs):
        logs[j] = p.stdout.read()
        p.wait()
        assert p.returncode == 0, logs[j]
    for f in glob.glob(os.path.join(idx, ".plan*")):
        os.remove(f)
    return logs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--work", required=True, help="prep/ and index dirs go here")
    ap.add_argument("--shard_chunks", type=int, default=0)
    ap.add_argument("--concurrent", type=int, default=1)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--sample", type=int, default=32)
    ap.add_argument("--tag", default="")
    ap.add_argument("--builder", choices=["v1", "v2"], default="v1",
                    help="v1: fsx_build (libsais, one shard per process); v2: fsx_build2 (plans, pipelined, gpu or cpu backend)")
    ap.add_argument("--backend", choices=["cpu", "gpu"], default="cpu")
    ap.add_argument("--gpus", type=int, default=8, help="v2 gpu: one process per GPU")
    ap.add_argument("--mode", type=int, default=0, help="v2: 0 SA-order samples, 1 text-order samples + marks")
    ap.add_argument("--shard_bytes", type=float, default=0, help="v2: pack consecutive chunks into shards up to this size")
    ap.add_argument("--chunk_bytes", type=float, default=0, help="prepare: split input files into parts of this size")
    ap.add_argument("--prep_limit", type=int, default=0, help="prepare: only the first N input files")
    ap.add_argument("--prep_procs", type=int, default=0, help="prepare: processes (default --threads)")
    ap.add_argument("--split_key", default="", help="prepare one part stream per value of this metadata field (e.g. "
                    "int_score); shards never mix values and record theirs in label.txt (filtered search)")
    ap.add_argument("--arity", type=int, default=2, choices=[1, 2, 4, 16], help="v2: wavelet tree arity (4 = 2-bit digits, half the levels)")
    ap.add_argument("--qtab", action="store_true", help="write q3.bin (fsx_qtab: ranges of all 2/3-byte suffixes) into each shard")
    ap.add_argument("--textref", action="store_true", help="v2: shards reference the prepare parts instead of copying text")
    ap.add_argument("--fsx_build_dir", default=os.environ.get("FSX_BUILD", "build"))
    a = ap.parse_args()
    os.environ["FSX_ARITY"] = str(a.arity)  # read by fsx_build2
    prep = os.path.join(a.work, "prep")
    t0 = time.time()
    cmd = [PY, os.path.join(FSX, "prepare.py"), "--data_dir", a.data_dir, "--out", prep, "--procs", str(a.prep_procs or a.threads)]
    if a.chunk_bytes:
        cmd += ["--chunk_bytes", str(int(a.chunk_bytes))]
    if a.prep_limit:
        cmd += ["--limit", str(a.prep_limit)]
    if a.split_key:
        cmd += ["--split_key", a.split_key]
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    prep_s = time.time() - t0
    print(r.stdout.strip(), f"(wall {prep_s:.1f} s)", flush=True)
    chunks = sorted(p[:-5] for p in glob.glob(os.path.join(prep, "*.moff")))
    k = a.shard_chunks or len(chunks)
    groups = [chunks[i:i + k] for i in range(0, len(chunks), k)]
    label_of = lambda c: (re.search(r"_k([^_/]+)_p\d+$", c) or [None, ""])[1] if a.split_key else ""
    if a.split_key:  # chunks of one label together (shards never mix labels)
        chunks = sorted(chunks, key=lambda c: (label_of(c), c))
    if a.shard_bytes:  # greedy packing by text size, in order, within each label
        groups, cur, size = [], [], 0
        for c in chunks:
            b = os.path.getsize(c + ".text")
            if cur and (size + b > a.shard_bytes or label_of(c) != label_of(cur[0])):
                groups.append(cur); cur, size = [], 0
            cur.append(c); size += b
        if cur:
            groups.append(cur)
        k = 0
    labels = [label_of(g[0]) for g in groups]
    idx = os.path.join(a.work, f"index{a.tag}")
    shutil.rmtree(idx, ignore_errors=True)
    os.makedirs(idx)
    th = max(1, a.threads // a.concurrent)
    t1 = time.time()
    if a.builder == "v2":
        logs, running, pending = build_v2(a, groups, idx), [], []
    else:
        logs, running, pending = {}, [], list(enumerate(groups))
    while pending or running:
        while pending and len(running) < a.concurrent:
            i, g = pending.pop(0)
            out = os.path.join(idx, f"shard_{i:03d}") if len(groups) > 1 else idx
            p = subprocess.Popen([os.path.join(FSX, a.fsx_build_dir, "fsx_build"), out, str(th), str(a.sample)] + g,
                                 stdout=subprocess.PIPE, text=True)
            running.append((i, p))
        for i, p in list(running):
            if p.poll() is not None:
                logs[i] = p.stdout.read()
                assert p.returncode == 0, logs[i]
                running.remove((i, p))
        time.sleep(0.05)
    if a.qtab:
        r = subprocess.run([os.path.join(FSX, a.fsx_build_dir, "fsx_qtab"), idx, str(a.threads)], capture_output=True, text=True, check=True)
        logs[max(logs) + 1 if logs else 0] = "".join(f"[step] q-gram table: {json.loads(l)['seconds']} s\n" for l in r.stdout.splitlines() if l.startswith("{"))
    build_s = time.time() - t1
    if a.split_key:
        for i, lab in enumerate(labels):
            out = os.path.join(idx, f"shard_{i:03d}") if len(groups) > 1 else idx
            open(os.path.join(out, "label.txt"), "w").write(lab + "\n")
    steps, text_bytes = {}, 0
    for i in sorted(logs):
        for m in re.finditer(r"^\[step\] (.+?): ([\d.]+) s", logs[i], re.M):
            steps[m.group(1)] = steps.get(m.group(1), 0) + float(m.group(2))  # summed over shards (v2: over processes)
        text_bytes += sum(int(x) for x in re.findall(r"text_bytes (\d+)", logs[i]))
    files = {}
    for f in glob.glob(os.path.join(idx, "**", "*.bin"), recursive=True):
        files[os.path.basename(f)] = files.get(os.path.basename(f), 0) + os.path.getsize(f)
    if a.textref:  # text and metadata are the prepare parts
        files["text (prepare parts)"] = sum(os.path.getsize(c + ".text") for c in chunks)
        files["meta (prepare parts)"] = sum(os.path.getsize(c + ".meta") for c in chunks)
    res = dict(engine="fsx" + a.tag, textref=a.textref, set=a.set, host=os.uname().nodename, cpus=a.threads, shards=len(groups),
               shard_chunks=k, concurrent=a.concurrent, sample=a.sample, text_bytes=text_bytes, builder=a.builder,
               backend=a.backend if a.builder == "v2" else "cpu", gpus=a.gpus if a.backend == "gpu" else 0, mode=a.mode,
               shard_bytes=a.shard_bytes, shard_text_bytes=[sum(os.path.getsize(c + ".text") for c in g) for g in groups],
               split_key=a.split_key, shard_labels=labels, arity=a.arity, qtab=a.qtab,
               wall_s=prep_s + build_s, prepare_s=prep_s, build_s=build_s, steps_sum_over_shards=steps,
               peak_rss_gb=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6, files=files,
               log0=logs[0])
    os.makedirs(os.path.join(HERE, "..", "results", "build"), exist_ok=True)
    p = os.path.join(HERE, "..", "results", "build", f"fsx{a.tag}_{a.set}.json")
    json.dump(res, open(p, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "log0"}, indent=1))


if __name__ == "__main__":
    main()
