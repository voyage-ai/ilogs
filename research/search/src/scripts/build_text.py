"""Build the text index of one dataset and record its cost in results/build/fsx<tag>_<set>.json.

Steps: ilogs_search/builders/prepare.py (jsonl -> text, offsets and metadata per chunk, one process per chunk), then ilogs_build2 per
segment; a segment is --shard_chunks consecutive ~1 GB chunks (0 = one segment for the whole set) or, with
--shard_bytes, consecutive chunks packed up to that many text bytes. --concurrent processes build at the same time,
each with threads/concurrent threads. Wall times are end to end (process start included).

This writes the text index only (hdr.bin, wt.bin, samp.bin, marks.bin and the offsets); ilogs_search/builders/add.py is the whole
recipe of a segment. The options --builder, --backend, --mode and --arity are kept for old command lines and accept
only the one layout the engine reads; versions 1 to 3 of the report used others (see the report's reproducibility).
"""

import argparse, glob, json, os, re, resource, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "..", "ilogs_search")
PY = sys.executable


def build(a, groups, idx):
    """ilogs_build2: the segments dealt in turn to --concurrent processes; returns their logs."""
    P = a.concurrent
    th = max(1, a.threads // P)
    exe = os.path.join(CODE, a.build_dir, "ilogs_build2")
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
        cmd = [exe, "cpu", str(th), str(a.sample), "1", plan] + (["1"] if a.textref else [])
        procs.append(subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True))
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
    ap.add_argument("--builder", choices=["v2"], default="v2")
    ap.add_argument("--backend", choices=["cpu"], default="cpu")
    ap.add_argument("--mode", type=int, default=1, choices=[1])
    ap.add_argument("--arity", type=int, default=1, choices=[1])
    ap.add_argument(
        "--shard_bytes", type=float, default=0, help="pack consecutive chunks into segments up to this size"
    )
    ap.add_argument("--chunk_bytes", type=float, default=0, help="prepare: split input files into parts of this size")
    ap.add_argument("--prep_limit", type=int, default=0, help="prepare: only the first N input files")
    ap.add_argument("--prep_procs", type=int, default=0, help="prepare: processes (default --threads)")
    ap.add_argument("--qtab", action="store_true", help="write q3.bin (ilogs_qtab: rows of all strings of 2 and 3 bytes)")
    ap.add_argument(
        "--textref", action="store_true", help="segments refer to the prepare parts instead of copying text"
    )
    ap.add_argument("--build_dir", default=os.environ.get("ILOGS_BUILD", "build"))
    a = ap.parse_args()
    prep = os.path.join(a.work, "prep")
    t0 = time.time()
    cmd = [
        PY,
        os.path.join(CODE, "prepare.py"),
        "--data_dir",
        a.data_dir,
        "--out",
        prep,
        "--procs",
        str(a.prep_procs or a.threads),
    ]
    if a.chunk_bytes:
        cmd += ["--chunk_bytes", str(int(a.chunk_bytes))]
    if a.prep_limit:
        cmd += ["--limit", str(a.prep_limit)]
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    prep_s = time.time() - t0
    print(r.stdout.strip(), f"(wall {prep_s:.1f} s)", flush=True)
    chunks = sorted(p[:-5] for p in glob.glob(os.path.join(prep, "*.moff")))
    k = a.shard_chunks or len(chunks)
    groups = [chunks[i : i + k] for i in range(0, len(chunks), k)]
    if a.shard_bytes:  # greedy packing by text size, in order
        groups, cur, size = [], [], 0
        for c in chunks:
            b = os.path.getsize(c + ".text")
            if cur and size + b > a.shard_bytes:
                groups.append(cur)
                cur, size = [], 0
            cur.append(c)
            size += b
        if cur:
            groups.append(cur)
        k = 0
    idx = os.path.join(a.work, f"index{a.tag}")
    shutil.rmtree(idx, ignore_errors=True)
    os.makedirs(idx)
    t1 = time.time()
    logs = build(a, groups, idx)
    if a.qtab:
        qtab = os.path.join(CODE, a.build_dir, "ilogs_qtab")
        r = subprocess.run([qtab, idx, str(a.threads)], capture_output=True, text=True, check=True)
        seconds = [json.loads(line)["seconds"] for line in r.stdout.splitlines() if line.startswith("{")]
        logs[max(logs) + 1 if logs else 0] = "".join(f"[step] q-gram table: {x} s\n" for x in seconds)
    build_s = time.time() - t1
    steps, text_bytes = {}, 0
    for i in sorted(logs):
        for m in re.finditer(r"^\[step\] (.+?): ([\d.]+) s", logs[i], re.M):
            steps[m.group(1)] = steps.get(m.group(1), 0) + float(m.group(2))  # summed over segments
        text_bytes += sum(int(x) for x in re.findall(r"text_bytes (\d+)", logs[i]))
    files = {}
    for f in glob.glob(os.path.join(idx, "**", "*.bin"), recursive=True):
        files[os.path.basename(f)] = files.get(os.path.basename(f), 0) + os.path.getsize(f)
    if a.textref:  # text and metadata are the prepare parts
        files["text (prepare parts)"] = sum(os.path.getsize(c + ".text") for c in chunks)
        files["meta (prepare parts)"] = sum(os.path.getsize(c + ".meta") for c in chunks)
    res = dict(
        engine="fsx" + a.tag,
        textref=a.textref,
        set=a.set,
        host=os.uname().nodename,
        cpus=a.threads,
        shards=len(groups),
        shard_chunks=k,
        concurrent=a.concurrent,
        sample=a.sample,
        text_bytes=text_bytes,
        builder="v2",
        backend="cpu",
        gpus=0,
        mode=1,
        shard_bytes=a.shard_bytes,
        shard_text_bytes=[sum(os.path.getsize(c + ".text") for c in g) for g in groups],
        arity=1,
        qtab=a.qtab,
        wall_s=prep_s + build_s,
        prepare_s=prep_s,
        build_s=build_s,
        steps_sum_over_shards=steps,
        peak_rss_gb=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6,
        files=files,
        log0=logs[0],
    )
    os.makedirs(os.path.join(HERE, "..", "results", "build"), exist_ok=True)
    p = os.path.join(HERE, "..", "results", "build", f"fsx{a.tag}_{a.set}.json")
    json.dump(res, open(p, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "log0"}, indent=1))


if __name__ == "__main__":
    main()
