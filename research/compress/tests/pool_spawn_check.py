"""ilogs inside multiprocessing.Pool workers (needs one GPU, so not in the default pytest run):
    .venv/bin/python -P tests/pool_spawn_check.py [CODER]

A spawn-context Pool(2) on one GPU round-trips several inputs through ilogs.api in its (daemonic) workers. Before
ilogs/procs.py this failed on decompress with "daemonic processes are not allowed to have children" (the CPU drafter and
the CPU pools fork). Each archive is also compared with the one the parent process writes (non-daemonic, normal path).
Two coders share the GPU, so each worker caps its KV cache with ILOGS_GPU_GB (default here 16; a cap never changes bytes):
without it the first worker's coder holds about 79 GB of the 80 and the second cannot load.
"""
import hashlib, multiprocessing as mp, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "benchmarks"))


def _inputs():
    import gb_header_probe as G
    pl = b"".join(d if isinstance(d, bytes) else d.encode() for d in G.docs("t1_pairlogs", 6_000_000))
    en = b"".join(d if isinstance(d, bytes) else d.encode() for d in G.docs("t1_enwik8", 3_000_000))

    def cut(b, a, n):
        j = b.rfind(b"\n", a, a + n) + 1
        return b[a:j or a + n]
    return [cut(pl, 0, 300_000), cut(en, 0, 800_000), cut(pl, 1_000_000, 2_500_000), cut(en, 500_000, 2_000_000),
            cut(pl, 0, 5_500_000), "héllo wörld\n".encode() * 1000]


def work(args):
    i, data, coder = args
    from ilogs import api
    assert mp.current_process().daemon
    a = api.compress(data, coder=coder)
    y = api.decompress(a)
    return i, hashlib.sha256(a).hexdigest()[:16], y == data, len(data), len(a), os.getpid()


def main():
    from ilogs import api
    coder = sys.argv[1] if len(sys.argv) > 1 else api.DEFAULT_CODER
    xs = _inputs()
    os.environ.setdefault("ILOGS_GPU_GB", "16")  # inherited by the spawned workers (and the parent's reference coder)
    with mp.get_context("spawn").Pool(2) as pool:
        res = sorted(pool.map(work, [(i, x, coder) for i, x in enumerate(xs)], chunksize=1))
    ref = [hashlib.sha256(api.compress(x, coder=coder)).hexdigest()[:16] for x in xs]  # parent: normal (forking) path
    ok = True
    for (i, sha, rt, n, m, pid), r in zip(res, ref):
        ok &= rt and sha == r
        print(f"input {i}: {n} B ratio {n / m:.3f} worker pid {pid} roundtrip {rt} sha {sha} parent sha {r} {'same' if sha == r else 'DIFF'}", flush=True)
    print(f"{coder}: {'POOL OK' if ok else 'POOL FAIL'} ({len(xs)} inputs, 2 spawn workers, workers {sorted({r[5] for r in res})})", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
