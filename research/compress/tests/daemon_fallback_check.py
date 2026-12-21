"""No-fork fallback check (needs one GPU, so not in the default pytest run):
    .venv/bin/python -P tests/daemon_fallback_check.py [CODER ...]   (default: ilogs.api.DEFAULT_CODER)

ilogs in a daemonic process (a multiprocessing.Pool worker) must not start child processes (ilogs/procs.py). This zips and
unzips each input with the normal path and with the fallback (ILOGS_NO_FORK=1, what a daemonic process gets) in one process
and checks that both give the same archive sha and exact round trips:
  - t1_pairlogs and t1_enwik8 (10 MB each, many inputs in one archive: field, hoist and tokenizer pools) via
    gb_archive.compress_archive with the coder's archive options, as ilogs.api runs it;
  - single inputs through ilogs.api.compress / decompress: 0.5 MiB (<= 1 MiB tier), 4 MB (1-4 MiB tier), 10 MiB (> 4 MiB).
It also lists every can_fork() call site that ran in normal mode, and times zip / unzip of the 4 MB input in both modes
(second of two repeats). Prints one JSON line per (coder, input).
"""
import collections, hashlib, json, os, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "benchmarks"))
import ilogs.procs as P

_real = P.can_fork
SITES = collections.Counter()


def _wrapped():
    f = sys._getframe(1)
    SITES[f"{os.path.basename(f.f_code.co_filename)}:{f.f_code.co_name}"] += 1
    return _real()


P.can_fork = _wrapped  # before any other ilogs module binds it
from ilogs import api
from ilogs.archive import gb as gb_archive  # noqa: E402
import gb_header_probe as G  # noqa: E402


def mode(no_fork):
    if no_fork:
        os.environ["ILOGS_NO_FORK"] = "1"
    else:
        os.environ.pop("ILOGS_NO_FORK", None)


def cut(b, n):
    j = b.rfind(b"\n", 0, n) + 1
    return b[:j or n]


def run_multi(name, texts):
    t = time.time(); a = api._model_call(name, lambda c, o: gb_archive.compress_archive(c, texts, **{k: v for k, v in o.items() if k not in api.API_OPTS})); z = time.time() - t
    t = time.time(); y = api._model_call(name, lambda c, o: gb_archive.decompress_archive(c, a)); u = time.time() - t
    return a, y == texts, z, u


def run_api(name, data):
    t = time.time(); a = api.compress(data, coder=name); z = time.time() - t
    t = time.time(); y = api.decompress(a); u = time.time() - t
    return a, y == data, z, u


def main():
    names = sys.argv[1:] or [api.DEFAULT_CODER]
    pl = [d if isinstance(d, bytes) else d.encode() for d in G.docs("t1_pairlogs", 10_000_000)]
    en = [d if isinstance(d, bytes) else d.encode() for d in G.docs("t1_enwik8", 10_000_000)]
    pls, ens = b"".join(pl), b"".join(en)
    cases = [("t1_pairlogs 10 MB (multi)", "multi", [x.decode("utf-8", "replace") for x in pl]),
             ("t1_enwik8 10 MB (multi)", "multi", [x.decode("utf-8", "replace") for x in en]),
             ("pairlogs 0.5 MiB (api)", "api", cut(pls, 1 << 19)),
             ("pairlogs 4 MB (api)", "api", cut(pls, 4_000_000)),
             ("enwik8 10 MiB (api)", "api", cut(ens, 10 << 20))]
    ok_all = True
    for name in names:
        mode(False); api.compress(cut(pls, 1 << 16), coder=name)  # load + self-test outside the timings
        for label, kind, x in cases:
            fn = run_multi if kind == "multi" else run_api
            nb = sum(len(t.encode()) for t in x) if kind == "multi" else len(x)
            reps = 2 if label.startswith("pairlogs 4 MB") else 1
            r = {}
            for _ in range(reps):
                for nf in (False, True):
                    mode(nf); SITES.clear()
                    a, ok, z, u = fn(name, x)
                    r[nf] = dict(sha=hashlib.sha256(a).hexdigest()[:16], roundtrip=ok, zip_s=round(z, 2), unzip_s=round(u, 2),
                                 ratio=round(nb / len(a), 3), sites=dict(SITES) if not nf else None)
            mode(False)
            same = r[False]["sha"] == r[True]["sha"]
            ok_all &= same and r[False]["roundtrip"] and r[True]["roundtrip"]
            print(json.dumps(dict(coder=name, input=label, bytes=nb, identical=same, normal=r[False], no_fork=r[True])), flush=True)
    print("ALL OK" if ok_all else "MISMATCH", flush=True)
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
