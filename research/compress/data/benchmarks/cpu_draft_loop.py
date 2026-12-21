"""CPU drafter health and threshold checks (ilogs/engine/cpu_draft.py, engine_coder._cpu_drafter), one GPU, one process.

loop: N rounds of zip + unzip of a 2 KB input (and a 2 MB one every 10th round) with the version's coder and archive options
      (as ilogs.api does); per call: seconds, exact round trip, live child processes, /dev/shm segments of this user. A per-call
      deadline (faulthandler, DEADLINE s) dumps the stacks and exits 3: a hang counts as a failure.
min:  unzip seconds at 1 / 2 / 10 MB (SIZES_MB) of rate_pairlogs and rate_enwik8 with and without the CPU drafter (ILOGS_CPU_DRAFT_MIN
      0 / huge, read per call), alternated, REPS rounds after one warm-up decode; picks the drafter threshold.
Run: .venv/bin/python data/benchmarks/cpu_draft_loop.py loop|min VERSION [N or REPS]; prints one JSON line per call."""
import faulthandler, json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as G  # noqa: E402
from ilogs.archive import gb as gb_archive  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402

mode, VER = sys.argv[1], sys.argv[2]
NARG = int(sys.argv[3]) if len(sys.argv) > 3 else (50 if mode == "loop" else 2)
DEADLINE = float(os.environ.get("DEADLINE", 120))
V = versions.VERSIONS[VER]
c = EngineCoder(V["model"], **V["coder"])
OPTS = dict(V.get("archive", {}))


def kids():
    me, n = str(os.getpid()), 0
    for p in os.listdir("/proc"):
        if p.isdigit():
            try:
                if open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()[1] == me:
                    n += 1
            except OSError:
                pass
    return n


def shm():
    uid = os.getuid()
    return sum(1 for f in os.listdir("/dev/shm") if f.startswith("psm_") and os.stat(f"/dev/shm/{f}").st_uid == uid)


def call(text, tag, **kw):
    faulthandler.dump_traceback_later(DEADLINE, exit=True)
    t = time.time(); a = gb_archive.compress_archive(c, [text], **OPTS); z = time.time() - t
    t = time.time(); (y,) = gb_archive.decompress_archive(c, a); u = time.time() - t
    faulthandler.cancel_dump_traceback_later()
    r = dict(mode=mode, version=VER, tag=tag, in_bytes=len(text.encode()), ratio=round(len(text.encode()) / len(a), 3), zip_s=round(z, 3),
             unzip_s=round(u, 3), exact=y == text, tokens=c.stats.get("tokens_total"), cpu_draft=c.stats.get("cpu_draft") is not None,
             reused=c.stats.get("cpu_draft_reused"), **kw)
    c.stats.pop("cpu_draft", None); c.stats.pop("cpu_draft_reused", None)
    print(json.dumps(r), flush=True)
    return r


def text_of(gset, nbytes, skip=0):
    out, n = [], 0
    for d in G.docs(gset, nbytes + skip):
        out.append(d.decode("utf-8", "replace")); n += len(d)
    s = "".join(out)
    return s[skip:skip + nbytes]


if mode == "loop":
    pool = text_of("rate_pairlogs", 8 << 20)
    t0, rows = time.time(), []
    for i in range(NARG):
        o = (i * 7919) % (len(pool) - 4096)
        rows.append(call(pool[o:o + 2048], "2KB", i=i))
        rows[-1]["children"], rows[-1]["shm"] = kids(), shm()
        if i % 10 == 9:
            o = (i * 104729) % (len(pool) - (2 << 20))
            rows.append(call(pool[o:o + (2 << 20)], "2MB", i=i))
            rows[-1]["children"], rows[-1]["shm"] = kids(), shm()
    u2 = sorted(r["unzip_s"] for r in rows if r["tag"] == "2KB")
    print(json.dumps(dict(summary=True, version=VER, calls=len(rows), exact=all(r["exact"] for r in rows), wall_s=round(time.time() - t0, 1),
                          max_children=max(r["children"] for r in rows), max_shm=max(r["shm"] for r in rows), unzip_2KB_median=u2[len(u2) // 2],
                          unzip_2MB=[r["unzip_s"] for r in rows if r["tag"] == "2MB"])), flush=True)
elif mode == "min":
    for gset in ("rate_pairlogs", "rate_enwik8"):
        for mb in [float(x) for x in os.environ.get("SIZES_MB", "1,2,10").split(",")]:
            text = text_of(gset, int(mb * (1 << 20)))
            a = gb_archive.compress_archive(c, [text], **OPTS)
            gb_archive.decompress_archive(c, a)  # warm-up: graphs of this size
            for rep in range(NARG):
                for arm in (("on", "off") if rep % 2 == 0 else ("off", "on")):
                    os.environ["ILOGS_CPU_DRAFT_MIN"] = "0" if arm == "on" else str(1 << 60)
                    faulthandler.dump_traceback_later(DEADLINE, exit=True)
                    t = time.time(); (y,) = gb_archive.decompress_archive(c, a); u = time.time() - t
                    faulthandler.cancel_dump_traceback_later()
                    print(json.dumps(dict(mode=mode, version=VER, set=gset, mb=mb, arm=arm, rep=rep, unzip_s=round(u, 3), exact=y == text,
                                          tokens=c.stats.get("tokens_total"), steps=c.stats.get("unzip_steps"), cpu_draft=c.stats.get("cpu_draft") is not None,
                                          reused=c.stats.get("cpu_draft_reused"))), flush=True)
                    c.stats.pop("cpu_draft", None); c.stats.pop("cpu_draft_reused", None)
    os.environ.pop("ILOGS_CPU_DRAFT_MIN", None)
