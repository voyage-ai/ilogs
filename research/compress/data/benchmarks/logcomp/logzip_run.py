"""Logzip compression of one log file (logcomp_bench.py runs it with the logcomp venv, one process per input).

Logzip's official code (github.com/logpai/logzip) takes a log format and a template file; its README says to make the
templates with a log parser from logpai/logparser. We do that: Drain (logparser's Drain.py) with logparser's benchmark
setting for the system (log format, regexes, st, depth), then Ziplog(level=3, kernel=bz2) on the same file, the strongest
level (fields split, parameters indexed) with bzip2, as in LogShrink's logzip baseline (.logzip.tar.bz2).
Generic text (no Loghub system): log format "<Content>", no regexes, Drain's defaults (st 0.4, depth 4).
--kernel lzma (bench tweak "lzma", the paper's best kernel, Table II): Ziplog(kernel="lzma") writes the streams to tmp_dir but
its lzma branch never packs them (files_to_tar is never called), so the same *.csv / *.json files the gz / bz2 branch tars
are packed here into a tar.xz with tarfile (xz preset 6), in the same order as the code's glob.
Run: python logzip_run.py --logzip DIR --logparser DIR --system NAME|generic --input FILE --work DIR --out FILE [--kernel bz2|lzma]
"""
import argparse, ast, os, shutil, sys


def settings(logparser_dir):
    """logparser's Drain benchmark_settings dict, read from its benchmark.py without running it."""
    src = open(os.path.join(logparser_dir, "logparser/Drain/benchmark.py")).read()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "benchmark_settings")
    return ast.literal_eval(node.value)


def main():
    ap = argparse.ArgumentParser()
    for k in ("logzip", "logparser", "system", "input", "work", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--kernel", default="bz2", choices=["bz2", "lzma"])
    a = ap.parse_args()
    sys.path.insert(0, a.logparser); sys.path.insert(0, a.logzip)
    from logparser.Drain import LogParser
    from logzip.logzipper import Ziplog
    from logzip import logloader
    # Python >= 3.7 rejects the unknown escape in logloader's re.sub(' +', '\s+', ...) replacement; Python 3.6 (logzip's
    # era, not installable with uv here) kept it as the literal "\s+". Give logloader an re whose sub does the same.
    import re as _re, types
    shim = types.SimpleNamespace(**{k: getattr(_re, k) for k in dir(_re) if not k.startswith("__")})
    shim.sub = lambda p, r, s, *x, **kw: _re.sub(p, r"\\s+" if r == "\\s+" else r, s, *x, **kw)
    logloader.re = shim
    if a.system == "generic":
        st = dict(log_format="<Content>", regex=[], st=0.4, depth=4)
    else:
        st = settings(a.logparser)[a.system]
    indir, name = os.path.dirname(os.path.abspath(a.input)), os.path.basename(a.input)
    drain_out = os.path.join(a.work, "drain")
    LogParser(log_format=st["log_format"], indir=indir, outdir=drain_out, depth=st["depth"], st=st["st"], rex=st["regex"]).parse(name)
    import pandas as pd
    tpl = pd.read_csv(os.path.join(drain_out, name + "_templates.csv"))["EventTemplate"].astype(str).tolist()
    tfile = os.path.join(a.work, "templates.txt")
    with open(tfile, "w") as f:
        f.write("\n".join(tpl) + "\n")
    outdir = os.path.join(a.work, "zip_out")
    tmp = os.path.join(a.work, "zip_tmp")
    z = Ziplog(logformat=st["log_format"], outdir=outdir, outname="archive", kernel=a.kernel, tmp_dir=tmp, level=3)
    z.zip_file(a.input, tfile)
    if a.kernel == "lzma":
        import glob, tarfile
        with tarfile.open(os.path.join(outdir, "archive.tar.xz"), "w:xz") as tar:
            for f in glob.glob(os.path.join(tmp, "*.csv")) + glob.glob(os.path.join(tmp, "*.json")):
                tar.add(f, arcname=os.path.basename(f))
    shutil.copy(os.path.join(outdir, "archive.tar." + ("xz" if a.kernel == "lzma" else "bz2")), a.out)


if __name__ == "__main__":
    main()
