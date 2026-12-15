"""The ilogs command line (zstd-style: inputs are kept unless --rm).

    ilogs large_text.txt        # writes large_text.txt.ilog
    ilogs --long large_text.txt # the long-window model: higher ratio, about 7x slower
    ilogs -d large_text.txt.ilog  # writes large_text.txt (any coder; the archive names it)
    ilogs -c large_text.txt > a.ilog  # to stdout ("-" or a pipe: stdin)
    ilogs -l large_text.txt.ilog  # coder, sizes and ratio, without loading a model
    ilogs -t large_text.txt.ilog  # decompress and check, write nothing
    ilogs --doctor              # can this machine run ilogs?
"""
import argparse
import os
import shutil
import sys
import time
from pathlib import Path

from ilogs import __version__, api


def _mb(n):
    return f"{n / 1e6:,.0f} MB" if n >= 10e6 else f"{n / 1e6:,.1f} MB"


def _clock(s):
    s = int(s)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


class Bar:
    """A one-line progress bar on stderr: drawn only on a terminal, and only once a job has run for 1 s (quick jobs
    print nothing). Its rate and time left are measured from the first coded byte (model loading excluded)."""

    def __init__(self, label, enabled):
        self.label, self.on, self.t0, self.t_draw, self.first, self.shown = label, enabled, time.time(), 0.0, None, False

    def __call__(self, done, total):
        now = time.time()
        if done and self.first is None:
            self.first = (now, done)
        if not self.on or now - self.t0 < 1.0 or (now - self.t_draw < 0.2 and done != total):
            return
        self.t_draw = now
        cols = shutil.get_terminal_size((80, 20)).columns
        label = self.label if len(self.label) <= 32 else "..." + self.label[-29:]
        if not total:
            line = f"{label}  {_mb(done)}  {_clock(now - self.t0)}"
        else:
            f = done / total
            tail = f"{f:4.0%}  {_mb(done)} / {_mb(total)}  {_clock(now - self.t0)}"
            if self.first and done > self.first[1] and f < 1:
                rate = (done - self.first[1]) / max(1e-6, now - self.first[0])
                tail += f", ~{_clock((total - done) / rate)} left"
            elif not done:
                tail += ", starting"  # model load (first file only) and the coder's preparation pass
            w = max(10, min(30, cols - len(label) - 48))  # fixed per terminal: the bar does not jump as the text changes
            k = int(w * f)
            line = f"{label} [{'#' * k}{'.' * (w - k)}] {tail}"
        sys.stderr.write("\r" + line[: cols - 1] + "\033[K")
        sys.stderr.flush()
        self.shown = True

    def close(self):
        if self.shown:
            sys.stderr.write("\r\033[K")
            sys.stderr.flush()
            self.shown = False


def _one(a, f, bar):
    t = time.time()
    if a.list:
        i = api.info(sys.stdin.buffer.read() if f == "-" else f)
        print(f"{f}\t{i['model'] or '-'}\t{i['raw_bytes']:,} -> {i['archive_bytes']:,} bytes\tratio {i['ratio']}"
              + (f"\t{'; '.join(i['written_by'])}" if a.verbose and i["written_by"] else ""))
        return
    if a.test:
        api.decompress(sys.stdin.buffer.read() if f == "-" else Path(f).read_bytes(), progress=bar)
        print(f"{f}: OK", file=sys.stderr)
        return
    if f == "-" or a.stdout:
        src = sys.stdin.buffer.read() if f == "-" else Path(f).read_bytes()
        out = (api.decompress(src, progress=bar) if a.decompress
               else api.compress(src, coder=a.coder, verify=a.verify, progress=bar))
        sys.stdout.buffer.write(out)
        n_in, n_out = len(src), len(out)
    else:
        fn = api.decompress_file if a.decompress else api.compress_file
        kw = {} if a.decompress else {"coder": a.coder, "verify": a.verify or a.rm}
        dst = fn(f, a.output, force=a.force, progress=bar, **kw)
        n_in, n_out = os.path.getsize(f), os.path.getsize(dst)
        if a.rm:
            os.remove(f)
    bar.close()
    if a.verbose:
        raw, packed = (n_out, n_in) if a.decompress else (n_in, n_out)
        print(f"{f}: ratio {raw / max(1, packed):.2f}, {time.time() - t:.1f} s", file=sys.stderr)


def main(argv=None):
    p = argparse.ArgumentParser(prog="ilogs", description="Lossless text and log compression with a language model "
                                "(needs an NVIDIA GPU). Writes FILE.ilog next to each FILE and keeps FILE.")
    p.add_argument("files", nargs="*", help='input files ("-" or none: stdin)')
    p.add_argument("-d", "--decompress", action="store_true", help="decompress")
    p.add_argument("-c", "--stdout", action="store_true", help="write to stdout")
    p.add_argument("-o", "--output", help="output file (one input)")
    p.add_argument("-f", "--force", action="store_true", help="overwrite outputs")
    p.add_argument("--rm", action="store_true", help="remove each input after a successful, verified write")
    p.add_argument("--verify", action="store_true",
                   help="decode each archive before writing it (costs a decode; always on with --rm)")
    p.add_argument("--doctor", action="store_true", help="check whether this machine can run ilogs, then exit")
    p.add_argument("-l", "--list", action="store_true", help="show the coder, sizes and ratio of archives")
    p.add_argument("-t", "--test", action="store_true", help="decompress and check archives, write nothing")
    p.add_argument("-v", "--verbose", action="store_true", help="print ratio and time per file")
    p.add_argument("-q", "--quiet", action="store_true", help="no progress bar (it is drawn only on a terminal)")
    p.add_argument("--coder", default="default", help=f"coder: {api.coder_label(api.DEFAULT_CODER)} or "
                   f"{api.coder_label(api.LONG_CODER)}; default: default")
    p.add_argument("--long", action="store_true",
                   help=f"compress with the long-window model ({api.HUB[api.LONG_CODER][0]}): higher ratio, about 7x slower")
    p.add_argument("-V", "--version", action="version", version=f"ilogs {__version__}")
    a = p.parse_args(argv)
    if a.long:
        if api.coder_id(a.coder) != api.DEFAULT_CODER:
            p.error("--long and --coder pick different coders; give one")
        a.coder = "long"
    if a.doctor:
        res = api.doctor(coder=a.coder)
        for name, ok, detail in res:
            print(f"{'ok ' if ok else 'FAIL'}  {name:18s} {detail}")
        return 0 if all(ok for _, ok, _ in res) else 1
    files = a.files or ["-"]
    if files == ["-"] and sys.stdin.isatty():
        p.error("no input (give files, or pipe data to stdin)")
    if a.output and len(files) != 1:
        p.error("-o takes one input")
    if not (a.stdout or a.list or a.test) and "-" in files:
        a.stdout = True
    if a.stdout and not (a.decompress or a.list or a.test) and sys.stdout.isatty():
        p.error("refusing to write an archive to a terminal (redirect stdout)")
    if not (a.list or a.quiet):
        try:
            cpu = api._backend() == "cpu"
        except Exception:  # noqa: BLE001  (the call below reports a bad ILOGS_DEVICE)
            cpu = False
        if cpu:
            why = "ILOGS_DEVICE=cpu" if os.environ.get("ILOGS_DEVICE", "").strip().lower() == "cpu" else "no GPU found"
            print(f"ilogs: {why}, using the CPU: exact but very slow ({api.CPU_SPEED})", file=sys.stderr)
    rc = 0
    for f in files:
        bar = Bar(f"ilogs: {'stdin' if f == '-' else f}", sys.stderr.isatty() and not a.quiet and not a.list)
        try:
            _one(a, f, bar)
        except (OSError, ValueError, RuntimeError) as e:
            bar.close()
            print(f"ilogs: {f}: {e}", file=sys.stderr)
            rc = 1
        except KeyboardInterrupt:
            bar.close()
            raise
    return rc


if __name__ == "__main__":
    sys.exit(main())
