"""TRACE (Mao et al., WWW 2022, arXiv 2203.16114) on the Mac (Apple M5 Max, PyTorch MPS): the Mac twin of data/benchmarks/trace_bench.py.
Mac changes, all in this wrapper: .cuda() on modules and tensors is mapped to .to("mps") (the official code calls .cuda()
directly; no custom kernels), torch.mps.synchronize, Mac inputs / results (mac_lb). Official code @ 328cd7e copied unmodified.

Code: github.com/mynotwo/A-Fast-Transformer-based-General-Purpose-LosslessCompressor (no licence file: run unmodified from its
clone at /data20/chandan.singh/tools/trace/src, not copied here). TRACE codes bytes with a one-layer SLiM Performer that starts
untrained and is trained online (Adam) while coding; the input is split into batch_size parallel streams, each coded by its own
arithmetic coder (Python), and the streams are concatenated with varint lengths. Settings: the README's example command
(batch 512, hidden 256, ffn 4096, seq_len 8 (x4 = 32 bytes of context), lr 1e-3, vocab_dim 64; 1 layer, 8 heads, sqr features).
This wrapper calls the official encode() and decode() with the official main()'s file handling, timed separately:
  zip   = encode + combine the stream files into one archive; unzip = split the archive + decode (model built afresh each time).
One change, needed for a lossless round trip: the official decoder writes chr(max(32, byte)) as UTF-8 text (newlines and
other control bytes become spaces); utils.decode_token is replaced by chr(byte) and the text is read back as UTF-8 then
encoded as Latin-1, giving the decoded bytes. The coded bitstream is unchanged.
load_s: Python + torch import and CUDA init (the per-file times exclude it). Ratio = input bytes / archive bytes.
Run: /data20/chandan.singh/tools/trace/venv/bin/python data/benchmarks/trace_bench.py --set enwik8 [--files N] [--max-bytes N] [--tag smoke]
Writes data/benchmarks/results/trace/<set>[_<tag>].json."""
import time
T0 = time.perf_counter()
import argparse, hashlib, json, math, os, platform, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = Path.home() / "ilogs-xplat/baselines/trace/src"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mac_lb as LB  # noqa: E402
sys.path.insert(0, str(ROOT / "data/benchmarks"))
FLAGSET = dict(batch_size=512, hidden_dim=256, ffn_dim=4096, seq_len=8, learning_rate=1e-3, vocab_dim=64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["enwik8", "pairlogs"], required=True)
    ap.add_argument("--files", type=int, default=0)
    ap.add_argument("--max-bytes", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--batch", type=int, default=512, help="--batch_size (README example: 512; the paper's efficiency tables also use 128)")
    ap.add_argument("--shard", default="", help="K/N: this process codes every N-th input from the K-th (N processes on one GPU)")
    ap.add_argument("--tweak", default="", help="audit tweak id written to the result (data/benchmarks/results/baseline_audit.md)")
    ap.add_argument("--note", default="")
    ap.add_argument("--device", default="mps", choices=["mps", "cpu"], help="cpu: the official .cuda() calls go to the CPU "
                    "(the MPS run does not round-trip: encoder and decoder floats differ)")
    a = ap.parse_args()
    FLAGSET["batch_size"] = a.batch
    sys.path.insert(0, str(SRC))
    import numpy as np, torch
    DEV = a.device
    torch.nn.Module.cuda = lambda self, *a, **k: self.to(DEV)  # Mac: the official .cuda() calls go to MPS (or the CPU)
    torch.Tensor.cuda = lambda self, *a, **k: self.to(DEV)
    _sync = (lambda: torch.mps.synchronize()) if DEV == "mps" else (lambda: None)
    import compressor as C, utils
    torch.zeros(1).cuda(); _sync()
    load_s = time.perf_counter() - T0
    utils.decode_token = lambda t: chr(int(t))  # lossless output (see docstring)
    C.FLAGS([sys.argv[0]] + [f"--{k}={v}" for k, v in FLAGSET.items()])
    F = C.FLAGS
    F.seq_len = F.seq_len * (F.hidden_dim // F.vocab_dim)  # as official main()
    files = LB.load_set(a.set)
    names = sorted(files)[:a.files or None]
    if a.shard:
        k, n = map(int, a.shard.split("/")); names = names[k::n]
    if a.max_bytes:
        files = {k: v[:v.rindex(b"\n", 0, a.max_bytes) + 1] for k, v in files.items()}
    out = LB.RESULTS / "trace" / (f"{a.set}_{a.tag}.json" if a.tag else f"{a.set}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    job = LB.job_id()
    gpu = LB.gpu_name() if a.device == "mps" else f"{platform.machine()} CPU ({torch.get_num_threads()} threads; TRACE on the CPU, MPS does not round-trip)"
    git = lambda d: subprocess.run(["git", "-C", str(d), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    res = dict(method="TRACE (official code, one GPU)", paper="arXiv 2203.16114", code="github.com/mynotwo/A-Fast-Transformer-based-General-Purpose-LosslessCompressor@328cd7e",
               licence="none stated (run unmodified from its clone; not redistributed)", commit=git(LB.HERE), platform="mac", decode_path_only=False, set=a.set,
               config="README example: " + ", ".join(f"{k} {v}" for k, v in FLAGSET.items()) + "; 1 layer, 8 heads, sqr features; torch "
               + torch.__version__, adjustments=["decoder output written as chr(byte) instead of chr(max(32, byte)) (lossless newlines)"],
               hardware=gpu,
               host=platform.node(), slurm_job=[job], files={},
               **(dict(tweak=a.tweak, note=a.note) if a.tweak else {}), **(dict(shard=a.shard) if a.shard else {}))
    if out.exists():
        old = json.loads(out.read_text()); res["files"], res["load_s_jobs"] = old["files"], old.get("load_s_jobs", {})
        res["slurm_job"] = sorted(set(old["slurm_job"]) | {job})
    base = Path(tempfile.gettempdir()) / "mac_trace"
    base.mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    def code(data):
        """zip and unzip one input with the official encode / decode: (zip_s, unzip_s, size, sha, decoded bytes)."""
        with tempfile.TemporaryDirectory(dir=base) as d:
            os.chdir(d)
            series = np.frombuffer(data, dtype=np.uint8).copy()
            _sync(); t = time.perf_counter()
            np.random.seed(F.random_seed); torch.manual_seed(F.random_seed)
            tmp = f"t_{F.batch_size}_temp"; cf = tmp.replace("_temp", ".compressed"); os.mkdir(tmp)
            sa = np.lib.stride_tricks.as_strided
            train = sa(series, shape=((series.size - F.seq_len - 1) + 1, F.seq_len + 1), strides=(1, 1))
            total = len(train)
            if total % F.batch_size == 0:
                C.encode(tmp, cf, F, series, train, None)
            else:
                l = total // F.batch_size * F.batch_size
                C.encode(tmp, cf, F, series[:l + F.seq_len], train[:l], series[l:])
            with open(cf + ".combined", "wb") as f:
                for i in range(F.batch_size):
                    b = open(f"{tmp}/{cf}.{i}", "rb").read(); C.var_int_encode(len(b), f); f.write(b)
                if total % F.batch_size:
                    b = open(f"{tmp}/{cf}.last", "rb").read(); C.var_int_encode(len(b), f); f.write(b)
            _sync(); zs = time.perf_counter() - t
            shutil.rmtree(tmp)
            size = os.path.getsize(cf + ".combined")
            sha = hashlib.sha256(open(cf + ".combined", "rb").read()).hexdigest()[:16]
            t = time.perf_counter()
            os.mkdir(tmp)
            with open(cf + ".combined", "rb") as f:
                for i in range(F.batch_size):
                    n = C.var_int_decode(f); open(f"{tmp}/{cf}.{i}", "wb").write(f.read(n))
                if f.peek(1):  # official main() always reads a .last part; there is none when (bytes - seq_len) % batch == 0
                    n = C.var_int_decode(f); open(f"{tmp}/{cf}.last", "wb").write(f.read(n))
            L = len(series)
            last = 0 if (L - F.seq_len) % F.batch_size == 0 else (L - F.seq_len) % F.batch_size + F.seq_len
            C.decode(tmp, cf, F, L, last)
            _sync(); us = time.perf_counter() - t
            back = open("tttdecompressed_out", encoding="utf-8").read().encode("latin-1") if os.path.exists("tttdecompressed_out") else b""
            os.chdir(cwd)
        return zs, us, size, sha, back

    t = time.perf_counter(); code(files[names[0]][:20011]); load_s += time.perf_counter() - t  # warm-up (CUDA kernels), counted as load
    res.setdefault("load_s_jobs", {})[job] = load_s
    for name in names:
        if name in res["files"]:
            continue
        data = files[name]
        zs, us, size, sha, back = code(data)
        ok = back == data
        r = dict(bytes=len(data), size=size, ratio=len(data) / size, zip_s=zs, unzip_s=us, roundtrip=ok, sha=sha, slurm_job=job, gpu=gpu,
                 **({} if ok else dict(back_bytes=len(back), first_mismatch=next((i for i, (x, y) in enumerate(zip(back, data)) if x != y), min(len(back), len(data))))))
        res["files"][name] = r
        print(time.strftime("%H:%M:%S"), name, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
        out.write_text(json.dumps(res, indent=1))
    f = [res["files"][n] for n in names if n in res["files"]]
    nb = sum(x["bytes"] for x in f); ld = sorted(res["load_s_jobs"].values())[len(res["load_s_jobs"]) // 2]
    pz, pu = sum(x["zip_s"] for x in f) / nb, sum(x["unzip_s"] for x in f) / nb
    res.update(load_s=ld, n_files=len(f), bytes=nb, size=sum(x["size"] for x in f),
               ratio_gm=math.exp(sum(math.log(x["ratio"]) for x in f) / len(f)), ratio_pooled=nb / sum(x["size"] for x in f),
               zip_s_per_MB=pz * 1e6, unzip_s_per_MB=pu * 1e6, zip_s_per_GB=ld + pz * 1e9, unzip_s_per_GB=ld + pu * 1e9,
               ratio=math.exp(sum(math.log(x["ratio"]) for x in f) / len(f)), n_exact=sum(x["roundtrip"] for x in f),
               roundtrip=all(x["roundtrip"] for x in f), gpu_s=sum(x["zip_s"] + x["unzip_s"] for x in f),
               done=len(f) == len(files) and not a.files and not a.max_bytes and not a.shard)
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out, {k: res[k] for k in ("ratio_gm", "zip_s_per_GB", "unzip_s_per_GB", "roundtrip", "done")}, flush=True)


if __name__ == "__main__":
    main()
