"""Adams et al. 2026 (arXiv 2610.17586) on the Mac (Apple M5 Max, PyTorch MPS): the Mac twin of data/benchmarks/adams_bench.py,
same configuration (Transformers engine + KV cache, Qwen2.5-0.5B dtype auto, batch 256, context 256 retain 100, global vocab mask,
AC_TARGET_INTERVAL + numba_packed + pipeline_encoding), the authors' code @ 5f6e189 copied unmodified to ~/ilogs-xplat/baselines/adams/src.
Mac changes, all in this wrapper: mac_lb instead of llm_baselines; torch.mps.synchronize; their code picks the device itself
(cuda, else mps); the cuDNN switch is skipped (no cuDNN); MPS has no float64, so fast_ac._intervals_from_probs_tensor and
target_intervals_from_probs_tensor get their inputs moved to the CPU first (same float64 maths, now on the CPU), and an MPS
tensor's .to(dtype=float64, device="cpu") copies to the CPU before the cast (fast_ac.py:570; MPS casts on the device first).
Round trip checked byte for byte; decode_path_only marks a set where the batched round trip failed.
Run (Mac): baselines/adams/venv/bin/python mac_adams_bench.py --part enwik8 [--files N --max-bytes N --tag smoke]"""
import argparse, copy, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mac_lb as LB  # noqa: E402

SRC = Path.home() / "ilogs-xplat/baselines/adams/src"
MODEL = str(Path.home() / "ilogs-xplat/models/Qwen2.5-0.5B")
METHOD = "adams"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=LB.SETS, required=True)
    ap.add_argument("--files", type=int, default=0)
    ap.add_argument("--max-bytes", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--context", type=int, default=256)
    ap.add_argument("--retain", type=int, default=100)
    ap.add_argument("--cudnn-sdp", action="store_true", help="leave torch's cuDNN SDPA backend on (default off: not exact)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    files = LB.load_set(a.part)  # before chdir / sys.path changes
    gpu = LB.gpu_name()
    sys.path.insert(0, str(SRC))
    os.chdir(SRC)  # their get_main_args reads ./models.json
    import torch
    import src.fast_ac as FA
    for fn in ("_intervals_from_probs_tensor", "target_intervals_from_probs_tensor"):  # MPS has no float64: same maths on the CPU
        f0 = getattr(FA, fn)
        setattr(FA, fn, (lambda f0: lambda probs, targets, *r, **k: f0(probs.detach().cpu(), targets.detach().cpu(), *r, **k))(f0))
    _to0 = torch.Tensor.to

    def _to_mps_safe(self, *args, **kw):  # MPS has no float64: .to(dtype=float64, device="cpu") of an MPS tensor (fast_ac.py:570)
        dt = kw.get("dtype", next((x for x in args if isinstance(x, torch.dtype)), None))  # casts on the device first; copy to the CPU,
        dv = kw.get("device", next((x for x in args if isinstance(x, (str, torch.device))), None))  # then cast (same values: widening is exact)
        if self.device.type == "mps" and dt == torch.float64 and dv is not None and torch.device(dv).type == "cpu":
            return _to0(self, "cpu").to(torch.float64)
        return _to0(self, *args, **kw)
    torch.Tensor.to = _to_mps_safe
    import src.global_mask_compressor as G
    from src.config import get_main_args
    from src.utils import save_global_mask_file, load_global_mask_file
    sys.argv = ["main.py", "--mode", "compress", "--model_name", "Qwen/Qwen2.5-0.5B", "--engine", "transformer",
                "--encoding", "AC_TARGET_INTERVAL", "--encode_backend", "numba_packed", "--pipeline_encoding",
                "--batch_size", str(a.batch_size), "--context_length", str(a.context), "--retain_tokens", str(a.retain),
                "--use_kv_cache", "--reduce_tokens"]
    base = get_main_args()
    base.model_name, base.first_n_tokens, base.input_path = MODEL, None, None
    work = LB.RUNS / METHOD / "work" / LB.job_id()
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)  # their HF cache_dir is ./.cache (unused: the model is a local path)

    loads = []
    orig = G.get_token_predictor

    def timed_predictor(*args, **kw):
        t = time.perf_counter()
        p = orig(*args, **kw)
        torch.mps.synchronize()
        loads.append(time.perf_counter() - t)
        return p
    G.get_token_predictor = timed_predictor

    # warm-up (not timed per file): compiles their numba coder kernels once per process; charged to load_s
    t = time.perf_counter()
    w = copy.deepcopy(base)
    w.text_input = next(iter(files.values()))[:200000].decode("utf-8", "ignore")
    G.run_global_mask_compression(w)
    warm_s = time.perf_counter() - t

    names = list(files)[:a.files or None]
    for name in names:
        if LB.done(METHOD, a.part, name, a.tag):
            continue
        data = files[name]
        if a.max_bytes:
            data = data[:data.rindex(b"\n", 0, a.max_bytes) + 1]
        arc = work / (name + ".bin")
        args = copy.deepcopy(base)
        args.text_input = data.decode("utf-8")
        loads.clear()
        torch.mps.synchronize()
        t = time.perf_counter()
        out = G.run_global_mask_compression(args)
        first_token, bit_string, bitmask_data, comp_stats, args = out[:5]
        args.input_path, args.output_path = name, str(arc)
        save_global_mask_file(args, first_token=first_token, bit_string=bit_string, bitmask_data=bitmask_data)
        zip_wall = time.perf_counter() - t
        zip_load = sum(loads)
        ntok = args.first_n_tokens
        loads.clear()
        dargs = copy.deepcopy(base)
        dargs.mode, dargs.input_path, dargs.output_path, dargs.spec_k = "decompress", str(arc), str(work / (name + ".out")), None
        torch.mps.synchronize()
        t = time.perf_counter()
        dargs, ft, bs, bm = load_global_mask_file(dargs)
        dargs.spec_k = None
        _, text, dstats = G.run_global_mask_decompression(args=dargs, first_tokens=ft, bit_string=bs, bitmap=bm)
        dec = text.encode("utf-8")
        unzip_wall = time.perf_counter() - t
        unzip_load = sum(loads)
        size = arc.stat().st_size
        LB.save_load(METHOD, a.part, warm_s, a.tag)
        LB.record(METHOD, a.part, name, dict(mode="exact", bytes=len(data), tokens=ntok, size=size, ratio=len(data) / size,
                                             zip_s=zip_wall - zip_load, unzip_s=unzip_wall - unzip_load, zip_wall_s=zip_wall,
                                             unzip_wall_s=unzip_wall, model_load_s=[zip_load, unzip_load], roundtrip=dec == data,
                                             their_comp_time_s=comp_stats.get("compression_time"),
                                             their_decomp_time_s=dstats.get("decompression_time_sec"),
                                             slurm_job=LB.job_id(), gpu=gpu, peak_gpu_gb=torch.mps.driver_allocated_memory() / 1e9), a.tag)
        arc.unlink()
    meta = dict(method="Adams et al. 2026, Transformers engine + O2 + O3 (multistream pipelined numba AC, target-interval encoding; authors' code, one GPU)",
                paper="arXiv 2610.17586", code=f"github.com/utndatasystems/compression-economics@{LB.git_head(SRC)} (branch tensorrtv3, MIT)",
                commit=LB.git_head(LB.HERE), model="Qwen/Qwen2.5-0.5B, bf16 (dtype auto; paper's model)",
                config=f"engine transformer + KV cache, batch {a.batch_size}, context {a.context} retain {a.retain}, global vocab mask, "
                       "AC_TARGET_INTERVAL, numba_packed, pipeline_encoding" + "; Mac: MPS, float64 intervals on the CPU",
                hardware=gpu, torch=torch.__version__)
    res = LB.merge(METHOD, a.part, meta, a.tag)
    print("ADAMS_RT", res.get("roundtrip"), res.get("n_exact"), flush=True)


if __name__ == "__main__":
    main()
