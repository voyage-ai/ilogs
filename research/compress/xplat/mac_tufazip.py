"""Mac (MPS) port of data/benchmarks/tufazip_bench.py (main): tufazip v2's official nn.py on the M5 Max GPU, timed on a small
slice per part (ilogs-main request 2026-12-12). Changes against the H100 run are device-only: nn.py (Mac copy, patched by
xplat/scripts/tufazip_mps.patch.py) picks "mps", keeps its bf16 autocast on MPS (the H100's precision) and syncs MPS before its
timer; here: the Fig. 1 inputs come from the exported 1 MB files (<inputs>/<part>), cc instead of gcc, the device name and peak
memory from MPS. --max-bytes cuts each input (smoke-size slice); per GB = load + coding time per byte x 1e9, as main's.

Original docstring:
tufazip (https://tufalabs.ai/research/tufazip/) as a Fig. 1 baseline on one H100, run with the official code.

tufazip v2 (github.com/Tufalabs/tufazip @ 51e3f68, cloned to /data20/chandan.singh/cache/tufazip) is an NNCP-style online coder:
NNCP's word preprocessor (case/space codes + a 4,097-entry word vocabulary, enwik9.voc), a 12-layer 163M-parameter Transformer
(d 1024, RoPE, SwiGLU, QK-norm, context 192 tokens) initialised from the shipped Cycle2 prior (weights.bin, 4.33 MB), then
trained online while coding: the token stream is cut into 64 interleaved streams, each step forwards the 64 contexts in bf16,
arithmetic-codes the 64 next tokens (32-bit coder, integer CDF at 10^7) and takes one Adam step on them; every 500K tokens it
replays up to 35M earlier tokens. Encoder and decoder repeat the same steps, so nothing but the bitstream is stored.

What this script adds (the official repo ships only the enwik9 decoder and its fixed V2_CONFIG):
- one GPU instead of DDP on two B200s (the same global batch of 64 streams, so the same math up to float rounding);
- an encoder for a fixed vocabulary: the official preprocessor builds a new vocabulary from its input, but weights.bin is tied to
  enwik9.voc, so inputs are case/space-encoded exactly as preprocess.c does and segmented by greedy longest match over enwik9.voc
  (any segmentation decodes, since the decoder just concatenates entries); detokenizing uses the official preprocess.c 'd';
- tensorboard is stubbed (logging only).
Model and coder code (nn.py, arithmetic_coder.py) are used unchanged, via nn.main().

Per file: zip = tokenize + coding loop; unzip = decoding loop + detokenize; the round trip is checked byte for byte. Model build
and prior load (nn.main before its loop) are timed separately as load_s. Ratio = input bytes / archive bytes (the 4-byte length
header included; the fixed vocabulary and prior are not charged, as no method's model is).
Run: .venv/bin/python data/benchmarks/tufazip_bench.py --part enwik8 [--batch 64] [--files N] [--tag smoke]
Writes data/benchmarks/results/tufazip/<part>[_<tag>].json."""
import argparse, json, os, subprocess, sys, time, types
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TZ = Path(os.environ.get("TUFAZIP", os.path.expanduser("~/ilogs-xplat/tufazip")))
RUNS = Path(os.path.expanduser("~/ilogs-xplat/runs_tufazip"))
OUT = ROOT / "xplat/results/mac_tufazip"
INPUTS = Path(os.environ.get("INPUTS", os.path.expanduser("~/ilogs-xplat/mac_classical_inputs")))


def inputs(part, size):
    d = INPUTS / part
    return {n: (d / n).read_bytes() for n in json.load(open(d / "_order.json"))}

CH_NO_SPACE, CH_TO_UPPER, CH_FIRST_UPPER = 1, 2, 3


def load_vocab(path):
    """enwik9.voc as preprocess.c's word_load reads it: one entry per line, \\n and \\\\ escaped."""
    raw, words, cur, i = path.read_bytes(), [], bytearray(), 0
    while i < len(raw):
        c = raw[i]; i += 1
        if c == 10:
            if cur:
                words.append(bytes(cur))
            cur = bytearray(); continue
        if c == 92:
            c = raw[i]; i += 1
            c = 10 if c == ord("n") else c
        cur.append(c)
    return words


def case_space(buf):
    """preprocess.c case_space_encoding (USE_CUT off): words lower-cased behind a space, with CH_* codes for case and no space."""
    is_word = lambda c: 65 <= c <= 90 or 97 <= c <= 122 or c >= 128
    is_lower = lambda c: 97 <= c <= 122 or c >= 128
    is_upper = lambda c: 65 <= c <= 90
    out, i, n = bytearray(), 0, len(buf)
    while i < n:
        c = buf[i]
        if not is_word(c):
            out.append(c); i += 1; continue
        j = i + 1
        if is_lower(c):
            while j < n and is_lower(buf[j]): j += 1
            t = 0
        elif j < n and is_upper(buf[j]):
            while j < n and is_upper(buf[j]): j += 1
            t = CH_TO_UPPER
        else:
            while j < n and is_lower(buf[j]): j += 1
            t = CH_FIRST_UPPER
        if not out:
            sp = True
        elif out[-1] == 32:
            sp = True; out.pop()
        else:
            sp = False
        if not sp:
            out.append(CH_NO_SPACE)
        if t:
            out.append(t)
        out.append(32)
        out += buf[i:j].lower()  # bytes.lower() maps only A-Z, as preprocess.c does
        i = j
    return bytes(out)


class Tokenizer:
    def __init__(self, words):
        self.trie = {}
        for k, w in enumerate(words):
            node = self.trie
            for c in w:
                node = node.setdefault(c, {})
            node[-1] = k

    def encode(self, data):
        """Greedy longest match of the case/space stream over the vocabulary (every single byte is an entry)."""
        s, ids, i, trie = case_space(data), [], 0, self.trie
        if data and not (data[:1].isalpha() or data[0] >= 128):
            s = b" " + s  # preprocess.c's decoder drops the first space symbol, meant for a leading word: give it one to drop
        n = len(s)
        while i < n:
            node, j, best, bj = trie, i, None, i
            while j < n:
                node = node.get(s[j])
                if node is None:
                    break
                j += 1
                if -1 in node:
                    best, bj = node[-1], j
            ids.append(best); i = bj
        return np.array(ids, dtype=">u2")


def import_nn():
    """The official nn.py, with tensorboard stubbed (it only logs)."""
    tb = types.ModuleType("torch.utils.tensorboard")
    tb.SummaryWriter = lambda *a, **k: types.SimpleNamespace(add_scalar=lambda *a, **k: None, add_hparams=lambda *a, **k: None,
                                                             flush=lambda: None, close=lambda: None)
    sys.modules["torch.utils.tensorboard"] = tb
    sys.path.insert(0, str(TZ))
    import nn
    nn.V2_CONFIG["distributed"] = False  # one GPU: the 64 streams in one batch instead of 32 on each of two GPUs
    return nn


def run_nn(nn, argv, run_dir):
    """nn.main() with argv; returns (wall s, coding-loop s from its FINAL_RESULT)."""
    log = run_dir / "log.txt"
    log.unlink(missing_ok=True)
    sys.argv = ["nn.py", "--run_dir", str(run_dir)] + argv
    t = time.perf_counter()
    rc = nn.main()
    wall = time.perf_counter() - t
    assert rc == 0, rc
    fin = [l for l in log.read_text().splitlines() if l.startswith("FINAL_RESULT ")][-1]
    return wall, json.loads(fin[len("FINAL_RESULT "):])["elapsed_seconds"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["enwik8", "pairlogs"], required=True)
    ap.add_argument("--batch", type=int, default=64, help="interleaved streams per step (tufazip v2: 64)")
    ap.add_argument("--files", type=int, default=0, help="first N files only (smoke test)")
    ap.add_argument("--max-bytes", type=int, default=0, help="cut each input to its first N bytes (smoke test)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    import torch
    nn = import_nn()
    out = OUT / (f"{a.part}_{a.tag}.json" if a.tag else f"{a.part}.json")
    job = os.environ.get("SLURM_JOB_ID", "local")
    work = RUNS / f"{job}_{a.part}{'_' + a.tag if a.tag else ''}"
    work.mkdir(parents=True, exist_ok=True)
    pre = work / "preprocess"
    subprocess.run(["cc", "-O3", "-fno-math-errno", "-fno-trapping-math", '-DCONFIG_VERSION="tufazip v2"', str(TZ / "preprocess.c"),
                    "-lm", "-o", str(pre)], check=True)
    vocab = TZ / "enwik9.voc"
    tok = Tokenizer(load_vocab(vocab))
    files = inputs(a.part, "1m")
    names = sorted(files)[:a.files or None]
    commit = os.environ.get("XPLAT_COMMIT", "")
    tz_commit = "51e3f68"
    res = dict(method="tufazip v2 (official nn.py, MPS device patch)", max_bytes=a.max_bytes, files_limit=a.files, code=f"github.com/Tufalabs/tufazip@{tz_commit}", commit=commit,
               model="12-layer 163M Transformer, Cycle2 prior weights.bin, online Adam while coding", vocab="enwik9.voc (4,097 words)",
               hardware="Apple M5 Max (MPS)", dtype="bf16 autocast", batch=a.batch, ctx_len=nn.V2_CONFIG["ctx_len"],
               slurm_job=job, files={})
    if out.exists():  # resume after a preemption: keep the files already done (each record names its job)
        res["files"] = json.loads(out.read_text())["files"]
    for name in names:
        if name in res["files"]:
            continue
        data = files[name][:a.max_bytes or None]
        assert not any(c in data for c in b"\x01\x02\x03"), "bytes 1-3 are preprocess.c's case/space codes"
        d = work / name
        d.mkdir(exist_ok=True)
        t = time.perf_counter()
        ids = tok.encode(data)
        (d / "in.pp").write_bytes(ids.tobytes())
        tok_s = time.perf_counter() - t
        common = ["--batch_size", str(a.batch), "--raw_bytes", str(len(data)), "--log_interval", "1000000000"]
        wall, loop = run_nn(nn, ["--input", str(d / "in.pp"), "--output", str(d / "out.bin")] + common, d / "zip")
        zip_s, zload = tok_s + loop, wall - loop
        wall, loop = run_nn(nn, ["--decompress", "--input", str(d / "out.bin"), "--output", str(d / "dec.pp")] + common, d / "unzip")
        t = time.perf_counter()
        subprocess.run([str(pre), "d", str(vocab), str(d / "dec.pp"), str(d / "dec")], check=True, capture_output=True)
        unzip_s, uload = loop + time.perf_counter() - t, wall - loop
        ok = (d / "dec").read_bytes() == data
        size = (d / "out.bin").stat().st_size
        res["files"][name] = dict(bytes=len(data), tokens=len(ids), size=size, ratio=len(data) / size, zip_s=zip_s, unzip_s=unzip_s,
                                  tokenize_s=tok_s, load_s_zip=zload, load_s_unzip=uload, roundtrip=ok, slurm_job=job,
                                  gpu="Apple M5 Max (MPS)")
        OUT.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(res, done=False), indent=1))
        print(name, res["files"][name], flush=True)
        for f in ("in.pp", "dec.pp", "dec"):
            (d / f).unlink()
    fs = res["files"].values()
    nb = sum(f["bytes"] for f in fs)
    res["load_s"] = float(np.median([f[k] for f in fs for k in ("load_s_zip", "load_s_unzip")]))
    res["slurm_job"] = sorted({f["slurm_job"] for f in fs})
    res["ratio_gm"] = float(np.exp(np.mean([np.log(f["ratio"]) for f in fs])))
    res["zip_s_per_GB"] = res["load_s"] + sum(f["zip_s"] for f in fs) / nb * 1e9
    res["unzip_s_per_GB"] = res["load_s"] + sum(f["unzip_s"] for f in fs) / nb * 1e9
    res["roundtrip"] = all(f["roundtrip"] for f in fs)
    res["tok_per_s_zip"] = sum(f["tokens"] for f in fs) / sum(f["zip_s"] for f in fs)
    res["peak_gpu_gb"] = torch.mps.driver_allocated_memory() / 1e9
    res["done"] = True
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "files"}, indent=1))


if __name__ == "__main__":
    main()
