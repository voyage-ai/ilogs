"""Ratio prototypes, pass 1: per-token outputs of the released short-window int model (ilogs-lm, v21.1 bytes) on several text
types. Exact code length from the integer CDF (IntV3.bounds, total 2^30) plus float-softmax stats for offline simulation of
APM/SSE, per-archive sharpening and an adaptive cache. No n-gram mixture, no dedup / side streams: plain LM + token pairs."""
import sys, json, time, numpy as np, torch
sys.path.insert(0, "/data/chandan.singh/misc/ilogs")
from ilogs.engine.intv3_ref import IntV3
from ilogs.archive import pairs as PR
from tokenizers import Tokenizer
SEG, NSEG = 8192, int(sys.argv[1]) if len(sys.argv) > 1 else 6
OUT = sys.argv[3] if len(sys.argv) > 3 else "/data20/chandan.singh/runs/ratio_proto"
H = "/data20/chandan.singh/data/h100eval"
SETS = {"code": f"{H}/x1_code", "multiling": f"{H}/x2_multiling", "enwik8": f"{H}/rate_enwik8_64", "pairlogs": f"{H}/rate_pairlogs_64",
        "agent": f"{H}/mix_170/0119.txt", "hdfs": "/data/chandan.singh/misc/ilogs/research/compress/data/sample_texts/HDFS_2k.log"}
TEMPS = [0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2]
tok = Tokenizer.from_file(sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else
    "/home/chandan.singh/.cache/huggingface/hub/models--Qwen--Qwen3-235B-A22B-Instruct-2507/snapshots/ac9c66cc9b46af7306746a9250f23d47083d689e/tokenizer.json")
m = IntV3("/data20/chandan.singh/models/ilogs-lm/model.safetensors", device="cuda")
pairs = np.load("/data20/chandan.singh/models/ilogs-pairs/p4096_a1bg/pairs.npy").astype(np.int32)[:m.NP]
import glob, os
for name, p in SETS.items():
    files = sorted(glob.glob(p + "/*.txt")) if os.path.isdir(p) else [p]
    raw = b""
    for f in files:
        raw += open(f, "rb").read()
        if len(raw) > 4 << 20: break
    t = np.array(tok.encode(raw[:4 << 20].decode("utf-8", "replace"), add_special_tokens=False).ids, dtype=np.int64)
    ev, _ = PR.pack(t, PR.packable(t, [0]), pairs)
    ev = ev[:SEG * NSEG]
    nbytes = int(len(raw[:4 << 20]) * len(ev) / max(1, len(PR.pack(t, PR.packable(t, [0]), pairs)[0])))
    rec = {k: [] for k in ("tok", "col", "bits", "top1", "rank", "lp1", "topc", "topp") + tuple(f"lpT{T}" for T in TEMPS)}
    t0 = time.time()
    for s in range(0, len(ev) - 1, SEG):
        seg = torch.as_tensor(ev[s:s + SEG], device="cuda")[None]
        with torch.no_grad():
            x = m.forward(seg)[0]
            for i in range(0, seg.shape[1] - 1, 1024):
                L = m.logits(x[i:min(i + 1024, seg.shape[1] - 1)])
                tg = seg[0, i + 1:i + 1 + L.shape[0]]
                lo, hi = m.bounds(L, tg)
                col = torch.where(tg >= m.pbase, m.V + tg - m.pbase, tg)
                lf = L.double() / 1024
                lt = lf.gather(1, col[:, None])[:, 0]
                rec["tok"].append(tg.cpu().numpy()); rec["col"].append(col.cpu().numpy())
                rec["bits"].append((30 - torch.log2((hi - lo).double())).cpu().numpy())
                rec["top1"].append(lf.argmax(1).cpu().numpy())
                rec["rank"].append((lf > lt[:, None]).sum(1).clamp(max=65535).cpu().numpy())
                ls = torch.log_softmax(lf, 1)
                tp, tc = ls.topk(8, 1)
                rec["topc"].append(tc.cpu().numpy().astype(np.int32)); rec["topp"].append(tp.exp().float().cpu().numpy())
                rec["lp1"].append(ls.gather(1, col[:, None])[:, 0].cpu().numpy())
                for T in TEMPS:
                    rec[f"lpT{T}"].append(torch.log_softmax(lf * T, 1).gather(1, col[:, None])[:, 0].cpu().numpy())
                del L, lf, ls
        print(name, s, f"{time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(f"{OUT}/{name}.npz", seglen=SEG, nbytes=nbytes, **{k: np.concatenate(v) for k, v in rec.items()})
    b = np.concatenate(rec["bits"])
    print(json.dumps({"set": name, "tokens": len(b), "bytes_est": nbytes, "bits": float(b.sum()), "ratio_lm": nbytes * 8 / b.sum()}), flush=True)
