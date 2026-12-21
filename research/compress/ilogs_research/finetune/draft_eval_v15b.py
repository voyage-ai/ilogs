"""Draft head (draft_head.py, v15b mode) on segments of S = 8K / 16K / 32K tokens (--seg), reading the float trunk's hidden state or the int engine's.

Sets: held-out engine GB streams (agent, syslog: test half of the alternate-file split, markers fed, marker targets
masked; first --segs x 8,192 / S segments), PairLogsLong (2 files) and enwik8 (2 x 1 MB), minified tokens cut every S (same cap).
Hidden states per segment ([EOS] + segment, one row):
  float  qwen3.hidden of the v15b merged checkpoint under its QAT spec (what the head was trained on)
  int    engine_intv3.IntV3Fast.forward_rows residual through the float final norm, as engine_coder feeds EngineHead (hfn)
Per chain start p (every position; depth j predicts lab[p + j]): ok_j = head argmax == true token.
Metrics: top-1 at depth 1 / 4 / 8; accepted-of-k (k = 3, 5, 7) = mean over starts of the matching prefix of a k-token
chain; stepping tokens/step: from position 1, a step at i proposes the chain of p = i - 1 and advances (accepted + 1);
a marker target is skipped (the engine feeds it in the same step) and that step has k - 1 drafts, as engine_coder.
Trunk top-1 (float: h E^T argmax; int: int logits argmax) on the same targets.
Run: python -m ilogs_research.finetune.draft_eval_v15b --head HEAD_PT --out JSON [--segs 128] [--seg 8192]
"""
import cProfile  # noqa: F401  (first: data/agent_logs has a profile.py)
import argparse, json, math, os, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ilogs_research.finetune import qwen3 as Q
from ilogs_research.finetune import data as D
from ilogs_research.finetune.draft_head import DraftHead, memory_mask, targets

MARKER = 151669
INT = "/data20/chandan.singh/models/ilogs-int-v3-v15b-l20h-full/model.safetensors"
KS = (3, 5, 7)


def sets(tok, nseg, S):
    from ilogs_research.finetune import archive_gains as AG
    from ilogs_research.minify import minify_exact
    out = {}
    for name in ("agent", "syslog"):
        r = f"/data20/chandan.singh/data/heldout_engine/{name}"
        files = sorted(f for f in os.listdir(r) if f.endswith(".txt"))[1::2]
        st, _, _ = AG.stream_of_texts(tok, [open(f"{r}/{f}", encoding="utf-8", errors="replace").read() for f in files], S)
        out[f"heldout_{name}"] = [np.asarray(x, np.int64) for x in AG.segments(st, S)[:nseg]]
    cut = lambda ids: [np.asarray(ids[s:s + S], np.int64) for s in range(0, len(ids), S)]  # noqa: E731
    segs = []
    for f in ("entire-97a8457ea218b225", "entire-e389a4297c937e50"):
        raw, _ = minify_exact(Path(f"/data20/chandan.singh/data/pairlogs/sessions/{f}.jsonl").read_bytes())
        segs += cut(tok(raw.decode("utf-8"), add_special_tokens=False)["input_ids"])
    out["pairlogs_long2"] = segs[:nseg]
    segs = []
    for k in range(2):
        raw = Path(f"/data20/chandan.singh/data/enwik8/enwik8_{k}.xml").read_bytes()
        segs += cut(tok(raw.decode("utf-8", "ignore"), add_special_tokens=False)["input_ids"])
    out["enwik8_long2"] = segs[:nseg]
    return out


def stepping(ok, mk, k):
    """ok bool [depth, n] (chain at p), mk bool [n] (target at i is a marker). -> (tokens, steps)."""
    n = ok.shape[1]
    cp = np.cumprod(ok[:k], 0).sum(0)  # accepted of a k-chain at each start
    cp1 = np.cumprod(ok[:max(k - 1, 1)], 0).sum(0) if k > 1 else np.zeros(n, np.int64)
    i, toks, steps, hole = 1, 0, 0, False  # position 0 has no previous hidden (the engine's first step drafts nothing)
    while i < n:
        if mk[i]:
            i += 1; hole = True
            continue
        a = int((cp1 if hole else cp)[i - 1]) if not (k == 1 and hole) else 0
        # the accepted run cannot pass a marker target (ok is False there), so i + a stays on coded tokens
        toks += a + 1; steps += 1; i += a + 1; hole = False
    return toks, steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--segs", type=int, default=128, help="segments at 8K; scaled by 8192 / S (same tokens per set)")
    ap.add_argument("--seg", type=int, default=8192)
    ap.add_argument("--dump", default=None, help="dir: per set <set>_<S>.npz of the int-hidden head (ok, top-1 prob per depth and chain "
                    "start), the int trunk's top-1 correctness and the stream (token ids), for data/benchmarks/results/draft_hybrid")
    ap.add_argument("--heldout-only", action="store_true", help="only the held-out GB streams (agent, syslog)")
    a = ap.parse_args()
    dev = torch.device("cuda")
    st = torch.load(a.head, map_location=dev, weights_only=False)
    ha = st["args"]
    trunk = Q.load(ha["trunk"], 0, 0, dev, attn="fa4")
    trunk.requires_grad_(False)
    c = trunk.config
    if c.get("ilogs_qat"):
        Q.set_qat(",".join(f"{k}={v}" for k, v in c["ilogs_qat"].items()))
    E = trunk.embed
    V, d = E.shape
    head = DraftHead(d, ha["width"], ha["ff"], ha["blocks"], layers=ha.get("layers", 1)).to(dev)
    head.load_state_dict(st["head"]); head.eval()
    keep = st["keep"].to(dev); K = len(keep)
    vmap = torch.full((V,), K, dtype=torch.long, device=dev); vmap[keep] = torch.arange(K, device=dev)
    Wh = torch.cat([E[keep], st["esc"].to(dev, E.dtype)[None]]).contiguous()
    depth = ha["depth"]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ha["trunk"])
    eos = tok.eos_token_id
    from ilogs.engine.intv2 import tiles_for
    from ilogs.engine.intv3 import IntV3Fast
    S = a.seg
    nseg = max(1, a.segs * 8192 // S)
    m = IntV3Fast(INT, 1, S + 8)
    from safetensors import safe_open
    with safe_open(str(Path(ha["trunk"]) / "model.safetensors"), "pt", device="cuda") as f:
        gam = f.get_tensor("model.norm.weight").float()
    eps = float(c.get("rms_norm_eps", 1e-6))
    T = -(-(S + 1) // 128) * 128
    hid = torch.compile(trunk.hidden, dynamic=False)
    res = dict(seg=S, head=a.head, trunk=ha["trunk"], int_model=INT, head_args={k: ha[k] for k in ("width", "ff", "blocks", "depth", "vocab", "steps", "kd") if k in ha},
               note=__doc__.split("Run:")[0], sets={})
    t0 = time.time()
    for name, segs in sets(tok, nseg, S).items():
        if a.heldout_only and not name.startswith("heldout"):
            continue
        dump = dict(y=[], seg=[], ok=[], conf=[], trunk_ok=[])
        agg = {src: dict(c=np.zeros(depth), n=np.zeros(depth), acck=np.zeros(len(KS)), chains=0, tok={k: 0 for k in KS},
                         steps={k: 0 for k in KS}, tr_ok=0, tr_n=0) for src in ("float", "int")}
        for seg in segs:
            n = len(seg)
            ids = np.full(T, eos, np.int64); ids[1:n + 1] = seg
            lab = np.full(T, -100, np.int64); lab[:n] = np.where(seg == MARKER, -100, seg)
            doc = np.zeros(T, np.int32); doc[n + 1:] = 1
            pos = np.concatenate([np.arange(n + 1), np.arange(T - n - 1)])
            ids_t, lab_t, doc_t, pos_t = (torch.from_numpy(x)[None].to(dev) for x in (ids, lab, doc, pos))
            with torch.no_grad():
                hf = hid(ids_t, pos_t, trunk.make_mask(doc_t, T, pos_t))
                X = torch.empty(n, 1024, dtype=torch.int64, device=dev)
                for s0 in range(0, n, 2048):
                    k = min(2048, n - s0)
                    rs, rp, tl_ = tiles_for([0], [s0], [k], 16)
                    X[s0:s0 + k] = m.forward_rows(ids_t[0, s0:s0 + k], rs, rp, tl_, 16)
                hi = torch.zeros_like(hf)
                hi[0, :n] = F.rms_norm(X.float(), (d,), gam, eps).to(hf.dtype)
                valid = lab_t[0, :n] >= 0
                tr_f = torch.cat([(hf[0, s0:min(s0 + 2048, n)] @ E.T).argmax(-1) for s0 in range(0, n, 2048)])
                tr_i = torch.cat([m.head_logits(X[s0:s0 + 512]).argmax(-1) for s0 in range(0, n, 512)])
                qpos = torch.arange(T, device=dev)[None]
                bm = memory_mask(doc_t, qpos)
                y = targets(lab_t, doc_t, qpos, depth, vmap)[:, 0]  # [depth, T]
                for src, h, tr in (("float", hf, tr_f), ("int", hi, tr_i)):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        f = head(h, E, ids_t, qpos, bm, depth)[:, 0]
                    ok = torch.zeros(depth, T, dtype=torch.bool, device=dev)
                    conf = torch.zeros(depth, T, dtype=torch.float32, device=dev)
                    for j in range(depth):
                        for s0 in range(0, T, 4160):
                            lg = (f[j, s0:s0 + 4160].to(Wh.dtype) @ Wh.T).float()
                            mx, am = lg.max(-1)
                            conf[j, s0:s0 + 4160] = 1.0 / torch.exp(lg - mx[:, None]).sum(-1)  # head top-1 probability (fast rows + escape)
                            yy = y[j, s0:s0 + 4160]
                            ok[j, s0:s0 + 4160] = (am == yy) & (yy >= 0) & (yy < K)
                    if a.dump and src == "int":
                        dump["y"].append(seg.astype(np.int32)); dump["seg"].append(np.full(n, len(dump["seg"]), np.int32))
                        dump["ok"].append(ok[:, :n].cpu().numpy()); dump["conf"].append(conf[:, :n].cpu().numpy().astype(np.float16))
                        dump["trunk_ok"].append(((tr == lab_t[0, :n]) & valid).cpu().numpy())
                    g = agg[src]
                    g["c"] += ok.sum(1).cpu().numpy(); g["n"] += (y >= 0).sum(1).cpu().numpy()
                    full = (y >= 0).all(0)
                    cp = ok.int().cumprod(0)
                    for i, k in enumerate(KS):
                        g["acck"][i] += float(cp[:k].sum(0)[full].sum())
                    g["chains"] += int(full.sum())
                    okn, mk = ok[:, :n].cpu().numpy(), (seg == MARKER)
                    for k in KS:
                        t_, s_ = stepping(okn, mk, k)
                        g["tok"][k] += t_; g["steps"][k] += s_
                    g["tr_ok"] += int(((tr == lab_t[0, :n]) & valid).sum()); g["tr_n"] += int(valid.sum())
        r = {}
        for src, g in agg.items():
            top1 = g["c"] / np.maximum(g["n"], 1)
            r[src] = dict(top1_d1=round(float(top1[0]), 4), top1_d4=round(float(top1[3]), 4), top1_d8=round(float(top1[7]), 4),
                          top1_by_depth=[round(float(x), 4) for x in top1],
                          accepted_of_k={k: round(float(g["acck"][i] / max(g["chains"], 1)), 4) for i, k in enumerate(KS)},
                          tokens_per_step={k: round(g["tok"][k] / max(g["steps"][k], 1), 4) for k in KS},
                          trunk_top1=round(g["tr_ok"] / max(g["tr_n"], 1), 4))
        r["segments"] = len(segs); r["targets"] = int(agg["float"]["n"][0])
        if a.dump:
            os.makedirs(a.dump, exist_ok=True)
            np.savez(f"{a.dump}/{name.replace('heldout_', '')}_{S}.npz", y=np.concatenate(dump["y"]), seg=np.concatenate(dump["seg"]),
                     ok=np.concatenate(dump["ok"], 1), conf=np.concatenate(dump["conf"], 1), trunk_ok=np.concatenate(dump["trunk_ok"]))
        res["sets"][name] = r
        print(name, json.dumps(r), f"{time.time() - t0:.0f}s", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
