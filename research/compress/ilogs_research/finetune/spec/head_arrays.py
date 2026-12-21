"""Teacher-forced arrays of the trained draft head (draft_head.DraftHead, head.pt) for sim.py (v6 plan, experiment 3).

Writes OUT/arrays_<name>.npz in probe.py's format (flat over the targets of all segments, segment order):
  tok [N], seglen [S]; pilot [N, 5] = (ln p(true), top-1 hit, top-2 hit, top-1 prob, entropy) and pilot_top1 [N] of the
  trunk itself (full vocabulary); q_lp / q_ok / q_conf / q_top [K=8, N]: head depth j (row j-1) predicting target t from
  the chain started at row p = t - j (h_p predicted target p; the chain is fed the true tokens = its own drafts while
  accepted). q_lp = ln q(true) over [fast rows; escape] (a target outside the fast vocabulary: ln q(escape) - ln |rest|,
  as draft_head.py's eval), q_ok = argmax is the true token (escape argmax = miss, q_top = -1), q_conf = max prob,
  NaN q_lp where target t - j is outside the segment.
Segments as the coder codes them (vllm_coder.py): text -> Qwen3 tokens (no special tokens), cut into independent segments of
--seg tokens, each prompted by [<|endoftext|> 151643] only. Trunk: HF bf16, h = model.model(ids).last_hidden_state.
Memory cap --W: chain start p reads only memory entries g in [p - W, p - 1] (0 = all g < p, draft_head.memory_mask).
Sets: pll = PairLogsLong 1 MB first 2 inputs (data/benchmarks/long_bench.py inputs("pairlogs", "1m"), ilogs_research.minify.minify_exact),
enwik8 = enwik8 1 MB first 2 inputs; valmix (probe.py's 8 validation sources, 80K tokens each, seed 1; --seg 8192 only).
Run: .venv/bin/python -m ilogs_research.finetune.spec.head_arrays --out DIR --seg 8192 --W 0 512 2048 [--sets pll enwik8 valmix]
Names: <set>_s<seg> (W = all), <set>_s<seg>_w<W>.
"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "data/benchmarks"))
from ilogs_research.finetune import draft_head as DHm  # noqa: E402

TRUNK = "/data20/chandan.singh/models/ilogs-lm-0.01"
HEAD = TRUNK + "/draft/head.pt"
DEPTH = 8
dev = "cuda"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def memory_mask_w(doc, qpos, W=0):
    """draft_head.memory_mask with a cap: chain start p reads entries g of its own unit with p - W <= g < p (W = 0: all)."""
    qdoc = torch.gather(doc, 1, qpos)

    def mask_mod(b, hh, qi, kv):
        m = (doc[b, kv] == qdoc[b, qi]) & (kv < qpos[b, qi])
        return m & (kv >= qpos[b, qi] - W) if W else m

    return create_block_mask(mask_mod, doc.shape[0], None, qpos.shape[1], doc.shape[1], device=doc.device, _compile=True)


def load_sets(tok, seg, names):
    from long_bench import inputs
    from ilogs_research.minify import minify_exact
    out, info = {}, {}
    cut = lambda ids: [np.asarray(ids[s:s + seg], np.int64) for s in range(0, len(ids), seg)]
    for name, part in (("pll", "pairlogs"), ("enwik8", "enwik8")):
        if name not in names:
            continue
        segs, nb, files = [], 0, []
        for fn, raw in list(inputs(part, "1m").items())[:2]:
            if part == "pairlogs":
                raw, _ = minify_exact(raw)
            nb += len(raw); files.append(fn)
            segs += cut(tok(raw.decode("utf-8"), add_special_tokens=False)["input_ids"])
        out[name] = segs; info[name] = dict(files=files, bytes=nb)
    if "valmix" in names and seg == 8192:
        from ilogs_research.finetune import data as D
        segs = DHm.corpus_segs(D.Corpus(DHm.VAL_SRC), DHm.VAL_SRC, 1, 80_000, seed=1, seg=seg)
        out["valmix"] = segs; info["valmix"] = dict(files="probe.py valmix (8 sources x 80K tokens, seed 1)")
    for k, s in out.items():
        info[k].update(segments=len(s), tokens=int(sum(len(x) for x in s)))
        log(k, info[k])
    return out, info


@torch.no_grad()
def run_set(m, head, Wh, keep_n, nrest, segs, seg, eos, Ws):
    """Pilot arrays (once) and head arrays per memory cap W, every segment padded to seg + 1 rows (one compiled shape)."""
    Wl = m.lm_head.weight
    E = m.model.embed_tokens.weight
    T = seg + 1
    N = sum(len(s) for s in segs)
    pilot = np.zeros((N, 5), np.float32); ptop = np.zeros(N, np.int32)
    Q = {W: dict(q_lp=np.full((DEPTH, N), np.nan, np.float32), q_ok=np.zeros((DEPTH, N), bool),
                 q_conf=np.zeros((DEPTH, N), np.float32), q_top=np.full((DEPTH, N), -1, np.int32),
                 esc=np.zeros(DEPTH), n=np.zeros(DEPTH)) for W in Ws}
    vmap = torch.full((E.shape[0],), keep_n, dtype=torch.long, device=dev)
    vmap[KEEP] = torch.arange(keep_n, device=dev)
    keep_l = torch.cat([KEEP, torch.tensor([-1], device=dev)])
    qpos = torch.arange(T, device=dev)[None]
    doc = torch.zeros(1, T, dtype=torch.int32, device=dev)
    masks = {W: memory_mask_w(doc, qpos, W) for W in Ws}
    off = 0
    for si, s in enumerate(segs):
        n = len(s)
        ids = torch.full((1, T), eos, dtype=torch.long, device=dev)
        ids[0, 1:1 + n] = torch.from_numpy(s).to(dev)
        h = m.model(input_ids=ids).last_hidden_state  # [1, T, d] bf16, final norm; h_p predicts ids[p + 1]
        tg = ids[0, 1:1 + n]
        lg = (h[0, :n] @ Wl.T).float(); lp = F.log_softmax(lg, -1); del lg
        top = lp.topk(2, -1)
        pilot[off:off + n] = torch.stack([lp.gather(1, tg[:, None])[:, 0], (top.indices[:, 0] == tg).float(),
                                          (top.indices == tg[:, None]).any(-1).float(), top.values[:, 0].exp(),
                                          -(lp.exp() * lp).sum(-1)], 1).cpu().numpy()
        ptop[off:off + n] = top.indices[:, 0].cpu().numpy(); del lp, top
        for W in Ws:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f = head(h, E, ids, qpos, masks[W], DEPTH)[:, 0]  # [D, T, d]; depth j at start p predicts ids[p + j + 1]
            q = Q[W]
            for j in range(1, DEPTH + 1):
                P = n - j  # chain starts p = 0 .. n - j - 1 have target t = p + j <= n - 1 in the segment
                if P <= 0:
                    continue
                lq = F.log_softmax(f[j - 1, :P].float() @ Wh.T, -1)  # [P, K + 1]
                y = ids[0, j + 1:j + 1 + P]
                yv = vmap[y]
                am = lq.argmax(-1)
                lpt = lq.gather(1, yv[:, None])[:, 0] - (yv == keep_n).float() * math.log(nrest)
                sl = slice(off + j, off + j + P)
                q["q_lp"][j - 1, sl] = lpt.cpu().numpy()
                q["q_ok"][j - 1, sl] = ((am == yv) & (yv < keep_n)).cpu().numpy()
                q["q_conf"][j - 1, sl] = lq.max(-1).values.exp().cpu().numpy()
                q["q_top"][j - 1, sl] = keep_l[am].cpu().numpy()
                q["esc"][j - 1] += float((am == keep_n).sum()); q["n"][j - 1] += P
        off += n
        if si % 20 == 0:
            log(f"segment {si + 1}/{len(segs)}")
    return pilot, ptop, Q


def main():
    global KEEP
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seg", type=int, default=8192)
    ap.add_argument("--W", type=int, nargs="+", default=[0])
    ap.add_argument("--sets", nargs="+", default=["pll", "enwik8", "valmix"])
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TRUNK)
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    assert eos == 151643, eos
    sets, info = load_sets(tok, a.seg, a.sets)
    m = AutoModelForCausalLM.from_pretrained(TRUNK, dtype=torch.bfloat16).to(dev).eval()
    st = torch.load(HEAD, map_location="cpu", weights_only=False)
    ha = st["args"]
    E = m.model.embed_tokens.weight
    head = DHm.DraftHead(E.shape[1], ha["width"], ha["ff"], ha["blocks"]).to(dev).eval()
    head.load_state_dict(st["head"])
    KEEP = st["keep"].to(dev)
    Wh = torch.cat([E[KEEP].float(), st["esc"].to(dev).float()[None]])  # [K + 1, d] (as draft_infer's selftest)
    nrest = E.shape[0] - len(KEEP)
    summ = {}
    for name, segs in sets.items():
        t = time.time()
        pilot, ptop, Q = run_set(m, head, Wh, len(KEEP), nrest, segs, a.seg, eos, a.W)
        tokv = np.concatenate(segs); sl = np.array([len(x) for x in segs])
        for W, q in Q.items():
            nm = f"{name}_s{a.seg}" + (f"_w{W}" if W else "")
            esc, nn_ = q.pop("esc"), q.pop("n")
            np.savez_compressed(out / f"arrays_{nm}.npz", tok=tokv, seglen=sl, pilot=pilot, pilot_top1=ptop, **q)
            v = ~np.isnan(q["q_lp"])
            summ[nm] = dict(**info[name], seg=a.seg, W=W, pilot_top1=float(pilot[:, 1].mean()),
                            pilot_bits_per_token=float(-pilot[:, 0].mean() / math.log(2)),
                            head_top1=[round(float(q["q_ok"][j][v[j]].mean()), 4) for j in range(DEPTH)],
                            escape_rate=[round(float(e / max(1, c)), 4) for e, c in zip(esc, nn_)])
            log(nm, json.dumps(summ[nm]))
        summ[nm]["gpu_s_set_all_W"] = round(time.time() - t, 1)
        (out / f"head_arrays_s{a.seg}.json").write_text(json.dumps(summ, indent=1))
    log("done")


if __name__ == "__main__":
    main()
