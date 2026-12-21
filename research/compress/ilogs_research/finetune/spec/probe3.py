"""Probe 3 (Jacobi carry): after a draft miss at target g, are the predictions of the already-computed rows behind the miss
(inputs: the wrong draft token, then the draft's continuation) right for targets g+1.. ? One forward per segment with
branch rows appended under a tree mask. Pilot model, HF bf16 (statistics only). Writes out3/jacobi_<set>.npz."""
import math, os, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE))
os.environ["OUT"] = str(Path(__file__).resolve().parents[3] / "data/agent_logs/results/spec" / "out3")
import probe as P
from sim import ngram
dev, M = "cuda", 8
log = P.log


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(P.BASE); eos = tok.convert_tokens_to_ids("<|endoftext|>")
    m = AutoModelForCausalLM.from_pretrained(P.PILOT, dtype=torch.bfloat16).to(dev).eval()
    W = m.lm_head.weight
    cur = {}

    def hook(mod, args, kwargs):
        if "mk" in cur: kwargs["attention_mask"] = cur["mk"]
        return args, kwargs
    for l in m.model.layers: l.register_forward_pre_hook(hook, with_kwargs=True)
    rng = np.random.default_rng(0)
    for name, nseg, nev in (("pairlogs_long2", 20, 360), ("valmix", 12, 360), ("enwik8_long2", 6, 360)):
        A = np.load(Path(__file__).resolve().parents[3] / "data/agent_logs/results/spec" / "out2" / f"arrays_{name}.npz")
        tk, seglen = A["tok"], A["seglen"]; starts = np.concatenate([[0], np.cumsum(seglen)])
        p_top1, p_ok = A["pilot_top1"], A["pilot"][:, 1] > 0.5
        t0 = time.time(); ng_pred, ng_ord, ng_src = ngram(tk, seglen); log(name, "ngram", round(time.time() - t0, 1))
        seg_of = np.repeat(np.arange(len(seglen)), seglen)
        full = np.nonzero(seglen >= 4096)[0]
        pick = full[np.linspace(0, len(full) - 1, min(nseg, len(full))).astype(int)]
        ev = {k: [] for k in ("kind", "g", "ord", "pred", "conf", "truth", "inp", "ctrl_agree")}
        for s in pick:
            b0, n = int(starts[s]), int(seglen[s]); seg = tk[b0:b0 + n]
            loc = np.arange(16, n - M - 1)
            miss_ng = loc[(ng_ord[b0 + loc] > 0) & (ng_pred[b0 + loc] != seg[loc])]
            miss_p = loc[~p_ok[b0 + loc]]
            ctrl = rng.choice(loc, 24, replace=False)
            evs = [(0, g) for g in rng.choice(miss_ng, min(nev, len(miss_ng)), replace=False)] + \
                  [(1, g) for g in rng.choice(miss_p, min(nev // 3, len(miss_p)), replace=False)] + [(2, g) for g in ctrl]
            B = len(evs); L = n + 1; T = L + B * M
            ids = torch.full((1, T), eos, dtype=torch.long, device=dev); ids[0, 1:L] = torch.from_numpy(seg).to(dev)
            pos = torch.zeros(1, T, dtype=torch.long, device=dev); pos[0, :L] = torch.arange(L, device=dev)
            vis = torch.zeros(T, dtype=torch.long, device=dev)  # prefix inputs visible to each row: indices < vis
            br = torch.full((T,), -1, dtype=torch.long, device=dev)
            inp = np.zeros((B, M), np.int64)
            for b, (kind, g) in enumerate(evs):
                if kind == 0:   # n-gram miss: wrong token, then the copy's continuation
                    sr = int(ng_src[b0 + g]); end = int(starts[seg_of[sr] + 1])
                    c = tk[sr:min(sr + M, end)]
                    c = np.concatenate([c, np.full(M - len(c), c[-1])])
                elif kind == 1:  # the model's own wrong top-1, then the true continuation (one wrong token only)
                    c = np.concatenate([[p_top1[b0 + g]], seg[g + 1:g + M]])
                else:            # control: true tokens
                    c = seg[g:g + M]
                inp[b] = c
                o = L + b * M
                ids[0, o:o + M] = torch.from_numpy(c).to(dev); pos[0, o:o + M] = torch.arange(g + 1, g + 1 + M, device=dev)
                vis[o:o + M] = g + 1; br[o:o + M] = b
            ar = torch.arange(T, device=dev)
            vis[:L] = ar[:L] + 1
            keep = (ar[None, :] < vis[:, None]) & (ar[None, :] < L)             # prefix part
            keep |= (br[:, None] == br[None, :]) & (br[:, None] >= 0) & (ar[None, :] <= ar[:, None])  # own branch, causal
            cur["mk"] = torch.zeros(T, T, device=dev, dtype=torch.bfloat16).masked_fill(~keep, float("-inf"))[None, None]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                h = m.model(input_ids=ids, position_ids=pos).last_hidden_state[0, L:]
                lp = F.log_softmax((h.to(W.dtype) @ W.T).float(), -1)
                top = lp.max(-1)
            pred = top.indices.view(B, M).cpu().numpy(); conf = top.values.exp().view(B, M).cpu().numpy()
            for b, (kind, g) in enumerate(evs):
                truth = seg[g + 1:g + 1 + M]
                ev["kind"].append(kind); ev["g"].append(b0 + g); ev["ord"].append(int(ng_ord[b0 + g])); ev["pred"].append(pred[b])
                ev["conf"].append(conf[b]); ev["truth"].append(truth); ev["inp"].append(inp[b])
                ev["ctrl_agree"].append(np.mean(pred[b] == p_top1[b0 + g + 1:b0 + g + 1 + M]) if kind == 2 else np.nan)
            del cur["mk"]
        out = {k: np.array(v) for k, v in ev.items()}
        # n-gram re-draft at the same targets (teacher-forced, knows the true token g)
        g = out["g"]; idx = g[:, None] + 1 + np.arange(M)[None, :]
        out["ng_pred"], out["ng_ord"] = ng_pred[idx], ng_ord[idx]
        P.OUT.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(P.OUT / f"jacobi_{name}.npz", **out)
        k0 = out["kind"] == 0
        log(name, "events", len(g), "ctrl agree", np.nanmean(out["ctrl_agree"]),
            "jacobi acc by depth (ngram-miss)", np.round((out["pred"][k0] == out["truth"][k0]).mean(0), 3),
            "ngram redraft acc", np.round((out["ng_pred"][k0] == out["truth"][k0]).mean(0), 3))


if __name__ == "__main__":
    main()
