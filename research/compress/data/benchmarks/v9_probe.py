"""v9 probes on ilogs-lm-0.02 (report 01b Sec. 10): ratio cost of smaller KV caches and the gain of a per-input vocabulary.

Teacher-forced bits per token (HF transformers, bf16 weights, sdpa) on the first segments of the 1 MB benchmark inputs
(minified, tokenized as the coder does, no dedup/hoist), so numbers are relative: the change against the FP8 KV cache of v8.
KV modes quantize K after RoPE and V after v_proj, as the engine's cache holds them:
  bf16 (no rounding), fp8 (e4m3 cast, as v8), intB_gG (symmetric B-bit integers, one fp16 scale per G values of a head).
Vocabulary: per input, the distinct tokens it uses; the gain of coding over that set = mean -log2(sum of p over the set).
Writes data/benchmarks/results/v9_probe/<part>.json.
    python data/benchmarks/v9_probe.py [--seg 2048 8192] [--tokens 65536]
"""
import argparse, json, math, sys, time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
from long_bench import inputs  # noqa: E402
from ilogs_research.minify import minify_exact  # noqa: E402

START = 151643
MODE = [None]


def quant(x, mode):
    if mode in (None, "bf16"):
        return x
    if mode == "fp8":
        return x.to(torch.float8_e4m3fn).to(x.dtype)
    b, g = mode[3:].split("_g")
    b, g = int(b), int(g)
    q = 2 ** (b - 1) - 1
    sh = x.shape
    y = x.float().reshape(*sh[:-1], sh[-1] // g, g)
    s = (y.abs().amax(-1, keepdim=True) / q).clamp_min(1e-8).half().float()
    return (torch.round(y / s).clamp(-q, q) * s).reshape(sh).to(x.dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data20/chandan.singh/models/ilogs-lm-0.02")
    ap.add_argument("--seg", type=int, nargs="+", default=[2048, 8192])
    ap.add_argument("--tokens", type=int, default=65536, help="tokens per part and segment length")
    ap.add_argument("--modes", nargs="+", default=["bf16", "fp8", "int8_g128", "int6_g32", "int4_g32", "int4_g128",
                                                       "k8v4_g32", "k4v8_g32"])
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers.models.qwen3.modeling_qwen3 as mq
    tok = AutoTokenizer.from_pretrained(a.model)
    lm = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    rope = mq.apply_rotary_pos_emb

    def kq(m):  # mode for K
        return None if m is None else ("int" + m[1] + "_g" + m.split("_g")[1]) if m.startswith("k") else m

    def vq(m):
        return None if m is None else ("int" + m[3] + "_g" + m.split("_g")[1]) if m.startswith("k") else m

    def rope_q(q, k, cos, sin, *args, **kw):
        q, k = rope(q, k, cos, sin, *args, **kw)
        return q, quant(k, kq(MODE[0]))
    mq.apply_rotary_pos_emb = rope_q
    for layer in lm.model.layers:  # V: per head of 128 values
        layer.self_attn.v_proj.register_forward_hook(lambda mod, i, o: quant(o, vq(MODE[0])))
    out = ROOT / "data/benchmarks/results/v9_probe"; out.mkdir(parents=True, exist_ok=True)
    for part in ("pairlogs", "enwik8"):
        res = dict(part=part, model=Path(a.model).name, modes=a.modes, seg={}, vocab={})
        ids = {}
        for k, raw in inputs(part, "1m").items():
            ids[k] = tok(minify_exact(raw)[0].decode("utf-8"), add_special_tokens=False)["input_ids"]
        union = set().union(*map(set, ids.values()))
        res["vocab"]["distinct_per_input"] = {k: len(set(v)) for k, v in ids.items()}
        res["vocab"]["tokens_per_input"] = {k: len(v) for k, v in ids.items()}
        res["vocab"]["distinct_union"] = len(union)
        for S in a.seg:
            segs = []  # (input, tokens) round-robin over inputs until --tokens
            pos = {k: 0 for k in ids}
            while sum(len(s) - 1 for _, s in segs) < a.tokens:
                for k in ids:
                    if pos[k] + S <= len(ids[k]):
                        segs.append((k, [START] + ids[k][pos[k]:pos[k] + S])); pos[k] += S
            r = {}
            t0 = time.time()
            for m in a.modes:
                MODE[0] = m
                nll = n = 0.0; gain = 0.0
                for k, s in segs:
                    x = torch.tensor([s], device="cuda")
                    with torch.no_grad():
                        lg = lm(x).logits[0, :-1].float()
                    lp = F.log_softmax(lg, -1)
                    y = x[0, 1:]
                    nll += float(-lp.gather(1, y[:, None]).sum()); n += len(y)
                    if m == "fp8":  # vocabulary gain under v8's cache
                        keep = torch.tensor(sorted(set(ids[k])), device="cuda")
                        gain += float(-torch.logsumexp(lp[:, keep], -1).sum())
                    del lg, lp
                r[m] = dict(bits_per_token=nll / n / math.log(2), tokens=int(n))
                if m == "fp8":
                    res["vocab"].setdefault("bits_saved_per_token", {})[S] = gain / n / math.log(2)
                print(part, S, m, round(r[m]["bits_per_token"], 5), flush=True)
            res["seg"][S] = dict(segments=len(segs), results=r, seconds=time.time() - t0)
        (out / f"{part}.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res["vocab"]), flush=True)


if __name__ == "__main__":
    main()
