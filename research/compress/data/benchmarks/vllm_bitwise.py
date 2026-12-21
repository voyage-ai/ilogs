"""Does vLLM give bitwise-identical next-token logprobs for prefill (one forward over the whole text) and decode (one token
at a time)? Parallel zip needs exactly this: zip scores the whole text in one prefill, unzip decodes token by token.

Run inside the vLLM 0.31 container (slurm_scripts/il01_vllm_bitwise.sbatch), one engine config per process:
  python data/benchmarks/vllm_bitwise.py --model PATH --name qwen3-0.6b --config bi [--chunk 256] --out DIR
--config bi sets VLLM_BATCH_INVARIANT=1 before vLLM is imported; --config default leaves it off. --chunk N caps
max_num_batched_tokens so long prefills are split into chunks of N tokens (chunked prefill). Prefix caching is off.

Tests, all with greedy decoding and the top-20 logprobs per position (any logit difference changes the normalizer and
so every logprob, so equal top-20 logprobs is strong evidence the rows are bitwise equal):
  decode_vs_prefill: for each of the 4 Loghub sample files, prompt = first 256 tokens, decode 128 tokens (all 4 prompts in one
    batch), then rescore prompt + generated tokens in one prefill (prompt_logprobs) and compare each generated position.
  batch: the same decode with each prompt alone, compared with the batched decode.
  rescore: one prefill over the first 2,000 tokens of each file; its logprobs are saved so runs with different --chunk
    and --config can be compared afterwards (compare mode).
Also records prefill time (tokens/s) and decode time per token, the zip / unzip cost model of parallel zip.
Compare: python data/benchmarks/vllm_bitwise.py --compare DIR [--rescore-dir RDIR]  (prints and writes DIR/summary.json)
"""
import argparse, json, os, sys, time
from pathlib import Path

FILES = ["Apache_2k.log", "HDFS_2k.log", "Linux_2k.log", "OpenSSH_2k.log"]
DATA = Path(__file__).resolve().parents[1] / "sample_texts"
K, PROMPT, GEN, RESCORE = 20, 256, 128, 2000


def lp_dict(d):
    return {int(t): float(v.logprob) for t, v in d.items()}


def cmp(a, b):
    """a, b: dicts token -> logprob. Returns (bitwise equal on common tokens and same top set, max abs diff)."""
    common = set(a) & set(b)
    diff = max((abs(a[t] - b[t]) for t in common), default=float("inf"))
    return (set(a) == set(b) and diff == 0.0), diff


def run(a):
    if a.config == "bi":
        os.environ["VLLM_BATCH_INVARIANT"] = "1"
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    PROMPT = a.prompt
    kw = dict(model=a.model, enable_prefix_caching=False, max_model_len=4096, gpu_memory_utilization=0.6, seed=0,
              max_logprobs=K + 1, max_num_batched_tokens=a.budget or a.chunk or 8192)
    if a.chunk:
        kw.update(enable_chunked_prefill=True)
    t0 = time.time()
    llm = LLM(**kw)
    load_s = time.time() - t0
    tok = llm.get_tokenizer()
    texts = [(DATA / f).read_text(errors="ignore") for f in FILES]
    ids = [tok.encode(t, add_special_tokens=False) for t in texts]
    greedy = SamplingParams(temperature=0.0, max_tokens=GEN, logprobs=K, ignore_eos=True)
    score = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=K)

    # decode (batched), then each prompt alone
    plen = [min(PROMPT, len(x)) for x in ids]  # guard for samples shorter than the prompt
    prompts = [TokensPrompt(prompt_token_ids=x[:n]) for x, n in zip(ids, plen)]
    llm.generate(prompts[:1], SamplingParams(max_tokens=8))  # warm-up
    t = time.time(); outs = llm.generate(prompts, greedy, use_tqdm=False); dec_s = time.time() - t
    gens = [o.outputs[0] for o in outs]
    alone = [llm.generate([p], greedy, use_tqdm=False)[0].outputs[0] for p in prompts]
    # one-at-a-time decode timing (latency per token, batch 1)
    t = time.time(); llm.generate(prompts[:1], greedy, use_tqdm=False); dec1_s = time.time() - t

    # rescore prompt + generated in one prefill
    full = [TokensPrompt(prompt_token_ids=x[:n] + list(g.token_ids)) for x, n, g in zip(ids, plen, gens)]
    resc = llm.generate(full, score, use_tqdm=False)
    resc1 = [llm.generate([p], score, use_tqdm=False)[0] for p in full]  # each sequence prefilled alone
    res = {"decode_vs_prefill": [], "decode_vs_prefill_alone": [], "prefill_alone_vs_batched": [], "batch": []}
    for f, g, al, r, r1, P0 in zip(FILES, gens, alone, resc, resc1, plen):
        n = len(g.token_ids)
        for key, other in (("decode_vs_prefill", r), ("decode_vs_prefill_alone", r1)):
            eq, worst = 0, 0.0
            for j in range(n):
                ok, d = cmp(lp_dict(g.logprobs[j]), lp_dict(other.prompt_logprobs[P0 + j]))
                eq += ok; worst = max(worst, d)
            res[key].append(dict(file=f, prompt_len=P0, positions=n, bitwise_equal=eq, max_abs_diff=worst))
        eq, worst, m = 0, 0.0, 0
        for x, y in zip(r.prompt_logprobs, r1.prompt_logprobs):
            if x is None:
                continue
            ok, d = cmp(lp_dict(x), lp_dict(y)); eq += ok; worst = max(worst, d); m += 1
        res["prefill_alone_vs_batched"].append(dict(file=f, positions=m, bitwise_equal=eq, max_abs_diff=worst))
        same_tokens = list(al.token_ids) == list(g.token_ids)
        beq = sum(cmp(lp_dict(x), lp_dict(y))[0] for x, y in zip(al.logprobs, g.logprobs))
        res["batch"].append(dict(file=f, same_tokens=same_tokens, bitwise_equal=beq, positions=len(al.logprobs)))

    # long rescore (prefill timing and cross-config comparison)
    long = [TokensPrompt(prompt_token_ids=x[:RESCORE]) for x in ids]
    t = time.time(); lo = llm.generate(long, score, use_tqdm=False); pre_s = time.time() - t
    n_pre = sum(len(x[:RESCORE]) for x in ids)
    rescore = {f: [lp_dict(d) if d else None for d in o.prompt_logprobs] for f, o in zip(FILES, lo)}

    import torch, vllm
    out = dict(model=a.model, name=a.name, config=a.config, chunk=a.chunk, budget=kw["max_num_batched_tokens"], prompt_len=PROMPT, vllm=vllm.__version__,
               gpu=torch.cuda.get_device_name(0), load_s=load_s,
               timing=dict(prefill_tokens=n_pre, prefill_s=pre_s, prefill_tok_per_s=n_pre / pre_s,
                           decode_batch5_s=dec_s, decode_batch5_tok_per_s=5 * GEN / dec_s,
                           decode_batch1_s=dec1_s, decode_batch1_ms_per_tok=1e3 * dec1_s / GEN),
               **res)
    d = Path(a.out); d.mkdir(parents=True, exist_ok=True)
    tag = f"{a.name}_{a.config}" + (f"_chunk{a.chunk}" if a.chunk else "") + (f"_budget{a.budget}" if a.budget else "") + \
        (f"_p{PROMPT}" if PROMPT != 256 else "")
    (d / f"{tag}.json").write_text(json.dumps(out, indent=1))
    rd = Path(a.rescore_dir or a.out); rd.mkdir(parents=True, exist_ok=True)
    (rd / f"{tag}_rescore.json").write_text(json.dumps(rescore))  # a few MB: keep out of the repo
    print(json.dumps({k: v for k, v in out.items() if k != "batch"}, indent=1), flush=True)


def compare(d, rescore_dir=None):
    d = Path(d)
    runs = {p.stem: json.loads(p.read_text()) for p in sorted(d.glob("*.json")) if not p.stem.endswith("_rescore") and p.stem != "summary"}
    summary = {"runs": {}, "rescore_pairs": []}
    for tag, r in runs.items():
        dvp = r["decode_vs_prefill"]
        summary["runs"][tag] = dict(
            decode_vs_prefill_equal=f'{sum(x["bitwise_equal"] for x in dvp)}/{sum(x["positions"] for x in dvp)}',
            **{k + "_equal": f'{sum(x["bitwise_equal"] for x in r[k])}/{sum(x["positions"] for x in r[k])}'
               for k in ("decode_vs_prefill_alone", "prefill_alone_vs_batched") if k in r},
            max_abs_diff=max(x["max_abs_diff"] for x in dvp),
            batch_equal=f'{sum(x["bitwise_equal"] for x in r["batch"])}/{sum(x["positions"] for x in r["batch"])}',
            **r["timing"])
    resc = {p.stem[:-len("_rescore")]: json.loads(p.read_text()) for p in Path(rescore_dir or d).glob("*_rescore.json")}
    tags = sorted(resc)
    for i, x in enumerate(tags):
        for y in tags[i + 1:]:
            if x.split("_")[0] != y.split("_")[0] or ("_p" in x) != ("_p" in y):
                continue  # same model only
            eq = tot = 0; worst = 0.0
            for f in FILES:
                for a, b in zip(resc[x][f], resc[y][f]):
                    if a is None or b is None:
                        continue
                    ok, df = cmp(a, b); eq += ok; tot += 1; worst = max(worst, df)
            summary["rescore_pairs"].append(dict(a=x, b=y, bitwise_equal=f"{eq}/{tot}", max_abs_diff=worst))
    (d / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model"); ap.add_argument("--name"); ap.add_argument("--config", choices=["bi", "default"], default="bi")
    ap.add_argument("--chunk", type=int, default=0); ap.add_argument("--out"); ap.add_argument("--compare")
    ap.add_argument("--prompt", type=int, default=PROMPT, help="prompt tokens before the decoded ones")
    ap.add_argument("--budget", type=int, default=0, help="max_num_batched_tokens without forcing chunked prefill")
    ap.add_argument("--rescore-dir", help="where the per-position rescore logprobs go (default: --out)")
    a = ap.parse_args()
    compare(a.compare, a.rescore_dir) if a.compare else run(a)
