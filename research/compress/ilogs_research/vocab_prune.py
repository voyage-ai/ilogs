"""A pruned Qwen3 vocabulary (v13 co-design): drop BPE tokens that are rare in every domain the coder serves, keep every
token any kept token is built from, renumber the rest contiguously.

Policy "p1" (user-approved 2026-12-08): from data/benchmarks/token_usage.py's counts (~10B sampled tokens of the fine-tuning
mix, tokenizer-only log sources and the benchmarks), prune a non-ASCII token if its rate is at most 0.1 per million in each of
agent logs, code (incl. structured) and English web (FineWeb-Edu + enwik8) and it never occurs in a benchmark part; prune an
ASCII token only if it never occurs at all. Bytes (ids 0-255) and special tokens always stay, so every text still tokenizes
(a pruned string falls back to the merges of its pieces) and decoding stays lossless.

build(policy, out_dir): writes tokenizer.json / tokenizer_config.json (new ids), keep.npy (old id of each new id) to out_dir.
remap_model(src, dst, keep): a float checkpoint with embedding / head rows cut to keep and config vocab_size updated.
"""
import json, os, shutil
from pathlib import Path

import numpy as np

COUNTS = "/data20/chandan.singh/runs/vocab_prune/counts.npz"
NBPE = 151643


def _byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def keep_ids(tok_json, policy="p1", thr=0.1, extra_specials=()):
    """Sorted old ids (BPE tokens and specials) to keep."""
    Z = np.load(COUNTS)
    doms, C = list(Z["domains"]), Z["counts"]
    groups = {"logs": ["agent", "agent_tokonly", "pairlogs_corpus", "bench_pairlogs", "bench_loghub", "bench_mongo"],
              "code": ["code", "structured", "bench_code"], "web": ["fineweb", "bench_enwik8"]}
    rates = [C[[doms.index(d) for d in ds]].sum(0) / C[[doms.index(d) for d in ds]].sum() * 1e6 for ds in groups.values()]
    core = np.maximum.reduce(rates)
    bench = C[[i for i, d in enumerate(doms) if d.startswith("bench_")]].sum(0)
    total = C[[i for i, d in enumerate(doms) if d != "multilingual"]].sum(0)
    m = tok_json["model"]
    vocab, merges = m["vocab"], m["merges"]
    bd = _byte_decoder()
    id2s = {v: k for k, v in vocab.items()}
    ascii_ = np.zeros(NBPE, bool)
    for i, s in id2s.items():
        ascii_[i] = all(bd[c] < 128 for c in s)
    assert policy == "p1"
    cand = {i for i in range(256, NBPE) if (not ascii_[i] and core[i] <= thr and bench[i] == 0) or (ascii_[i] and total[i] == 0)}
    parts = {}
    for mm in merges:
        a, b = mm.split(" ") if isinstance(mm, str) else mm
        parts[vocab[a + b]] = (vocab[a], vocab[b])
    keep = set(range(NBPE)) - cand
    stack = list(keep)
    while stack:
        for q in parts.get(stack.pop(), ()):
            if q not in keep:
                keep.add(q); stack.append(q)
    specials = sorted({a["id"] for a in tok_json["added_tokens"]} | set(extra_specials))
    return np.array(sorted(keep) + sorted(specials), dtype=np.int64)


def build(src_model, out_dir, policy="p1"):
    tj = json.load(open(Path(src_model) / "tokenizer.json"))
    tc = json.load(open(Path(src_model) / "tokenizer_config.json"))
    keep = keep_ids(tj, policy, extra_specials=[int(k) for k in tc.get("added_tokens_decoder", {})])
    old2new = {int(o): n for n, o in enumerate(keep)}
    m = tj["model"]
    id2s = {v: k for k, v in m["vocab"].items()}
    m["vocab"] = {id2s[o]: old2new[o] for o in keep if o < NBPE}
    kept_strs = set(m["vocab"])
    new_merges = []
    for mm in m["merges"]:
        a, b = mm.split(" ") if isinstance(mm, str) else mm
        if a + b in kept_strs:
            assert a in kept_strs and b in kept_strs
            new_merges.append(mm)
    m["merges"] = new_merges
    for a in tj["added_tokens"]:
        a["id"] = old2new[a["id"]]
    os.makedirs(out_dir, exist_ok=True)
    json.dump(tj, open(Path(out_dir) / "tokenizer.json", "w"), ensure_ascii=False)
    if "added_tokens_decoder" in tc:
        tc["added_tokens_decoder"] = {str(old2new[int(k)]): v for k, v in tc["added_tokens_decoder"].items()}
    json.dump(tc, open(Path(out_dir) / "tokenizer_config.json", "w"), indent=1, ensure_ascii=False)
    np.save(Path(out_dir) / "keep.npy", keep)
    return keep


def remap_model(src, dst, keep):
    """Copy a float checkpoint dir with embedding (and untied head) rows = keep, vocab_size = len(keep) padded to 64."""
    import torch
    from safetensors.torch import load_file, save_file
    os.makedirs(dst, exist_ok=True)
    sd = load_file(str(Path(src) / "model.safetensors"))
    k = torch.from_numpy(keep)
    V = (len(keep) + 63) // 64 * 64
    for name in list(sd):
        if name.endswith("embed_tokens.weight") or name == "lm_head.weight":
            w = sd[name][k]
            sd[name] = torch.cat([w, w.new_zeros(V - len(keep), w.shape[1])]).contiguous()
    save_file(sd, str(Path(dst) / "model.safetensors"), metadata={"format": "pt"})
    cfg = json.load(open(Path(src) / "config.json"))
    cfg["vocab_size"] = V
    o2n = {int(o): n for n, o in enumerate(keep)}
    for k in ("bos_token_id", "eos_token_id", "pad_token_id"):  # special ids move with the renumbering
        if isinstance(cfg.get(k), int) and cfg[k] in o2n:
            cfg[k] = o2n[cfg[k]]
    cfg["ilogs_vocab_keep"] = "keep.npy (old Qwen3 id of each new id)"
    json.dump(cfg, open(Path(dst) / "config.json", "w"), indent=1)
    for f in os.listdir(src):
        if f not in ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                     "special_tokens_map.json", "added_tokens.json") and not f.startswith("model") and os.path.isfile(Path(src) / f):
            shutil.copy(Path(src) / f, Path(dst) / f)
    np.save(Path(dst) / "keep.npy", keep)
    tok_dir = Path(dst)  # the pruned tokenizer files (tokenizer.json, tokenizer_config.json) are written by build(src, dst)
    if not (tok_dir / "tokenizer.json").exists():
        build(src, dst)
