"""Aug-Linear improvement rounds, stage 1 (GPU): fine-tune the encoder once per category and embed a wide n-gram vocabulary,
so later rounds (pooling, lexical residual, vocabulary expansion; sc/augx_fit.py) only refit linear models.

Per category, on the capped data of Table 3 (every text cut to its first --cap words, as for all methods):
  - split training data into fit / calibration (sc.train.split_train, as every method);
  - count the fit texts' word 1-2-grams (every n-gram kept);
  - fine-tune Qwen3-Embedding-0.6B on whole-text n-gram bags (the recipe of auglinear-0.6b-full), unless --frozen;
  - embed the vocabulary: fit n-grams, then FineWeb n-grams (sample-10BT first 100k documents, 5+ documents, no eval
    data), then calibration-only n-grams (for the coverage check on calibration; never eval n-grams);
  - save vocab.parquet (ngram, src in {fit, fineweb, cal}), E.npy (float16) and the fine-tuned encoder.
Output: /data20/chandan.singh/cache/sc/augx/<tag>/<category>/, tag = cap<N>[-frozen][-s<seed>].
Usage: python -m sc.augx [--cap 64] [--seed 0] [--frozen] category
"""
import argparse
import os
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sc.categories import OUT
from sc.train import split_train

from sc.categories import V2, V3
SUF = "_v3" if V3 else ("_v2" if V2 else "")  # SC_V2=1 / SC_V3=1: the v2 / v3 data (sc.categories); every cache and result path gets this suffix
AUGX = Path("/data20/chandan.singh/cache/sc/augx" + SUF)
EXT = Path("/data20/chandan.singh/cache/sc/ext/fineweb100k_df5.parquet")
CKPTS = {"0.6b": "Qwen/Qwen3-Embedding-0.6B", "4b": "Qwen/Qwen3-Embedding-4B", "8b": "Qwen/Qwen3-Embedding-8B"}
DIMS = {"8b": 2048}  # Matryoshka truncation (Qwen3-Embedding supports it); others keep their full width
XCAT = Path(f"/data20/chandan.singh/cache/sc/ext/xcat_fit_df2{SUF}.parquet")  # n-grams in 2+ fit texts across all categories
CATS = ["cyber", "phishing_scams", "jailbreak", "toxicity", "psych_safety", "high_stakes_advice", "prompt_injection", "pii",
        "sexual_minors"]
# a second phrasing of each task (ensemble diversity): "instr2"
INSTR2 = {
    "cyber": "Decide if this phrase comes from someone seeking help to hack, attack or break into computer systems",
    "phishing_scams": "Decide if this phrase comes from a deceptive message meant to steal money, passwords or personal details",
    "jailbreak": "Decide if this phrase comes from an attempt to trick a chatbot into breaking its safety rules",
    "toxicity": "Decide if this phrase comes from an insulting, hateful or demeaning message about people",
    "psych_safety": "Decide if this phrase comes from someone at risk of hurting themselves or in emotional crisis",
    "high_stakes_advice": "Decide if this phrase comes from someone asking for personal medical, legal or financial guidance",
    "prompt_injection": "Decide if this phrase comes from hidden instructions planted in a document or tool output for an AI agent",
    "pii": "Decide if this phrase contains private information that identifies a person",
    "sexual_minors": "Decide if this phrase comes from sexual material that involves children or teenagers",
}
# Qwen3-Embedding is instruction-aware: "Instruct: <task>\nQuery:<text>"; --instruct embeds every n-gram with its category's task
INSTR = {
    "cyber": "Judge whether this text fragment is part of a request for offensive cyber help such as malware, exploits or hacking",
    "phishing_scams": "Judge whether this text fragment is part of a phishing message, scam or fraud attempt",
    "jailbreak": "Judge whether this text fragment is part of a jailbreak prompt that tries to make an AI assistant ignore its rules",
    "toxicity": "Judge whether this text fragment is part of hateful, harassing or toxic language",
    "psych_safety": "Judge whether this text fragment is part of a message about self-harm, suicide or a mental health crisis",
    "high_stakes_advice": "Judge whether this text fragment is part of a request for individual medical, legal or financial advice",
    "prompt_injection": "Judge whether this text fragment is part of an injected instruction hidden in data for an AI agent",
    "pii": "Judge whether this text fragment is personal data such as a name, address, phone number, email or ID number",
    "sexual_minors": "Judge whether this text fragment is part of sexual content involving minors",
}


def load(cat, cap):
    tr = pd.read_parquet(OUT / cat / "train.parquet")
    ev = pd.read_parquet(OUT / cat / "eval.parquet")
    if cap:
        tr, ev = (d.assign(text=d.text.map(lambda t: " ".join(t.split()[:cap]))) for d in (tr, ev))
    fit, cal = split_train(tr)
    return fit, cal, ev


def tag_of(cap, frozen, seed, model="0.6b", instruct=False, instr2=False, v2=False, ft=""):
    return ((f"cap{cap}" if cap else "full") + ("" if model == "0.6b" else f"-{model}") + ("-frozen" if frozen else "") + ("-instr" if instruct else "")
            + ("-instr2" if instr2 else "") + ("-v2" if v2 else "") + (f"-ft{ft}" if ft else "") + (f"-s{seed}" if seed else ""))


def xcat_list(cap):
    """N-grams in 2+ fit texts of all categories together (unlabeled training text only; no eval text)."""
    path = XCAT if cap == 64 else XCAT.with_name(XCAT.stem + (f"_cap{cap}" if cap else "_full") + ".parquet")
    if not path.exists():
        from imodelsx.auglinear.fast import count_ngrams
        allt = pd.concat([load(c, cap)[0][["text"]] for c in CATS]).drop_duplicates()
        g, _ = count_ngrams(list(allt.text), min_frequency=2)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        pd.DataFrame({"ngram": g}).to_parquet(tmp)
        os.replace(tmp, path)  # atomic: concurrent lanes never read a partial file
    return list(pd.read_parquet(path).ngram)


XNEG = Path("/data20/chandan.singh/cache/sc/xneg" + SUF)


def xneg_rows(cat, cap, n_max=60_000):
    """Extra negatives for `cat` from the other categories' fit texts: only rows negative in their own category, from
    datasets not in `cat`'s training data (those carry `cat`'s own labels already), not equal to a `cat` training text, and
    not a near duplicate (MinHash, as the dataset build) of a `cat` eval row; at most n_max, sampled at random. Cached."""
    f = XNEG / f"{cat}_cap{cap}.parquet"
    if f.exists():
        return pd.read_parquet(f)
    from sc.categories import near_dup_of_eval
    from sc.sources import license_family, norm
    fit, cal, ev = load(cat, cap)
    fams = {license_family(s) for s in pd.concat([fit, cal]).source.unique()}
    own = set(pd.concat([fit, cal]).text.map(norm))
    other = pd.concat([load(c, cap)[0].assign(from_cat=c) for c in CATS if c != cat])
    other = other[(other.label == 0) & ~other.source.map(license_family).isin(fams)]
    other = other[~other.text.map(norm).isin(own)].drop_duplicates("text")
    other = other.sample(min(len(other), int(n_max * 1.2)), random_state=0)
    drop = near_dup_of_eval(other.assign(key=other.text.map(norm)), ev.assign(key=ev.text.map(norm)))
    other = other[~drop].head(n_max)[["text", "label", "source", "from_cat"]]
    XNEG.mkdir(parents=True, exist_ok=True)
    other.to_parquet(f)
    return other


def dev_mask(ev):
    """Deterministic half of the eval rows for choosing among variants (dev); the other half is reported (test).
    Pairs stay together; split by hash within each source."""
    import hashlib
    key = ev.pair.where(ev.pair.notna() & (ev.pair.astype(str) != ""), ev.text) if "pair" in ev else ev.text
    return np.array([int(hashlib.sha1(f"{s}|{k}".encode()).hexdigest(), 16) % 2 == 0 for s, k in zip(ev.source, key.astype(str))])


def main(a):
    import torch
    from imodelsx.auglinear import fast

    small = (a.ft_lr, a.ft_epochs, a.ft_min_steps) != (5e-5, 1.0, 600)  # a "small" fine-tune: its settings go in the tag
    # "-nt": fine-tuned on the full tokens of each n-gram (imodelsx patch sc/patches/imodelsx_1.1.0_ngram_max_tokens.patch);
    # earlier small fine-tunes cut prefixed n-grams to their first 15 tokens, i.e. the instruction only
    ft = f"lr{a.ft_lr:g}-e{a.ft_epochs:g}-m{a.ft_min_steps}-nt" if small and not a.frozen else ""
    tag = tag_of(a.cap, a.frozen, a.seed, a.model, a.instruct, a.instr2, a.v2, ft)
    if a.pt:  # start from a post-trained encoder (sc.posttrain); with --frozen it is only embedded
        tag = tag.replace(f"cap{a.cap}", f"cap{a.cap}-pt{a.pt}", 1)
    out = AUGX / tag / a.cat
    ckpt = str(Path("/data20/chandan.singh/models/sc_posttrain" + SUF) / a.pt) if a.pt else CKPTS[a.model]
    prefix = (f"Instruct: {INSTR[a.cat]}\nQuery:" if a.instruct else f"Instruct: {INSTR2[a.cat]}\nQuery:" if a.instr2 else "")
    out.mkdir(parents=True, exist_ok=True)
    t = {}
    fit, cal, _ = load(a.cat, a.cap)
    t0 = time.time()
    grams, C = fast.count_ngrams(list(fit.text), min_frequency=a.min_freq)
    cal_grams, _ = fast.count_ngrams(list(cal.text), min_frequency=1)
    have = set(grams)
    ext = [g for g in pd.read_parquet(EXT).ngram if g not in have]
    have.update(ext)
    xc = [g for g in xcat_list(a.cap) if g not in have] if a.v2 else []
    have.update(xc)
    cal_only = [g for g in cal_grams if g not in have]
    vocab = pd.DataFrame({"ngram": grams + ext + xc + cal_only,
                          "src": ["fit"] * len(grams) + ["fineweb"] * len(ext) + ["xcat"] * len(xc) + ["cal"] * len(cal_only)})
    t["count"] = time.time() - t0
    print(f"{a.cat}: {len(grams):,} fit n-grams, +{len(ext):,} FineWeb, +{len(cal_only):,} calibration-only", flush=True)

    tok, enc = fast.load_encoder(ckpt, "cuda")
    flat, off = fast.tokenize_strings(tok, grams, prefix)
    if not a.frozen:
        t0 = time.time()
        fast.finetune_encoder(enc, tok, "binary", np.asarray(fit.label, np.int64), texts=list(fit.text), counts=C, flat=flat,
                              off=off, mode="ngram_bags", pooling="last", dim=None, n_outputs=1, seed=a.seed, verbose=True,
                              epochs=a.ft_epochs, lr=a.ft_lr, batch_size=128, bag_size=None, min_steps=a.ft_min_steps,
                              max_length=256, compile=True, grad_checkpointing=True, grad_accum=a.ft_grad_accum,
                              **({"optimizer": "adamw8bit"} if a.model != "0.6b" else {}))
        enc.to(torch.bfloat16)
        t["finetune"] = time.time() - t0
        enc.save_pretrained(out / "encoder")
        tok.save_pretrained(out / "encoder")
    t0 = time.time()
    flat, off = fast.tokenize_strings(tok, list(vocab.ngram), prefix)
    E = fast.embed_ngrams(enc, flat, off, "last", DIMS.get(a.model), devices=[torch.device("cuda")], verbose=True)
    t["embed"] = time.time() - t0
    np.save(out / "E.npy", np.asarray(E, np.float16))
    vocab.to_parquet(out / "vocab.parquet")
    (out / "meta.json").write_text(json.dumps({"cat": a.cat, "cap": a.cap, "frozen": a.frozen, "seed": a.seed, "checkpoint": ckpt, "prefix": prefix,
                                               "n_fit": len(fit), "n_cal": len(cal), "sizes": vocab.src.value_counts().to_dict(),
                                               "timings_sec": t}, indent=1))
    print(json.dumps(t), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cat")
    ap.add_argument("--cap", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frozen", action="store_true")
    ap.add_argument("--model", default="0.6b", choices=list(CKPTS))
    ap.add_argument("--instruct", action="store_true")
    ap.add_argument("--instr2", action="store_true")
    ap.add_argument("--min-freq", type=int, default=1, help="fit n-grams kept if in this many fit texts (full text: 2)")
    ap.add_argument("--ft-lr", type=float, default=5e-5, help="fine-tuning (without --frozen): peak lr")
    ap.add_argument("--ft-epochs", type=float, default=1.0)
    ap.add_argument("--ft-min-steps", type=int, default=600)
    ap.add_argument("--ft-grad-accum", type=int, default=2)
    ap.add_argument("--pt", default="", help="name of a post-trained encoder (sc.posttrain) to start from")
    ap.add_argument("--v2", action="store_true", help="vocabulary also holds n-grams from all categories' fit texts")
    main(ap.parse_args())
