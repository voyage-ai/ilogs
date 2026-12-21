"""FineZip on the Mac (Apple M5 Max, PyTorch MPS): the Mac twin of data/benchmarks/finezip_bench.py (copied from it, the method
code unchanged). Mac changes: device "mps" for every .to(DEV) / generator / autocast; torch.mps.synchronize; the model from the
local HF cache (HF_HOME=~/ilogs-xplat/hf); Mac inputs and results (mac_lb: results/mac_baselines/finezip/<part>_c<ctx>_<mem>.json);
--batch-tokens default 131072 (48 GB unified memory: the H100's 524288 would need ~60 GB of KV cache). The batch only groups
chunks (ranks depend on the chunking, not the batch) and is stored in the archive. --mem heldout is not ported.
Linux docstring follows.
FineZip (Mittu et al. 2024, arXiv:2409.17141, github.com/fazalmittu/FineZip) as a report 01 baseline on one H100, with Qwen3-0.6B-Base.

FineZip's method (paper + official code finezip/eval_clean.py and finezip/finetune.py, read, not copied: the repo has no licence):
- rank coding: the text is tokenized, cut into chunks of CONTEXT (512) tokens, an EOS is put in front of each chunk, and the
  model runs over each chunk token by token with a KV cache ("dynamic context": token i of a chunk sees the i-1 tokens before
  it in its chunk). For every position the rank of the true next token in the model's sorted next-token distribution is
  stored; the ranks (int32) are compressed with bzip2. Decoding repeats the steps and picks the token at the stored rank.
  Chunks are independent, so BATCH chunks are coded together (one forward per position for the whole batch).
- "online memorization": before coding, a LoRA adapter is trained on the data being compressed (finetune.py: r 8, alpha 32,
  dropout 0.05, the PEFT default target modules, i.e. q_proj and v_proj for Llama / Qwen, blocks of 128 tokens, batch 16 x 8
  accumulation, 'epochs' = max_steps 256 for Llama-3-8B, AdamW lr 1e-4 with 500 warmup steps (so the lr ramps to 5.1e-5 and
  never decays), weight decay 0.01, grad clip 1.0, fp16).
- Paper results (10 MB of enwik8, Llama-3-8B): FineZip 0.128 compressed/original (7.8x) in 250 min; 4-bit 0.1445 (6.9x) in 67 min.

Adjustments here (all listed in the result JSON under "adjustments"):
- model: Qwen/Qwen3-0.6B-Base in bf16 (HF transformers, eager attention, DynamicCache; SDPA's
  kernels are not run-to-run deterministic on the H100 past 128 cached keys, which made decoding fail) instead of Llama-3-8B (fp16 / 4-bit);
- --mem none: no adapter (FineZip's coder alone, the paper's "w/o memorization" ablation);
  --mem heldout: one adapter per dataset trained with the paper's recipe on held-out text of the same dataset (enwik8 outside
  the 8 eval slices; the PairLogs sessions other than the 6 PairLogsLong eval sessions); like every method's model it is not
  charged to the archive and its training is a one-off cost (train_s);
  --mem online: the paper's own setting, an adapter trained on each input itself before zipping; the adapter (fp16 A/B) is
  stored in the archive and its training time is part of zip time. ratio = with the adapter charged; ratio_noadapter = the
  paper's way (adapter not counted);
- LoRA is a small local module (same init and math as PEFT) instead of the peft package; the trained A/B are rounded to fp16
  and merged into the bf16 weights the same way on both sides (zip and unzip use identical weights);
- ranks are positions in a stable descending sort (ties by token id), found by sorting on both sides as in the paper; the official unzip path reads zlib/uint16 while zip writes
  bz2/int32 (a bug); here both use bz2/int32;
- batch: up to --batch-tokens / CONTEXT chunks at once (H100 memory, paper: 64-70 chunks on a 48 GB A6000), split into equal
  batches; the archive stores the batch size since the coding depends on it;
- the end-of-input padding is EOS tokens whose ranks are dropped (as the paper does).

Per file: zip = tokenize (+ online finetune) + coding loop + bzip2; unzip = bunzip2 + decoding loop + detokenize; the round trip is
checked byte for byte. Model load is timed once (load_s). per GB = load_s (+ one finetune for online) + coding s/byte x 10^9.
Run: .venv/bin/python data/benchmarks/finezip_bench.py --part enwik8 [--ctx 512] [--mem none|heldout|online] [--files N] [--tag t]
     .venv/bin/python data/benchmarks/finezip_bench.py --part enwik8 --train-heldout   (builds the heldout adapter)
Writes data/benchmarks/results/finezip/<part>_c<ctx>_<mem>[_<tag>].json."""
import argparse, bz2, io, json, math, os, struct, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data/benchmarks"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mac_lb as LB  # noqa: E402
inputs = lambda part, size: LB.load_set(part)
DEV = "mps"

BASE = "Qwen/Qwen3-0.6B-Base"
OUT = LB.RESULTS / "finezip"
RUNS = Path("/data20/chandan.singh/runs/finezip")
ADAPTERS = Path("/data20/chandan.singh/models/finezip-lora")
ENWIK9 = Path("/data20/chandan.singh/hutter/enwik9/enwik9")
# finetune.py's recipe for the paper's Llama-3-8B run (finetune(..., block_size=128, epochs=256, r=8, learning_rate=1e-4, batch_size=16))
LORA = dict(r=8, alpha=32, dropout=0.05, targets=("q_proj", "v_proj"), block=128, batch=16, accum=8, steps=256, lr=1e-4,
            warmup=500, wd=0.01, clip=1.0)
MAGIC = b"FZQ1"


# ---------------------------------------------------------------- LoRA (PEFT's LoraLayer math, local)
def lora_modules(model):
    return [(n, m) for n, m in model.named_modules() if n.split(".")[-1] in LORA["targets"]]


class LoraLinear:
    """Wraps an nn.Linear: y = W x + (alpha / r) B A dropout(x); A kaiming-uniform(a=sqrt 5), B zeros (PEFT's defaults)."""

    def __init__(self, lin, torch, gen):
        r = LORA["r"]
        self.lin, self.scale = lin, LORA["alpha"] / r
        dev = lin.weight.device
        self.A = torch.empty(r, lin.in_features, device=dev, dtype=torch.float32)
        torch.nn.init.kaiming_uniform_(self.A, a=math.sqrt(5), generator=gen)
        self.B = torch.zeros(lin.out_features, r, device=dev, dtype=torch.float32)
        self.A.requires_grad_(); self.B.requires_grad_()
        self.drop = torch.nn.Dropout(LORA["dropout"])
        self.fwd = lin.forward
        lin.forward = self.forward

    def forward(self, x):
        y = self.fwd(x)
        return y + (self.drop(x).float() @ self.A.t() @ self.B.t() * self.scale).to(y.dtype)

    def unwrap(self):
        self.lin.forward = self.fwd


def token_blocks(tok, text, block):
    """TextDataset-style blocks: the text's tokens cut into consecutive blocks of `block` tokens (the tail dropped); tokenized
    in pieces cut at newlines (parallel), which only changes merges at piece boundaries."""
    pieces, i, step = [], 0, 1 << 20
    while i < len(text):
        j = text.find("\n", i + step)
        j = len(text) if j < 0 else j + 1
        pieces.append(text[i:j]); i = j
    ids = np.concatenate([np.asarray(x, np.int64) for x in tok(pieces, add_special_tokens=False)["input_ids"]])
    n = len(ids) // block
    return ids[:n * block].reshape(n, block)


def finetune(model, blocks, torch, seed=0):
    """finetune.py's loop on token blocks: AdamW (Trainer defaults, wd 0.01), linear warmup over 500 steps (Trainer's first step
    has lr 0), grad clip 1.0, max_steps 256 of 16 x 8 sequences, shuffled epochs (RandomSampler); bf16 autocast instead of fp16.
    Returns (fp16 A/B per target module, seconds, final mean loss)."""
    torch.mps.synchronize(); t = time.perf_counter()
    gen = torch.Generator(device=DEV).manual_seed(seed)
    torch.manual_seed(seed)
    mods = [(n, LoraLinear(m, torch, gen)) for n, m in lora_modules(model)]
    params = [p for _, l in mods for p in (l.A, l.B)]
    opt = torch.optim.AdamW(params, lr=LORA["lr"], weight_decay=LORA["wd"], betas=(0.9, 0.999), eps=1e-8)
    # (no model.train(): it makes transformers kernelize from the Hub; Qwen3 has no dropout of its own, the LoRA dropout is on)
    model.set_attn_implementation("sdpa")  # training only: the adapter is stored, so its run-to-run noise does not matter
    rng = np.random.default_rng(seed)
    order, pos, data = rng.permutation(len(blocks)), 0, torch.from_numpy(blocks).to(DEV)
    micro, accum, losses = LORA["batch"], LORA["accum"], []
    for step in range(LORA["steps"]):
        for g in opt.param_groups:
            g["lr"] = LORA["lr"] * step / LORA["warmup"]
        tot = 0.0
        for _ in range(accum):
            if pos + micro > len(order):
                order, pos = rng.permutation(len(blocks)), 0
            x = data[torch.from_numpy(order[pos:pos + micro]).to(DEV)]; pos += micro
            with torch.autocast("mps", dtype=torch.bfloat16):
                loss = model(input_ids=x, labels=x).loss / accum
            loss.backward(); tot += loss.item()
        torch.nn.utils.clip_grad_norm_(params, LORA["clip"])
        opt.step(); opt.zero_grad(set_to_none=True)
        losses.append(tot)
    model.set_attn_implementation("eager")
    ad = {n: (l.A.detach().half().cpu(), l.B.detach().half().cpu()) for n, l in mods}
    for _, l in mods:
        l.unwrap()
    torch.mps.synchronize()
    return ad, time.perf_counter() - t, float(np.mean(losses[-16:]))


def adapter_bytes(ad):
    """fp16 A then B of each target module, in module order (the decoder knows the shapes from the model)."""
    return b"".join(a.numpy().tobytes() + b.numpy().tobytes() for a, b in ad.values())


def adapter_from_bytes(raw, model, torch):
    ad, off = {}, 0
    for n, m in lora_modules(model):
        r = LORA["r"]
        na, nb = r * m.in_features, m.out_features * r
        a = torch.from_numpy(np.frombuffer(raw, np.float16, na, off).reshape(r, m.in_features).copy()); off += 2 * na
        b = torch.from_numpy(np.frombuffer(raw, np.float16, nb, off).reshape(m.out_features, r).copy()); off += 2 * nb
        ad[n] = (a, b)
    assert off == len(raw)
    return ad


class Weights:
    """Merges an fp16 adapter into the bf16 weights (W + (alpha/r) B A in fp32, rounded to bf16) and restores the base."""

    def __init__(self, model, torch):
        self.model, self.torch = model, torch
        self.base = {n: m.weight.detach().clone() for n, m in lora_modules(model)}

    def merge(self, ad):
        mods = dict(lora_modules(self.model))
        with self.torch.no_grad():
            for n, (a, b) in ad.items():
                w = self.base[n].float() + (b.to(DEV).float() @ a.to(DEV).float()) * (LORA["alpha"] / LORA["r"])
                mods[n].weight.copy_(w.to(self.base[n].dtype))

    def restore(self):
        mods = dict(lora_modules(self.model))
        with self.torch.no_grad():
            for n, w in self.base.items():
                mods[n].weight.copy_(w)


# ---------------------------------------------------------------- the coder (eval_clean.py's ZipModel, batched by chunk)
def layout(n_tok, ctx, batch_cap):
    n_chunks = max(1, -(-n_tok // ctx))
    nb = -(-n_chunks // batch_cap)
    per = -(-n_chunks // nb)
    return n_chunks, per


def step_logits(model, x, cache, torch):
    out = model(input_ids=x, past_key_values=cache, use_cache=True)
    return out.logits[:, -1].float(), out.past_key_values


def encode(model, ids, ctx, per, eos, torch):
    """Ranks of every token: chunk rows of ctx tokens behind an EOS, `per` rows per batch, one forward per position."""
    from transformers import DynamicCache
    n = len(ids)
    n_chunks = max(1, -(-n // ctx))
    pad = n_chunks * ctx - n
    toks = torch.cat([torch.from_numpy(ids.astype(np.int64)), torch.full((pad,), eos, dtype=torch.int64)]).view(n_chunks, ctx)
    toks = torch.cat([torch.full((n_chunks, 1), eos, dtype=torch.int64), toks], 1).to(DEV)
    ranks = torch.empty(n_chunks, ctx, dtype=torch.int32, device=DEV)
    for b0 in range(0, n_chunks, per):
        cur, cache = toks[b0:b0 + per], DynamicCache()
        for j in range(ctx):
            lg, cache = step_logits(model, cur[:, j:j + 1], cache, torch)
            nxt = cur[:, j + 1]
            order = torch.sort(lg, dim=1, descending=True, stable=True).indices
            ranks[b0:b0 + per, j] = (order == nxt[:, None]).int().argmax(1).int()
        del cache
    return ranks.flatten()[:n].cpu().numpy()


def decode(model, ranks, ctx, per, eos, torch):
    from transformers import DynamicCache
    n = len(ranks)
    n_chunks = max(1, -(-n // ctx))
    pad = n_chunks * ctx - n
    rk = torch.cat([torch.from_numpy(ranks.astype(np.int64)), torch.zeros(pad, dtype=torch.int64)]).view(n_chunks, ctx).to(DEV)
    toks = torch.empty(n_chunks, ctx + 1, dtype=torch.int64, device=DEV)
    toks[:, 0] = eos
    for b0 in range(0, n_chunks, per):
        cur, r, cache = toks[b0:b0 + per], rk[b0:b0 + per], DynamicCache()
        rows = torch.arange(cur.shape[0], device=DEV)
        for j in range(ctx):
            lg, cache = step_logits(model, cur[:, j:j + 1], cache, torch)
            order = torch.sort(lg, dim=1, descending=True, stable=True).indices
            cur[:, j + 1] = order[rows, r[:, j]]
        del cache
    return toks[:, 1:].flatten()[:n].cpu().numpy()


def pack(n_tok, ctx, per, ranks, ad_raw=b""):
    return MAGIC + struct.pack("<IIII", n_tok, ctx, per, len(ad_raw)) + ad_raw + bz2.compress(ranks.astype("<i4").tobytes())


def unpack(blob):
    assert blob[:4] == MAGIC
    n_tok, ctx, per, na = struct.unpack("<IIII", blob[4:20])
    ad_raw = blob[20:20 + na]
    ranks = np.frombuffer(bz2.decompress(blob[20 + na:]), "<i4")
    assert len(ranks) == n_tok
    return n_tok, ctx, per, ad_raw, ranks


# ---------------------------------------------------------------- held-out training text
def heldout_text(part):
    """enwik8 without the 8 eval slices (the 1 MB slices contain the 100 KB ones); PairLogs sessions other than PairLogsLong's."""
    if part == "enwik8":
        data = open(ENWIK9, "rb").read(10 ** 8)
        keep, a0 = [], 0
        for k in range(8):  # data/enwik8/make_sample.py --long
            a = data.index(b"  <page>", k * len(data) // 8)
            b = data.rindex(b"\n", a, a + 1_000_000) + 1
            keep.append(data[a0:a]); a0 = b
        keep.append(data[a0:])
        return b"".join(keep).decode("utf-8", "ignore"), "enwik8 minus the 8 eval slices"
    evals = {Path(f).name for f in DATASETS["pairlogs_long"][1]}
    sess = sorted(Path("/data20/chandan.singh/data/pairlogs/sessions").glob("*.jsonl"))
    keep = [p for p in sess if p.name not in evals]
    return "".join(p.read_bytes().decode("utf-8", "ignore") for p in keep), f"{len(keep)} PairLogs sessions (not the 6 eval sessions)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["enwik8", "pairlogs"], required=True)
    ap.add_argument("--ctx", type=int, default=512, help="chunk length in tokens (paper: 512)")
    ap.add_argument("--mem", choices=["none", "heldout", "online", "shared"], default="none")
    ap.add_argument("--batch-tokens", type=int, default=131072, help="most chunks per batch = this / ctx (Mac: 48 GB)")
    ap.add_argument("--files", type=int, default=0)
    ap.add_argument("--max-bytes", type=int, default=0)
    ap.add_argument("--train-heldout", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    job = LB.job_id()
    gpu = LB.gpu_name()
    torch.mps.synchronize(); t = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, attn_implementation="eager").to(DEV).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    eos = tok.eos_token_id
    torch.mps.synchronize(); load_s = time.perf_counter() - t
    commit = subprocess.run(["git", "-C", str(LB.HERE), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    W = Weights(model, torch)

    if a.train_heldout:
        t = time.perf_counter()
        text, desc = heldout_text(a.part)
        blocks = token_blocks(tok, text, LORA["block"])
        prep_s = time.perf_counter() - t
        ad, train_s, loss = finetune(model, blocks, torch)
        ADAPTERS.mkdir(parents=True, exist_ok=True)
        raw = adapter_bytes(ad)
        (ADAPTERS / f"{a.part}.bin").write_bytes(raw)
        meta = dict(part=a.part, data=desc, chars=len(text), blocks=int(len(blocks)), tokens_seen=LORA["steps"] * LORA["batch"] * LORA["accum"] * LORA["block"],
                    lora=LORA, train_s=train_s, prep_s=prep_s, final_loss=loss, adapter_bytes=len(raw), slurm_job=job, gpu=gpu, commit=commit)
        (ADAPTERS / f"{a.part}.json").write_text(json.dumps(meta, indent=1))
        print(json.dumps(meta), flush=True)
        return

    per_cap = max(1, a.batch_tokens // a.ctx)
    name = f"{a.part}_c{a.ctx}_{a.mem}" + (f"_{a.tag}" if a.tag else "")
    out = OUT / f"{name}.json"
    res = dict(method="FineZip (rank coding + bzip2, dynamic context; Mittu et al. 2024) on Qwen3-0.6B-Base",
               paper="arXiv:2409.17141", code_read="github.com/fazalmittu/FineZip (no licence: reimplemented, not copied)",
               model=BASE, dtype="bf16", ctx=a.ctx, mem=a.mem, batch_cap=per_cap, lora=LORA if a.mem != "none" else None,
               hardware=gpu, commit=commit, files={}, platform="mac", decode_path_only=False,
               adjustments=["Qwen3-0.6B-Base in bf16 instead of Llama-3-8B (fp16 / 4-bit QLoRA); eager attention (SDPA is not deterministic run to run past 128 cached keys on the H100)",
                            "batch up to batch_cap chunks (H100) instead of 64-70; equal batches; batch size stored in the archive",
                            "stable sort (ties by token id) on both sides",
                            "bz2 + int32 on both sides (the official unzip reads zlib / uint16)",
                            "LoRA as a local module with PEFT's init and math; fp16 A/B merged into bf16 weights on both sides; bf16 autocast instead of fp16",
                            {"none": "no memorization (the paper's w/o-memorization ablation)",
                             "heldout": "memorization on held-out text of the same dataset (one adapter per dataset, not charged, training time not in zip)",
                             "online": "the paper's online memorization on each input: adapter trained on the input, stored in the archive (charged) and its training time in zip",
                             "shared": "the paper's online memorization on the data being compressed, one adapter for the whole archive (as the paper's one adapter for its 10 MB): trained once on all of this part's inputs, charged once per GB (adapter bytes x input bytes / 1e9 per input) and its training time added once to zip per GB"}[a.mem]])
    if a.mem == "heldout":
        meta = json.loads((ADAPTERS / f"{a.part}.json").read_text())
        res["heldout_adapter"] = {k: meta[k] for k in ("data", "tokens_seen", "train_s", "final_loss", "slurm_job")}
        W.merge(adapter_from_bytes((ADAPTERS / f"{a.part}.bin").read_bytes(), model, torch))
    files = inputs(a.part, "1m")
    shared_raw = b""
    if a.mem == "shared":  # audit tweak finezip_shared (data/benchmarks/results/baseline_audit.md)
        torch.mps.synchronize(); t = time.perf_counter()
        sids = [np.asarray(tok(files[f].decode("utf-8"), add_special_tokens=False)["input_ids"], np.int64) for f in sorted(files)]
        blocks = np.concatenate([x[:len(x) // LORA["block"] * LORA["block"]].reshape(-1, LORA["block"]) for x in sids])
        ad, train_s, loss = finetune(model, blocks, torch)
        shared_raw = adapter_bytes(ad)
        W.merge(adapter_from_bytes(shared_raw, model, torch))  # zip and unzip both use the adapter as stored
        torch.mps.synchronize()
        res["shared_adapter"] = dict(data=f"all {len(files)} inputs of {a.part}", blocks=int(len(blocks)), train_s=time.perf_counter() - t,
                                     final_loss=loss, adapter_bytes=len(shared_raw), slurm_job=job)
        res["tweak"] = "finezip_shared"
        res["note"] = ("one LoRA adapter (paper recipe) trained on all inputs of the part, shared by every input of a GB archive: "
                       "adapter charged once per GB, training once per GB in zip; the per-input 'online' run charged one adapter per 1 MB input")
    if out.exists() and a.mem != "shared":  # resume (shared: the adapter is retrained, so the run restarts)
        old = json.loads(out.read_text())
        res["files"] = old["files"]; res["load_s_all"] = old.get("load_s_all", [])
    res.setdefault("load_s_all", []).append(load_s)
    # warm-up (CUDA / cuBLAS init) on a short text, untimed
    w = np.asarray(tok("warm up " * 64, add_special_tokens=False)["input_ids"])
    encode(model, w, 64, 8, eos, torch); decode(model, encode(model, w, 64, 8, eos, torch), 64, 8, eos, torch)
    for fname in sorted(files)[:a.files or None]:
        if fname in res["files"]:
            continue
        raw = files[fname][:a.max_bytes or None]
        raw = raw[:raw.rindex(b"\n") + 1] if a.max_bytes else raw
        text = raw.decode("utf-8")
        torch.mps.synchronize(); t0 = time.perf_counter()
        ids = np.asarray(tok(text, add_special_tokens=False)["input_ids"], np.int64)
        assert tok.decode(ids.tolist(), clean_up_tokenization_spaces=False) == text, "tokenizer does not round trip"  # (all 14 inputs do)
        tok_s = time.perf_counter() - t0
        ft_s, ad_raw, loss = 0.0, b"", None
        if a.mem == "online":
            blocks = ids[:len(ids) // LORA["block"] * LORA["block"]].reshape(-1, LORA["block"])
            ad, ft_s, loss = finetune(model, blocks, torch)
            ad_raw = adapter_bytes(ad)
            W.merge(ad)
        _, per = layout(len(ids), a.ctx, per_cap)
        torch.mps.synchronize(); t1 = time.perf_counter()
        ranks = encode(model, ids, a.ctx, per, eos, torch)
        torch.mps.synchronize(); t2 = time.perf_counter()
        blob = pack(len(ids), a.ctx, per, ranks, ad_raw)
        zip_s = time.perf_counter() - t0
        code_s_zip = t2 - t1
        if a.mem == "online":
            W.restore()  # unzip starts from the base model and the archive
        torch.mps.synchronize(); t3 = time.perf_counter()
        n_tok, ctx, per2, ad2, rk2 = unpack(blob)
        if ad2:
            W.merge(adapter_from_bytes(ad2, model, torch))
        torch.mps.synchronize(); t4 = time.perf_counter()
        dec = decode(model, rk2, ctx, per2, eos, torch)
        torch.mps.synchronize(); t5 = time.perf_counter()
        back = tok.decode(dec.tolist(), clean_up_tokenization_spaces=False).encode("utf-8")
        unzip_s = time.perf_counter() - t3
        if a.mem == "online":
            W.restore()
        ok = back == raw
        bad = np.flatnonzero(dec != ids)
        rk = ranks.astype(np.int64)
        charge = len(shared_raw) * len(raw) / 1e9
        rec = dict(bytes=len(raw), tokens=int(len(ids)), size=len(blob) + charge, ratio=len(raw) / (len(blob) + charge), adapter_bytes=len(ad_raw),
                   adapter_charge=charge,
                   ratio_noadapter=len(raw) / (len(blob) - len(ad_raw)), zip_s=zip_s, unzip_s=unzip_s, tokenize_s=tok_s,
                   finetune_s=ft_s, finetune_loss=loss, code_s_zip=code_s_zip, code_s_unzip=t5 - t4, batch_rows=int(per),
                   chunks=int(-(-len(ids) // a.ctx)), rank0=float((rk == 0).mean()), rank_lt16=float((rk < 16).mean()),
                   bits_per_token=8 * (len(blob) - len(ad_raw) - 20) / len(ids), roundtrip=ok,
                   tok_mismatch=int(len(bad)), first_mismatch=[int(bad[0]) // a.ctx, int(bad[0]) % a.ctx, int(ranks[bad[0]])] if len(bad) else None, slurm_job=job, gpu=gpu,
                   peak_gpu_gb=torch.mps.driver_allocated_memory() / 1e9)
        res["files"][fname] = rec
        OUT.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(res, done=False), indent=1))
        print(fname, json.dumps(rec), flush=True)
    fs = list(res["files"].values())
    nb = sum(f["bytes"] for f in fs)
    res["load_s"] = float(np.median(res["load_s_all"]))
    res["slurm_job"] = sorted({f["slurm_job"] for f in fs})
    res["ratio_gm"] = float(np.exp(np.mean([np.log(f["ratio"]) for f in fs])))
    res["ratio_noadapter_gm"] = float(np.exp(np.mean([np.log(f["ratio_noadapter"]) for f in fs])))
    ft = float(np.median([f["finetune_s"] for f in fs]))  # online: one finetune per archive, whatever its size
    if a.mem == "shared":
        ft = res["shared_adapter"]["train_s"]
    res["zip_s_per_MB"] = sum(f["zip_s"] for f in fs) / nb * 1e6
    res["unzip_s_per_MB"] = sum(f["unzip_s"] for f in fs) / nb * 1e6
    res["zip_s_per_GB"] = res["load_s"] + ft + sum(f["zip_s"] - f["finetune_s"] for f in fs) / nb * 1e9
    res["unzip_s_per_GB"] = res["load_s"] + sum(f["unzip_s"] for f in fs) / nb * 1e9
    res["roundtrip"] = all(f["roundtrip"] for f in fs)
    res["tok_per_s_zip"] = sum(f["tokens"] for f in fs) / sum(f["code_s_zip"] for f in fs)
    res["tok_per_s_unzip"] = sum(f["tokens"] for f in fs) / sum(f["code_s_unzip"] for f in fs)
    res["n_files"] = len(fs)
    res["ratio"] = res["ratio_gm"]
    res["n_exact"] = sum(f["roundtrip"] for f in fs)
    res["n_files_set"] = len(files)
    res["ratio_from"] = "all files" if len(fs) == len(files) else f"subset: {len(fs)} of {len(files)} files ({', '.join(sorted(res['files']))})"
    res["done"] = len(fs) == len(files) and not a.max_bytes
    res["gpu_s"] = sum(f["zip_s"] + f["unzip_s"] for f in fs)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("files", "adjustments")}, indent=1))


if __name__ == "__main__":
    main()
