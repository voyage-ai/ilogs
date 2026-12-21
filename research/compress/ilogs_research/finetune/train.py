"""LoRA fine-tune of Qwen3-0.6B-Base on the agent-log corpus (report 02 Sec. 4), built for throughput:
packed [EOS]+segment units in fixed T-token rows (data.py), flex_attention with a per-unit mask, torch.compile of the
decoder stack (static shapes), chunked fused cross-entropy (no [tokens, vocab] logits kept), frozen bf16 base, fp32 LoRA
master weights with fused AdamW, one flat all-reduce of the LoRA grads per step (torchrun, any number of GPUs).

Every log line has tokens/s per GPU and MFU = model FLOPs / (time x 989 TFLOP/s per H100, dense bf16), where model
FLOPs count real (non-padding) tokens: 4 N_linear (forward + input grad of frozen weights) + 4 V d (logits and dL/dh) +
LoRA (6 r (in + out) per linear) + attention 12 n_heads head_dim per causal (q, kv) pair (forward 4, backward 8).
Eval: bits per byte (sum of token NLL in bits / UTF-8 bytes) on held-out docs of each source and on the benchmark
samples of report 01 (8 / bpb approximates the coder's compression ratio for that set).
Report 02 Sec. 7 (ilogs-lm-0.03): --tok-root qwen3_zip trains on the coder's LM input (prepare_zip.py), with units of up
to 16,384 tokens and --cuts random segment lengths; agent and general-text units go to separate rows and micro-batches
(data.pure_batches), so general rows can distil from their own teacher (--general-teacher, e.g. the unmodified base) while
agent rows use plain CE or --teacher. Eval adds the coder-matched benchmark sets zbench_* (data.zip_units: minify_exact,
hoist 64, dedup 48/192, S = 8,192; zbench_pairlogs_long_s16k at S = 16,384) and, for every set, bits per byte with the copy
lists counted (bpb_copies = (LM bits + 8 x copy bytes) / minified bytes). --eval-only evaluates --model and exits.
Long context (tokens/qwen3_zip32, prepare_zip --settings long): units longer than a row go to long rows of B x T tokens
(one per micro-batch, so B x T >= 32,769); --long-eval adds zbench_*_s32k (S = 32,768) with bits per token by position.
Run (1 node): torchrun --standalone --nproc_per_node 8 -m ilogs_research.finetune.train --out RUN_DIR [options]
"""
import argparse, datetime, glob, json, math, os, sys, time
from zoneinfo import ZoneInfo
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from ilogs_research.finetune import data as D
from ilogs_research.finetune import qwen3 as Q
from ilogs_research.finetune.qwen3 import fused_ce, fused_kd, load, merge_and_save

PEAK = 989e12
MODEL = sorted(glob.glob("/data20/chandan.singh/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/"))[0]
REPO = Path(__file__).resolve().parents[2]
BENCH = {  # report 01 eval sets (data/benchmarks/datasets.py); kept out of the corpus (build.py ids, eval_overlap.py content)
    "bench_swe_chat": sorted(glob.glob(str(REPO / "data/swe_chat/sample/*.jsonl"))),
    "bench_pairlogs": sorted(glob.glob(str(REPO / "data/pairlogs/sample/*.jsonl"))),
    "bench_loghub": sorted(glob.glob(str(REPO / "data/sample_texts/*_2k.log"))),
    "bench_enwik8": sorted(glob.glob(str(REPO / "data/sample_texts/enwik8_*.xml"))),
    "bench_pairlogs_long": [f"/data20/chandan.singh/data/pairlogs/sessions/{f}.jsonl" for f in (
        "entire-97a8457ea218b225", "entire-e389a4297c937e50", "entire-962c011007c81d7c", "entire-f509303d3b318fe5",
        "entire-9eb064acd0634165", "entire-5e823f0d2fde4dff")],
    "bench_swe_chat_long": ["/data20/chandan.singh/data/swe_chat/sessions/b87fd1f8-04af-4031-bfeb-2a57d393cf9e.jsonl",
                            "/data20/chandan.singh/data/swe_chat/sessions/019ed936-c4f5-7a21-ad41-d1eed95dc4df.jsonl"],
}


BUCKETS = [0, 512, 1024, 2048, 4096, 8192, 16384, 32768]  # --long-eval: token position in its segment


def flops_per_token(c, r, full=False, teacher_layers=0):
    """Executed model FLOPs per real token and per causal (q, kv) pair. Frozen weights: forward + dL/dx (4 N); full
    fine-tuning adds dL/dW (6 N). A distillation teacher adds its forward (2 N_teacher, its logits 2 V d, attention 4 per pair)."""
    d, ff, nh, nkv, hd, V, nl = (c[k] for k in ("hidden_size", "intermediate_size", "num_attention_heads",
                                                "num_key_value_heads", "head_dim", "vocab_size", "num_hidden_layers"))
    shapes = [(d, nh * hd), (d, nkv * hd), (d, nkv * hd), (nh * hd, d), (d, ff), (d, ff), (ff, d)]
    per_layer = sum(i * o for i, o in shapes)
    lin = nl * per_layer
    lora = nl * sum(r * (i + o) for i, o in shapes)
    for f in c.get("ilogs_intermediate") or []:  # pruned MLPs: that layer's gate / up / down
        lin += 3 * d * (f - ff)
        lora += 3 * r * (f - ff)
    for n in c.get("ilogs_kv_heads") or []:  # per-layer KV heads: that layer's k / v projections
        lin += 2 * d * (n - nkv) * hd
        lora += 2 * r * (n - nkv) * hd
    fpt = (6 if full else 4) * lin + 6 * lora + 4 * V * d + (2 * teacher_layers * per_layer + 2 * V * d if teacher_layers else 0)
    return fpt, 12 * nh * hd * nl + 4 * nh * hd * teacher_layers


def seg_rows(segs, T):
    """Pack plain segment arrays (eval) like data.pack: returns (units-like array, rows, token source)."""
    units = np.array([[0, i, len(s)] for i, s in enumerate(segs)], np.int64)
    return units, D.pack(units, T, seed=0)


class FileCorpus:
    """What training needs of a data.Corpus once the units are fixed: token shards by file index (--data-cache)."""

    def __init__(self, files, counts):
        self.files, self.mm = files, {}
        self.n_dup, self.n_secret, self.n_nonagentic, self.n_eval_overlap = counts

    def tokens(self, fid, off, n):
        if fid not in self.mm:
            self.mm[fid] = np.memmap(self.files[fid][1] + ".bin", dtype=np.uint32, mode="r")
        return self.mm[fid][off:off + n]


class SegCorpus:
    def __init__(self, segs):
        self.segs = segs

    def tokens(self, fid, off, n):
        return self.segs[off][:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--sources", nargs="+", default=None, help="default: every tokenized source")
    ap.add_argument("--caps", default=None, help='JSON {source: max train tokens}, "*" = default cap')
    ap.add_argument("--T", type=int, default=16512, help="row length (multiple of 128, >= 2 x 8193 fits two full units)")
    ap.add_argument("--B", type=int, default=3, help="rows per GPU per micro-step (3 fits 80 GB at T=16512: 69 GB)")
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=float, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--steps", type=int, default=0, help="0 = one pass over the packed rows")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-tokens", type=int, default=2_000_000, help="held-out tokens per source")
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--attn", default="varlen", choices=["varlen", "flex", "fa4"], help="fa4: FlashAttention 4 varlen (kernels.py)")
    ap.add_argument("--fp8", default="none", choices=["none", "all", "fwd", "bwd"],
                    help="FP8 matmuls for the frozen base linears (kernels.fp8_linear): forward and dL/dx, forward only, or dL/dx only")
    ap.add_argument("--compile-mode", default=None)
    ap.add_argument("--profile", type=int, default=0, help="profile 3 steps starting at this step; CUDA time by kernel -> OUT/profile.txt")
    ap.add_argument("--fa4", action="store_true", help="varlen attention through FlashAttention-4 (flash-attn-4, CuTe DSL)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep-layers", default=None, help="layer pruning: comma list of original layer indices to keep, or a JSON file with {'keep': [...]}")
    ap.add_argument("--train-embed", action="store_true", help="with --full-ft: also train the tied embedding / LM head (fp32 master; "
                    "QAT e=... rounds it only when merged); for a projected narrower model (width_project.py)")
    ap.add_argument("--full-ft", action="store_true", help="train all layer weights and norms (fp32 master); use --rank 0")
    ap.add_argument("--one-layout", action="store_true", help="fa4: one compiled graph for every micro-batch (one row of B x T "
                    "tokens, unit boundaries padded to a fixed length, tight kernel arguments chosen inside the kernel call)")
    ap.add_argument("--balance-steps", type=int, default=0, help="window in steps within which micro-batches of similar attention "
                    "cost are put in the same step (0: off; the ranks of a step then finish together)")
    ap.add_argument("--step-stats", action="store_true", help="train log lines also carry, over the steps since the last line, the "
                    "mean / std / min / max of the step loss (bits per token, all ranks) and of the step's mean unit length")
    ap.add_argument("--merge-saves", action="store_true", help="also write OUT/merged_step<N> at every --save-every")
    ap.add_argument("--merge-every", type=int, default=0, help="with --merge-saves: write merged_step<N> only when N is a multiple of this "
                    "(0: at every save), so the resumable state (lora_last.pt) can be saved more often than the merged checkpoints")
    ap.add_argument("--phase-times", action="store_true", help="log seconds per step by phase, mean / max / min over ranks (adds syncs)")
    ap.add_argument("--no-warmup", action="store_true", help="skip compiling every batch layout before the first step")
    ap.add_argument("--data-cache", default=None, help="directory: store / load the selected units, batches and validation units of this data spec")
    ap.add_argument("--data-cache-only", action="store_true", help="write the --data-cache entry and exit (1 process is enough)")
    ap.add_argument("--cap-units", action="store_true", help="--caps limit each source's training units (a random sample of the units of "
                    "4x as many docs) instead of whole docs; needed for exact domain shares (mix.py)")
    ap.add_argument("--tokonly-sources", nargs="*", default=[], help="sources (also listed in --sources) read from tokens/qwen3_min_tokonly: "
                    "tokenizer-only sources cleared for training, e.g. heldout_eval.SYSLOG_TRAIN")
    ap.add_argument("--stride", type=int, default=0, help="strided global memory in the non-windowed layers (qwen3.STRIDE rule); saved as ilogs_stride")
    ap.add_argument("--stride-near", type=int, default=0, help="dense recent span D of the strided layers (default: the last s keys); saved as ilogs_stride_near")
    ap.add_argument("--qat", default=None, help="fake quantization (qwen3.set_qat), e.g. k=fp8,v=fp8,w=int8; on from --qat-start")
    ap.add_argument("--qat-start", type=float, default=0.75, help="fraction of the steps after which --qat is switched on")
    ap.add_argument("--window-global", default=None, help="local/global hybrid: comma list of base-model layer indices that keep full "
                    "attention; every other kept layer sees 1,024 keys plus 4 sink positions (kernels.window_visible)")
    ap.add_argument("--teacher", default=None, help="HF checkpoint to distill from (frozen; fused KD loss against its softmax)")
    ap.add_argument("--kd-alpha", type=float, default=0.5, help="weight of the teacher distribution in the soft target")
    ap.add_argument("--general-teacher", default=None, help="teacher for general-text rows (default: --teacher; 'none': plain CE). "
                    "With no --teacher, agent rows use plain CE and only general rows are distilled")
    ap.add_argument("--tok-root", default=str(D.TOK_ROOT), help="token root: a path, or a name under tokens/ (qwen3_zip: prepare_zip.py)")
    ap.add_argument("--general", nargs="*", default=None, help="general-text sources (default: catalog.GENERAL); they keep their own rows")
    ap.add_argument("--general-share", type=float, default=0.0, help="> 0: cap the general sources so they are this share of the selected training tokens")
    ap.add_argument("--cuts", default="0", help="fraction of training docs cut at random lengths in [2048, S] instead of every S tokens, "
                    "or logu:LO:HI[:fraction] for lengths drawn log-uniformly from [LO, HI] whatever the doc's S (data.Corpus.units)")
    ap.add_argument("--eval-only", action="store_true", help="evaluate --model on every eval set and exit (use --rank 0)")
    ap.add_argument("--general-kd-alpha", type=float, default=None, help="--kd-alpha of the general-text rows (default: --kd-alpha)")
    ap.add_argument("--long-eval", action="store_true", help="also evaluate enwik8 and PairLogsLong at S = 32,768, with bits per token "
                    "by position bucket (needs B x T >= 32,769)")
    ap.add_argument("--kv-share", default=None, help="cross-layer KV sharing, stored layer indices 'R:S[,R:S]' (reader R attends over "
                    "source S's keys and values); qwen3.set_kv_share (config ilogs_kv_share)")
    ap.add_argument("--k4-layers", default=None, help="stored layers 'I,J' whose keys QAT g=k4 quantizes (windowed or not; "
                    "qwen3.set_k4_layers, config ilogs_k4_layers); needs g=k4 in --qat")
    ap.add_argument("--layer-windows", default=None, help="per-layer windows, stored layer indices: 'I,J,...:W[;I,...:W]' (e.g. "
                    "0,2,3,4,5,7,9,10:512); each must be a windowed layer; qwen3.set_layer_windows (config ilogs_windows)")
    ap.add_argument("--head-windows", default=None, help="per-KV-head windows on windowed stored layers: 'L:h,h,...:W[;L:h,...:W]' "
                    "(e.g. 3:0,1,2,4:117;10:0,1,2,3:181); those KV heads see W keys plus the layer's sinks; qwen3.set_head_windows "
                    "(config ilogs_head_windows, applied after --layer-windows)")
    ap.add_argument("--stride-heads", default=None, help="strided long heads on fa4 stored layers: 'L:h,h,...:S[:LAG][;...]' (e.g. "
                    "3:3,5,6,7:2;10:4,5,6,7:2); those KV heads' query heads reuse the attention output of in-unit position "
                    "max(p - p mod S - LAG, 0); qwen3.set_stride_heads (config ilogs_stride_heads, applied after --head-windows)")
    ap.add_argument("--splice", default="none", choices=["none", "A", "B"], help="training rows with long repeats cut out as the v15 "
                    "GB dedup cuts them (research/compress/ilogs_research/finetune/splice.py): A plain splice, B one marker token per hole; none: unchanged rows")
    ap.add_argument("--splice-ctx", type=int, default=16384, help="tokens of the unit's shard before it that the splice parse sees (splice.CTX; "
                    "65536 matches the hole density of the GB parse)")
    ap.add_argument("--splice-min", type=int, default=64, help="minimum copy length of the splice parse (splice.M_FAR; a copy from inside "
                    "the unit needs max(192, this)): set it to the GB archive's m_far")
    ap.add_argument("--train-marker", action="store_true", help="--splice B: train the marker's input embedding row (splice.MARKER, "
                    "qwen3.enable_marker) with the other parameters; without it the marker keeps the frozen row")
    ap.add_argument("--splice-rate", type=float, default=1.0, help="share of the eligible repeats cut (--splice A / B)")
    ap.add_argument("--pairs", default=None, help="token pairs (research/compress/ilogs_research/finetune/pairs.py): a dictionary dir (pairs.npy; pair id = 151936 + "
                    "rank) or 'none' (the literal control on the same loss path); student rows are packed, the teacher sees the original rows")
    ap.add_argument("--pair-init", default="untied", choices=["untied", "tied_mean", "tied_first"], help="pair rows (qwen3.enable_pairs)")
    ap.add_argument("--pair-lr-mult", type=float, default=1.0, help="learning-rate multiplier of the pair rows")
    ap.add_argument("--pair-compose", type=int, default=0, help="> 0: compositional pair rows (pairs.Composer, hidden width r): every "
                    "micro-batch packs with its own dictionary (pairs.rand_dict from --pair-pool); saves composer.pt (needs --pairs none)")
    ap.add_argument("--pair-compose-init", default=None, help="--pair-compose: start the composer from this composer.pt (state dict)")
    ap.add_argument("--pair-freeze-trunk", action="store_true", help="--pair-compose: train only the composer (layers frozen; gradients still flow through them)")
    ap.add_argument("--pair-seg-events", type=int, default=0, help="> 0: train on event segments: each unit keeps its first this many events")
    ap.add_argument("--pair-init-from", default=None, help="pair checkpoint whose trained pair rows (same dictionary) start this run's rows")
    ap.add_argument("--pair-pool", default="/data20/chandan.singh/models/ilogs-pairs/p65536_a1bg", help="corpus pairs of the random dictionaries")
    ap.add_argument("--pair-rand", default="4096,1024,16384", help="pairs per batch, corpus-part size, pool ranks sampled")
    ap.add_argument("--teacher-packed", action="store_true", help="--pairs (2026-12-12, il02-kvw2): the teacher is a pair model of the same "
                    "dictionary (e.g. v28q merged: its own pair rows and windows, no QAT); it reads the packed student row (same positions "
                    "and mask) and KD is fused_kd over the full head [embed; pair out rows] of both (pair id = 151936 + rank = head row)")
    ap.add_argument("--cold-weights", default=None, help="il02-sink (2026-12-12): cold-start loss weights by in-unit position, "
                    "'LIM:W[,LIM:W]' (e.g. 64:2,256:1.5: events at position < 64 weigh 2, 64-255 1.5, the rest 1), renormalized per "
                    "micro-batch so the mean weight over its labelled tokens is 1; --teacher-packed rows only (fused_kd wt)")
    a = ap.parse_args()

    if a.data_cache_only and not torch.cuda.is_available():  # CPU-only job: python -m ilogs_research.finetune.train, no launcher
        rank, world, dev = 0, 1, torch.device("cpu")
    else:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(dev)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    if a.fa4:
        from torch.nn.attention import activate_flash_attention_impl
        activate_flash_attention_impl("FA4")
    torch._dynamo.config.cache_size_limit = 64  # varlen: one graph per power-of-two count of units in a micro-batch
    torch._dynamo.config.recompile_limit = 64
    out = Path(a.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    log = open(out / "log.jsonl", "a") if rank == 0 else None

    def emit(rec):
        if rank == 0:
            rec["time_et"] = datetime.datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M:%S")
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()

    # ---------------------------------------------------------------- data
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    eos = tok.eos_token_id
    sys.path.insert(0, str(REPO / "data" / "agent_logs"))
    import catalog  # only the sources kept in the catalog (licence and trace audits, report 02 Sec. 2)
    root = Path(a.tok_root) if "/" in a.tok_root else D.TOK_ROOT.parent / a.tok_root
    general = list(catalog.GENERAL) if a.general is None else a.general
    # agent sources must be in the chosen root (no silent mix of pipelines); general text may come from tokens/qwen3_min
    sources = a.sources or sorted(s for s in {**catalog.SOURCES, **catalog.GENERAL}
                                  if (root / s).is_dir() or (s in catalog.GENERAL and (D.TOK_ROOT / s).is_dir()))
    miss = [s for s in sources if not (root / s).is_dir() and s not in catalog.GENERAL and s not in a.tokonly_sources
            and not (a.general is not None and s in general and (D.TOK_ROOT / s).is_dir())]  # general text named with --general: tokens/qwen3_min
    if miss:
        raise SystemExit(f"sources not in {root}: {miss}")
    # --data-cache DIR: the selected units, batches and validation units of this exact data spec are stored once (rank 0)
    # and loaded by later runs, which skips the 15 minutes every rank spends on the doc tables of all sources
    cache, cpath = None, None
    if a.data_cache:
        import hashlib, pickle
        spec = [sources, str(root), general, a.tokonly_sources, a.caps, a.cuts, a.seed, a.cap_units, a.general_share, a.T, a.B,
                a.eval_tokens, a.eval_only]
        cpath = Path(a.data_cache) / (hashlib.sha1(json.dumps(spec).encode()).hexdigest()[:16] + ".pkl")
        if cpath.exists():
            cache = pickle.loads(cpath.read_bytes())
            assert cache["spec"] == spec
    corpus = FileCorpus(cache["files"], cache["counts"]) if cache else D.Corpus(sources, root, general, tokonly=a.tokonly_sources)
    caps = json.loads(a.caps) if a.caps else None
    max_unit, steps, my_batches = D.SEG, 0, []
    if not a.eval_only and cache:
        units, ugen, batches, per_src, caps, train_docs = (cache[k] for k in ("units", "ugen", "batches", "per_src", "caps", "train_docs"))
    elif not a.eval_only:
        if a.general_share > 0:  # general sources: share of the selected training tokens (split evenly among them)
            td = corpus.select(0, caps, seed=a.seed)
            agent = int(corpus.docs["ntok"][td][~corpus.general[td]].sum())
            gs = [s for s in sources if s in general]
            caps = dict(caps or {}, **{s: int(a.general_share / (1 - a.general_share) * agent / len(gs)) for s in gs})
        train_docs = corpus.select(0, {s: 4 * c for s, c in caps.items()} if a.cap_units else caps, seed=a.seed)
        units, udoc = corpus.units(train_docs, cuts=a.cuts, seed=a.seed, with_doc=True)
        if a.cap_units:  # caps count units, not whole docs: a source of few huge docs gets its share, not one doc's size
            usid, keep = corpus.sid[train_docs][udoc], np.zeros(len(units), bool)  # source codes (sorted-name order = np.unique order of the names)
            rng = np.random.default_rng([a.seed, 5])
            for c in np.unique(usid):
                s = str(corpus.src.names[c]); ii = np.nonzero(usid == c)[0]
                ii = ii[rng.permutation(len(ii))]
                cap = caps.get(s, caps.get("*"))
                keep[ii if cap is None else ii[:max(1, int(np.searchsorted(np.cumsum(units[ii, 2]), cap, side="right")))]] = True
            units, udoc = units[keep], udoc[keep]
        ugen = corpus.general[train_docs][udoc]
        batches = D.pure_batches(units, ugen, a.T, a.B, seed=a.seed)
        max_unit = int(units[:, 2].max())
        def by_src(sid, w):  # {source: exact int sum of w over its rows}, every source of `sources`
            acc = np.zeros(len(corpus.src.names) + 1, np.int64); np.add.at(acc, sid, w.astype(np.int64))
            return {s: int(acc[corpus.src.code[s]]) if s in corpus.src.code else 0 for s in sources}
        per_src = by_src(corpus.sid[train_docs], corpus.docs["ntok"][train_docs])
        if a.cap_units:
            per_src = by_src(corpus.sid[train_docs][udoc], units[:, 2])
    if not a.eval_only:
        max_unit = int(units[:, 2].max())
        fill = float(units[:, 2].sum() + len(units)) / max(1, len(batches) * a.B * a.T)
        long_tokens = int(units[units[:, 2] + 1 > a.T, 2].sum())
        steps_pass = len(batches) // (a.accum * world)
        steps = a.steps or steps_pass
        gen_tokens = int(units[ugen, 2].sum())
        emit(dict(event="data", tok_root=str(root), sources=sources, general=general, caps=caps, train_docs=len(train_docs), units=len(units),
                  rows=len(batches) * a.B, batches=len(batches), general_batches=sum(k for k, _ in batches), fill=fill, cuts=a.cuts,
                  max_unit=max_unit, long_batches=sum(len(r) < a.B for _, r in batches) if a.B > 1 else None,
                  long_unit_token_share=long_tokens / max(1, int(units[:, 2].sum())),
                  train_tokens=int(units[:, 2].sum()), general_tokens=gen_tokens,
                  general_share=gen_tokens / max(1, int(units[:, 2].sum())), tokens_per_source=per_src, dup_docs_dropped=corpus.n_dup,
                  secret_docs_dropped=corpus.n_secret, nonagentic_docs_dropped=corpus.n_nonagentic, eval_overlap_docs_dropped=corpus.n_eval_overlap, steps=steps, steps_per_pass=steps_pass,
                  tokens_per_step=a.B * a.accum * world * a.T))
        if a.balance_steps and world > 1:
            # A step lasts as long as its slowest rank, and a micro-batch's time grows with its causal attention pairs
            # (one 32K unit: 0.54e9 pairs; a row of 512-token units: 0.01e9). Within every window of --balance-steps
            # steps the micro-batches are sorted by pairs, dealt to steps in runs of `world`, and the steps shuffled:
            # the ranks of a step get similar work, each window trains on the same micro-batches as before.
            assert a.accum == 1
            cost = np.array([sum(D.attn_pairs(units, r) for r in rs) for _, rs in batches], np.float64)
            rng, new, W = np.random.default_rng([a.seed, 7]), [], a.balance_steps * world
            n_full = len(batches) // world * world
            for lo in range(0, n_full, W):
                idx = lo + np.argsort(cost[lo:min(lo + W, n_full)], kind="stable")
                groups = idx.reshape(-1, world)
                new += [batches[i] for g in groups[rng.permutation(len(groups))] for i in rng.permutation(g)]
            g = cost[:n_full].reshape(-1, world); g2 = np.array([sum(D.attn_pairs(units, r) for r in rs) for _, rs in new]).reshape(-1, world)
            emit(dict(event="balance_steps", window=a.balance_steps, mean_pairs=float(g.mean()), mean_step_max_before=float(g.max(1).mean()),
                      mean_step_max_after=float(g2.max(1).mean())))
            batches = new + batches[n_full:]
        my_batches = batches[rank::world]
        if steps > steps_pass:  # more than one pass: repeat (re-shuffled) batches
            rng = np.random.default_rng(a.seed + 1)
            while len(my_batches) < steps * a.accum:
                my_batches += [my_batches[i] for i in rng.permutation(len(my_batches))]

    evals = {}  # name -> (corpus-like, units, rows, bytes, copy-list bytes)
    if cache:
        vals = cache["vals"]
    else:
        vals, val_docs = [], corpus.select(1, {"*": a.eval_tokens})
        for s in sources:
            di = val_docs[corpus.sid[val_docs] == corpus.src.code[s]] if s in corpus.src.code else val_docs[:0]
            if len(di):
                dd = corpus.docs[di]
                vals.append((s, corpus.units(di), int(dd["nbytes"].sum()), int(dd["copy_bytes"].sum()) if "copy_bytes" in dd.dtype.names else 0))
    for s, u, nb, cb in vals:
        evals[f"val_{s}"] = (corpus, u, D.pack(u, a.T, seed=0), nb, cb)
    if a.data_cache and not cache and rank == 0:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        blob = dict(spec=spec, files=corpus.files, counts=(corpus.n_dup, corpus.n_secret, corpus.n_nonagentic, corpus.n_eval_overlap), vals=vals)
        if not a.eval_only:
            blob.update(units=units, ugen=ugen, batches=batches, per_src=per_src, caps=caps, train_docs=train_docs)
        tmp = cpath.with_suffix(f".tmp{os.getpid()}")
        tmp.write_bytes(pickle.dumps(blob, protocol=4)); os.replace(tmp, cpath)
        emit(dict(event="data_cache", written=str(cpath)))
    if a.data_cache_only:
        emit(dict(event="done", data_cache=str(cpath), cached=bool(cache)))
        return
    zstats = {}
    for name, files in BENCH.items():
        if files:
            segs, nb = D.text_units(tok, [open(f, encoding="utf-8").read() for f in files])  # legacy: stored text, no hoist / dedup
            u, r = seg_rows(segs, a.T)
            evals[name] = (SegCorpus(segs), u, r, nb, 0)
            raws = [open(f, "rb").read() for f in files]
            for zname, S in [("z" + name, D.SEG)] + ([("z" + name + "_s16k", D.SEG_MAX)] if name == "bench_pairlogs_long" else []):
                segs, nb, cb, kept = D.zip_units(tok, raws, S=S)  # the ilogs-gpu-v6 LM input (hoist 64, dedup 48/192)
                u, r = seg_rows(segs, a.T)
                evals[zname] = (SegCorpus(segs), u, r, nb, cb)
                zstats[zname] = dict(bytes=nb, copy_bytes=cb, tokens=int(u[:, 2].sum()), kept=round(kept, 4))
    TL = a.B * a.T  # long rows: one row of B x T tokens per micro-batch
    long_evals = {}  # --long-eval: name -> (corpus-like, units, rows of TL tokens, bytes, copy-list bytes), S = 32,768
    if a.long_eval:
        for name in ("bench_enwik8", "bench_pairlogs_long"):
            segs, nb, cb, kept = D.zip_units(tok, [open(f, "rb").read() for f in BENCH[name]], S=D.SEG_LONG)
            u, r = seg_rows(segs, TL)
            long_evals["z" + name + "_s32k"] = (SegCorpus(segs), u, r, nb, cb)
            zstats["z" + name + "_s32k"] = dict(bytes=nb, copy_bytes=cb, tokens=int(u[:, 2].sum()), kept=round(kept, 4))
    emit(dict(event="eval_sets", zbench=zstats))
    max_unit = max([max_unit] + [int(u[:, 2].max()) for _, u, *_ in list(evals.values()) + list(long_evals.values()) if len(u)])
    Q.MAX_UNIT = max(Q.MAX_UNIT, max_unit + 1)  # varlen attention: longest unit ([EOS] + segment)
    assert Q.MAX_UNIT <= (a.T if max_unit + 1 <= a.T else TL), "a unit does not fit a long row of B x T tokens"

    # ---------------------------------------------------------------- model
    keep = None
    if a.keep_layers:
        keep = json.loads(Path(a.keep_layers).read_text())["keep"] if a.keep_layers.endswith(".json") else [int(x) for x in a.keep_layers.split(",")]
    model = load(a.model, a.rank, a.alpha, dev, attn=a.attn, keep=keep)
    if a.qat and "e" in dict(x.split("=") for x in a.qat.split(",")):  # the frozen tied embedding on its int8 rows, from step 0
        Q.embed_qat(model, dict(x.split("=") for x in a.qat.split(","))["e"])
    if a.window_global:
        from ilogs_research.finetune.qwen3 import set_window
        set_window(model, [int(x) for x in a.window_global.split(",")])
    if a.layer_windows:  # per-layer windows on top of the hybrid (the model's own or --window-global's)
        from ilogs_research.finetune.qwen3 import set_layer_windows
        set_layer_windows(model, {int(i): int(w) for grp in a.layer_windows.split(";") for i in grp.split(":")[0].split(",") for w in [grp.split(":")[1]]})
        emit(dict(event="layer_windows", windows=model.config["ilogs_windows"]))
    if a.head_windows:  # per-KV-head windows, after the layer windows
        from ilogs_research.finetune import kernels as _K, qwen3 as _Q
        _Q.set_head_windows(model, [[int(L), int(h), int(w), _K.SINKS] for grp in a.head_windows.split(";")
                                    for L, hs, w in [grp.split(":")] for h in hs.split(",")])
        emit(dict(event="head_windows", head_windows=model.config["ilogs_head_windows"]))
    if a.stride_heads:  # strided long heads, after the head windows
        from ilogs_research.finetune import qwen3 as _Q
        _Q.set_stride_heads(model, {int(f[0]): dict(heads=[int(h) for h in f[1].split(",")], stride=int(f[2]), lag=int(f[3]) if len(f) > 3 else 0)
                                    for grp in a.stride_heads.split(";") for f in [grp.split(":")]})
        emit(dict(event="stride_heads", stride_heads=model.config["ilogs_stride_heads"]))
    if a.k4_layers:  # after the windows (set_layer_windows clears the global mark of a windowed global)
        assert a.qat and "g=k4" in a.qat, "--k4-layers needs g=k4 in --qat"
        Q.set_k4_layers(model, [int(x) for x in a.k4_layers.split(",")])
        emit(dict(event="k4_layers", layers=model.config["ilogs_k4_layers"]))
    if a.kv_share:  # after the windows (set_kv_share checks that reader and source have the same window rule)
        from ilogs_research.finetune.qwen3 import set_kv_share
        set_kv_share(model, {int(r): int(s_) for r, s_ in (x.split(":") for x in a.kv_share.split(","))})
        emit(dict(event="kv_share", share=model.config["ilogs_kv_share"]))
    if a.stride:
        assert a.attn == "fa4", "--stride needs --attn fa4"
        model.stride, model.stride_near = a.stride, a.stride_near
    if a.fp8 != "none":
        model.enable_fp8(a.fp8)
    if a.full_ft:
        model.enable_full_ft()
        params = model.trainable_parameters()
    else:
        params = model.lora_parameters()
    if a.train_embed:  # the tied embedding / head trains too (the frozen-head assumption of enable_full_ft dropped)
        assert a.full_ft, "--train-embed needs --full-ft"
        model.embed = torch.nn.Parameter(model.embed.data.float(), requires_grad=True)
        params = params + [model.embed]
    if a.train_marker:
        from ilogs_research.finetune.splice import MARKER
        assert a.splice == "B", "--train-marker needs --splice B"
        params = params + [model.enable_marker(MARKER)]
    pd, pair_params = None, []
    composer, rand = None, None  # also for runs without --pairs: save() reads composer (2026-12-13, v7l crash at the first save)
    if a.pairs:  # token pairs: new input / output rows (trainable), packed student rows, pair_kd loss
        from ilogs_research.finetune import pairs as PP
        assert a.splice in ("none", "B") and not a.long_eval, "--pairs: plain or splice B rows"
        pd = PP.PairDict(a.pairs)
        if pd.N:
            rows = None
            if a.pair_init_from:  # warm start: the rows of another trunk with the same tied embedding and dictionary
                from safetensors.torch import load_file
                pc = json.loads((Path(a.pair_init_from) / "config.json").read_text())["ilogs_pairs"]
                assert pc["sha256"] == pd.sha256 and pc["init"] == a.pair_init, (pc, pd.sha256)
                sd0 = load_file(str(Path(a.pair_init_from) / "model.safetensors"))
                V0 = sd0["model.embed_tokens.weight"].shape[0] - pd.N
                e0, e1 = sd0["model.embed_tokens.weight"][:V0].to(dev), model.embed.data.to(sd0["model.embed_tokens.weight"].dtype)
                same = (e0 == e1).all(-1); same[151669] = True  # the splice marker's input row is trained per run
                assert bool(same.all()), f"tied embeddings differ in {int((~same).sum())} rows"
                rows = (sd0["ilogs.pair_in.weight"].to(dev), sd0["model.embed_tokens.weight"][V0:].to(dev))
            pair_params = model.enable_pairs(pd.pairs, a.pair_init, rows=rows)
            model.pair_meta = PP.config_meta(pd, a.pair_init)
            params = params + pair_params
        composer, rand = None, None
        if a.pair_compose:  # compositional rows: a fixed-size input leaf (refilled every step), output rows passed to pair_kd
            assert pd.N == 0, "--pair-compose takes --pairs none"
            nr, nc, top = (int(x) for x in a.pair_rand.split(","))
            rand = dict(pool=np.load(Path(a.pair_pool) / "pairs.npy").astype(np.int64), n=nr, corpus=nc, top=top, seed=a.seed)
            composer = PP.IntComposer(model.config["hidden_size"], a.pair_compose).to(dev)
            if a.pair_compose_init:
                composer.load_state_dict(torch.load(a.pair_compose_init, map_location=dev))
            model.pair_exact = True  # c1 rows are exact integers: no further rounding
            pair_params = list(composer.parameters())
            if a.pair_freeze_trunk:
                for p_ in params:
                    p_.requires_grad_(False)
                params = []
            params = params + pair_params
            model.pair_out = None
            model.pair_in = torch.nn.Parameter(torch.zeros(nr, model.config["hidden_size"], device=dev), requires_grad=True)
        a.eval_every = 0  # the in-run evals score literal rows; packed evals: data/benchmarks/pair_eval.py
        emit(dict(event="pairs", **pd.meta(), init=a.pair_init, lr_mult=a.pair_lr_mult, K=pd.K))
    n_lora = sum(p.numel() for p in params)
    # teacher per row kind (0 agent, 1 general text): None = plain CE
    tpath = {0: a.teacher, 1: None if a.general_teacher == "none" else (a.general_teacher or a.teacher)}
    teachers = {}  # checkpoint -> (model, hidden fn)
    for tp in sorted({v for v in tpath.values() if v}) if not a.eval_only else []:
        tm = Q.no_qat(load(tp, 0, 0, dev, attn=a.attn))
        teachers[tp] = (tm, tm.hidden if a.no_compile else torch.compile(tm.hidden, dynamic=False, mode=a.compile_mode))
    t_hid = {k: teachers[v][1] if v in teachers else None for k, v in tpath.items()}
    # teacher head per row kind: its own tied embedding when it is wider than the student (width_project.py), else the student's (as before)
    t_W = {k: teachers[v][0].embed if v in teachers and teachers[v][0].config["hidden_size"] != model.config["hidden_size"] else None for k, v in tpath.items()}
    fl = {k: flops_per_token(model.config, a.rank, a.full_ft, teachers[v][0].config["num_hidden_layers"] if v in teachers else 0)
          for k, v in tpath.items()}
    fpt, fpp = fl[0]
    kd_a = {0: a.kd_alpha, 1: a.kd_alpha if a.general_kd_alpha is None else a.general_kd_alpha}
    hidden = model.hidden if a.no_compile else torch.compile(model.hidden, dynamic=False, mode=a.compile_mode)
    start = 0
    ck = out / "lora_last.pt"
    if not a.eval_only:
        groups = [{"params": [p for p in params if all(p is not q for q in pair_params)]}] + ([{"params": pair_params, "lr": a.lr * a.pair_lr_mult}] if pair_params else [])
        opt = torch.optim.AdamW(groups if pair_params else params, lr=a.lr, betas=(0.9, 0.99), weight_decay=0.0, fused=True)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / a.warmup) *
                                                  (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / max(1, steps))))))
    if ck.exists() and not a.eval_only:
        st = torch.load(ck, map_location=dev)
        for p, v in zip(params, st["lora"]):
            p.data.copy_(v)
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); start = st["step"]
        if composer is not None and "composer_buffers" in st:  # the composer's calibrated shifts
            for b, v in zip(composer.buffers(), st["composer_buffers"]):
                b.copy_(v)
    emit(dict(event="model", lora_params=n_lora, trainable_params=n_lora, layers=model.config["num_hidden_layers"], kept_layers=model.config.get("kept_layers"),
              full_ft=a.full_ft, teacher=a.teacher, general_teacher=tpath[1], kd_alpha=a.kd_alpha if teachers else None, rank=a.rank, alpha=a.alpha,
              general_kd_alpha=kd_a[1] if tpath[1] in teachers else None,
              flops_per_token=fpt, flops_per_pair=fpp, flops_per_token_general=fl[1][0], max_unit=Q.MAX_UNIT, world=world, start_step=start))

    def to_dev(batch):
        ids, pos, doc, lab = (x.to(dev, non_blocking=True) for x in batch)
        return ids, pos, doc.to(torch.int32), lab

    @torch.no_grad()
    def evaluate(step):
        res = {}
        for name, (c, u, r, nb, cb) in evals.items():
            mine = r[rank::world]
            tot = torch.zeros(2, device=dev, dtype=torch.float64)
            for s in range(0, len(mine), a.B):
                rs = mine[s:s + a.B]
                rs = rs + [[]] * (a.B - len(rs))  # pad to static B (empty rows: all labels -100)
                arr = [D.make_row(c, u, x, a.T, eos) for x in rs]
                ids, pos, doc, lab = to_dev([torch.from_numpy(np.stack(x)) for x in zip(*arr)])
                h = hidden(ids, pos, model.make_mask(doc, a.T, pos))
                tot[0] += fused_ce(h, model.embed.to(torch.bfloat16), lab, a.T // 4).double()
                tot[1] += (lab >= 0).sum()
            dist.all_reduce(tot)
            bpb = tot[0].item() / math.log(2) / nb
            res[name] = dict(bpb=bpb, ratio=8 / bpb, nll_per_token=tot[0].item() / max(1, tot[1].item()), bpb_copies=bpb + 8 * cb / nb)
        edges = torch.tensor(BUCKETS[1:-1], device=dev)
        by_pos = {}
        for name, (c, u, r, nb, cb) in long_evals.items():  # one long row per batch; NLL per position bucket
            mine = r[rank::world]
            tot = torch.zeros(2, len(BUCKETS) - 1, device=dev, dtype=torch.float64)
            for x in mine:
                ids, pos, doc, lab = to_dev([torch.from_numpy(z[None]) for z in D.make_row(c, u, x, TL, eos)])
                h = hidden(ids, pos, model.make_mask(doc, TL, pos))
                bk = torch.bucketize(pos, edges, right=True)
                for b in range(len(BUCKETS) - 1):
                    lb = torch.where(bk == b, lab, torch.full_like(lab, -100))
                    tot[0, b] += fused_ce(h, model.embed.to(torch.bfloat16), lb, a.T // 4).double(); tot[1, b] += (lb >= 0).sum()
            dist.all_reduce(tot)
            bits = tot[0] / math.log(2)
            bpb = bits.sum().item() / nb
            res[name] = dict(bpb=bpb, ratio=8 / bpb, nll_per_token=tot[0].sum().item() / max(1, tot[1].sum().item()), bpb_copies=bpb + 8 * cb / nb)
            by_pos[name] = {f"{BUCKETS[b]}-{BUCKETS[b + 1]}": round((bits[b] / tot[1, b]).item(), 4) for b in range(len(BUCKETS) - 1) if tot[1, b] > 0}
        ag = [k for k in res if k.startswith("val_") and k[4:] not in general]
        mean = lambda key: round(float(np.mean([res[k][key] for k in ag])), 5) if ag else None  # noqa: E731
        emit(dict(event="eval", step=step, **{k: round(v["bpb"], 5) for k, v in res.items()},
                  ratios={k: round(v["ratio"], 3) for k, v in res.items()},
                  bpb_copies={k: round(v["bpb_copies"], 5) for k, v in res.items()},  # LM bits + copy lists, per minified byte
                  agent_mean=mean("bpb"), agent_mean_copies=mean("bpb_copies"),
                  **(dict(bits_per_token_by_position=by_pos) if by_pos else {})))
        return res

    _evaluate = evaluate

    def evaluate(step):  # eval rows keep their own layouts (more units per row than a training row): --one-layout is off here
        keep, Q.CU_LEN = Q.CU_LEN, 0
        try:
            return _evaluate(step)
        finally:
            Q.CU_LEN = keep

    def save(step, final=False):
        if rank == 0:
            torch.save(dict(lora=[p.detach() for p in params], opt=opt.state_dict(), sched=sched.state_dict(), step=step,
                            **(dict(composer_buffers=[b.detach() for b in composer.buffers()]) if composer is not None else {})),
                       str(ck) + ".tmp")
            os.replace(str(ck) + ".tmp", ck)
            if final or (a.merge_saves and (not a.merge_every or step % a.merge_every == 0)):  # --merge-saves: merged_step<N> at every save, for evals while the run goes on
                if a.train_embed and a.qat and "e" in dict(x.split("=") for x in a.qat.split(",")):  # the trained rows on the int8 grid at merge
                    model.embed_int = Q.embed_rows(model.embed.data, dict(x.split("=") for x in a.qat.split(","))["e"])
                merge_and_save(model, a.model, out / ("merged" if final else f"merged_step{step}"))
                if a.pairs and a.pair_compose:  # compositional rows: a literal-vocabulary checkpoint plus composer.pt (pair_eval.py --compose)
                    md = out / ("merged" if final else f"merged_step{step}")
                    torch.save({k: v.detach().cpu() for k, v in composer.state_dict().items()}, md / "composer.pt")
                    torch.save(composer.export(), md / "composer_c1.pt")  # integer weights of rule c1 (pairs.c1_rows)
                    cfg = json.loads((md / "config.json").read_text())
                    cfg["vocab_size"] = int(model.embed.shape[0]); cfg.pop("ilogs_pairs", None)
                    cfg["ilogs_pair_compose"] = dict(r=a.pair_compose, pool=a.pair_pool, rand=a.pair_rand, composer="composer.pt",
                                                     rule="c1", int_weights="composer_c1.pt")
                    (md / "config.json").write_text(json.dumps(cfg, indent=2))
        dist.barrier()

    if a.eval_only:
        evaluate(0)
        emit(dict(event="done", step=0, eval_only=True))
        dist.destroy_process_group()
        return

    # ---------------------------------------------------------------- train
    splice = dict(mode=a.splice, rate=a.splice_rate, seed=a.seed, ctx=a.splice_ctx, m_far=a.splice_min) if a.splice != "none" else None  # training rows only (data path)
    if pd is not None:
        loader = iter(PP.PairBatchLoader(corpus, units, my_batches[start * a.accum:], a.T, eos, pd, splice=splice, rand=rand, max_events=a.pair_seg_events))
        PD = pd.dev(dev)
        t_E = {k: teachers[v][0].embed for k, v in tpath.items() if v in teachers}
        assert all(t_hid[k] is not None for k in (0, 1)), "--pairs needs a teacher for both row kinds"
        t_head = None
        if a.teacher_packed:  # pair-model teacher on the packed rows: its full head [V + N, d] (frozen, bf16)
            assert pd.N and composer is None, "--teacher-packed needs a fixed dictionary (--pairs DIR)"
            t_head = {}
            for k, v in tpath.items():
                tm = teachers[v][0]
                tc = tm.config.get("ilogs_pairs") or {}
                assert tc.get("sha256") == pd.sha256 and tm.config["hidden_size"] == model.config["hidden_size"], (v, tc.get("sha256"), pd.sha256)
                with torch.no_grad():
                    t_head[k] = tm.head_weight().detach()
                assert t_head[k].shape[0] == PP.BASE + pd.N == model.embed.shape[0] + pd.N, t_head[k].shape
            emit(dict(event="teacher_packed", teachers=sorted(set(tpath.values())), head_rows=int(t_head[0].shape[0])))
        cold_w = [(int(x.split(":")[0]), float(x.split(":")[1])) for x in a.cold_weights.split(",")] if a.cold_weights else None
        assert cold_w is None or t_head is not None, "--cold-weights needs --teacher-packed"
        if cold_w:
            emit(dict(event="cold_weights", weights=cold_w))
        orig_win = torch.zeros((), device=dev, dtype=torch.float64)
    else:
        loader = iter(D.BatchLoader(corpus, units, my_batches[start * a.accum:], a.T, eos, long_T=TL, splice=splice))
    if start == 0 and a.eval_every:
        evaluate(0)
    # LoRA grads live in one flat fp32 buffer (p.grad are views into it; autograd accumulates in place), with the step's
    # token count in its last slot: one all-reduce per step, no copy kernels, no per-parameter memsets, no host syncs
    flat = torch.zeros(n_lora + 1, device=dev, dtype=torch.float32)
    off = 0
    for p in params:
        p.grad = flat[off:off + p.numel()].view_as(p); off += p.numel()
    # Warm-up: torch.compile builds one graph per batch layout (rows x row length, padded unit count, unit-length bucket).
    # In the loop a rank that meets a new layout compiles for a minute while the other ranks wait at the all-reduce, so
    # the stalls add up over ranks and layouts (2,000 steps took over two hours on 8 GPUs with the six-domain mix). Here
    # every rank compiles all the layouts of its own batches first, all ranks at the same time, without any sync.
    if a.one_layout:
        assert a.attn == "fa4"
        Q.CU_LEN = 1 << max(int(sum(len(r) + -(-((TL if len(rs) == 1 and int(units[rs[0], 2].sum()) + len(rs[0]) > a.T else a.T)
                                                    - int(units[r, 2].sum()) - len(r)) // (D.SEG + 1)) for r in rs))
                            for _, rs in my_batches[:steps * a.accum]).bit_length()
        emit(dict(event="one_layout", cu_len=Q.CU_LEN))

    def one(ids, pos, doc, lab):  # --one-layout: every micro-batch as one row of B x T tokens (the units and masks do not change)
        mask = model.make_mask(doc, a.T, pos.view(1, -1) if a.one_layout else pos)
        return ((ids.view(1, -1), pos.view(1, -1), lab.view(1, -1)) if a.one_layout else (ids, pos, lab)) + (mask,)

    if not a.no_warmup and not a.no_compile:
        def layout(rs):
            if a.one_layout:
                return 0
            Tr = TL if len(rs) == 1 and int(units[rs[0], 2].sum()) + len(rs[0]) > a.T else a.T
            n, longest = 0, 0
            for r in rs:
                used = int(units[r, 2].sum()) + len(r)
                n += len(r) + -(-(Tr - used) // (D.SEG + 1))
                longest = max(longest, int(units[r, 2].max()) + 1, min(Tr - used, D.SEG + 1))
            bucket = next((b for b in (8193, 16385, 32769) if longest <= b <= Q.MAX_UNIT), Q.MAX_UNIT) if Q.MAX_UNIT > 8193 else Q.MAX_UNIT
            return len(rs), Tr, max(16, 1 << n.bit_length()), bucket
        tw, first = time.time(), {}
        for kind, rs in my_batches[start * a.accum:steps * a.accum]:
            first.setdefault(layout(rs), (kind, rs))
        wspecs = [None, a.qat] if a.qat else [None]
        if a.qat and a.qat_start == 0 and os.environ.get("ILOGS_WARMUP_QAT_ONLY") == "1":  # QAT from step 0: the no-QAT graph never runs
            wspecs = [a.qat]
        for spec in wspecs:
            Q.set_qat(spec)
            for kind, rs in first.values():
                Tr = TL if len(rs) == 1 and int(units[rs[0], 2].sum()) + len(rs[0]) > a.T else a.T
                arr = [D.make_row(corpus, units, r, Tr, eos) for r in rs]
                ids, pos, lab, mask = one(*to_dev([torch.from_numpy(np.stack(x)) for x in zip(*arr)]))
                h = hidden(ids, pos, mask)
                if t_hid[kind] is not None:
                    with torch.no_grad():
                        ht = t_hid[kind](ids, pos, mask[:2])  # teachers are not strided
                    fused_kd(h, ht, model.embed.to(torch.bfloat16), lab, kd_a[kind], Wt=t_W[kind])[0].backward()
                else:
                    fused_ce(h, model.embed.to(torch.bfloat16), lab, a.T // 4).backward()
        Q.set_qat(None)
        flat.zero_()
        mine = torch.tensor([len(first), time.time() - tw], device=dev, dtype=torch.float64)
        dist.all_reduce(mine, op=dist.ReduceOp.MAX)
        emit(dict(event="warmup", layouts_max_per_rank=int(mine[0]), seconds=round(float(mine[1]))))
    t0, tok_win, flop_win, n_win = time.time(), 0, 0.0, 0
    loss_win = torch.zeros((), device=dev)
    st_hist = []
    prof = None
    for step in range(start, steps):
        if a.qat and not Q.QAT and step >= int(a.qat_start * steps):
            Q.set_qat(a.qat)
            emit(dict(event="qat", step=step, qat=Q.QAT))
        if a.profile and step == a.profile and rank == 0:
            prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA, torch.profiler.ProfilerActivity.CPU]); prof.__enter__()
        if prof is not None and step == a.profile + 3:
            torch.cuda.synchronize(); prof.__exit__(None, None, None)
            ka = prof.key_averages()
            kern = [k for k in ka if k.device_type == torch.autograd.DeviceType.CUDA]  # GPU kernels and memcpy / memset
            tot = sum(k.self_device_time_total for k in kern)
            cpu = sum(k.self_cpu_time_total for k in ka if k.device_type == torch.autograd.DeviceType.CPU)
            fam = {}
            for k in kern:
                n = k.key.lower()
                f = ("attention" if any(x in n for x in ("flash", "fmha", "attn", "cudnn")) else
                     "matmul" if any(x in n for x in ("gemm", "sm90_xmma", "cutlass", "nvjet", "matmul")) else
                     "nccl" if "nccl" in n else "triton (fused elementwise / norm / CE)" if "triton" in n else "other")
                fam[f] = fam.get(f, 0) + k.self_device_time_total
            lines = [f"{f}: {v / tot:.1%}" for f, v in sorted(fam.items(), key=lambda x: -x[1])]
            lines += [f"GPU kernel time per step: {tot / 3e6:.3f} s; host CPU time per step (profiled ops): {cpu / 3e6:.3f} s"]
            lines += ["", ka.table(sort_by="device_time_total", row_limit=40)]
            (out / "profile.txt").write_text("\n".join(lines))
            emit(dict(event="profile", gpu_s_step=tot / 3e6, cpu_s_step=cpu / 3e6, **{f: round(v / tot, 4) for f, v in fam.items()}))
            prof = None
        cnt, st_real, st_nll0 = 0, 0, loss_win.clone()
        if a.phase_times:
            torch.cuda.synchronize(); ph = [time.time()]
        for _ in range(a.accum):
            if pd is not None:  # packed student row, original teacher row (same slots, positions and mask)
                batch, real, pairs, kind, _nev, *pdb = next(loader)
                cnt += int((batch[3] >= 0).sum()); st_real += real
                ids_s, pos, doc, lab, ids_t, i1, a1, v2 = (x.to(dev, non_blocking=True) for x in batch)
                ids_s, pos, lab, mask = one(ids_s, pos, doc.to(torch.int32), lab)
                if composer is not None:  # this batch's dictionary: rows from the composer (QAT-rounded, straight-through)
                    pdb = pdb[0]
                    fin, gout = PP.compose_float_rows(composer, model, pdb.pairs)
                    model.pair_in.data.copy_(fin.detach())
                h = hidden(ids_s, pos, mask)
                if t_head is not None:  # --teacher-packed: the pair teacher on the same packed row, KD over the full event head
                    with torch.no_grad():
                        ht = t_hid[kind](ids_s, pos, mask[:2])
                    wt = None
                    if cold_w:  # cold-start weighting: weight by in-unit position (= event index of the label), mean 1 over labels
                        wt = torch.ones(pos.shape, device=dev, dtype=torch.float32)
                        for lim, wv in sorted(cold_w, reverse=True):
                            wt = torch.where(pos < lim, wv, wt)
                        lv = (lab >= 0).view(pos.shape)
                        wt = wt / ((wt * lv).sum() / lv.sum().clamp(min=1))
                    loss, nll = fused_kd(h, ht, model.head_weight(), lab, kd_a[kind], Wt=t_head[kind], wt=wt)
                    loss.backward()
                    loss_win += nll
                    orig_win += ((lab >= 0).sum() + (lab >= PP.BASE).sum()).double()
                    tok_win += real; flop_win += real * fl[kind][0] + pairs * fl[kind][1]
                    continue
                with torch.no_grad():
                    ht = t_hid[kind](ids_t.view_as(ids_s), pos, mask[:2])
                if composer is not None:
                    loss, nll = PP.pair_kd(h, gout.to(torch.bfloat16), model.embed, t_E[kind], ht, lab, i1, a1, v2, kd_a[kind], pdb.dev(dev))
                elif pd.N:
                    loss, nll = PP.pair_kd(h, model.pair_rows("out").to(torch.bfloat16), model.embed, t_E[kind], ht, lab, i1, a1, v2, kd_a[kind], PD)
                else:  # literal control: student row = teacher row, pair_kd = fused_kd exactly (checked to 1e-7 relative); the fused kernel is faster
                    loss, nll = fused_kd(h, ht, model.embed.to(torch.bfloat16), lab, kd_a[kind], Wt=t_E[kind])
                loss.backward()
                if composer is not None:  # the input rows' gradient (on the leaf hidden() read) into the composer
                    fin.backward(model.pair_in.grad); model.pair_in.grad = None
                loss_win += nll
                orig_win += ((lab >= 0).sum() + (lab >= PP.BASE).sum()).double()
                tok_win += real; flop_win += real * fl[kind][0] + pairs * fl[kind][1]
                continue
            batch, real, pairs, kind = next(loader)
            if a.phase_times:
                ph.append(time.time()); ph_pairs = pairs
            cnt += int((batch[3] >= 0).sum())
            st_real += real
            ids, pos, lab, mask = one(*to_dev(batch))
            h = hidden(ids, pos, mask)
            if t_hid[kind] is not None:
                with torch.no_grad():
                    ht = t_hid[kind](ids, pos, mask[:2])  # teachers are not strided
                loss, nll = fused_kd(h, ht, model.embed.to(torch.bfloat16), lab, kd_a[kind], Wt=t_W[kind])
                loss.backward()
                loss_win += nll  # logged loss stays the hard-label NLL per token
            else:
                loss = fused_ce(h, model.embed.to(torch.bfloat16), lab, a.T // 4)
                loss.backward()  # sum of token NLLs; divided by the global token count after the all-reduce
                loss_win += loss.detach()
            tok_win += real; flop_win += real * fl[kind][0] + pairs * fl[kind][1]
        flat[-1] = cnt
        if a.phase_times:
            torch.cuda.synchronize(); ph.append(time.time())
        dist.all_reduce(flat)
        if a.phase_times:
            torch.cuda.synchronize(); ph.append(time.time())
        g = flat[:-1]
        g.div_(flat[-1])  # global mean NLL per token
        g.mul_(torch.clamp(1.0 / (g.norm() + 1e-6), max=1.0))  # clip the global grad norm to 1
        opt.step(); sched.step(); flat.zero_()
        if a.step_stats:  # this step over all ranks: NLL per token (bits) and mean unit length (real = tokens + units)
            sv = torch.stack([(loss_win - st_nll0).double(), torch.tensor(float(cnt), device=dev, dtype=torch.float64),
                              torch.tensor(float(st_real - cnt), device=dev, dtype=torch.float64)])
            dist.all_reduce(sv)
            st_hist.append(torch.stack([sv[0] / sv[1] / math.log(2), sv[1] / sv[2]]))
        if a.phase_times:  # seconds per step: loader wait, forward + backward, all-reduce (includes waiting for the slowest rank), optimizer
            torch.cuda.synchronize(); ph.append(time.time())
            v = torch.tensor([ph[1] - ph[0], ph[2] - ph[1], ph[3] - ph[2], ph[4] - ph[3], ph_pairs / 1e9], device=dev, dtype=torch.float64)
            vmax, vmin = v.clone(), v.clone()
            dist.all_reduce(v); dist.all_reduce(vmax, op=dist.ReduceOp.MAX); dist.all_reduce(vmin, op=dist.ReduceOp.MIN)
            ph_sum = ph_sum + torch.stack([v / world, vmax, vmin]) if step > start else torch.stack([v / world, vmax, vmin]); ph_n = ph_n + 1 if step > start else 1
            if (step + 1) % a.log_every == 0:
                emit(dict(event="phase_times", step=step + 1, cols=["loader", "fwd_bwd", "all_reduce", "optimizer", "attn_pairs_1e9"],
                          mean_over_ranks=[round(x, 4) for x in (ph_sum[0] / ph_n).tolist()], max_over_ranks=[round(x, 4) for x in (ph_sum[1] / ph_n).tolist()],
                          min_over_ranks=[round(x, 4) for x in (ph_sum[2] / ph_n).tolist()]))
                ph_sum, ph_n = torch.zeros_like(ph_sum), 0
        n_win += cnt
        if (step + 1) % a.log_every == 0 or step + 1 == steps:
            torch.cuda.synchronize()
            dt = time.time() - t0
            extra = {}
            if a.step_stats and len(st_hist) > 1:  # over the steps since the last log line (use --log-every 64 with --balance-steps 64)
                h = torch.stack(st_hist).cpu().numpy(); st_hist.clear()
                extra = dict(step_bits_mean=float(h[:, 0].mean()), step_bits_std=float(h[:, 0].std()), step_bits_min=float(h[:, 0].min()),
                             step_bits_max=float(h[:, 0].max()), unit_len_mean=float(h[:, 1].mean()), unit_len_step_std=float(h[:, 1].std()),
                             unit_len_step_min=float(h[:, 1].min()), unit_len_step_max=float(h[:, 1].max()))
            if pd is not None:  # bits per original token = event NLL sum / original tokens of the label events
                extra["events_per_orig_token"] = n_win / max(1.0, orig_win.item())
                extra["bits_per_orig_token"] = loss_win.item() / math.log(2) / max(1.0, orig_win.item())
                orig_win.zero_()
            emit(dict(event="train", step=step + 1, loss=loss_win.item() / max(1, n_win), lr=sched.get_last_lr()[0],
                      tok_s_gpu=tok_win / dt, mfu=flop_win / dt / PEAK, mem_gb=torch.cuda.max_memory_allocated() / 1e9,
                      tokens_seen=(step + 1) * a.B * a.accum * world * a.T, **extra))
            t0, tok_win, flop_win, n_win = time.time(), 0, 0.0, 0
            loss_win.zero_()
        if a.eval_every and (step + 1) % a.eval_every == 0 and step + 1 < steps:
            evaluate(step + 1); t0 = time.time()
        if (a.save_every and (step + 1) % a.save_every == 0) or (a.merge_saves and a.merge_every and (step + 1) % a.merge_every == 0):
            save(step + 1); t0 = time.time()  # --merge-every steps save too, so merged_step<N> exists at every multiple of it
    if a.eval_every:
        evaluate(steps)
    save(steps, final=True)
    emit(dict(event="done", step=steps))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
