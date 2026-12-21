"""General speculative draft head on a frozen coder trunk (report 02 Sec. 6.2.4, 6.6, 6.7 Stage 2).

The coder verifies drafts exactly, so what matters is the head's top-1 accuracy against the TRUE token at draft depths
1..D (about 60% at depth 1 is needed for a 1.3x unzip speed-up, report 02 Sec. 6.2.4). "General": trained on about 40%
FineWeb-Edu tokens and 60% agent-log tokens (water-filled: one shared per-source cap, so small sources are taken whole and
large ones are capped), evaluated on agent logs (valmix, PairLogsLong), FineWeb-Edu and enwik8.

Architecture (choice from the Sec. 6 evidence). Recurrent draft head with a slim attention memory, as in probe 4:
- Sec. 6.2.3 / Table 15: the attention-free recurrent MLP stays at 41-44% depth-1 top-1 whether trained on 3M or 34M
  tokens; tenfold more data moved it 3 points, so the limit is architectural: h_{t-1} was computed to predict x_t, and
  what follows x_t is often a copy from the context keyed on x_t, which needs a lookup with x_t in the query.
- Sec. 6.2.4: probe 4 (the same MLP head plus one attention read per draft step over a memory of verified positions)
  ended at 36.5% after only 1,780 steps with its loss still falling (3.3-3.9 nats against 2.2-2.5 for the MLP head):
  inconclusive, undertrained. It is the only design that can express induction-style copying, and the EAGLE family
  (Sec. 6.4, Table 19, closest fit) also reads the context with attention. So this script trains probe 4's design at
  about 100x its training budget (billions of streamed tokens on 8 GPUs instead of 25M on one), which is the test
  Sec. 6.2.4 left open.
Head (per chain started at row position p, whose hidden h_p predicted the now-known token x_{p+1}):
  s_0 = W_in RMSNorm(h_p); step j = 1..D: s += W_e RMSNorm(E(x_{p+j}))   (true token = the draft while the chain is accepted)
                                         s += W_o Attn(W_q RMSNorm(s); memory entries g <= p - 1 of the same unit)
                                         s += MLP_b(s) for b in blocks;  q_j = softmax(RMSNorm(W_out s) [E_fast; e_esc]^T)
  Memory entry g: key from (h_g, x_{g+1}), value from (h_g, x_{g+1}, x_{g+2}); NH x DH = 8 x 64 (2 KB per token, 1.8% of the
  trunk's KV), computed once per row; entry g needs x_{g+2} verified, hence g <= p - 1 (matches probe4.py's shift). Four of
  the eight heads get a fixed ALiBi recency bias (slopes 2^-4 .. 2^-13 per token) so the copy lookup can prefer the most
  recent match (probe 4 had no position signal); the other four are position-free.
  Output: frozen tied embedding rows of the 32,768 most frequent training tokens + one escape row (fixed: the scaled mean of
  the other rows' embeddings; the trainable W_out learns when to point at it); a target outside the fast set is a miss
  (Sec. 6.3.3, probe2.py).
Training: trunk hidden states on the fly (fast qwen3.py path, FA4 varlen, compiled, no_grad, no trunk logits); chains
  start at a random FRAC of the positions of every packed row (static count per row, sorted), unrolled D steps with the
  head's own states and true tokens (the inference condition under exact acceptance); loss = depth-weighted CE to the
  true token (weights DECAY^(j-1), normalised; depth 1 weighted most, where rounds are lost), computed with the fused
  chunked CE of qwen3.py over [fast + escape] rows (no logits stored). The acceptance-weighted loss and the n-gram
  proposal input of Sec. 6.6 are not used here (CE first; both can be added once the head clears 60%).
Eval (every --eval-every steps and at the end): teacher-forced top-1 by depth 1..D with chains at every position, bits of
  the true token (escape: uniform over the rest), mean accepted length of an 8-token chain (sum over j of prod_{i<=j}
  correct_i), and the trunk's own top-1, on valmix (probe.py's 8 validation sources, 80K tokens each, seed 1), PairLogsLong
  (2 files, minified, as Table 15), FineWeb-Edu validation docs and enwik8 (2 x 1 MB).
Throughput: tokens/s per GPU counts real trunk tokens; MFU = executed FLOPs / (989 TFLOP/s x time): trunk forward 2 N_lin
  + 4 n_heads head_dim per causal pair; head 6 N_head per chain step (forward + both backward GEMMs), 4 V' d for the CE
  (frozen rows: forward + dL/dh), memory projections 6 N_mem per position, memory attention 12 NH DH per (query, entry) pair.
v15b mode (--heal-args, ilogs-gpu-v15.3 / v16 trunk): the training rows are exactly those of the trunk's heal run (its
  --data-cache pickle: sources, caps, cuts, B, T), built by data.BatchLoader with its splice (B = one marker per GB hole);
  rows longer than T (32K units) are skipped (one compiled shape). The trunk runs under its QAT spec (config ilogs_qat), as
  the int file's source. --kd w: loss = (1 - w) CE(true token) + w CE(trunk argmax) (hard KD from the trunk). Eval sets:
  valmix from the heal cache's validation units, the held-out engine GB streams (agent / syslog test halves, markers fed,
  marker targets masked), PairLogsLong and enwik8 at 8K. Eval adds accepted-of-k (k = 3, 5, 7; chain at every start).
Resume: OUT/head_last.pt (head, optimizer, step, fast vocabulary); rerunning with the same OUT continues.
Run (1 node): torchrun --standalone --nproc_per_node 8 -m ilogs_research.finetune.draft_head --out OUT --trunk MERGED_DIR [options]
"""
import argparse, datetime, json, math, os, sys, time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from ilogs_research.finetune import data as D
from ilogs_research.finetune.qwen3 import fused_ce, load
from ilogs_research.finetune.train import PEAK, REPO, SegCorpus, seg_rows

NH, DH = 8, 64
KS = (3, 5, 7)  # accepted-of-k in eval
SLOPES = [0.0, 0.0, 0.0, 0.0, 2 ** -4, 2 ** -7, 2 ** -10, 2 ** -13]
VAL_SRC = ["swe_chat", "codex_desktop", "terminal_trials", "forum_swarm", "dataclaw_pom", "openresearcher", "pybot_swarm", "longtail_swe"]
flex = torch.compile(flex_attention, dynamic=False)


class DraftHead(nn.Module):
    def __init__(self, d=1024, w=1536, ff=4096, nb=2, gamma=None, layers=1):
        super().__init__()
        self.nh, self.ne, self.nq = nn.RMSNorm(d), nn.RMSNorm(d), nn.RMSNorm(w)
        self.inp, self.emb = nn.Linear(d, w), nn.Linear(d, w, bias=False)
        self.mk, self.mv = nn.Linear(2 * d, NH * DH, bias=False), nn.Linear(3 * d, NH * DH, bias=False)
        self.q, self.o = nn.Linear(w, NH * DH, bias=False), nn.Linear(NH * DH, w, bias=False)
        self.blocks = nn.ModuleList(nn.Sequential(nn.RMSNorm(w), nn.Linear(w, ff), nn.SiLU(), nn.Linear(ff, w)) for _ in range(nb))
        self.out, self.no = nn.Linear(w, d), nn.RMSNorm(d)
        if gamma is not None:
            self.no.weight.data.copy_(gamma)
        nn.init.zeros_(self.o.weight)
        for b in self.blocks:
            nn.init.zeros_(b[3].weight); nn.init.zeros_(b[3].bias)
        # layers > 1: per draft step, further (memory read + MLP blocks) layers with their own query / output / blocks,
        # reading the same memory keys / values (xl.{l-1}.nq / q / o / blocks)
        self.xl = nn.ModuleList()
        for _ in range(layers - 1):
            m = nn.Module()
            m.nq, m.q, m.o = nn.RMSNorm(w), nn.Linear(w, NH * DH, bias=False), nn.Linear(NH * DH, w, bias=False)
            m.blocks = nn.ModuleList(nn.Sequential(nn.RMSNorm(w), nn.Linear(w, ff), nn.SiLU(), nn.Linear(ff, w)) for _ in range(nb))
            nn.init.zeros_(m.o.weight)
            for b in m.blocks:
                nn.init.zeros_(b[3].weight); nn.init.zeros_(b[3].bias)
            self.xl.append(m)
        self.register_buffer("slopes", torch.tensor(SLOPES), persistent=False)

    def n_linear(self):
        """(params applied per chain step, params applied per memory position) for the FLOP count."""
        step = self.emb.weight.numel() + self.q.weight.numel() + self.o.weight.numel() + self.out.weight.numel() + \
            sum(b[1].weight.numel() + b[3].weight.numel() for b in self.blocks) + \
            sum(m.q.weight.numel() + m.o.weight.numel() + sum(b[1].weight.numel() + b[3].weight.numel() for b in m.blocks) for m in self.xl)
        return step, self.mk.weight.numel() + self.mv.weight.numel()

    def forward(self, h, E, ids, qpos, bm, depth):
        """h [B, T, d] trunk hidden (bf16), E frozen embedding, ids [B, T], qpos [B, P] sorted chain starts, bm = memory_mask().
        Returns head output features [depth, B, P, d] (before the output rows)."""
        B, T, d = h.shape
        P = qpos.shape[1]
        ar = torch.arange(T, device=h.device)
        e1 = F.embedding(ids.roll(-1, 1), E)  # x_{g+1}
        e2 = F.embedding(ids.roll(-2, 1), E)  # x_{g+2}
        hn, e1n = self.nh(h), self.ne(e1)
        k = self.mk(torch.cat([hn, e1n], -1)).view(B, T, NH, DH).transpose(1, 2)
        v = self.mv(torch.cat([hn, e1n, self.ne(e2)], -1)).view(B, T, NH, DH).transpose(1, 2)
        slopes = self.slopes

        def score_mod(score, b, hh, qi, kv):
            return score - slopes[hh] * (qpos[b, qi] - kv).to(score.dtype)

        hq = torch.gather(h, 1, qpos[..., None].expand(B, P, d))
        s = self.inp(self.nh(hq))
        feats = []
        for j in range(1, depth + 1):
            x = torch.gather(ids, 1, (qpos + j).clamp(max=T - 1))
            s = s + self.emb(self.ne(F.embedding(x, E)))
            q = self.q(self.nq(s)).view(B, P, NH, DH).transpose(1, 2)
            a = flex(q, k, v, score_mod=score_mod, block_mask=bm).transpose(1, 2).reshape(B, P, NH * DH)
            s = s + self.o(a)
            for blk in self.blocks:
                s = s + blk(s)
            for m in self.xl:
                q = m.q(m.nq(s)).view(B, P, NH, DH).transpose(1, 2)
                a = flex(q, k, v, score_mod=score_mod, block_mask=bm).transpose(1, 2).reshape(B, P, NH * DH)
                s = s + m.o(a)
                for blk in m.blocks:
                    s = s + blk(s)
            feats.append(self.no(self.out(s)))
        return torch.stack(feats)


def memory_mask(doc, qpos, window=0):
    """Flex block mask: chain start p reads memory entries g < p of its own unit (only g >= p - window if window > 0)."""
    qdoc = torch.gather(doc, 1, qpos)

    def mask_mod(b, hh, qi, kv):
        m = (doc[b, kv] == qdoc[b, qi]) & (kv < qpos[b, qi])
        return m & (kv >= qpos[b, qi] - window) if window > 0 else m

    return create_block_mask(mask_mod, doc.shape[0], None, qpos.shape[1], doc.shape[1], device=doc.device, _compile=True)


def targets(lab, doc, qpos, depth, vmap):
    """Head-vocabulary targets [depth, B, P] (-100 = no target in the same unit): depth j predicts lab[p + j] = ids[p + j + 1]."""
    T = lab.shape[1]
    qdoc = torch.gather(doc, 1, qpos)
    out = []
    for j in range(1, depth + 1):
        i = (qpos + j).clamp(max=T - 1)
        y = torch.gather(lab, 1, i)
        ok = (y >= 0) & (torch.gather(doc, 1, i) == qdoc) & (qpos + j < T)
        out.append(torch.where(ok, vmap[y.clamp(min=0)], torch.full_like(y, -100)))
    return torch.stack(out)


def water_fill(avail, total):
    """Shared cap c with sum(min(avail_s, c)) = total (all sources whole if they sum to less)."""
    v = np.sort(np.array(list(avail.values()), np.float64))
    if v.sum() <= total:
        return float(v.max())
    lo, hi = 0.0, float(v.max())
    for _ in range(100):
        c = (lo + hi) / 2
        lo, hi = (c, hi) if np.minimum(v, c).sum() < total else (lo, c)
    return hi


def corpus_segs(c, sources, split, per_source, seed, seg=D.SEG):
    """probe.py's held-out segment sample: per source, shuffled docs, first up to 4 segments of each, until per_source tokens."""
    rng = np.random.default_rng(seed)
    out = []
    for s in sources:
        idx = np.nonzero((c.docs["split"] == split) & (c.src == s))[0]
        idx = idx[rng.permutation(len(idx))]
        got = 0
        for i in idx:
            dd = c.docs[i]
            for k in range(min((int(dd["ntok"]) + seg - 1) // seg, 4)):
                n = min(seg, int(dd["ntok"]) - k * seg)
                if n < 64:
                    continue
                out.append(np.asarray(c.tokens(int(c.fid[i]), int(dd["offset"]) + k * seg, n), np.int64))
                got += n
            if got >= per_source:
                break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--trunk", default="/data20/chandan.singh/runs/lp03_ft/heal_drop8_kd/merged", help="frozen HF-format coder (any layer count)")
    ap.add_argument("--mix-tokens", type=float, default=3e9, help="train tokens selected (agent logs + general)")
    ap.add_argument("--general-frac", type=float, default=0.4, help="share of fineweb_edu tokens in the mix")
    ap.add_argument("--caps", default=None, help='JSON {source: cap} overriding the water-filled mix')
    ap.add_argument("--T", type=int, default=16512)
    ap.add_argument("--B", type=int, default=4, help="rows per GPU per step")
    ap.add_argument("--frac", type=float, default=0.25, help="share of row positions that start a training chain")
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--decay", type=float, default=0.8, help="depth weight decay of the CE")
    ap.add_argument("--width", type=int, default=1536)
    ap.add_argument("--ff", type=int, default=4096)
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--vocab", type=int, default=32768, help="fast output rows (plus 1 escape row; 32767 makes 32,768 rows, a multiple of 64)")
    ap.add_argument("--mem-window", type=int, default=0, help="memory reads only the last W verified positions (0 = whole unit)")
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--max-minutes", type=float, default=0, help="stop training (then final eval + save) after this wall time; 0 = off")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-scale", type=float, default=1.0, help="shrink eval sets (smoke tests)")
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--heal-args", default=None, help="v15b mode: the trunk's heal run args.json (its data cache, splice, QAT)")
    ap.add_argument("--kd", type=float, default=0.0, help="weight of the CE to the trunk's argmax (hard KD); 1 - kd on the true token")
    ap.add_argument("--kd-full", type=float, default=-1.0, help=">= 0: loss = (1 - w) KL(trunk softmax || head) + w CE(true token) "
                    "per depth (trunk distribution on the fast rows, the rest of its mass on the escape row); replaces --kd")
    ap.add_argument("--layers", type=int, default=1, help="head layers per draft step (memory read + MLP blocks each)")
    ap.add_argument("--accum", type=int, default=1, help="micro-batches per optimizer step (1 GPU with the batch of 4)")
    ap.add_argument("--heldout-segs", type=int, default=64, help="v15b mode: 8K segments of each held-out GB stream in eval")
    a = ap.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(dev)
    torch.manual_seed(a.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch._dynamo.config.cache_size_limit = 64
    torch._dynamo.config.recompile_limit = 64
    out = Path(a.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    log = open(out / "log.jsonl", "a") if rank == 0 else None
    T0 = time.time()

    def emit(rec):
        if rank == 0:
            rec["time_et"] = datetime.datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M:%S")
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()

    # ---------------------------------------------------------------- data (catalog sources only; never TOKENIZER_ONLY)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.trunk)
    eos = tok.eos_token_id
    evals = {}

    def add_eval(name, segs):
        u, r = seg_rows(segs, a.T)
        evals[name] = (SegCorpus(segs), u, r)

    sc = a.eval_scale
    splice = None
    if a.heal_args:
        corpus, units, my_rows, splice = heal_data(a, rank, world, emit, add_eval, tok)
    else:
        corpus, units, my_rows = default_data(a, rank, world, emit, add_eval)
    from ilogs_research.minify import minify_exact
    cut = lambda ids: [np.asarray(ids[s:s + D.SEG], np.int64) for s in range(0, len(ids), D.SEG)]
    segs = []
    for f in ("entire-97a8457ea218b225", "entire-e389a4297c937e50"):
        raw, _ = minify_exact(Path(f"/data20/chandan.singh/data/pairlogs/sessions/{f}.jsonl").read_bytes())
        segs += cut(tok(raw.decode("utf-8"), add_special_tokens=False)["input_ids"])
    add_eval("pairlogs_long2", segs[:max(1, int(len(segs) * sc))])
    segs = []
    for k in range(2):
        raw = Path(f"/data20/chandan.singh/data/enwik8/enwik8_{k}.xml").read_bytes()
        segs += cut(tok(raw.decode("utf-8", "ignore"), add_special_tokens=False)["input_ids"])
    add_eval("enwik8_long2", segs[:max(1, int(len(segs) * sc))])
    emit(dict(event="eval_sets", **{k: int(v[1][:, 2].sum()) for k, v in evals.items()}))
    _main_rest(a, rank, world, dev, out, emit, log, T0, tok, eos, corpus, units, my_rows, splice, evals)


def default_data(a, rank, world, emit, add_eval):
    """report 02 Table 25 mix: water-filled agent sources + general text. -> (corpus, units, my_rows) (rows of unit indices)."""
    sys.path.insert(0, str(REPO / "data" / "agent_logs"))
    import catalog
    sources = sorted(s for s in {**catalog.SOURCES, **catalog.GENERAL} if (D.TOK_ROOT / s).is_dir())
    assert not set(sources) & set(catalog.TOKENIZER_ONLY)
    general = [s for s in sources if s in catalog.GENERAL]
    corpus = D.Corpus(sources)
    tr = corpus.docs["split"] == 0
    avail = {s: int(corpus.docs["ntok"][tr & (corpus.src == s)].sum()) for s in sources}
    if a.caps:
        caps = json.loads(a.caps)
    else:
        agent = {s: v for s, v in avail.items() if s not in general and v > 0}
        cap = water_fill(agent, (1 - a.general_frac) * a.mix_tokens)
        agent_tot = sum(min(v, cap) for v in agent.values())
        gen_tot = agent_tot * a.general_frac / (1 - a.general_frac)
        caps = {"*": int(cap), **{s: int(gen_tot / len(general)) for s in general}}
    train_docs = corpus.select(0, caps, seed=a.seed)
    units = corpus.units(train_docs)
    rows = D.pack(units, a.T, seed=a.seed)
    per_src = {s: int(corpus.docs["ntok"][train_docs][corpus.src[train_docs] == s].sum()) for s in sources}
    ntr = sum(per_src.values())
    steps_pass = len(rows) // (a.B * world)
    emit(dict(event="data", sources=len(sources), caps=caps, train_tokens=ntr, general_share=sum(per_src[s] for s in general) / max(1, ntr),
              tokens_per_source=per_src, units=len(units), rows=len(rows), steps=a.steps, steps_per_pass=steps_pass,
              tokens_per_step=a.B * world * a.T))
    my_rows = [rows[i] for i in range(rank, len(rows), world)]
    if a.steps > steps_pass:
        rng = np.random.default_rng(a.seed + 1)
        base = list(my_rows)
        while len(my_rows) < a.steps * a.B:
            my_rows += [base[i] for i in rng.permutation(len(base))]

    add_eval("valmix", corpus_segs(corpus, VAL_SRC, 1, int(80_000 * a.eval_scale), seed=1))
    add_eval("fineweb_edu", corpus_segs(corpus, general, 1, int(600_000 * a.eval_scale), seed=1))
    return corpus, units, my_rows


def heal_data(a, rank, world, emit, add_eval, tok):
    """v15b mode: the heal run's cached units and batches (train.py --data-cache spec), its splice. -> (corpus, units,
    my_rows: per step a list of rows (unit index lists), splice dict)."""
    import hashlib, pickle
    from ilogs_research.finetune.train import FileCorpus
    h = json.loads(Path(a.heal_args).read_text())
    root = Path(h["tok_root"]) if "/" in h["tok_root"] else D.TOK_ROOT.parent / h["tok_root"]
    spec = [h["sources"], str(root), h["general"], h["tokonly_sources"], h["caps"], h["cuts"], h["seed"], h["cap_units"],
            h["general_share"], h["T"], h["B"], h["eval_tokens"], h["eval_only"]]
    cpath = Path(h["data_cache"]) / (hashlib.sha1(json.dumps(spec).encode()).hexdigest()[:16] + ".pkl")
    cache = pickle.loads(cpath.read_bytes())
    assert cache["spec"] == spec and h["T"] == a.T, "heal cache spec / T mismatch"
    corpus = FileCorpus(cache["files"], cache["counts"])
    a.B = h["B"]  # the heal run's micro-batches (rows per GPU per step)
    units, batches = cache["units"], cache["batches"]
    fits = [(k, rs) for k, rs in batches if all(int(units[r, 2].sum()) + len(r) <= a.T for r in rs) and len(rs) == h["B"]]
    my = fits[rank::world]
    if a.steps * a.accum > len(my):
        rng = np.random.default_rng(a.seed + 1)
        base = list(my)
        while len(my) < a.steps * a.accum:
            my += [base[i] for i in rng.permutation(len(base))]
    splice = dict(mode=h["splice"], rate=h["splice_rate"], seed=h["seed"], ctx=h["splice_ctx"], m_far=h["splice_min"]) if h["splice"] != "none" else None
    emit(dict(event="data", heal_cache=str(cpath), batches=len(batches), batches_fit_T=len(fits), rows_per_step=h["B"] * world,
              train_tokens_one_pass=int(sum(units[r, 2].sum() for _, rs in fits for r in rs)), splice=splice, steps=a.steps,
              steps_per_pass=len(fits) // world, tokens_per_step=h["B"] * world * a.T))
    vs = []  # valmix: the cache's validation units of VAL_SRC, first 80K tokens each
    for s, u, _nb, _cb in cache["vals"]:
        if s in VAL_SRC:
            got = 0
            for fid, off, n in u:
                n = min(int(n), D.SEG)
                vs.append(np.asarray(corpus.tokens(int(fid), int(off), n), np.int64)); got += n
                if got >= 80_000 * a.eval_scale:
                    break
    add_eval("valmix", vs)
    from ilogs_research.finetune import archive_gains as AG
    for name in ("agent", "syslog"):  # held-out engine GB streams (test half of the alternate-file split), markers fed
        r = f"/data20/chandan.singh/data/heldout_engine/{name}"
        files = sorted(f for f in os.listdir(r) if f.endswith(".txt"))[1::2]
        st, _, _ = AG.stream_of_texts(tok, [open(f"{r}/{f}", encoding="utf-8", errors="replace").read() for f in files], D.SEG)
        add_eval(f"heldout_{name}", [np.asarray(x, np.int64) for x in AG.segments(st, D.SEG)[:a.heldout_segs]])
    return corpus, units, [rs for _, rs in my], splice


def _main_rest(a, rank, world, dev, out, emit, log, T0, tok, eos, corpus, units, my_rows, splice, evals):

    # ---------------------------------------------------------------- trunk, fast vocabulary, head
    trunk = load(a.trunk, 0, 0, dev, attn="fa4")
    trunk.requires_grad_(False)
    c = trunk.config
    if a.heal_args and c.get("ilogs_qat"):  # the int file's source forward (archive_gains.Tuner does the same)
        from ilogs_research.finetune import qwen3 as Q
        Q.set_qat(",".join(f"{k}={v}" for k, v in c["ilogs_qat"].items()))
        emit(dict(event="qat", spec=Q.QAT))
    E = trunk.embed  # [V, d] bf16, frozen
    V, d = E.shape
    hidden = torch.compile(trunk.hidden, dynamic=False)
    ck = out / "head_last.pt"
    st = torch.load(ck, map_location=dev) if ck.exists() else None
    if st is not None:
        keep = st["keep"].to(dev)
    else:
        keep = torch.zeros(a.vocab, dtype=torch.long, device=dev)
        if rank == 0:  # token frequencies over a seeded sample of the training mix
            rng = np.random.default_rng(a.seed + 7)
            cnt = np.zeros(V, np.int64)
            for ui in rng.permutation(len(units))[:3000]:
                fid, off, n = units[ui]
                cnt += np.bincount(np.asarray(corpus.tokens(int(fid), int(off), int(n)), np.int64), minlength=V)[:V]
            keep = torch.from_numpy(np.sort(np.argsort(-cnt, kind="stable")[:a.vocab])).to(dev)
            emit(dict(event="vocab", sample_tokens=int(cnt.sum()), coverage=float(cnt[keep.cpu().numpy()].sum() / cnt.sum())))
        dist.broadcast(keep, 0)
    K = len(keep)
    vmap = torch.full((V,), K, dtype=torch.long, device=dev); vmap[keep] = torch.arange(K, device=dev)
    rest = torch.ones(V, dtype=torch.bool, device=dev); rest[keep] = False
    esc = E[rest].float().mean(0)
    esc = (esc / esc.norm() * E.float().norm(dim=1).mean()).to(E.dtype)
    Wh = torch.cat([E[keep], esc[None]]).contiguous()  # [K + 1, d] frozen output rows
    ESC_NATS = math.log(int(rest.sum()))

    torch.manual_seed(a.seed)
    head = DraftHead(d, a.width, a.ff, a.blocks, gamma=trunk.norm.weight.float(), layers=a.layers).to(dev)
    params = list(head.parameters())
    nparam = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / a.warmup) *
                                              (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / max(1, a.steps))))))
    start, history = 0, []
    if st is not None:
        head.load_state_dict(st["head"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        start, history = st["step"], st.get("history", [])
    head_c = torch.compile(head, dynamic=False)
    dw = torch.tensor([a.decay ** j for j in range(a.depth)], device=dev); dw = dw / dw.sum()

    # FLOPs
    nl = c["num_hidden_layers"]
    lin = nl * (d * (c["num_attention_heads"] + 2 * c["num_key_value_heads"]) * c["head_dim"] +
                c["num_attention_heads"] * c["head_dim"] * d + 3 * d * c["intermediate_size"])
    n_step, n_mem = head.n_linear()
    P = int(round(a.T * a.frac / 128)) * 128
    f_tok = 2 * lin + 6 * n_mem  # per row position (trunk forward, memory projections fwd + bwd)
    f_chain = a.depth * (6 * n_step + 4 * (K + 1) * d)  # per chain start
    f_pair, f_qpair = 4 * c["num_attention_heads"] * c["head_dim"] * nl, a.depth * 12 * NH * DH
    emit(dict(event="model", trunk=a.trunk, trunk_layers=nl, head_params=nparam, out_rows=K + 1, chains_per_row=P,
              flops_per_token=f_tok, flops_per_chain=f_chain, world=world, start_step=start))

    def to_dev(batch):
        ids, pos, doc, lab = (x.to(dev, non_blocking=True) for x in batch)
        return ids, pos, doc.to(torch.int32), lab

    def sample_qpos(lab, Pn):
        """Pn sorted chain starts per row among positions with a depth-1 target (falls back to any position)."""
        B, T = lab.shape
        ok = torch.zeros_like(lab, dtype=torch.bool); ok[:, :-1] = (lab[:, :-1] >= 0) & (lab[:, 1:] >= 0)
        r = torch.rand(B, T, device=dev) + ok.float()  # valid positions first
        return torch.topk(r, Pn, dim=1).indices.sort(1).values

    @torch.no_grad()
    def evaluate(step):
        head.eval()
        res = {}
        for name, (cc, u, r) in evals.items():
            mine = r[rank::world]
            acc = torch.zeros(4 * a.depth + 4 + len(KS), device=dev, dtype=torch.float64)  # correct, valid, nll per depth; trunk ok, trunk n, acc-len sum, chains
            for x in mine + [[]] * (math.ceil(len(r) / world) - len(mine)):
                ids, pos, doc, lab = to_dev([torch.from_numpy(z[None]) for z in D.make_row(cc, u, x, a.T, eos)])
                h = hidden(ids, pos, trunk.make_mask(doc, a.T))
                qpos = torch.arange(a.T, device=dev)[None]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    f = head_c(h, E, ids, qpos, memory_mask(doc, qpos, a.mem_window), a.depth)[:, 0]  # [D, T, d]
                y = targets(lab, doc, qpos, a.depth, vmap)[:, 0]  # [D, T]
                ok_all = torch.zeros(a.depth, a.T, dtype=torch.bool, device=dev)
                for j in range(a.depth):
                    for s0 in range(0, a.T, 4128):
                        lg = (f[j, s0:s0 + 4128].to(Wh.dtype) @ Wh.T).float()
                        lp = lg.log_softmax(-1)
                        yy = y[j, s0:s0 + 4128]; v = yy >= 0; yc = yy.clamp(min=0)
                        ok = (lp.argmax(-1) == yc) & (yc < K) & v
                        ok_all[j, s0:s0 + 4128] = ok
                        nll = -(lp.gather(1, yc[:, None])[:, 0]) + (yc == K).float() * ESC_NATS
                        acc[j] += ok.sum(); acc[a.depth + j] += v.sum(); acc[2 * a.depth + j] += (nll * v).sum()
                for s0 in range(0, a.T, 4128):  # the trunk's own top-1 (full vocabulary)
                    t = lab[0, s0:s0 + 4128]; v = t >= 0
                    acc[3 * a.depth] += ((h[0, s0:s0 + 4128] @ E.T).argmax(-1) == t)[v].sum(); acc[3 * a.depth + 1] += v.sum()
                full = (y >= 0).all(0)  # chains with all D targets in the unit: accepted length of a D-token draft
                cp = ok_all.int().cumprod(0)
                acc[3 * a.depth + 2] += cp.sum(0)[full].sum(); acc[3 * a.depth + 3] += full.sum()
                for i, k in enumerate(KS):  # accepted of a k-token draft (k <= depth), chains with all k targets in the unit
                    acc[4 * a.depth + 4 + i] += cp[:k].sum(0)[full].sum()
            dist.all_reduce(acc)
            A = acc.cpu().numpy(); n = np.maximum(A[a.depth:2 * a.depth], 1)
            res[name] = dict(top1=[round(float(x), 4) for x in A[:a.depth] / n],
                             bits=[round(float(x), 3) for x in A[2 * a.depth:3 * a.depth] / n / math.log(2)],
                             trunk_top1=round(float(A[3 * a.depth] / max(1, A[3 * a.depth + 1])), 4),
                             accept_len=round(float(A[3 * a.depth + 2] / max(1, A[3 * a.depth + 3])), 4), targets=int(n[0]),
                             accepted_of_k={k: round(float(A[4 * a.depth + 4 + i] / max(1, A[3 * a.depth + 3])), 4) for i, k in enumerate(KS)})
        head.train()
        emit(dict(event="eval", step=step, **{k: v["top1"][:4] for k, v in res.items()}))
        history.append(dict(step=step, time_et=datetime.datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M:%S"), **res))
        if rank == 0:
            (out / "results.json").write_text(json.dumps(dict(args=vars(a), trunk_layers=nl, head_params=nparam, history=history), indent=1))
        return res

    def save(step, final=False):
        if rank == 0:
            sd = dict(head=head.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step, keep=keep.cpu(),
                      history=history, args=vars(a))
            torch.save(sd, str(ck) + ".tmp"); os.replace(str(ck) + ".tmp", ck)
            if final:
                torch.save(dict(head=head.state_dict(), keep=keep.cpu(), esc=esc.cpu(), args=vars(a), trunk=a.trunk), out / "head.pt")
        dist.barrier()

    # ---------------------------------------------------------------- train
    flat = torch.zeros(nparam, device=dev, dtype=torch.float32)
    off = 0
    for p in params:
        p.grad = flat[off:off + p.numel()].view_as(p); off += p.numel()
    if start == 0 and a.eval_every:
        evaluate(0)
    if a.heal_args:
        loader = iter(D.BatchLoader(corpus, units, [(0, rs) for rs in my_rows[start * a.accum:]], a.T, eos, splice=splice))
    else:
        loader = iter(D.Loader(corpus, units, my_rows[start * a.B:], a.B, a.T, eos))
    t0, tok_win, flop_win = time.time(), 0, 0.0
    loss_win = torch.zeros(a.depth, device=dev); n_win = 0
    qsum_win = torch.zeros((), device=dev, dtype=torch.float64)
    step = start
    from torch.utils.checkpoint import checkpoint

    def kl_rows(fr, tl, valid):  # sum over rows of KL(teacher || head) on the fast rows + escape
        lq = (fr.to(torch.bfloat16) @ Wh.T).float().log_softmax(-1)
        t = tl.float()
        return ((t.exp() * (t - lq)).sum(-1) * valid).sum()

    for step in range(start, a.steps):
        for mi in range(a.accum):  # micro-batches of one optimizer step
            batch, real, pairs = next(loader)[:3]
            ids, pos, doc, lab = to_dev(batch)
            with torch.no_grad():
                h = hidden(ids, pos, trunk.make_mask(doc, a.T))
            qpos = sample_qpos(lab, P)
            y = targets(lab, doc, qpos, a.depth, vmap)  # [D, B, P]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f = head_c(h, E, ids, qpos, memory_mask(doc, qpos, a.mem_window), a.depth)  # [D, B, P, d]
            cnt = (y >= 0).flatten(1).sum(1).clamp(min=1)
            nll = torch.stack([fused_ce(f[j].to(torch.bfloat16), Wh, y[j]) for j in range(a.depth)])
            loss = (dw * nll / cnt).sum()
            if a.kd > 0:  # hard KD: the trunk's argmax at the target's position (its prediction of lab[i] is argmax h_i E^T)
                with torch.no_grad():
                    am = torch.empty_like(lab)
                    for b in range(lab.shape[0]):
                        for s0 in range(0, a.T, 4128):
                            am[b, s0:s0 + 4128] = (h[b, s0:s0 + 4128] @ E.T).argmax(-1)
                    ykd = targets(torch.where(lab >= 0, am, torch.full_like(lab, -100)), doc, qpos, a.depth, vmap)
                nkd = torch.stack([fused_ce(f[j].to(torch.bfloat16), Wh, ykd[j]) for j in range(a.depth)])
                loss = (1 - a.kd) * loss + a.kd * (dw * nkd / cnt).sum()
            if a.kd_full >= 0:  # full-distribution KD: the trunk's log-probs at the target's position on the fast rows + escape
                with torch.no_grad():
                    Bq = lab.shape[0]
                    tl = torch.empty(Bq, a.T, K + 1, dtype=torch.bfloat16, device=dev)
                    for b in range(Bq):
                        for s0 in range(0, a.T, 2064):
                            lg = (h[b, s0:s0 + 2064] @ E.T).float()
                            lf = lg[:, keep] - lg.logsumexp(-1, keepdim=True)
                            tl[b, s0:s0 + 2064, :K] = lf
                            tl[b, s0:s0 + 2064, K] = torch.log1p(-lf.exp().sum(-1).clamp(max=1 - 1e-6))
                    tl = tl.view(Bq * a.T, K + 1)
                klj = []
                for j in range(a.depth):
                    idx = ((qpos + j + 1).clamp(max=a.T - 1) + torch.arange(Bq, device=dev)[:, None] * a.T).flatten()
                    fj = f[j].reshape(-1, d); vj = (y[j] >= 0).flatten().float()
                    klj.append(sum(checkpoint(kl_rows, fj[c:c + 4096], tl[idx[c:c + 4096]], vj[c:c + 4096], use_reentrant=False)
                                   for c in range(0, fj.shape[0], 4096)))
                loss = a.kd_full * loss + (1 - a.kd_full) * (dw * torch.stack(klj) / cnt).sum()
            (loss / a.accum).backward()
            loss_win += (nll / cnt).detach(); n_win += 1
            # FLOPs: trunk tokens and causal pairs, chain steps, memory reads (entries per chain start = its position in the unit)
            tok_win += real
            flop_win += real * f_tok + pairs * f_pair + a.B * P * f_chain
            qsum_win += pos.gather(1, qpos).sum()
        dist.all_reduce(flat); flat.div_(world)
        flat.mul_(torch.clamp(1.0 / (flat.norm() + 1e-6), max=1.0))
        opt.step(); sched.step(); flat.zero_()
        last = (step + 1) % a.log_every == 0 or step + 1 == a.steps
        if last:
            torch.cuda.synchronize()
            flop_win += qsum_win.item() * f_qpair; qsum_win.zero_()
            dt = time.time() - t0
            l = (loss_win / n_win).tolist()
            emit(dict(event="train", step=step + 1, loss_d1=round(l[0], 4), loss_d4=round(l[min(3, a.depth - 1)], 4), loss_dD=round(l[-1], 4),
                      lr=sched.get_last_lr()[0], tok_s_gpu=round(tok_win / dt), mfu=round(flop_win / dt / PEAK, 4),
                      mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1), elapsed_min=round((time.time() - T0) / 60, 1)))
            t0, tok_win, flop_win, n_win = time.time(), 0, 0.0, 0
            loss_win.zero_()
        stop = 0.0
        if last and a.max_minutes:  # all ranks decide together
            st_t = torch.tensor(float((time.time() - T0) / 60 > a.max_minutes), device=dev)
            dist.all_reduce(st_t); stop = st_t.item()
        if a.eval_every and (step + 1) % a.eval_every == 0 and step + 1 < a.steps:
            evaluate(step + 1); t0 = time.time()
        if a.save_every and (step + 1) % a.save_every == 0:
            save(step + 1); t0 = time.time()
        if stop > 0:
            emit(dict(event="time_budget_stop", step=step + 1)); break
    step = step + 1
    if not history or history[-1]["step"] != step:
        evaluate(step)
    save(step, final=True)
    emit(dict(event="done", step=step, minutes=round((time.time() - T0) / 60, 1)))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
