"""Layer importance for pruning the coder model (report 02 Sec. 6): greedy removal of whole decoder layers.

At each round every remaining layer is removed in turn and the model (no retraining) is scored in bits per byte on a fixed
held-out mix: the validation split of agent-log sources and FineWeb-Edu (general text, so the pruned model stays general).
The layer whose removal costs the least is dropped for good and the next round starts. Candidates of a round are spread
over the GPUs of one node (torchrun), each GPU holding the full model and skipping one layer per evaluation.

Writes OUT/prune_scan.json: per round the bits per byte of every candidate, the layer dropped and the cumulative order,
plus "keep_<k>" lists (layers kept after dropping k) that train.py --keep-layers reads.
Run: torchrun --standalone --nproc_per_node 8 -m ilogs_research.finetune.prune_scan --model MERGED --out DIR [--rounds 16]

--multi-domain (report 02 Sec. 7, the scan from the base weights): the validation mix is one group of rows per domain (agent logs
as the coder feeds them, system logs, code, structured files, multilingual text, prose; DOMAINS), cut at segment lengths
log-uniform in [512, 32768] (--cuts), and a candidate's score is the mean over domains of its bits per token relative to the
unpruned model, so no domain dominates. Each round also stores the chosen cut's bits per token by domain and by position
bucket. --force-keep pins layers. The mix is validation text of training sources, never the frozen held-out sets.
"""
import argparse, json, math, os, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from ilogs_research.finetune import data as D
from ilogs_research.finetune.qwen3 import fused_ce, load

REPO = Path(__file__).resolve().parents[2]
BUCKETS = [0, 512, 1024, 2048, 4096, 8192, 16384, 32768]
# --multi-domain: domain -> (token root under tokens/, sources; None = every catalog.SOURCES source in the root)
DOMAINS = {"agent": ("qwen3_zip32", None), "syslog": ("qwen3_min_tokonly", "SYSLOG_TRAIN"), "code": ("qwen3_min", ["code_permissive"]),
           "structured": ("qwen3_min", ["struct_json", "struct_yaml", "struct_xml", "struct_csv"]),
           "multilingual": ("qwen3_min", ["multiling_fw2"]), "prose": ("qwen3_min", ["fineweb_edu"])}


def domain_units(name, tokens, cuts):
    """(corpus, units) of one domain: `tokens` validation tokens spread evenly over its sources, random units of each."""
    sys.path.insert(0, str(REPO / "data" / "agent_logs"))
    import catalog
    from ilogs_research.finetune import heldout_eval as H
    root, sources = DOMAINS[name]
    root = D.TOK_ROOT.parent / root
    sources = sorted(catalog.SOURCES) if sources is None else H.SYSLOG_TRAIN if sources == "SYSLOG_TRAIN" else sources
    sources = [s for s in sources if (root / s).is_dir()]
    if not sources:
        return None, None
    D.NO_TOOLS_OK = set(D.NO_TOOLS_OK) | set(sources) if name != "agent" else D.NO_TOOLS_OK  # not agent traces: no tool-call filter
    corpus = D.Corpus(sources, root, general=())
    held = set()  # the frozen held-out FineWeb pages stay out of the scan
    if name == "prose" and H.SETS.exists():
        held = {d["sha1"] for d in json.loads(H.SETS.read_text())["sets"].get("fineweb_val", {}).get("docs", [])}
    parts, per = [], tokens // len(sources)
    for s in sources:
        di = np.nonzero((corpus.src == s) & (corpus.docs["split"] == 1) & ~np.isin(corpus.docs["sha1"], list(held)))[0]
        if not len(di):  # a tokenizer-only source without a validation split: all of it (the scanned model never saw it)
            di = np.nonzero(corpus.src == s)[0]
        if not len(di):
            continue
        di = di[np.random.default_rng(0).permutation(len(di))][:2000]
        u = corpus.units(np.sort(di), cuts=cuts)
        u = u[np.random.default_rng(1).permutation(len(u))]
        parts.append(u[:max(1, int(np.searchsorted(np.cumsum(u[:, 2]), per, side="right")))])
    return corpus, np.concatenate(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=16)
    ap.add_argument("--tokens", type=int, default=150_000, help="held-out tokens per source")
    ap.add_argument("--general-tokens", type=int, default=1_500_000, help="held-out FineWeb-Edu tokens")
    ap.add_argument("--T", type=int, default=16512)
    ap.add_argument("--B", type=int, default=4)
    ap.add_argument("--tok-root", default=str(D.TOK_ROOT), help="token root: a path, or a name under tokens/ (qwen3_zip: the coder's LM input)")
    ap.add_argument("--multi-domain", action="store_true", help="score on the per-domain mix (DOMAINS), mean relative bits per token")
    ap.add_argument("--domain-tokens", type=int, default=1_000_000, help="--multi-domain: validation tokens per domain")
    ap.add_argument("--cuts", default="logu:512:32768", help="--multi-domain: segment lengths (data.Corpus.units)")
    ap.add_argument("--domains", nargs="*", default=list(DOMAINS), help="--multi-domain: which of DOMAINS to use")
    ap.add_argument("--force-keep", default="", help="comma list of layers that are never dropped")
    a = ap.parse_args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(dev)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    eos = AutoTokenizer.from_pretrained(a.model).eos_token_id
    if a.multi_domain:
        model = load(a.model, 0, 0, dev, attn="fa4")
        return multi_domain(a, model, list(model.layers), [int(x) for x in a.force_keep.split(",") if x], rank, world, dev, eos, out)
    sys.path.insert(0, str(REPO / "data" / "agent_logs"))
    import catalog
    root = Path(a.tok_root) if "/" in a.tok_root else D.TOK_ROOT.parent / a.tok_root
    sources = sorted(s for s in {**catalog.SOURCES, **catalog.GENERAL}
                     if (root / s).is_dir() or (s in catalog.GENERAL and (D.TOK_ROOT / s).is_dir()))
    corpus = D.Corpus(sources, root)
    # caps in select() keep whole documents and some are millions of tokens, so cap each source by a random sample of its 8,192-token units;
    # bytes of the kept units are estimated from the source's bytes per token
    val = corpus.select(1, {"*": a.tokens, "fineweb_edu": a.general_tokens})
    parts, nbytes = [], 0.0
    for s in sources:
        di = val[corpus.src[val] == s]
        if not len(di):
            continue
        u = corpus.units(di)
        u = u[np.random.default_rng(0).permutation(len(u))]  # units are independent 8,192-token rows: a random sample spreads over documents
        cap = a.general_tokens if s == "fineweb_edu" else a.tokens
        u = u[:max(1, int(np.searchsorted(np.cumsum(u[:, 2]), cap, side="right")))]
        parts.append(u)
        nbytes += int(u[:, 2].sum()) * corpus.docs["nbytes"][di].sum() / corpus.docs["ntok"][di].sum()
    units = np.concatenate(parts)
    rows = D.pack(units, a.T, seed=0)
    nbytes = int(nbytes)
    batches = []
    for s in range(0, len(rows), a.B):
        rs = rows[s:s + a.B]; rs = rs + [[]] * (a.B - len(rs))
        arr = [D.make_row(corpus, units, x, a.T, eos) for x in rs]
        ids, pos, doc, lab = (torch.from_numpy(np.stack(x)) for x in zip(*arr))
        batches.append((ids.to(dev), pos.to(dev), doc.to(dev, torch.int32), lab.to(dev)))
    if rank == 0:
        print(json.dumps(dict(event="data", val_tokens=int(units[:, 2].sum()), val_bytes=nbytes, rows=len(rows), batches=len(batches))), flush=True)
    model = load(a.model, 0, 0, dev, attn="fa4")
    all_layers = list(model.layers)
    n = len(all_layers)

    @torch.no_grad()
    def bpb(keep):
        model.layers = torch.nn.ModuleList(all_layers[i] for i in keep)
        tot = 0.0
        for ids, pos, doc, lab in batches:
            h = model.hidden(ids, pos, model.make_mask(doc, a.T))
            tot += float(fused_ce(h, model.embed, lab))
        return tot / math.log(2) / nbytes

    keep, order, rounds = list(range(n)), [], []
    t0 = time.time()
    base = bpb(keep)
    if rank == 0:
        print(json.dumps(dict(event="base", bpb=round(base, 5), s=round(time.time() - t0))), flush=True)
    for r in range(a.rounds):
        cand = keep[rank::world]
        res = torch.full((n,), float("nan"), device=dev, dtype=torch.float64)
        for c in cand:
            res[c] = bpb([i for i in keep if i != c])
            if rank == 0:
                print(json.dumps(dict(event="cand", round=r + 1, layer=c, bpb=round(float(res[c]), 5), s=round(time.time() - t0))), flush=True)
        g = [torch.empty_like(res) for _ in range(world)]
        dist.all_gather(g, res)
        allr = torch.stack(g).nan_to_num(float("inf")).min(0).values.cpu().tolist()
        best = min(keep, key=lambda i: allr[i])
        keep.remove(best); order.append(best)
        rounds.append(dict(round=r + 1, dropped=best, bpb=allr[best], candidates={str(i): allr[i] for i in keep + [best]}))
        if rank == 0:
            print(json.dumps(dict(round=r + 1, dropped=best, bpb=round(allr[best], 5), base=round(base, 5), s=round(time.time() - t0))), flush=True)
            (out / "prune_scan.json").write_text(json.dumps(dict(model=a.model, base_bpb=base, val_bytes=nbytes, val_sources=sources,
                tok_root=str(root), tokens_per_source=a.tokens, general_tokens=a.general_tokens, order=order, rounds=rounds,
                **{f"keep_{k + 1}": sorted(set(range(n)) - set(order[:k + 1])) for k in range(len(order))}), indent=1))
            for k in range(len(order)):  # one file per pruning level for train.py --keep-layers
                (out / f"keep_drop{k + 1}.json").write_text(json.dumps(dict(keep=sorted(set(range(n)) - set(order[:k + 1])))))
    dist.destroy_process_group()


def multi_domain(a, model, all_layers, force, rank, world, dev, eos, out):
    from ilogs_research.finetune import qwen3 as Q
    Q.MAX_UNIT, T, n = 32769, 32896, len(all_layers)  # one row holds a [EOS] + 32,768-token unit
    edges = torch.tensor(BUCKETS[1:-1], device=dev)
    doms, batches = [], []  # batches: (domain index, ids, pos, doc, lab), every row of one domain
    for name in a.domains:
        corpus, units = domain_units(name, a.domain_tokens, a.cuts)
        if corpus is None:
            if rank == 0:
                print(json.dumps(dict(event="missing_domain", domain=name)), flush=True)
            continue
        doms.append(dict(name=name, tokens=int(units[:, 2].sum()), units=len(units), sources=sorted(set(corpus.src))))
        for row in D.pack(units, T, seed=0):
            ids, pos, doc, lab = (torch.from_numpy(x[None]) for x in D.make_row(corpus, units, row, T, eos))
            batches.append((len(doms) - 1, ids.to(dev), pos.to(dev), doc.to(dev, torch.int32), lab.to(dev)))
    ntok = torch.tensor([d["tokens"] for d in doms], dtype=torch.float64)
    if rank == 0:
        print(json.dumps(dict(event="data", domains=doms, rows=len(batches))), flush=True)

    @torch.no_grad()
    def bits(keep, buckets=False):
        """Bits per token of each domain [D] (and, with buckets, the bits and tokens by domain and position bucket [D, 7])."""
        model.layers = torch.nn.ModuleList(all_layers[i] for i in keep)
        tot = torch.zeros(len(doms), dtype=torch.float64)
        bb, bn = torch.zeros(len(doms), len(BUCKETS) - 1, dtype=torch.float64), torch.zeros(len(doms), len(BUCKETS) - 1, dtype=torch.float64)
        for d, ids, pos, doc, lab in batches:
            h = model.hidden(ids, pos, model.make_mask(doc, T))
            if not buckets:
                tot[d] += float(fused_ce(h, model.embed, lab))
                continue
            bk = torch.bucketize(pos, edges, right=True)
            for b in range(len(BUCKETS) - 1):
                lb = torch.where(bk == b, lab, torch.full_like(lab, -100))
                k = int((lb >= 0).sum())
                if k:
                    bb[d, b] += float(fused_ce(h, model.embed, lb)); bn[d, b] += k
        if buckets:
            return bb.sum(1) / math.log(2) / ntok, bb / math.log(2), bn
        return tot / math.log(2) / ntok

    def detail(keep):  # the chosen cut by domain and position bucket
        bpt, bb, bn = bits(keep, buckets=True)
        return dict(bits_per_token={d["name"]: round(float(x), 5) for d, x in zip(doms, bpt)},
                    by_position={d["name"]: {f"{BUCKETS[b]}-{BUCKETS[b + 1]}": round(float(bb[i, b] / bn[i, b]), 5)
                                             for b in range(len(BUCKETS) - 1) if bn[i, b]} for i, d in enumerate(doms)})

    keep, order, rounds = list(range(n)), [], []
    t0 = time.time()
    base = bits(keep)
    base_detail = detail(keep) if rank == 0 else None
    if rank == 0:
        print(json.dumps(dict(event="base", **base_detail, s=round(time.time() - t0))), flush=True)
    for r in range(a.rounds):
        cand = [i for i in keep if i not in force][rank::world]
        res = torch.full((n,), float("nan"), device=dev, dtype=torch.float64)
        for c in cand:
            res[c] = float((bits([i for i in keep if i != c]) / base).mean())  # mean over domains of relative bits per token
        g = [torch.empty_like(res) for _ in range(world)]
        dist.all_gather(g, res)
        allr = torch.stack(g).nan_to_num(float("inf")).min(0).values.cpu().tolist()
        best = min((i for i in keep if i not in force), key=lambda i: allr[i])
        keep.remove(best); order.append(best)
        if rank == 0:
            rounds.append(dict(round=r + 1, dropped=best, layers=len(keep), score=allr[best], **detail(keep),
                               candidates={str(i): allr[i] for i in keep + [best] if i not in force}))
            print(json.dumps(dict(round=r + 1, dropped=best, layers=len(keep), score=round(allr[best], 5),
                                  bits_per_token=rounds[-1]["bits_per_token"], s=round(time.time() - t0))), flush=True)
            (out / "prune_scan.json").write_text(json.dumps(dict(
                model=a.model, score="mean over domains of bits per token relative to the unpruned model", domains=doms, cuts=a.cuts,
                force_keep=force, base=base_detail, order=order, rounds=rounds,
                **{f"keep_{k + 1}": sorted(set(range(n)) - set(order[:k + 1])) for k in range(len(order))}), indent=1))
            for k in range(len(order)):
                (out / f"keep_drop{k + 1}.json").write_text(json.dumps(dict(keep=sorted(set(range(n)) - set(order[:k + 1])))))
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
