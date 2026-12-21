"""Accepted length of a draft head (draft_infer.Drafter) on held-out text, two ways, to compare with the engine.

  every_start  mean over chain starts at every position (stride) of the greedy accepted prefix, as draft_head.py's eval
               (results.json accept_len): runs of easy tokens contribute one high-acceptance start per position
  stepping     what a decoder sees: start at 0, propose D drafts, accept the matching prefix k, advance k + 1, repeat;
               mean k per step (the engine's "accepted drafts per step")
Both on the same 8,192-token segments of minified text (no hoist / dedup), trunk hidden states from one HF forward per segment.

Sets: heldout_agent_0.1 (frozen held-out agent docs the 0.1% overlap rule keeps), pairlogs_long2 (the two report 01 PairLogsLong
files of draft_head.py's eval), enwik8_long2. Run: python -m ilogs_research.finetune.draft_accept --head HEAD_PT --trunk DIR --out JSON
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch

from ilogs_research.finetune import qwen3 as Q  # noqa: F401  (before heldout_eval: puts data/agent_logs on sys.path in the right order)
from ilogs_research.finetune import heldout_eval as HE
from ilogs_research.finetune.draft_infer import Drafter
from ilogs_research.minify import minify_exact

SEG = 8192


def texts_heldout_agent(threshold=0.001):
    sets = json.loads(Path(HE.SETS).read_text())
    v = sets["sets"]["heldout_agent"]
    keep = {x["sha1"] for x in v["scan"] if HE.kept_at(x, threshold)}
    docs = [d for d in v["docs"] if d["sha1"] in keep]
    return [t for _, t in HE.read_docs(docs)], len(docs), len({d["source"] for d in docs})


def texts_pairlogs():
    out = []
    for f in ("entire-97a8457ea218b225", "entire-e389a4297c937e50"):
        raw, _ = minify_exact(Path(f"/data20/chandan.singh/data/pairlogs/sessions/{f}.jsonl").read_bytes())
        out.append(raw.decode("utf-8"))
    return out


def texts_enwik8():
    return [Path(f"/data20/chandan.singh/data/enwik8/enwik8_{k}.xml").read_bytes().decode("utf-8", "ignore") for k in range(2)]


@torch.no_grad()
def score(m, dr, segs, Ds, stride):
    Dmax = max(Ds)
    es = {D: [0, 0] for D in Ds}          # every_start: accepted sum, chains
    st = {D: [0, 0, 0] for D in Ds}       # stepping: accepted sum, steps, tokens covered
    for ids in segs:
        T = len(ids)
        h = m.model(torch.tensor([ids], device="cuda")).last_hidden_state[0].float()
        # every start: walk positions in order, extending the drafter one verified position at a time
        dr.reset()
        dr.extend(h[:1], ids[:2])
        for p in range(1, T - Dmax - 1):
            dr.extend(h[p:p + 1], ids[:p + 2])
            if p < 64 or p % stride:
                continue
            dft = dr.propose(Dmax)
            k = 0
            while k < len(dft) and dft[k] == ids[p + 2 + k]:
                k += 1
            for D in Ds:
                es[D][0] += min(k, D); es[D][1] += 1
        # stepping, one walk per D
        for D in Ds:
            dr.reset()
            dr.extend(h[:65], ids[:66])
            p = 64
            while p < T - D - 2:
                dft = dr.propose(D)
                k = 0
                while k < len(dft) and dft[k] == ids[p + 2 + k]:
                    k += 1
                st[D][0] += k; st[D][1] += 1; st[D][2] += k + 1
                dr.extend(h[p + 1:p + 2 + k], ids[:p + 3 + k])
                p += k + 1
    return ({D: round(a / max(1, n), 3) for D, (a, n) in es.items()},
            {D: round(a / max(1, n), 3) for D, (a, n, _) in st.items()},
            {D: round(c / max(1, n), 3) for D, (_, n, c) in st.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default="/data20/chandan.singh/models/ilogs-lm-0.02/draft/head.pt")
    ap.add_argument("--trunk", default="/data20/chandan.singh/models/ilogs-lm-0.02")
    ap.add_argument("--Ds", type=int, nargs="*", default=[3, 7, 8])
    ap.add_argument("--stride", type=int, default=4, help="every_start: one chain start per this many positions")
    ap.add_argument("--max-segs", type=int, default=24, help="segments of 8,192 tokens per set")
    ap.add_argument("--out", default="data/agent_logs/results/draft_accept_lm002.json")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.trunk)
    m = AutoModelForCausalLM.from_pretrained(a.trunk, dtype=torch.bfloat16).cuda().eval()
    dr = Drafter(a.head, m.model.embed_tokens.weight, device="cuda")
    ha, nd, ns = texts_heldout_agent()
    sets = {"heldout_agent_0.1": ha, "pairlogs_long2": texts_pairlogs(), "enwik8_long2": texts_enwik8()}
    res = dict(head=a.head, trunk=a.trunk, seg=SEG, stride=a.stride, Ds=a.Ds, heldout_agent_docs=nd, heldout_agent_sources=ns,
               note="every_start = mean greedy accepted prefix over chain starts at every stride-th position (draft_head eval); "
                    "stepping = mean accepted drafts per propose/verify step walking the text (engine view); "
                    "tokens_per_step = accepted + 1", sets={})
    for name, texts in sets.items():
        segs = []
        for t in texts:
            ids = tok(t, add_special_tokens=False)["input_ids"]
            segs += [ids[s:s + SEG] for s in range(0, len(ids), SEG) if len(ids[s:s + SEG]) >= 1024]
        segs = segs[:a.max_segs]
        es, st, tps = score(m, dr, segs, a.Ds, a.stride)
        res["sets"][name] = dict(segments=len(segs), tokens=int(sum(map(len, segs))), every_start=es, stepping=st, tokens_per_step=tps)
        print(name, res["sets"][name], f"{time.time() - t0:.0f}s", flush=True)
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    res["elapsed_s"] = round(time.time() - t0, 1)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
