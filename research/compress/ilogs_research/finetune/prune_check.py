"""Report 02 Sec. 6.10: bits per byte of the round 3 pilot coder with whole layers removed (no retraining), on the validation split of
agentlogs, FineWeb-Edu and ccbench (200K tokens each); both load paths (plain bf16 and the fp32 full fine-tuning copy) must agree.
Run (1 GPU): python -m ilogs_research.finetune.prune_check  -> data/agent_logs/results/prune/check.json"""
import json, math
from pathlib import Path

import numpy as np
import torch

from ilogs_research.finetune import data as D
from ilogs_research.finetune.qwen3 import fused_ce, load

M = "/data20/chandan.singh/runs/lp03_ft/pilot_2656665/merged"
SETS = ["agentlogs", "fineweb_edu", "ccbench"]
CONFIGS = {"none": [], "layer 25": [25], "layers 20-26": list(range(20, 27))}
OUT = Path(__file__).resolve().parents[2] / "data/agent_logs/results/prune/check.json"


def main():
    from transformers import AutoTokenizer
    eos = AutoTokenizer.from_pretrained(M).eos_token_id
    c, dev, res = D.Corpus(SETS), torch.device("cuda"), []
    for full_ft in (False, True):
        for name, drop in CONFIGS.items():
            m = load(M, 0, 0, dev, attn="fa4", keep=[i for i in range(28) if i not in drop])
            if full_ft:
                m.enable_full_ft()
            r = dict(dropped=name, n_dropped=len(drop), load="full_ft" if full_ft else "plain")
            for s in SETS:
                v = c.select(1, {"*": 200_000}); v = v[c.src[v] == s]; u = c.units(v); tot = 0.0
                with torch.no_grad():
                    for x in D.pack(u, 16512, seed=0):
                        ids, pos, doc, lab = (torch.from_numpy(np.stack([a])).to(dev) for a in D.make_row(c, u, x, 16512, eos))
                        tot += float(fused_ce(m.hidden(ids, pos, m.make_mask(doc.to(torch.int32), 16512)), m.embed, lab))
                r[s] = tot / math.log(2) / int(c.docs["nbytes"][v].sum())
            print(json.dumps(r), flush=True); res.append(r)
    OUT.write_text(json.dumps(dict(model=M, tokens_per_set=200_000, results=res), indent=1))


if __name__ == "__main__":
    main()
