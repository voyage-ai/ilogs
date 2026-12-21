"""Report 01's Loghub sets (data/sample_texts/*_2k.log) under a model's QAT spec: bits per byte incl. copies of the coder input.
PYTHONPATH=<repo> python -P loghub_eval.py <out.json> <qat spec> name=<model dir> ..."""
import cProfile, json, math, sys
from pathlib import Path
import numpy as np, torch
from ilogs_research.finetune import data as D, qwen3 as Q
from ilogs_research.finetune.train import BENCH, SegCorpus, seg_rows
from transformers import AutoTokenizer
out, spec, models = sys.argv[1], sys.argv[2], sys.argv[3:]
dev, T, res = torch.device("cuda"), 8192 * 4, {}
for mspec in models:
    name, path = mspec.split("=", 1)
    tok = AutoTokenizer.from_pretrained(path)
    eos = tok.eos_token_id
    m = Q.load(path, 0, 0, dev, attn="fa4")
    Q.set_qat(None if spec == "none" else spec)
    Q.MAX_UNIT = 8193
    res[name] = {}
    with torch.no_grad():
        for f in BENCH["bench_loghub"]:
            segs, nb, cb, _ = D.zip_units(tok, [open(f, "rb").read()])
            u, rows = seg_rows(segs, T)
            c, bits = SegCorpus(segs), 0.0
            for r in rows:
                ids, pos, doc, lab = (torch.from_numpy(np.stack([x])).to(dev) for x in D.make_row(c, u, r, T, eos))
                h = m.hidden(ids, pos, m.make_mask(doc.to(torch.int32), T, pos))
                bits += float(Q.fused_ce(h, m.embed, lab)) / math.log(2)
            res[name][Path(f).name] = dict(bytes=nb, copy_bytes=cb, tokens=int(u[:, 2].sum()), bits=bits, bpb_copies=round((bits + 8 * cb) / nb, 5))
            print(name, Path(f).name, res[name][Path(f).name], flush=True)
    Q.set_qat(None); del m
    json.dump(dict(qat=spec, models=dict(x.split("=", 1) for x in models), sets=res), open(out, "w"), indent=1)
