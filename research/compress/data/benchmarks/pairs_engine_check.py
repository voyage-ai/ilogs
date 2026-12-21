"""Int-v3 engine with trained pair rows (ilogs/archive/pairs.py rule "file") against intv3_ref 1b (IntV3 with meta "pairs").
Rows: PairLogs text, tokenized, packed with the file's dictionary (canonical rule), B rows of T events with pair ids.
The engine (IntV3Engine, the coder's class) prefills half of each row in calls of 16 and decodes the rest one event per call,
under pairs.full_pack (every token id < V and every pair present: packed columns = the reference's [V + n] columns).
Checks: embedding (emb32[ids] vs IntV3.embed), logits (head_logits vs IntV3.logits on IntV3.forward), CDF bounds of the next
event (the coder's GPU path vllm_coder.bounds_rows_block vs IntV3.bounds). Writes data/benchmarks/results/pair_dict/engine_check_<name>.json.
Run: .venv/bin/python data/benchmarks/pairs_engine_check.py INT_FILE MERGED_DIR [B] [T]"""
import json, sys
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs.archive import pairs as P
from ilogs.engine import vllm_coder as vc
from ilogs.engine import intv2_coder as C2  # noqa: E402
from ilogs.engine.intv2 import tiles_for  # noqa: E402
from ilogs.engine.intv3 import IntV3Engine  # noqa: E402
from ilogs.engine.intv3_ref import IntV3  # noqa: E402
from ilogs.engine.intv2_ref import sha  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

INT, MERGED = sys.argv[1], sys.argv[2]
B = int(sys.argv[3]) if len(sys.argv) > 3 else 4
T = int(sys.argv[4]) if len(sys.argv) > 4 else 320
cfg = json.load(open(Path(MERGED) / "config.json"))
tok = AutoTokenizer.from_pretrained(MERGED)
files = sorted(Path("/data20/chandan.singh/data/pairlogs/sessions").glob("*.jsonl"))[:B]
eng = IntV3Engine(INT, B + 1, T + 16, cfg)
C2.install_fused(vc)
pairs = P.full_pack(eng)
rows = []
for f in files:
    t = np.asarray(tok(f.read_text()[:20000], add_special_tokens=False)["input_ids"], dtype=np.int64)
    ev, _ = P.pack(t, P.packable(t, [0]), pairs)
    rows.append([tok.convert_tokens_to_ids("<|endoftext|>")] + ev[:T].tolist())
toks = torch.tensor(rows, device="cuda")
B, T1 = toks.shape
ref = IntV3(INT, "cuda")
res = dict(int=INT, rows=B, T=T1, pair_events=int((toks >= P.BASE).sum()), n=len(pairs))
res["embedding"] = sha(eng.emb32[toks].to(torch.int64)) == sha(ref.embed(toks))
X = torch.zeros(B, T1, 1024, dtype=torch.int64, device="cuda")
half = T1 // 2
for a in range(0, half, 16):
    n = min(16, half - a)
    rs, rp, tl_ = tiles_for(list(range(B)), [a] * B, [n] * B, 16)
    X[:, a:a + n] = eng.forward_rows(toks[:, a:a + n].reshape(-1), rs, rp, tl_, 16).view(B, n, -1)
for t in range(half, T1):
    rs, rp, tl_ = tiles_for(list(range(B)), [t] * B, [1] * B, 8)
    X[:, t] = eng.forward_rows(toks[:, t], rs, rp, tl_, 8)
xr = ref.forward(toks)
res["residual"] = bool(torch.equal(X, xr))
lg = eng.logits(X.reshape(-1, 1024)).clone()
lr = ref.logits(xr.reshape(-1, 1024))
res["logits"] = bool(lg.shape == lr.shape and torch.equal(lg.to(torch.int64), lr))
tg = torch.roll(toks, -1, 1).reshape(-1)
lo, hi = vc.bounds_rows_block(lg, tg)
rlo, rhi = ref.bounds(lr, tg)
res["bounds"] = bool(torch.equal(lo.to(torch.int64), rlo) and torch.equal(hi.to(torch.int64), rhi))
res["ok"] = all(res[k] for k in ("embedding", "residual", "logits", "bounds"))
print(json.dumps(res), flush=True)
out = ROOT / "data/benchmarks/results/pair_dict" / f"engine_check_{Path(INT).parent.name}.json"
out.write_text(json.dumps(res, indent=1))
