"""How many 64-key blocks of the global layers carry any nonzero integer attention weight at a decode step (int-v3,
12-bit polynomial P)? A block is live for a (slot, KV head) when any of the step's rows (4 positions x 2 q heads) has
P > 0 on one of its keys. Dead blocks need neither V nor their score scratch in pass 2. Real text (the first 32,768
tokens of each 1 MB benchmark input), the int-v3 probe model; prefill in calls of 1,024 positions, then one 4-row step at
positions 8K, 16K and 32K. Writes data/benchmarks/results/v17_engine/live_blocks.json."""
import json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
from tokenizers import Tokenizer  # noqa: E402
from long_bench import inputs  # noqa: E402
from ilogs_research.minify import minify_exact  # noqa: E402
from ilogs.engine.qwen3 import ring_sizes  # noqa: E402
from ilogs.engine.intv2 import tiles_for  # noqa: E402
import ilogs.engine.intv3 as E3  # noqa: E402

INT = "/data20/chandan.singh/models/ilogs-int-v3-probe/model.safetensors"
tok = Tokenizer.from_file("/data20/chandan.singh/runs/lp03_ft/v14_p1_v12/tokenizer.json")
C1, C2, C3 = E3.POLY
CAP = {}


def capture(orig):
    def f(q8, ql, kc, vc, tiles, *a, **k):
        if k.get("W", 0) == 0 and CAP.get("on"):
            CAP.setdefault("calls", []).append((q8.clone(), k["qe"].clone(), kc, tiles))
        return orig(q8, ql, kc, vc, tiles, *a, **k)
    return f


E3.iattn = capture(E3.iattn); E3.iattn_split = capture(E3.iattn_split)
res = {}
for part in ("pairlogs", "enwik8"):
    docs = [minify_exact(t)[0].decode() for t in inputs(part, "1m").values()]
    ids = [tok.encode(d, add_special_tokens=False).ids[:32768] for d in docs]
    ids = [x for x in ids if len(x) == 32768]
    B = len(ids)
    toks = torch.tensor(ids, device="cuda")
    m0 = E3.IntV3Fast(INT, 1, 8); win = [w[0] if w else 0 for w in m0.win]; SH = [p["SH"] for p in m0.layers]; del m0
    m = E3.IntV3Fast(INT, B, 32768 + 8, ring=ring_sizes(win, 1024, 32776))
    glob = [i for i, w in enumerate(win) if not w]
    out = {}
    a = 0
    for stop in (8192, 16384, 32764):
        while a < stop:
            n = min(1024, stop - a)
            rs, rp, tl_ = tiles_for(list(range(B)), [a] * B, [n] * B, 16)
            m.forward_rows(toks[:, a:a + n].reshape(-1), rs, rp, tl_, 16); a += n
        CAP.clear(); CAP["on"] = True
        rs, rp, tl_ = tiles_for(list(range(B)), [a] * B, [4] * B, 8)
        m.forward_rows(toks[:, a:a + 4].reshape(-1), rs, rp, tl_, 8)
        CAP["on"] = False
        live = []
        for li, (q8, qe, kc, tiles) in zip(glob, CAP["calls"]):
            nk = a + 4
            K = kc[:B, :nk].to(torch.int64)                         # [B, nk, 8, 128]
            q = q8.view(B, 4, 16, 128).to(torch.int64)              # rows ordered slot-major (tiles_for)
            s = torch.einsum("brhd,bkhd->brhk", q.double(), K.repeat_interleave(2, 2).double()).round().to(torch.int64)  # exact: |s| < 2^22  # [B, 4, 16, nk]
            pos = a + torch.arange(4, device="cuda")
            vis = torch.arange(nk, device="cuda")[None, :] <= pos[:, None]     # [4, nk]
            s = torch.where(vis[None, :, None, :], s, torch.full_like(s, -(1 << 62)))
            mx = s.amax(-1, keepdim=True)
            sh = (SH[li] - qe.view(B, 4, 16, 1).to(torch.int64)).clamp(min=0)
            dd = (mx - torch.where(vis[None, :, None, :], s, mx)) >> sh
            ee, f = dd >> 6, dd & 63
            y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6)
            P = ((y >> 3).clamp(max=4095) >> ee.clamp(max=31)) * vis[None, :, None, :]
            nb = (nk + 63) // 64
            Pp = torch.nn.functional.pad(P, (0, nb * 64 - nk)).view(B, 4, 8, 2, nb, 64)
            blk = (Pp > 0).any(-1).any(3).any(1)                   # [B, 8 kv heads, nb]
            live.append(dict(layer=li, live=round(float(blk.float().mean()), 4), keys_nonzero=round(float((P > 0).float().sum() / vis.sum() / (B * 16)), 5)))
        out[a] = live
        print(part, a, live, flush=True)
    res[part] = out
    del m; torch.cuda.empty_cache()
o = ROOT / "data/benchmarks/results/v17_engine"; o.mkdir(parents=True, exist_ok=True)
json.dump(res, open(o / "live_blocks.json", "w"), indent=1)
