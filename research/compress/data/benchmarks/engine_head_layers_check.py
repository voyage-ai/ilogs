"""EngineHead (research/compress/ilogs_research/engine_head.py) against draft_infer.Drafter for a draft head with layers > 1 (draft_head.py --layers).

Random speculative steps on S slots, as engine_head_check.py: each step gives every slot E = D + 1 rows of random hidden
states, a random number of accepted drafts and random fast-vocabulary tokens. EngineHead takes them through update();
Drafter (float32, one per slot) gets the verified history through extend(). After every step both propose D greedy drafts
and the share of equal drafts is counted, up to Drafter's escape stop (bf16 vs float32 may flip near-ties: expect close
to 1); also times EngineHead.propose (eager) at 64 and 512 slots. Usage: python data/benchmarks/engine_head_layers_check.py HEAD_PT TRUNK_DIR [out.json]
"""
import json, sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    head_pt, trunk = sys.argv[1], sys.argv[2]
    from safetensors import safe_open
    from ilogs_research.engine_head import EngineHead
    from ilogs_research.finetune.draft_infer import Drafter
    with safe_open(f"{trunk}/model.safetensors", "pt", device="cuda") as f:
        embed = f.get_tensor("model.embed_tokens.weight").to(torch.bfloat16)
    d = embed.shape[1]
    S, D, steps = 8, 7, 60
    E = D + 1
    gen = torch.Generator(device="cuda").manual_seed(0)
    eh = EngineHead(head_pt, embed, S + 1)
    drs = [Drafter(head_pt, embed.float(), device="cuda") for _ in range(S)]
    keep = eh.keep
    slot = torch.arange(S, device="cuda")
    eh.reset(slot)
    n = torch.zeros(S, dtype=torch.int64, device="cuda")
    tok = keep[torch.randint(0, len(keep), (S,), device="cuda", generator=gen)]
    hist_h = [[] for _ in range(S)]
    hist_x = [[int(t)] for t in tok]
    eq = tot = 0
    for step in range(steps):
        if step:
            de = eh.propose(slot, n.to(torch.int32), tok, D)
            for s_ in range(S):
                if int(n[s_]) == 0:
                    continue
                dr = drs[s_]
                dr.reset(); dr.extend(torch.stack(hist_h[s_]).float(), hist_x[s_])
                dd = dr.propose(D)
                eq += sum(int(a == int(b)) for a, b in zip(dd, de[s_].tolist())); tot += len(dd)
        h = (torch.randn(S * E, d, device="cuda", generator=gen) * 2).to(torch.bfloat16)
        acc = torch.randint(0, E, (S,), device="cuda", generator=gen)
        forced = keep[torch.randint(0, len(keep), (S, E), device="cuda", generator=gen)]
        ok = torch.ones(S, dtype=torch.bool, device="cuda")
        eh.update(slot, n.to(torch.int32), ok, acc, h, tok, forced)
        hv = h.view(S, E, d)
        for s_ in range(S):
            a = int(acc[s_])
            hist_h[s_] += [hv[s_, j] for j in range(a + 1)]
            hist_x[s_] += [int(forced[s_, j]) for j in range(a + 1)]
        n = n + acc + 1
        tok = forced.gather(1, acc[:, None])[:, 0]
    res = dict(head=head_pt, layers=eh.layers, steps=steps, slots=S, D=D, W=eh.W, drafts_compared=tot, drafts_equal=eq,
               share_equal=round(eq / max(tot, 1), 4))
    import time
    for R in (64, 512):  # eager propose time (as engine_head_check.py)
        e2 = EngineHead(head_pt, embed, R + 1)
        sl = torch.arange(R, device="cuda")
        e2.pos[:R] = torch.arange(e2.W, device="cuda")[None]
        nn_ = torch.full((R,), e2.W + 1, dtype=torch.int32, device="cuda")
        x = keep[:R].clone()
        for _ in range(3):
            e2.propose(sl, nn_, x, D)
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(10):
            e2.propose(sl, nn_, x, D)
        torch.cuda.synchronize()
        res[f"propose_ms_R{R}_D{D}_eager"] = round(100 * (time.time() - t0), 3)
        del e2
    print(json.dumps(res), flush=True)
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
