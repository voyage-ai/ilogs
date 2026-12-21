"""EngineHead (research/compress/ilogs_research/engine_head.py, the draft head inside EngineCoder's spec graph) against GpuHead (research/compress/ilogs_research/gpu_head.py, v6).

Random speculative steps on S slots: each step gives every live slot E = D + 1 rows of hidden states, a random number of
accepted drafts and random tokens. EngineHead takes them through update(); GpuHead gets the same memory entries through
add() and set_last(). After every step both propose D drafts and the share of equal drafts is counted (bf16 numerics and
the Triton memory attention may flip near-ties, so expect close to 1, not exactly 1). Also times propose at 64 and 512
slots. Writes data/benchmarks/results/v9_head/engine_head_check.json.
"""
import json, sys, time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
HEAD = "/data20/chandan.singh/models/ilogs-lm-0.02/draft/head.pt"
MODEL = "/data20/chandan.singh/models/ilogs-lm-0.02"


def main():
    from safetensors import safe_open
    from ilogs_research.engine_head import EngineHead
    from ilogs_research.gpu_head import GpuHead
    with safe_open(f"{MODEL}/model.safetensors", "pt", device="cuda") as f:
        embed = f.get_tensor("model.embed_tokens.weight").to(torch.bfloat16)
    d = embed.shape[1]
    S, D, steps = 16, 7, 300
    E = D + 1
    gen = torch.Generator(device="cuda").manual_seed(0)
    eh = EngineHead(HEAD, embed, S + 1)
    gh = GpuHead(HEAD, embed, S + 1, W=eh.W)
    gh.use_graphs = False
    keep = eh.keep
    slot = torch.arange(S, device="cuda")
    eh.reset(slot); gh.reset(slot)
    n = torch.zeros(S, dtype=torch.int64, device="cuda")
    tok = keep[torch.randint(0, len(keep), (S,), device="cuda", generator=gen)]
    hist_h = [[] for _ in range(S)]  # h_0, h_1, ..
    hist_x = [[int(t)] for t in tok]  # x_n (x_0 counts as position 0)
    eq = tot = 0
    for step in range(steps):
        if step:
            de = eh.propose(slot, n.to(torch.int32), tok, D)
            dg = gh._propose(slot, D)[0]
            live = n > 0
            eq += int((de[live] == dg[live]).sum()); tot += int(live.sum()) * D
        h = torch.randn(S * E, d, device="cuda", generator=gen).to(torch.bfloat16)
        acc = torch.randint(0, E, (S,), device="cuda", generator=gen)
        forced = keep[torch.randint(0, len(keep), (S, E), device="cuda", generator=gen)]
        ok = torch.ones(S, dtype=torch.bool, device="cuda")
        eh.update(slot, n.to(torch.int32), ok, acc, h, tok, forced)
        # the same entries for GpuHead: g = n - 1 .. n + acc - 1, then h_last = h_{n + acc}, x_last = x_{n + acc + 1}
        hv = h.view(S, E, d)
        for s_ in range(S):
            a = int(acc[s_]); nn = int(n[s_])
            hist_h[s_] += [hv[s_, j] for j in range(a + 1)]
            hist_x[s_] += [int(forced[s_, j]) for j in range(a + 1)]
            for g in range(max(0, nn - 1), nn + a):
                t = torch.tensor([s_], device="cuda")
                gh.add(t, torch.tensor([g], device="cuda"), hist_h[s_][g][None], torch.tensor([hist_x[s_][g + 1]], device="cuda"),
                       torch.tensor([hist_x[s_][g + 2]], device="cuda"))
            gh.set_last(torch.tensor([s_], device="cuda"), hist_h[s_][nn + a][None], torch.tensor([hist_x[s_][nn + a + 1]], device="cuda"),
                        torch.tensor([nn + a + 1], device="cuda"))
        n = n + acc + 1
        tok = forced.gather(1, acc[:, None])[:, 0]
    res = dict(steps=steps, slots=S, D=D, W=eh.W, drafts_compared=tot, drafts_equal=eq, share_equal=round(eq / max(tot, 1), 4))
    print(res, flush=True)
    for R in (64, 512):
        e2 = EngineHead(HEAD, embed, R + 1)
        sl = torch.arange(R, device="cuda")
        e2.pos[:R] = torch.arange(e2.W, device="cuda")[None]
        nn = torch.full((R,), e2.W + 1, dtype=torch.int32, device="cuda")
        x = keep[:R].clone()
        for _ in range(3):
            e2.propose(sl, nn, x, D)
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(10):
            e2.propose(sl, nn, x, D)
        torch.cuda.synchronize()
        res[f"propose_ms_R{R}_D{D}_eager"] = round(100 * (time.time() - t0), 3)
        print(R, res[f"propose_ms_R{R}_D{D}_eager"], flush=True)
        del e2
    out = ROOT / "data/benchmarks/results/v9_head"; out.mkdir(parents=True, exist_ok=True)
    (out / "engine_head_check.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
