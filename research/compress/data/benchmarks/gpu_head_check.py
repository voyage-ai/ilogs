"""Check and time ilogs/gpu_head.GpuHead (v6 experiment 4) against the reference research/compress/ilogs_research/finetune/draft_infer.Drafter.

1) Agreement: B slots decode B windows of a minified PairLogsLong session (HF ilogs-lm-0.01 bf16 hidden states) in rounds of
   random length (1..9 verified tokens, as speculative unzip advances); GpuHead's state is built the way vllm_coder feeds it
   (add: memory entries g = n_old - 1 .. n_new - 2; set_last: h_{n-1}, x_n, n), and after each round its drafts are compared
   with Drafter.propose (fp32, full memory) on the same prefix. Reports the share of identical drafts by depth and the
   greedy accepted length of both against the true text.
2) Speed: propose() wall time (CUDA events, median of 20) for R slots x W memory entries x D depths, all slots full.
Writes data/benchmarks/results/v6_head/gpu_head_check.json.
    python data/benchmarks/gpu_head_check.py [--W 2048]
"""
import argparse, json, random, sys, time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
TRUNK = "/data20/chandan.singh/models/ilogs-lm-0.01"
HEAD = TRUNK + "/draft/head.pt"
FILE = "/data20/chandan.singh/data/pairlogs/sessions/entire-97a8457ea218b225.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--W", type=int, default=2048)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=3072)
    ap.add_argument("--D", type=int, default=8)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from ilogs_research.minify import minify_exact
    from ilogs_research.gpu_head import GpuHead
    from ilogs_research.finetune.draft_infer import Drafter
    tok = AutoTokenizer.from_pretrained(TRUNK)
    m = AutoModelForCausalLM.from_pretrained(TRUNK, dtype=torch.bfloat16).cuda().eval()
    raw, _ = minify_exact(Path(FILE).read_bytes())
    allids = tok(raw.decode("utf-8", "ignore"), add_special_tokens=False)["input_ids"]
    B, T, D = a.slots, a.tokens, a.D
    E = m.model.embed_tokens.weight
    texts, hs = [], []
    for b in range(B):
        ids = [151643] + allids[b * T:(b + 1) * T]  # x_0 = the start token, as each coder segment
        with torch.no_grad():
            hs.append(m.model(torch.tensor([ids], device="cuda")).last_hidden_state[0])
        texts.append(ids)
    gh = GpuHead(HEAD, E, slots=B + 3, W=a.W)
    ref = Drafter(HEAD, E, device="cuda")
    slots = torch.arange(3, 3 + B, device="cuda")  # not 0..B-1, to exercise the slot indexing
    gh.reset(slots)
    rng = random.Random(0)
    n = [0] * B
    same = torch.zeros(D); cnt = 0; acc_g = acc_r = 0; rounds = 0
    while min(n) < T - D - 2:
        sl, gg, hh, x1, x2, ls, lh, lx, ln = [], [], [], [], [], [], [], [], []
        for b in range(B):
            step = 1 if n[b] == 0 else rng.randint(1, 9)
            new = min(T - D - 2, n[b] + step)
            for g in range(max(0, n[b] - 1), new - 1):  # entries g <= new - 2
                sl.append(3 + b); gg.append(g); hh.append(hs[b][g]); x1.append(texts[b][g + 1]); x2.append(texts[b][g + 2])
            n[b] = new
            ls.append(3 + b); lh.append(hs[b][new - 1]); lx.append(texts[b][new]); ln.append(new)
        t = lambda v: torch.tensor(v, device="cuda")
        if sl:
            gh.add(t(sl), t(gg), torch.stack(hh), t(x1), t(x2))
        gh.set_last(t(ls), torch.stack(lh), t(lx), t(ln))
        dr, nok, _ = gh.propose(slots, D)
        dr, nok = dr.tolist(), nok.tolist()
        for b in range(B):
            ref.reset(); ref.extend(hs[b][:n[b]].float(), texts[b][:n[b] + 1])
            rd = ref.propose(D)
            gd = dr[b][:nok[b]]
            for j in range(D):
                same[j] += int((gd[j] if j < len(gd) else -1) == (rd[j] if j < len(rd) else -1))
            cnt += 1
            truth = texts[b][n[b] + 1:n[b] + 1 + D]
            for dd, which in ((gd, "g"), (rd, "r")):
                k = 0
                while k < len(dd) and k < len(truth) and dd[k] == truth[k]:
                    k += 1
                if which == "g": acc_g += k
                else: acc_r += k
        rounds += 1
    res = dict(W=a.W, slots=B, tokens=T, rounds=rounds, chains=cnt, same_by_depth=[round(float(x) / cnt, 4) for x in same],
               accept_gpu_head=round(acc_g / cnt, 3), accept_reference=round(acc_r / cnt, 3))
    print(json.dumps(res), flush=True)
    # 2) speed
    sp = []
    d = E.shape[1]
    for R, W in ((64, 2048), (170, 1024), (263, 2048), (263, 1024), (263, 512), (1024, 512), (1024, 128)):
        g2 = GpuHead(HEAD, E, slots=R, W=W)
        g2.mk.normal_(); g2.mv.normal_()
        g2.pos.copy_(torch.arange(W, device="cuda")[None].expand(R, W)); g2.n.fill_(W + 1)
        g2.hlast.normal_(); g2.xlast.random_(0, 30000)
        s = torch.arange(R, device="cuda")
        tm = {}
        for graphs in (False, True):
            g2.use_graphs = graphs
            for _ in range(3):
                g2.propose(s, D)
            ts = []
            for _ in range(20):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record(); g2.propose(s, D); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1))
            ts.sort(); tm[graphs] = ts[10]
        # add() of one round's entries (about 3 per slot)
        g = torch.arange(3 * R, device="cuda") % W; sl = torch.arange(3 * R, device="cuda") % R
        h = torch.randn(3 * R, d, device="cuda", dtype=torch.bfloat16); x = torch.randint(0, 30000, (3 * R,), device="cuda")
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(10):
            g2.add(sl, g, h, x, x)
        e1.record(); torch.cuda.synchronize()
        sp.append(dict(R=R, W=W, D=D, propose_ms=round(tm[True], 3), propose_eager_ms=round(tm[False], 3), add_ms=round(e0.elapsed_time(e1) / 10, 3)))
        print(json.dumps(sp[-1]), flush=True)
        del g2; torch.cuda.empty_cache()
    res["speed"] = sp
    out = ROOT / "data/benchmarks/results/v6_head"; out.mkdir(parents=True, exist_ok=True)
    (out / f"gpu_head_check_W{a.W}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
