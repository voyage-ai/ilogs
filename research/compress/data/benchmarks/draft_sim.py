"""Better n-gram drafts for speculative unzip? (v11 engine work; report 01b Sec. 10.2). CPU only, no model.

A draft is accepted when it equals the next token of the input, so acceptance depends only on the token streams. This
replays unzip's order: the input's minified tokens cut into segments, every segment advancing one token per step, and at
each step every segment drafts up to D tokens from the tokens decoded so far by all segments. Accepted = the length of the
draft's prefix equal to the true continuation. Drafters:
  recent   the engine's rule (ilogs/engine/gpu_draft.py, vllm_coder._NgramDrafter): orders 32, 16, 8, 4, 2, 1, longest first;
           the window's most recent earlier occurrence; draft = the D tokens that followed it;
  chain    as recent, but each drafted token is looked up again with the drafted tokens appended (re-match per token);
  vote     per order, the continuation token seen most often after the window (ties: most recent); chained per token;
  mg       vote with one slot per window, as a GPU hash table can hold: Boyer-Moore majority (candidate, count;
           +1 on a match, -1 otherwise, replaced at 0); chained per token;
  vote2    vote, but an order is used only if its top token was seen at least twice (else the next shorter order).
Reports accepted drafts per step (a) at D = 1, 2, 3, 7, for positions >= 1,024 and all positions. Writes
data/benchmarks/results/v11_draft/draft_sim_<parts>_<segment>.json.
"""
import json, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data/benchmarks"))
from long_bench import inputs  # noqa: E402
from ilogs_research.minify import minify_exact  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

ORDERS = (32, 16, 8, 4, 2, 1)
DS = (1, 2, 3, 7)


class Tables:
    def __init__(self):
        self.recent = [dict() for _ in ORDERS]                       # window -> (stream, pos after window)
        self.count = [defaultdict(lambda: defaultdict(int)) for _ in ORDERS]  # window -> {next: count}
        self.last = [dict() for _ in ORDERS]                         # (window, next) -> step last seen (tie-break)
        self.mg = [dict() for _ in ORDERS]                           # window -> [candidate, count] (Boyer-Moore majority)

    def add(self, toks, i, step):
        """Stream toks gained token toks[i - 1]: register every window ending at i - 1 with its next token."""
        for oi, n in enumerate(ORDERS):
            if i - 1 - n < 0:
                continue
            w = tuple(toks[i - 1 - n:i - 1]); nx = toks[i - 1]
            self.count[oi][w][nx] += 1
            self.last[oi][(w, nx)] = step
            self.recent[oi][w] = (id(toks), i - 1)  # the window's most recent occurrence with a known next token
            e = self.mg[oi].get(w)
            if e is None or e[1] == 0:
                self.mg[oi][w] = [nx, 1]
            elif e[0] == nx:
                e[1] += 1
            else:
                e[1] -= 1


def propose(T, streams, ctx, D, mode):
    """Draft up to D tokens after ctx (a list)."""
    out = []
    if mode == "recent":
        for oi, n in enumerate(ORDERS):
            if len(ctx) >= n:
                hit = T.recent[oi].get(tuple(ctx[-n:]))
                if hit:
                    src, q = hit
                    s = streams[src]
                    return s[q:q + D]
        return out
    c = list(ctx)
    for _ in range(D):
        nxt = None
        for oi, n in enumerate(ORDERS):
            if len(c) < n:
                continue
            w = tuple(c[-n:])
            if mode == "chain":
                hit = T.recent[oi].get(w)
                if hit:
                    src, q = hit
                    s = streams[src]
                    if q < len(s):
                        nxt = s[q]
                        break
            elif mode == "mg":
                e = T.mg[oi].get(w)
                if e is not None and e[1] > 0:
                    nxt = e[0]
                    break
            else:
                cnt = T.count[oi].get(w)
                if cnt:
                    best = max(cnt.items(), key=lambda kv: (kv[1], T.last[oi][(w, kv[0])]))
                    if mode == "vote2" and best[1] < 2 and n > 1:
                        continue
                    nxt = best[0]
                    break
        if nxt is None:
            break
        out.append(nxt); c.append(nxt)
    return out


def run(segs, mode):
    T = Tables()
    streams = {}
    dec = [[] for _ in segs]
    for d in dec:
        streams[id(d)] = d
    acc = {D: [0, 0, 0, 0] for D in DS}  # accepted all, steps all, accepted >= 1024, steps >= 1024
    for step in range(max(len(s) for s in segs)):
        for si, s in enumerate(segs):
            if step >= len(s):
                continue
            ctx = dec[si]
            if step > 0:
                dr = propose(T, streams, ctx, max(DS), mode)  # every drafter's D-token draft is a prefix of its longest
                a7 = 0
                for j, t in enumerate(dr):
                    if step + j < len(s) and s[step + j] == t:
                        a7 += 1
                    else:
                        break
                for D in DS:
                    a = min(a7, D)
                    acc[D][0] += a; acc[D][1] += 1
                    if step >= 1024:
                        acc[D][2] += a; acc[D][3] += 1
        for si, s in enumerate(segs):
            if step < len(s):
                dec[si].append(s[step])
                T.add(dec[si], len(dec[si]), step)
    return {D: dict(a_all=v[0] / max(v[1], 1), a_1k=v[2] / max(v[3], 1)) for D, v in acc.items()}


def main():
    tok = AutoTokenizer.from_pretrained("/data20/chandan.singh/models/ilogs-lm-0.03")
    seg = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
    parts = sys.argv[2].split(",") if len(sys.argv) > 2 else ["pairlogs", "enwik8", "code"]
    out = {}
    for part in parts:
        size = "ho1m" if part in ("code", "mongo") else "1m"
        segs = []
        for _, raw in inputs(part, size).items():
            ids = tok(minify_exact(raw)[0].decode("utf-8"), add_special_tokens=False)["input_ids"]
            segs += [ids[a:a + seg] for a in range(0, len(ids), seg)]
        for mode in (sys.argv[3].split(",") if len(sys.argv) > 3 else ("recent", "chain", "vote", "vote2")):
            r = run(segs, mode)
            out[f"{part}_{seg}_{mode}"] = r
            print(part, seg, mode, {D: round(v["a_1k"], 3) for D, v in r.items()}, flush=True)
    o = ROOT / "data/benchmarks/results/v11_draft"; o.mkdir(parents=True, exist_ok=True)
    f = o / f"draft_sim_{'_'.join(parts)}_{seg}.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    old.update(out); f.write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    main()
