"""Speculative unzip, round-level simulation with a cost model (Fable round 5, step 1; no model run).
Per batch (all segments of a set at S, decoded in lockstep): each round, a row either drafts k tokens (Q = k + 1 verify
rows) or runs plain (Q = 1). Policies: 'all' (every unfinished row drafts), 'deadline' (draft only rows whose
remaining tokens exceed the critical row's estimated rounds left, i.e. rows that would otherwise finish last).
Drafts: 'own' n-gram copy from the row's own prefix (n = 4..1), 'cross' falls back to the other rows' prefixes up to
the same round. Cost of a round with M verify rows: a + b M ms (a = 5.7, b = 0.081 from the measured B = 21 / 64 step
times; an ideal decode-style verify kernel); plain = T rounds at M = B. Prints the speedup estimate per policy.
    python xplat/probes/spec_sim2.py [SETS...]"""
import sys
sys.path.insert(0, "xplat"); sys.path.insert(0, "data/benchmarks")
import xzip, datasets as D
A, Bc = 5.7, 0.081

def find(src, key, upto, k):
    n = len(key)
    for j in range(upto - n, -1, -1):
        if src[j:j + n] == key:
            return src[j + n:min(j + n + k, upto)]
    return []

def draft(segs, r, i, pos, k, cross):
    x = segs[r]
    for n in range(min(4, i), 0, -1):
        key = x[i - n:i]
        # own prefix: occurrences ending before i - 1 (the key itself ends at i - 1)
        for j in range(i - n - 1, -1, -1):
            if x[j:j + n] == key:
                return x[j + n:j + n + k]
        if cross:
            for o in range(len(segs)):
                if o != r:
                    d = find(segs[o], key, pos[o], k)
                    if d:
                        return d
    return []

def simulate(segs, k, policy, cross):
    B = len(segs)
    pos = [0] * B
    acc = [[1.0, 1] for _ in segs]                  # running (tokens, rounds) per row
    cost = rounds = 0
    while any(p < len(x) for p, x in zip(pos, segs)):
        rem = [len(x) - p for p, x in zip(pos, segs)]
        est = [rm / (a / n) for rm, (a, n) in zip(rem, acc)]
        crit = max(est)
        M = 0
        newpos = list(pos)
        for r, x in enumerate(segs):
            if rem[r] <= 0:
                continue
            # deadline: a plain row advances 1 token per round, so it is safe if rem <= crit (rounds left of the
            # critical row); draft the others (the critical rows themselves included)
            do = policy == "all" or rem[r] > 0.999 * crit or est[r] >= 0.999 * crit
            if do:
                d = draft(segs, r, pos[r], pos, k, cross)
                M += k + 1
                a = 0
                while a < len(d) and pos[r] + a < len(x) and d[a] == x[pos[r] + a]:
                    a += 1
                step = min(a + 1, rem[r])
            else:
                M += 1
                step = 1
            newpos[r] = pos[r] + step
            acc[r][0] += step; acc[r][1] += 1
        pos = newpos
        cost += A + Bc * M
        rounds += 1
    T = max(len(x) for x in segs)
    plain = T * (A + Bc * B)
    return rounds, cost, plain

tk = xzip.tokenizer()
for s in sys.argv[1:] or ["loghub-10k", "pairlogs-10k", "swe_chat-10k", "enwik8-10k"]:
    texts = D.texts(s)
    for S in (256, 1024):
        segs = []
        for t in texts.values():
            segs += xzip.segments(tk.encode(t if isinstance(t, str) else t.decode(), add_special_tokens=False).ids, S)
        out = [f"{s} S={S} B={len(segs)}"]
        for k in (2, 4):
            for policy in ("all", "deadline"):
                for cross in (False, True):
                    r, c, p = simulate(segs, k, policy, cross)
                    out.append(f"k{k} {policy[:4]}{'+x' if cross else ''}: {r} rnd x{p / c:.2f}")
        print("; ".join(out), flush=True)
