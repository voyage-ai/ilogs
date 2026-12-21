"""Speculative unzip for the GPU coder, simulated without a model: how many tokens a draft-and-verify round advances.

In unzip, a drafted token is accepted only if it equals the true next token of the original text (the arithmetic decoder
still decodes every token from the target model's exact distribution; the draft only decides how many positions one
forward verifies). So a draft's value is its accuracy on the real token stream, which can be simulated from the text
alone. The draft never has to match anything at zip time: it may use anything unzip has at that moment.

Setup as in ilogs/engine/vllm_coder.py: the model's tokenizer (no special tokens), independent segments of --segment tokens,
all segments decoded together; each GPU step runs one round per active segment: draft up to k tokens, verify them in one
forward (1 + k rows), advance by 1 + the length of the matching draft prefix.

Drafts: n-gram lookup of the decoded tokens' last n tokens, longest order first (ORDERS), continuation copied from a
source; the most recent occurrence wins unless "oracle" is in the name.
  local    the segment's own decoded tokens
  batch    every segment's decoded tokens so far (the whole batch, as unzip has them at that step)
  corpus   held-out sessions of the same dataset (--corpus N: PairLogs sessions not in the test set), n-gram hash tables
  batch+corpus   the longer match of the two (batch on ties)
  batch-ig infini-gram style: token by token, the longest seen context's most frequent next token (simulate_ig)
  model    a draft as good as a model whose per-token top-1 agreement with the truth is given (spec_top1.py; --alpha
           keeps each correct guess with probability alpha, for a weaker draft head); --tau stops it at low confidence
  hybrid   batch n-gram when its match has at least --T tokens, otherwise the model draft
  *-vote   token by token, the most common next token among the occurrences still agreeing with the draft
  *-chain  when the copied draft is shorter than k, look up again with the draft appended to the context
  *-oracle the occurrence whose continuation agrees longest with the truth (an upper bound on choosing among occurrences)
Per set: tokens, segments, rounds (one per active segment per step), tokens per round, verify rows per round, acceptance,
for each k in --ks. Default inputs: the first 2 PairLogsLong sessions (--inputs 0: all).
Writes data/benchmarks/results/spec_sim/<set>[_first<N>]__<draft>[_corpus<M>].json. Token ids are cached in
/data20/chandan.singh/cache/ilogs_spec/.
  .venv/bin/python data/benchmarks/spec_sim.py [--set pairlogs_long-1m] [--inputs 2] --draft local batch corpus batch+corpus
"""
import argparse, hashlib, json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data/benchmarks"))
OUT = ROOT / "data/benchmarks/results/spec_sim"
CACHE = Path("/data20/chandan.singh/cache/ilogs_spec")
ORDERS = (32, 24, 16, 12, 8, 6, 4, 3, 2, 1)
CORPUS_ORDERS = (32, 16, 8, 6, 4, 3, 2)
MASK, B = (1 << 64) - 1, 1_000_003  # rolling hash mod 2^64 (numpy uint64 wraps the same way)
PAIRLOGS = Path("/data20/chandan.singh/data/pairlogs/sessions")


def load_texts(set_id):
    """{name: text}: a datasets.py set, or 'loghub-full2k' (the four whole 2k-line Loghub files in data/sample_texts)."""
    if set_id == "loghub-full2k":
        return {p.name: p.read_text() for p in sorted((ROOT / "data/sample_texts").glob("*_2k.log"))}
    from long_bench import SIZES, inputs
    for size, parts in SIZES.items():
        for part, s in parts.items():
            if s == set_id:
                return {k: v.decode("utf-8") for k, v in inputs(part, size).items()}
    from datasets import texts
    return {k: v.decode("utf-8", "ignore") for k, v in texts(set_id).items()}


def encode(tok, text):
    """Token ids of text, cached by content hash."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / (hashlib.sha1(text.encode()).hexdigest()[:20] + ".npy")
    if f.exists():
        return np.load(f).tolist()
    ids = tok.encode(text, add_special_tokens=False)
    np.save(f, np.array(ids, dtype=np.int32))
    return ids


def pw(n):
    return pow(B, n, 1 << 64)


class Seg:
    def __init__(self, toks):
        self.t = toks
        H = [0] * (len(toks) + 1)
        for i, x in enumerate(toks):
            H[i + 1] = (H[i] * B + x + 1) & MASK
        self.H = H
        self.i = 0  # tokens decoded

    def h(self, a, b):
        return (self.H[b] - self.H[a] * PW[b - a]) & MASK


PW = [pw(n) for n in range(max(ORDERS) + 1)]
ORDER_SET = set(ORDERS)


class Corpus:
    """Held-out token stream with sorted n-gram hash tables (one per order): lookup gives an occurrence's end."""

    def __init__(self, toks, orders=CORPUS_ORDERS):
        self.t = np.asarray(toks, dtype=np.int64)
        x = (self.t + 1).astype(np.uint64)
        H = self._prefix(x)  # H[i+1] = H[i]*B + x[i] (mod 2^64), as Seg.H
        self.tab = {}
        with np.errstate(over="ignore"):
            for n in orders:
                hv = H[n:] - H[:-n] * np.uint64(pw(n))   # hash of window ending at position e = n..len
                ends = np.arange(n, len(x) + 1, dtype=np.int64)
                o = np.argsort(hv, kind="stable")       # stable: later occurrences last within equal hashes
                self.tab[n] = (hv[o], ends[o])

    @staticmethod
    def _prefix(x):
        acc, hb = 0, [0]
        for v in x.tolist():
            acc = (acc * B + v) & MASK
            hb.append(acc)
        return np.array(hb, dtype=np.uint64)

    def lookup(self, n, h, k, oracle=None):
        """Continuation (up to k tokens) after an occurrence of the n-gram with hash h, or None. Most recent (last)
        occurrence, or with oracle=truth the occurrence (among up to 64) agreeing longest with it."""
        hv, ends = self.tab[n]
        lo = np.searchsorted(hv, np.uint64(h), "left")
        hi = np.searchsorted(hv, np.uint64(h), "right")
        if lo == hi:
            return None
        if oracle is None:
            e = int(ends[hi - 1]); return self.t[e:e + k].tolist()
        best = None
        for e in ends[max(lo, hi - 64):hi].tolist():
            c = self.t[e:e + k].tolist(); a = 0
            while a < len(c) and a < len(oracle) and c[a] == oracle[a]:
                a += 1
            if best is None or a > best[0]:
                best = (a, c)
        return best[1]


def hash_list(x):
    h = 0
    for v in x:
        h = (h * B + v + 1) & MASK
    return h


def ngram_draft(segs, s, i, k, tab, truth=None, vote=False, ctx=None, cur=None, cur_i=None):
    """(draft, order): continuation of the longest matching order's occurrences in tab. Default: the most recent
    occurrence; truth: the one agreeing longest with it (oracle); vote: token by token, the most common next token among
    up to 64 occurrences still agreeing with the draft (ties: most recent). ctx: match the end of this token list instead
    of segment s's first i tokens (chain drafting; cur, cur_i: the drafting segment and its decoded length)."""
    cur, cur_i = (s, i) if ctx is None else (cur, cur_i)
    for n in ORDERS:
        if n > i:
            continue
        hits = tab.get((n, s.h(i - n, i) if ctx is None else hash_list(ctx[-n:])))
        if not hits:
            continue
        def cont(src_i, p):
            src = segs[src_i]
            return src.t[p:min(p + k, cur_i if src is cur else src.i)]
        if vote:
            alive = [cont(*v) for v in hits[-64:]]
            draft = []
            for j in range(k):
                cnt = {}
                for r, c in enumerate(alive):
                    if len(c) > j:
                        x = c[j]; cnt[x] = (cnt.get(x, (0, 0))[0] + 1, r)
                if not cnt:
                    break
                x = max(cnt, key=lambda t: cnt[t])
                draft.append(x); alive = [c for c in alive if len(c) > j and c[j] == x]
            return tuple(draft), n
        if truth is None:
            return cont(*hits[-1]), n
        best = None
        for v in hits[-64:]:
            c = cont(*v); a = 0
            while a < len(c) and a < len(truth) and c[a] == truth[a]:
                a += 1
            if best is None or a > best[0]:
                best = (a, c)
        return best[1], n
    return (), 0


def simulate(segs, k, scope, corpus=None, model=None, T=8, tau=0.0):
    """Rounds per segment, verify rows, accepted and proposed draft tokens for one draft scope. model: per segment
    (correct bits, top-1 probabilities) of a model draft; 'model' uses it alone, 'hybrid' when the batch n-gram match is
    shorter than T; tau: the model draft stops before a position whose top-1 probability is below tau."""
    oracle = scope.endswith("-oracle")
    base = scope.removesuffix("-oracle")
    vote = chain = False
    while base.endswith(("-vote", "-chain")):
        if base.endswith("-vote"):
            vote, base = True, base[:-5]
        else:
            chain, base = True, base[:-6]
    use_local, use_batch, use_corpus = base == "local", base in ("batch", "batch+corpus", "hybrid"), "corpus" in base
    use_model = base in ("model", "hybrid")
    tables = [{} for _ in segs] if use_local else None
    shared = {} if use_batch else None
    for s in segs:
        s.i = 0
    rounds = [0] * len(segs); rows = 0; accepted = 0; proposed = 0
    active = list(range(len(segs)))
    pending = []  # batch: insertions become visible at the next step (all segments draft from the same snapshot)
    while active:
        for si in active:
            s = segs[si]; i = s.i
            truth = s.t[i:i + k] if oracle else None
            draft, order = (), 0
            if use_local or use_batch:
                tab = tables[si] if use_local else shared
                draft, order = ngram_draft(segs, s, i, k, tab, truth, vote)
                while chain and 0 < len(draft) < k:  # extend by a lookup on the decoded tokens + the draft so far
                    ctx = list(s.t[max(0, i - max(ORDERS)):i]) + list(draft)
                    more, _ = ngram_draft(segs, None, len(ctx), k - len(draft), tab, None, vote, ctx=ctx, cur=s, cur_i=i)
                    if not more:
                        break
                    draft = tuple(draft) + tuple(more)
            if use_corpus:
                for n in CORPUS_ORDERS:
                    if n > i or n <= order:
                        continue
                    c = corpus.lookup(n, s.h(i - n, i), k, truth)
                    if c is not None:
                        draft = c
                        break
            if use_model and (base == "model" or order < T):
                c, pr = model[si]
                L = 0
                while L < k and i + L < len(s.t) - 1 and pr[i + L] >= tau:
                    L += 1
                r = 0
                while r < L and c[i + r]:
                    r += 1
                draft = tuple(s.t[i:i + r]) + (-1,) * (L - r)  # right for r tokens, then a wrong guess
            draft = draft[:max(0, len(s.t) - i - 1)]
            acc = 0
            while acc < len(draft) and s.t[i + acc] == draft[acc]:
                acc += 1
            adv = acc + 1
            rounds[si] += 1; rows += 1 + len(draft); accepted += acc; proposed += len(draft)
            if tables is not None or shared is not None:
                new = []
                for p in range(i, i + adv):  # windows ending at p (continuation starts at p)
                    for n in ORDERS:
                        if n <= p:
                            new.append(((n, s.h(p - n, p)), (si, p)))
                if tables is not None:
                    for key, v in new:
                        tables[si].setdefault(key, []).append(v)
                else:
                    pending.extend(new)
            s.i = i + adv
        if shared is not None:
            for key, v in pending:
                shared.setdefault(key, []).append(v)
            pending.clear()
        active = [si for si in active if segs[si].i < len(segs[si].t)]
    return rounds, rows, accepted, proposed


def simulate_ig(segs, k, min_order=1):
    """batch-ig: infini-gram style draft over the whole batch's decoded tokens. Token by token: the longest n-gram context
    (n in ORDERS) of (decoded + draft so far) seen before, its most frequent next token (ties: most recent). Counts become
    visible at the next step, as for batch."""
    counts = {}  # (n, hash) -> {token: [count, last step]}
    for s in segs:
        s.i = 0
    rounds = [0] * len(segs); rows = 0; accepted = 0; proposed = 0
    active = list(range(len(segs))); pending = []; step = 0
    PB = PW  # B^j
    while active:
        step += 1
        for si in active:
            s = segs[si]; i = s.i
            ctx = s.t[max(0, i - max(ORDERS)):i]
            draft = []
            for _ in range(min(k, len(s.t) - i - 1)):
                # suffix hashes of ctx: h_n = h_{n-1} + (x_{-n} + 1) B^{n-1}
                best = None; h = 0; L = len(ctx)
                for n in range(1, min(max(ORDERS), L) + 1):
                    h = (h + (ctx[L - n] + 1) * PB[n - 1]) & MASK
                    if n in ORDER_SET:
                        c = counts.get((n, h))
                        if c is not None:
                            best = (n, c)
                        elif best is not None and n > best[0] + 8:
                            break  # longer contexts unseen (they contain this one)
                if best is None or best[0] < min_order:
                    break
                tk = max(best[1].items(), key=lambda kv: (kv[1][0], kv[1][1]))[0]
                draft.append(tk); ctx.append(tk)
            acc = 0
            while acc < len(draft) and s.t[i + acc] == draft[acc]:
                acc += 1
            adv = acc + 1
            rounds[si] += 1; rows += 1 + len(draft); accepted += acc; proposed += len(draft)
            for p in range(i, i + adv):  # token p follows the windows ending at p
                for n in ORDERS:
                    if n <= p:
                        pending.append(((n, s.h(p - n, p)), s.t[p]))
            s.i = i + adv
        for key, tk in pending:
            d = counts.setdefault(key, {})
            e = d.get(tk)
            if e is None:
                d[tk] = [1, step]
            else:
                e[0] += 1; e[1] = step
        pending.clear()
        active = [si for si in active if segs[si].i < len(segs[si].t)]
    return rounds, rows, accepted, proposed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="pairlogs_long-1m"); ap.add_argument("--inputs", type=int, default=2, help="first N inputs of the set (0: all)")
    ap.add_argument("--draft", nargs="+", default=["local", "batch"])
    ap.add_argument("--orders", default=None, help="n-gram orders, comma separated (default ORDERS); file tag _o<orders>")
    ap.add_argument("--ks", type=int, nargs="+", default=[4, 8, 16, 32]); ap.add_argument("--segment", type=int, default=8192)
    ap.add_argument("--corpus", type=int, default=100, help="held-out PairLogs sessions for the corpus drafts")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--top1", default="Qwen3-0.6B-Base@fp8", help="model whose top-1 bits (spec_top1.py) drive model / hybrid")
    ap.add_argument("--T", type=int, default=8, help="hybrid: model draft when the n-gram match is shorter")
    ap.add_argument("--tau", type=float, default=0.0, help="model draft stops at top-1 probability below tau")
    ap.add_argument("--alpha", type=float, default=1.0, help="model draft accuracy: each correct top-1 kept with prob alpha")
    a = ap.parse_args()
    if a.orders:
        global ORDERS
        ORDERS = tuple(int(x) for x in a.orders.split(","))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    T_all = load_texts(a.set)
    T = dict(list(T_all.items())[:a.inputs or None])
    tag = a.set + (f"_first{a.inputs}" if a.inputs and a.inputs < len(T_all) else "")
    ids = {k: encode(tok, v) for k, v in T.items()}
    segs = [Seg(t[s:s + a.segment]) for t in ids.values() for s in range(0, len(t), a.segment)]
    n = sum(len(s.t) for s in segs)
    corpus = None
    if any("corpus" in d for d in a.draft):
        test = {Path(p).stem for p in T_all} | set(T_all)
        files = [p for p in sorted(PAIRLOGS.glob("*.jsonl")) if p.stem not in test and p.name not in test][:a.corpus]
        t0 = time.time(); ct = []
        for p in files:
            ct += encode(tok, p.read_text()) + [tok.eos_token_id or 0]
        corpus = Corpus(ct)
        print(f"corpus: {len(files)} sessions, {len(ct):,} tokens, {time.time() - t0:.0f} s", flush=True)
    model = None
    if any(d.split('-')[0] in ('model', 'hybrid') for d in a.draft):
        z = np.load(CACHE / f"top1__{tag}__{a.top1}.npz")
        rng = np.random.default_rng(0)
        model = [(z[f'c{j}'] & (rng.random(len(z[f'c{j}'])) < a.alpha), z[f'p{j}']) for j in range(len(segs))]
        assert all(len(m[0]) == len(sg.t) for m, sg in zip(model, segs)), 'top-1 bits do not match the segments'
    OUT.mkdir(parents=True, exist_ok=True)
    for scope in a.draft:
        ctag = f"_corpus{a.corpus}" if "corpus" in scope else ""
        ctag += f"_o{a.orders.replace(',', '-')}" if a.orders else ""
        if scope.split("-")[0] in ("model", "hybrid"):
            ctag += f"_{a.top1}" + (f"_T{a.T}" if scope.startswith("hybrid") else "") + (f"_tau{a.tau}" if a.tau else "") + (f"_alpha{a.alpha}" if a.alpha < 1 else "")
        res = dict(set=a.set, inputs=list(T), draft=scope, model=a.model, segment=a.segment, tokens=n, segments=len(segs),
                   orders=ORDERS, corpus_sessions=a.corpus if "corpus" in scope else 0, corpus_tokens=len(corpus.t) if "corpus" in scope else 0, by_k={})
        for k in a.ks:
            t0 = time.time()
            rounds, rows, acc, prop = simulate_ig(segs, k) if scope == "batch-ig" else simulate(segs, k, scope, corpus, model, a.T, a.tau)
            r = sum(rounds)
            res["by_k"][k] = dict(rounds=r, tokens_per_round=n / r, rows_per_round=rows / r, accepted=acc, proposed=prop,
                                  acceptance=acc / prop if prop else 0.0, max_rounds=max(rounds), sim_s=time.time() - t0)
            print(tag, scope + ctag, k, {x: round(y, 3) if isinstance(y, float) else y for x, y in res["by_k"][k].items()}, flush=True)
        (OUT / f"{tag}__{scope}{ctag}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
