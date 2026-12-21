"""CPU: (a) vocabulary usage of the agent-log corpus sample, (b) BPE merges learned on top of Qwen3 token ids (log-specific
tokens): token-count reduction on train sample and on held-out eval sets. Writes out/tok.json and out/merges.npy."""
import glob, json, sys, time
from pathlib import Path
import numpy as np
REPO = Path("/data/chandan.singh/misc/ilogs"); sys.path.insert(0, str(REPO))
from ilogs_research.finetune import data as D
from ilogs_research.minify import minify_exact
OUT = Path("data/agent_logs/results/spec/out")
V = 151936
rng = np.random.default_rng(0)
srcs = sorted(p.name for p in D.TOK_ROOT.iterdir() if p.name not in ("pairlogs",))
c = D.Corpus(srcs)
def sample(split, per, seed):
    r = np.random.default_rng(seed); out = {}
    for s in srcs:
        idx = np.nonzero((c.docs["split"] == split) & (c.src == s))[0]
        if not len(idx): continue
        idx = idx[r.permutation(len(idx))]; got, parts = 0, []
        for i in idx:
            d = c.docs[i]; n = int(min(d["ntok"], 65536))
            parts.append(np.asarray(c.tokens(int(c.fid[i]), int(d["offset"]), n), np.int64)); got += n
            if got >= per: break
        out[s] = parts
    return out
t0 = time.time()
tr = sample(0, 400_000, 0); va = sample(1, 100_000, 1)
res = {"sources": len(tr), "train_tokens": int(sum(len(x) for p in tr.values() for x in p))}
# (a) vocab usage
cnt = np.zeros(V + 4096, np.int64)
for p in tr.values():
    for x in p: cnt += np.bincount(x, minlength=len(cnt))
cv = np.zeros(V + 4096, np.int64)
for p in va.values():
    for x in p: cv += np.bincount(x, minlength=len(cv))
order = np.argsort(-cnt); cum = np.cumsum(cnt[order]) / cnt.sum()
res["vocab"] = {"distinct_train": int((cnt > 0).sum()), "val_tokens": int(cv.sum()),
                "coverage_topK_train": {str(k): float(cum[k - 1]) for k in (8192, 16384, 32768, 65536, 100000)},
                "val_escape_rate_topK": {str(k): float(cv[order[k:]].sum() / cv.sum()) for k in (8192, 16384, 32768, 65536, 100000)},
                "val_unseen_rate": float(cv[cnt == 0].sum() / cv.sum())}
print(res, time.time() - t0, flush=True)
# (b) BPE over ids
SEP = -1
def cat(parts):
    out = []
    for x in parts: out += [x, np.array([SEP])]
    return np.concatenate(out)
arr = cat([x for p in tr.values() for x in p]); n0 = (arr >= 0).sum()
def apply(arr, a, b, new, grp=None):
    m = (arr[:-1] == a) & (arr[1:] == b)
    if a == b:  # non-overlapping, left to right
        idx = np.flatnonzero(m); keep = []; last = -2
        for i in idx.tolist():
            if i > last + 1: keep.append(i); last = i
        m = np.zeros(len(arr) - 1, bool); m[keep] = True
    i = np.flatnonzero(m)
    arr = arr.copy(); arr[i] = new
    d = np.ones(len(arr), bool); d[i + 1] = False
    return arr[d], (None if grp is None else grp[d])
merges, curve = [], {}
BIG = 1 << 20; nxt = V; NM = 4096
while len(merges) < NM:
    ok = (arr[:-1] >= 0) & (arr[1:] >= 0)
    key = arr[:-1][ok] * BIG + arr[1:][ok]
    u, ct = np.unique(key, return_counts=True)
    top = np.argsort(-ct)[:64]; used = set(); took = 0
    for t in top:
        a, b = int(u[t] // BIG), int(u[t] % BIG)
        if a in used or b in used: continue
        if took >= 8 or ct[t] < 0.5 * ct[top[0]]: break
        used |= {a, b}; arr, _ = apply(arr, a, b, nxt); merges.append((a, b, nxt)); nxt += 1; took += 1
        if len(merges) in (64, 256, 1024, 2048, 4096): curve[len(merges)] = float((arr >= 0).sum() / n0)
    if len(merges) % 256 < 8: print(len(merges), (arr >= 0).sum() / n0, time.time() - t0, flush=True)
res["bpe_train_ratio"] = curve
np.save(OUT / "merges.npy", np.array(merges, np.int64))
# eval: val corpus sample and PairLogsLong / enwik8 arrays (tokens from probe arrays if present, else tokenize)
ev = {"valmix_all_sources": cat([x for p in va.values() for x in p])}
for s in ("swe_chat", "codex_desktop", "terminal_trials", "fineweb_edu"):
    if s in va: ev["val:" + s] = cat(va[s])
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sorted(glob.glob("/data20/chandan.singh/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/"))[0])
raw = b"".join(minify_exact(Path(f"/data20/chandan.singh/data/pairlogs/sessions/{f}.jsonl").read_bytes())[0] for f in ("entire-97a8457ea218b225", "entire-e389a4297c937e50"))
ev["pairlogs_long2"] = np.asarray(tok(raw.decode(), add_special_tokens=False)["input_ids"], np.int64)
ev["enwik8_long2"] = np.asarray(tok(b"".join(Path(f"/data20/chandan.singh/data/enwik8/enwik8_{k}.xml").read_bytes() for k in range(2)).decode("utf-8", "ignore"), add_special_tokens=False)["input_ids"], np.int64)
res["bpe_eval_ratio"] = {}
for name, a in ev.items():
    n = (a >= 0).sum(); cur = {}; grp = np.arange(len(a))
    for k, (x, y, new) in enumerate(merges, 1):
        a, grp = apply(a, x, y, new, grp)
        if k in (64, 256, 1024, 2048, 4096): cur[k] = float((a >= 0).sum() / n)
    res["bpe_eval_ratio"][name] = cur
    if name in ("pairlogs_long2", "enwik8_long2"): np.save(OUT / f"grp_{name}.npy", grp)  # first original index of each merged token
    print(name, cur, flush=True)
(OUT / "tok.json").write_text(json.dumps(res, indent=1))
