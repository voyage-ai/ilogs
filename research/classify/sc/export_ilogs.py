"""Export the final safety models (results/safety_final_pick.json) as ilogs classifier files (ilogs/classifier.py): the members'
average folded into one dictionary (as sc.augx_bench.build), n-grams stored as 48-bit hashes, scores as int16. The constant is
moved so that a score of 0.5 flags FPR of the benign texts in the development half of the unseen datasets.
Checks each file against the members' own eval scores and writes results/ilogs_export.json (AUC, recall and false flags).
Usage, from research/classify, with ilogs importable (PYTHONPATH=../..):  python -m sc.export_ilogs OUT_DIR
"""
import json
import random
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ilogs import _ngram
from ilogs.classifier import Classifier, _scan
from sc.augx import dev_mask
from sc.sources import license_family

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path("/data20/chandan.singh/cache/sc")
NAME = {"phishing_scams": "phishing"}
FPR = 0.01
CAP = 64


def cut(t):
    return " ".join(str(t).split()[:CAP])


@lru_cache
def ordinary(n=30_000):
    """64-word chunks of ordinary text: web pages (FineWeb) and the messages and tool outputs of coding-agent sessions (SWE-chat,
    PairLogs: strings of 8+ words in the JSON), to report how much of it each classifier flags."""
    fw = pd.read_parquet("/data20/chandan.singh/cache/aug-linear/fineweb_sample10bt_first100k.parquet")
    col = next(c for c in fw if str(fw[c].dtype) in ("str", "string", "object"))
    rng, T = random.Random(0), {"web": fw[col].astype(str).tolist()[50_000:58_000], "agent": []}

    def strings(o):
        for v in o.values() if isinstance(o, dict) else o if isinstance(o, list) else ():
            if isinstance(v, str):
                yield v
            else:
                yield from strings(v)
    alog = CACHE / "alog" / "train.parquet"  # sessions the models train on (sc.alog; PairLogs is evaluation only)
    used = {str(s).split("__")[0] for s in pd.read_parquet(alog, columns=["session"]).session} if alog.exists() else set()
    for d in ("swe_chat", "pairlogs"):
        fs = [f for f in sorted(Path(f"/data20/chandan.singh/data/{d}/sessions").glob("*.jsonl")) if f.stem not in used]
        for f in rng.sample(fs, 80):
            for line in f.read_text(errors="replace")[:1_500_000].split("\n")[:600]:
                try:
                    T["agent"] += [t[:20_000] for t in strings(json.loads(line)) if len(t.split()) >= 8]
                except ValueError:
                    pass
    out = {}
    for k, v in T.items():
        o = [" ".join(w[i: i + CAP]) for w in map(str.split, v) for i in range(0, len(w), CAP)]
        out[k] = [o[i] for i in np.random.default_rng(0).permutation(len(o))[:n]]
    return out


def export(cat, members, rnd, out):
    z = [np.load(CACHE / f"augx_dicts_{rnd}" / m / f"{cat}.npz", allow_pickle=True) for m in members]
    grams = list(z[0]["ngrams"])
    assert all(np.array_equal(x["ngrams"], z[0]["ngrams"]) for x in z[1:])
    idf, mean, K = [x for x in z if float(x["p"]) == 0.5], [x for x in z if float(x["p"]) == 1.0], len(z)
    assert len(idf) + len(mean) == K
    cols = ([sum(x["s"] for x in idf) / K, idf[0]["a"]] if idf else []) + ([sum(x["s"] for x in mean) / K] if mean else [])
    V = np.stack(cols, 1).astype(np.float64)
    const = sum(float(x["const"]) for x in z) / K
    # keys: a one-token n-gram's own key, or the pair key of a two-token one
    r = np.frombuffer(_ngram.tokens(grams, 0, len(grams), 0), np.int64).reshape(-1, 5)
    n = np.bincount(r[:, 0], minlength=len(grams))
    first = np.concatenate([[0], np.cumsum(n)[:-1]])
    ok = (n == 1) | (n == 2)
    key = np.where(n == 1, r[np.minimum(first, len(r) - 1), 3], r[np.minimum(first, len(r) - 1), 4])[ok]
    V = V[ok]
    key, u = np.unique(key, return_index=True)
    V = V[u]
    scale = np.abs(V).max(0) / 32767
    order = np.argsort(key & 0xFFFFFF)  # near slot order: faster to load
    key, Q = key[order], np.round(V[order] / scale).astype(np.int16)
    K6 = key.astype("<u8").view(np.uint8).reshape(-1, 8)[:, :6]
    name = NAME.get(cat, cat)
    meta = dict(name=name, labels=["benign", name], idf=int(bool(idf)), mean=int(bool(mean)), window=CAP)
    m = Classifier(K6, Q, scale, [const], meta)
    d = CACHE / f"data_{rnd}" / cat
    ev, tr = pd.read_parquet(d / "eval.parquet"), pd.read_parquet(d / "train.parquet")
    raw = lambda t: _scan([m], t, 0)[0][:, 0]
    s, ref = raw([cut(t) for t in ev.text]), sum(x["eval_scores"] for x in z) / K
    un, dev, y = ~ev.source.map(license_family).isin({license_family(x) for x in tr.source.unique()}).values, dev_mask(ev), ev.label.values
    thr = float(np.quantile(s[un & dev & (y == 0)], 1 - FPR))  # chosen on the development half; the numbers below are on the test half
    Classifier(K6, Q, scale, [const - thr], {**meta, "info": {"source": "https://github.com/voyage-ai/ilogs/tree/main/research/classify"}}).save(out / f"{name}.safetensors")
    un, f = un & ~dev, s >= thr
    size = (out / f"{name}.safetensors").stat().st_size
    return dict(name=name, ngrams=len(key), dropped=int((~ok).sum()) + int(ok.sum()) - len(u), mb=round(size / 1e6, 1),
                max_err=float(np.abs(s - ref).max()), auc_unseen=float(roc_auc_score(y[un], s[un])), auc_unseen_ref=float(roc_auc_score(y[un], ref[un])),
                threshold=thr, **{f"flagged_{k}": float((raw(v) >= thr).mean()) for k, v in ordinary().items()},
                recall_unseen=float(f[un & (y == 1)].mean()), false_flags_unseen=float(f[un & (y == 0)].mean()))


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    fin = json.loads((ROOT / "results" / "safety_final_pick.json").read_text())
    R = {}
    for cat, members in fin["members"].items():
        R[cat] = export(cat, members, fin["choice"][cat].split(":")[0], out)
        print({k: round(v, 5) if isinstance(v, float) else v for k, v in R[cat].items()}, flush=True)
    (ROOT / "results" / "ilogs_export.json").write_text(json.dumps(R, indent=1) + "\n")
