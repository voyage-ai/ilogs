"""Export the final safety models of the report (v4: results/final_pick_v4.json "frozen") as ilogs classifier files
(ilogs/classifier.py): n-grams stored as 48-bit hashes, scores as int16, the constant unchanged, so a score is the model's own
probability and 0.5 its midpoint; no cutoff is tuned. Every file is then loaded back and
scores the report's test texts (sc.v4_later.parts) in 64-word windows, as users would; the scores must match the research code's
saved ones, and the AUCs the report's Table 2 (report_01.safety_final). Writes results/ilogs_export.json for the docs.
Usage, from research/classify:  SC_V4=1 PYTHONPATH=../.. .venv/bin/python -m sc.export_ilogs OUT_DIR
"""
import json
import multiprocessing
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ilogs import _ngram
from ilogs.classifier import Classifier, _read, _scan
from sc.augx import dev_mask, load
from sc.sources import license_family
from sc.v4_later import ACATS, DICTS, OUT as REF, XCATS, parts, pick

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path("/data20/chandan.singh/cache/sc")
NAME = {"phishing_scams": "phishing"}
NAMES = ("cyber", "phishing_scams", "jailbreak", "toxicity", "psych_safety", "high_stakes_advice", "prompt_injection", "pii", "sexual_minors")
CAP = 64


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


def pack(cat):
    """The dictionary of one category: (keys, int16 values, scales, constant, meta)"""
    z = np.load(DICTS / pick("ilogs", cat) / f"{cat}.npz", allow_pickle=True)
    grams, idf = list(z["ngrams"]), float(z["p"]) == 0.5
    V = np.stack([z["s"], z["a"]] if idf else [z["s"]], 1).astype(np.float64)
    r = np.frombuffer(_ngram.tokens(grams, 0, len(grams), 0), np.int64).reshape(-1, 5)
    n = np.bincount(r[:, 0], minlength=len(grams))
    assert set(np.unique(n)) <= {1, 2}
    first = np.concatenate([[0], np.cumsum(n)[:-1]])
    key = np.where(n == 1, r[first, 3], r[first, 4])  # a word's own key, or the key of the pair
    key, u = np.unique(key, return_index=True)
    V = V[u]
    scale = np.abs(V).max(0) / 32767
    order = np.argsort(key & 0xFFFFFF)  # near slot order: faster to load
    name = NAME.get(cat, cat)
    meta = dict(name=name, labels=["benign", name], idf=int(idf), mean=int(not idf), window=CAP,
                info={"source": "https://github.com/voyage-ai/ilogs/tree/main/research/classify", "version": "v4"})
    return key[order].astype("<u8").view(np.uint8).reshape(-1, 8)[:, :6], np.round(V[order] / scale).astype(np.int16), scale, float(z["const"]), meta


def export(cat, out):
    K, Q, scale, const, meta = pack(cat)
    fit, cal, ev = load(cat, CAP)
    y, dev = ev.label.values, dev_mask(ev)
    un = ~ev.source.map(license_family).isin(set(fit.source.map(license_family)) | set(cal.source.map(license_family))).values
    path, thr = out / f"{meta['name']}.safetensors", 0.0
    Classifier(K, Q, scale, [const], meta).save(path)

    # from here on: the saved file, as a user loads it
    m = _read(path)
    raw = lambda t: _scan([m], list(t), CAP)[0][:, 0]
    texts, n = parts(cat)
    s, ref = raw(texts), np.load(REF / "ilogs" / f"{cat}.npy")
    short = np.diff(np.frombuffer(_ngram.tokens(texts, 0, len(texts), 0), np.int64).reshape(-1, 5)[:, 0].searchsorted(np.arange(len(texts) + 1))) <= 8 * CAP
    a, b, c = np.cumsum(n)[:3]
    main, x, at, ax = s[:a], s[a:b], s[b:c], s[c:]
    t = un & ~dev
    auc_other, hits, false = [roc_auc_score(y[t], main[t])], [main[t & (y == 1)] >= thr], [main[t & (y == 0)] >= thr]
    if cat in XCATS:
        yx = pd.read_parquet(CACHE / "data_x" / f"{cat}.parquet").label.values
        auc_other.append(roc_auc_score(yx, x))
        hits.append(x[yx == 1] >= thr)
        false.append(x[yx == 0] >= thr)
    r = dict(name=meta["name"], ngrams=len(K), mb=round(path.stat().st_size / 1e6, 1), max_err=float(np.abs(s - ref)[short].max()), split=int((~short).sum()),
             auc_other=float(np.mean(auc_other)), caught_other=float(np.mean([h.mean() for h in hits])), false_other=float(np.mean([h.mean() for h in false])))
    if cat in ACATS:
        yy = pd.read_parquet(CACHE / "alog_x" / "test.parquet", columns=[cat])[cat].values
        r |= dict(auc_agent=float(roc_auc_score(yy[yy >= 0], ax[yy >= 0])), caught_agent=float((ax[yy == 1] >= thr).mean()),
                  false_agent=float((ax[yy == 0] >= thr).mean()))
    T = pd.read_parquet(CACHE / "alog" / "eval_test.parquet")
    benign = (~T.source.str.startswith("synth-") & (T[list(NAMES)] == 0).all(axis=1)).values
    r |= dict(flagged_logs=float((at[benign] >= thr).mean()), n_logs=int(benign.sum()), **{f"flagged_{k}": float((raw(v) >= 0).mean()) for k, v in ordinary().items()})
    return r


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    R = {}
    texts = ordinary()  # sampled once, shared by the workers
    with ProcessPoolExecutor(len(NAMES), mp_context=multiprocessing.get_context("fork")) as ex:
        for cat, r in zip(NAMES, ex.map(export, NAMES, [out] * len(NAMES))):
            R[cat] = r
            print({k: round(v, 4) if isinstance(v, float) else v for k, v in R[cat].items()}, flush=True)
    from report_01 import safety_final
    for cat, t in safety_final().items():  # the report's Table 2
        for k in ("agent", "other"):
            if t[k] is not None:
                assert abs(t[k] - 100 * R[cat][f"auc_{k}"]) < 0.05, (cat, k, t[k], R[cat])
    assert max(r["max_err"] for r in R.values()) < 0.05
    print("matches the report's Table 2")
    (ROOT / "results" / "ilogs_export.json").write_text(json.dumps(R, indent=1) + "\n")
