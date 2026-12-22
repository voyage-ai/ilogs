"""Throughput (MiB/s of UTF-8 text, raw strings -> per-document outputs) on the Luxical 2.0 paper's speed corpus: the first
100,000 documents of FineWeb sample-10BT (al.fineweb_sample; the paper's Table 9 setup, as in the luxical repo's
projects/arrow_tokenize_benchmarks/bench_fineweb.py). Models are fit on FineWeb-Edu train (the dictionary holds its n-grams).

luxical : Luxical-Two embedding on CPU (native API), threads pinned via RAYON/NUMBA/OMP_NUM_THREADS.
dict    : Aug-Linear n-gram dictionary (imodelsx.auglinear.fastdict: Numba, hashed open-addressing tables, threads): per-document mean
          of the coefficients of the train n-grams found (one per n-gram: binary task).
tfidf   : sklearn TF-IDF + SGD log-loss baseline (al.baselines settings), fit on train first (fit not timed).
fasttext: fastText baseline (al.baselines settings, 1 epoch fit on train, not timed); prediction includes text cleaning.
qwen    : Qwen3-Embedding-0.6B on CPU (bf16, first 512 tokens, last-token pooling; al.embed_docs) on the first --n documents;
          the MLP head is not included (a few microseconds per document).
Model loading, table building and compilation warm-up are excluded; timing covers text -> scores.

Usage: python -m al.speed luxical --threads 12
       python -m al.speed dict --threads 12
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results" / "speed"
TASK = "fineweb_edu"


BASE2 = ("model2vec", "minilm", "vw", "xgboost", "naive-bayes")


def corpus(n=None):
    from al.fineweb_sample import load

    return load(n)


def report(name, texts, sec, extra=None):
    mib = sum(len(t.encode()) for t in texts) / 2**20
    r = {"method": name, "docs": len(texts), "MiB": mib, "sec": sec, "docs_s": len(texts) / sec, "MiB_s": mib / sec,
         "host": os.uname().nodename, "cpu": _cpu(),
         "corpus": "FineWeb sample-10BT, first 100,000 documents" + (f" (first {len(texts):,} used)" if len(texts) < 100_000 else "")} | (extra or {})
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(r, indent=1))
    print(json.dumps(r))


def _cpu():
    for l in open("/proc/cpuinfo"):
        if l.startswith("model name"):
            return l.split(":", 1)[1].strip()


def _cores():
    """The CPUs this process may use (the sbatch pins 12 distinct physical cores with taskset)."""
    return sorted(os.sched_getaffinity(0))


def run_procs(name, texts, make, run, extra=None):
    """Throughput with one single-thread process per allowed core: each child builds its model (make, before timing),
    then embeds or classifies a contiguous 1/k of the documents; timed from a shared start signal until the last child
    finishes. This is how a user gets all cores from code whose own threading does not scale (Luxical's per-document
    Numba calls from a Python thread pool) or does not exist (sklearn transform, fastText predict)."""
    import multiprocessing as mp

    cores = _cores()
    parts = np.array_split(np.arange(len(texts)), len(cores))
    ctx = mp.get_context("fork")
    q, go = ctx.Queue(), ctx.Event()

    def work(i):
        os.sched_setaffinity(0, {cores[i]})
        m = make()
        chunk = [texts[j] for j in parts[i]]
        run(m, chunk[:200])  # warm-up
        q.put("ready")
        go.wait()
        t0 = time.time()
        run(m, chunk)
        q.put(time.time() - t0)

    sec = []
    for _ in range(2):
        ps = [ctx.Process(target=work, args=(i,)) for i in range(len(cores))]
        [p.start() for p in ps]
        [q.get() for _ in ps]
        t0 = time.time()
        go.set()
        [q.get() for _ in ps]
        sec.append(time.time() - t0)
        [p.join() for p in ps]
        go.clear()
    report(name, texts, min(sec), {"threads": 1, "processes": len(cores), "repeats": 2, "sec_all": sec, **(extra or {})})


def run_luxical(a):
    from huggingface_hub import snapshot_download

    import luxical

    texts = corpus(a.n)
    path = snapshot_download("DatologyAI/luxical-two")
    if a.procs:  # model loaded in each child (Numba's thread pool is not fork-safe)
        return run_procs(f"luxical-two_proc{len(_cores())}", texts, lambda: luxical.load_model(path),
                         lambda m, t: m.batch_embed_texts(t))
    model = luxical.load_model(path)
    model.batch_embed_texts(texts[:2000])  # warm-up (numba JIT)
    sec = []
    for _ in range(3):  # best of 3, batches of 4,096 documents (the API default, as in the paper)
        t0 = time.time()
        model.batch_embed_texts(texts)
        sec.append(time.time() - t0)
    report(f"luxical-two_cpu{a.threads}", texts, min(sec), {"threads": a.threads, "repeats": 3, "sec_all": sec})


# ---- dict: compiled n-gram dictionary (imodelsx.auglinear.fastdict) --------------------------------------------
def run_dict(a):
    import numba
    from imodelsx.auglinear.fast import count_ngrams
    from imodelsx.auglinear.fastdict import FastDict

    from al.tasks import load_split

    numba.set_num_threads(a.threads)

    # FineWeb-Edu train n-grams in >= min_frequency documents (the dictionary's rows; imodelsX default 2)
    grams = count_ngrams(load_split(TASK, "train")[0], min_frequency=a.min_frequency)[0]
    coef = np.random.default_rng(0).standard_normal((len(grams), 1), dtype=np.float32)  # binary task: one score per n-gram
    fd = FastDict(grams, coef)
    texts = corpus(a.n)
    from imodelsx.auglinear.fastdict import to_buffer

    fd.score(texts[:256])  # JIT warm-up
    sec, sec_b = [], []
    b = to_buffer(texts)
    for _ in range(3):  # best of 3 (the whole corpus takes about a second)
        t0 = time.time()
        fd.score(texts)  # raw text (list of str) -> scores, including the UTF-8 conversion
        sec.append(time.time() - t0)
        t0 = time.time()
        fd.score_bytes(*b)  # same documents already UTF-8 encoded (as when read from disk)
        sec_b.append(time.time() - t0)
    mib = len(b[0]) / 2**20
    name = "auglinear-dict" + ("" if a.min_frequency == 2 else f"-mf{a.min_frequency}")
    report(f"{name}_cpu{a.threads}", texts, min(sec), {"threads": a.threads, "min_frequency": a.min_frequency, "table_rows": len(grams),
           "table_slots": len(fd.tu) + len(fd.tb), "width": 1, "repeats": 3, "sec_all": sec,
           "MiB_s_from_bytes": mib / min(sec_b), "sec_from_bytes_all": sec_b})


# ---- baselines of the Luxical 2.0 paper, timed on the same CPU cores ---------------------------------------------
def _train_xy():
    from al.run_api import targets
    from al.tasks import load_split

    X, y = load_split(TASK, "train")
    return X, targets(TASK, y)[0]


def run_tfidf(a):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import SGDClassifier

    X, y = _train_xy()
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=100_000, min_df=2, sublinear_tf=True)
    clf = SGDClassifier(loss="log_loss", alpha=2.5e-6, early_stopping=True, random_state=0).fit(vec.fit_transform(X), y.astype(int))
    texts = corpus(a.n)
    if a.procs:
        return run_procs(f"sklearn-tfidf_proc{len(_cores())}", texts, lambda: (vec, clf),
                         lambda m, t: m[1].decision_function(m[0].transform(t)))
    sec = []
    for _ in range(2):  # best of 2 (each pass takes tens of seconds)
        t0 = time.time()
        clf.decision_function(vec.transform(texts))
        sec.append(time.time() - t0)
    report(f"sklearn-tfidf_cpu{a.threads}", texts, min(sec), {"threads": a.threads, "repeats": 2, "sec_all": sec,
           "note": "sklearn's transform and predict run on one thread"})


def run_fasttext(a):
    import os
    import tempfile

    import fasttext

    from al.baselines import _clean

    X, y = _train_xy()
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
        f = os.path.join(td, "train.txt")
        with open(f, "w") as fh:
            for t, v in zip(X, y):
                fh.write(f"__label__{int(v)} {_clean(t)}\n")
        m = fasttext.train_supervised(f, epoch=1, lr=1.0, wordNgrams=2, bucket=500_000, minCount=5, thread=a.threads, seed=0,
                                      verbose=0, dim=a.ft_dim)
    texts = corpus(a.n)
    tag = "fasttext" if a.ft_dim == 100 else f"fasttext-{a.ft_dim}d-vec"
    if a.ft_dim != 100:  # the paper's speed row: a 256-d fastText document vector (get_sentence_vector), no classifier
        fn = lambda mm, t: [mm.get_sentence_vector(_clean(x)) for x in t]
    else:
        fn = lambda mm, t: mm.predict([_clean(x) for x in t], k=-1, threshold=0.0)
    if a.procs:
        return run_procs(f"{tag}_proc{len(_cores())}", texts, lambda: m, fn, {"dim": a.ft_dim})
    sec = []
    for _ in range(2):
        t0 = time.time()
        fn(m, texts)
        sec.append(time.time() - t0)
    report(f"{tag}_cpu{a.threads}", texts, min(sec), {"threads": a.threads, "repeats": 2, "sec_all": sec, "dim": a.ft_dim,
           "note": "fastText's Python predict runs on one thread"})


def run_qwen(a):
    import torch
    from transformers import AutoModel, AutoTokenizer

    import al.embed_docs as ed

    torch.set_num_threads(a.threads)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B")
    enc = AutoModel.from_pretrained("Qwen/Qwen3-Embedding-0.6B", torch_dtype=torch.bfloat16).eval()
    texts = corpus(a.n)
    real_cuda = torch.Tensor.cuda
    torch.Tensor.cuda = lambda self, *x, **k: self  # al.embed_docs.embed on CPU
    _t = torch.tensor
    torch.tensor = lambda *x, device=None, **k: _t(*x, **k)
    _ar = torch.arange
    torch.arange = lambda *x, device=None, **k: _ar(*x, **k)
    try:
        ed.embed(enc, tok, texts[:8], 512, budget=8192)  # warm-up
        t0 = time.time()
        _, ntok = ed.embed(enc, tok, texts, 512, budget=8192)
        sec = time.time() - t0
    finally:
        torch.Tensor.cuda, torch.tensor, torch.arange = real_cuda, _t, _ar
    report(f"qwen3-emb-0.6b_cpu{a.threads}", texts, sec, {"threads": a.threads, "repeats": 1, "tokens": ntok,
           "dtype": "bfloat16", "max_len": 512, "note": "first --n test documents; MLP head not included"})


# ---- the baselines of al.baselines2 (user, 2026-12-22), fitted on the binary task with their own settings ------------------
def run_base2(a):
    """Both modes in one call: one thread pool (cpu<threads>) or, with --procs, one single-thread process per core. Model2Vec is timed
    without its MLP head, as Luxical-Two and Qwen3."""
    import al.baselines2 as b2
    from al.tasks import load_split

    texts, m = corpus(a.n), a.mode
    if m == "model2vec":
        from model2vec import StaticModel
        mod = StaticModel.from_pretrained(b2.POTION)
        make, run = lambda: mod, lambda e, t: e.encode(t, max_length=None)
    elif m == "minilm":  # speed does not depend on the weights
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        def make():
            torch.set_num_threads(1 if a.procs else a.threads)
            tok = AutoTokenizer.from_pretrained(b2.MINILM)
            return b2.minilm_scores(AutoModelForSequenceClassification.from_pretrained(b2.MINILM, num_labels=1).eval(), tok, "binary", "cpu", 32, a.dtype)
        run = lambda f, t: f(t)
    else:
        (X, y), (Xv, yv) = load_split(TASK, "train"), load_split(TASK, "validation")
        fit = {"vw": b2.fit_vw, "xgboost": b2.fit_xgb, "naive-bayes": b2.fit_nb}[m]
        f, info = fit("binary", X, np.asarray(y, np.float32), (Xv, np.asarray(yv, np.float32)), None, 0, TASK)
        print(m, info, flush=True)
        if m == "xgboost":
            f.booster.set_param({"nthread": 1 if a.procs else a.threads})
        make, run = lambda: f, lambda g, t: g.decision_function(t)
    extra = {"dtype": a.dtype, "max_len": 512} if m == "minilm" else {}
    if a.procs:
        return run_procs(f"{m}_proc{len(_cores())}", texts, make, run, extra)
    g = make()
    run(g, texts[:50])  # warm-up
    sec = []
    for _ in range(1 if m == "minilm" else 2):
        t0 = time.time()
        run(g, texts)
        sec.append(time.time() - t0)
    report(f"{m}_cpu{a.threads}", texts, min(sec), {"threads": a.threads, "repeats": len(sec), "sec_all": sec, **extra})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["luxical", "dict", "tfidf", "fasttext", "qwen", *BASE2])
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--procs", action="store_true", help="one single-thread process per allowed core (run_procs)")
    ap.add_argument("--dtype", default="float32", help="minilm: bfloat16 or float32")
    ap.add_argument("--ft-dim", type=int, default=100, help="fastText dim; 256 times a document vector as in the paper")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--min-frequency", type=int, default=2, help="dict: keep n-grams in >= this many train documents")
    a = ap.parse_args()
    {"luxical": run_luxical, "dict": run_dict, "tfidf": run_tfidf, "fasttext": run_fasttext, "qwen": run_qwen, **{m: run_base2 for m in BASE2}}[a.mode](a)
