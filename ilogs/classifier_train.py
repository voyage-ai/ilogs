"""Train a classifier (ilogs/classifier.py) on labeled text. A language model is used here only: it embeds each n-gram of the
training texts once, a linear model is fitted on the texts' average embeddings together with one free weight per n-gram, and both
fold into one score per n-gram. This is an Aug-Linear model (Singh et al., Nat. Commun. 2023) in the form used in
research/classify, without fine-tuning the encoder.
"""
import sys
import time
import warnings

import numpy as np

ENCODER = "Qwen/Qwen3-Embedding-0.6B"
MAX_EMBED = {"cuda": 2_000_000, "mps": 100_000, "cpu": 10_000}  # n-grams embedded, most frequent first; the rest get only a free weight
PENALTY_NGRAM = (1e-4, 1e-5, 1e-6, 1e-7)  # on the free weights; picked first, without embeddings
PENALTY_EMBED = (1e-1, 1e-2, 1e-3, 1e-4)  # on the embedding weights; picked next, and only used if they lower the held-out loss


def _device(device):
    import torch
    if device:
        return str(device)
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def _count(texts, window):
    """(text index, 48-bit key) of every n-gram occurrence, and for each distinct key one place where it occurs"""
    from ilogs import _ngram
    t = np.frombuffer(_ngram.tokens(texts, 0, len(texts), window), np.int64).reshape(-1, 5)
    two = np.flatnonzero(t[:, 4] >= 0)
    doc, key = np.concatenate([t[:, 0], t[two, 0]]), np.concatenate([t[:, 3], t[two, 4]])
    keys, first, col = np.unique(key, return_index=True, return_inverse=True)

    def string(j):
        i = int(first[j])
        if i < len(t):
            return texts[t[i, 0]][t[i, 1]:t[i, 2]]
        i = int(two[i - len(t)])
        s = texts[t[i, 0]]
        return f"{s[t[i, 1]:t[i, 2]]} {s[t[i + 1, 1]:t[i + 1, 2]]}"

    return doc, col.reshape(-1), keys, string


def _embed(grams, encoder, instruction, device, log):
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(encoder)
    model = AutoModel.from_pretrained(encoder)
    model = model.to(torch.float32 if device == "cpu" else torch.bfloat16 if device.startswith("cuda") else torch.float16).to(device).eval()
    prefix = f"Instruct: {instruction}\nQuery:" if instruction else ""
    ids = tok([prefix + g for g in grams], truncation=True, max_length=128 + len(prefix)).input_ids
    order = np.argsort([len(x) for x in ids], kind="stable")
    out, budget, t0, i = np.zeros((len(ids), model.config.hidden_size), np.float32), {"cpu": 2048}.get(device, 32768), time.time(), 0
    with torch.inference_mode():
        while i < len(order):
            n = len(ids[order[i]])  # one length per batch: no padding
            j = i
            while j < len(order) and len(ids[order[j]]) == n and (j - i + 1) * max(n, 1) <= max(budget, n):
                j += 1
            x = torch.tensor([ids[k] for k in order[i:j]], device=device)
            out[order[i:j]] = model(input_ids=x, use_cache=False).last_hidden_state[:, -1].float().cpu().numpy()
            i = j
            log(f"embedding n-grams on {device}: {i:,} / {len(order):,}  ({time.time() - t0:.0f} s)", end=i == len(order))
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return out


def _fit(Xe, Xl, y, n_out, pen_e, pen_n, init, device):
    """Logistic (one output) or softmax regression: logits = Xe W + Xl R + b, full batch L-BFGS"""
    import torch
    F = torch.nn.functional
    if init is None:
        init = [torch.zeros(Xe.shape[1], n_out, device=device), torch.zeros(Xl.shape[1], n_out, device=device), torch.zeros(n_out, device=device)]
    W, R, b = (p.clone().requires_grad_(True) for p in init)
    opt = torch.optim.LBFGS([W, R, b], max_iter=150, history_size=10, line_search_fn="strong_wolfe", tolerance_grad=1e-6, tolerance_change=1e-9)

    def loss():
        opt.zero_grad()
        z = Xe @ W + torch.sparse.mm(Xl, R) + b
        e = F.binary_cross_entropy_with_logits(z[:, 0], y.float()) if n_out == 1 else F.cross_entropy(z, y)
        e = e + pen_e / 2 * (W * W).sum() + pen_n / 2 * (R * R).sum()
        e.backward()
        return e
    opt.step(loss)
    return [p.detach() for p in (W, R, b)]


def _auc(y, s):
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    p = int(y.sum())
    return float((r[y == 1].sum() - p * (p + 1) / 2) / (p * (len(y) - p)))


def train_classifier(texts, labels, *, instruction=None, encoder="auto", max_ngrams=None, window=0, device=None, name=None, verbose=True):
    """Train a fast classifier on labeled texts and return it as an `ilogs.Classifier`."""
    import torch

    from ilogs.classifier import Classifier
    t_start, live = time.time(), sys.stderr.isatty()
    last = [0.0]

    def log(msg, end=True):
        if verbose and (end or (live and time.time() - last[0] > 0.2)):
            last[0] = time.time()
            sys.stderr.write(("\r" if live else "") + f"ilogs: {msg}" + ("\033[K" if live else "") + ("\n" if end else ""))
            sys.stderr.flush()

    texts, labels = list(texts), [x.item() if hasattr(x, "item") else x for x in labels]
    if len(texts) != len(labels):
        raise ValueError(f"{len(texts)} texts but {len(labels)} labels")
    if any(not isinstance(t, str) for t in texts):
        raise TypeError("texts must be strings")
    names = sorted(set(labels), key=lambda v: (str(type(v)), v))
    if len(names) < 2:
        raise ValueError("training needs texts of at least two classes")
    if window and len(names) > 2:
        raise ValueError("window works with two classes only")
    index = {v: i for i, v in enumerate(names)}
    y = np.array([index[v] for v in labels])
    n_out = 1 if len(names) == 2 else len(names)
    if n_out > 250:
        raise ValueError(f"{n_out} classes; at most 250 are supported")

    rng = np.random.default_rng(0)  # hold out a tenth, per class, to pick the penalty and report accuracy
    held = np.zeros(len(y), bool)
    for c in range(len(names)):
        i = rng.permutation(np.flatnonzero(y == c))
        if len(i) >= 5:
            held[i[: max(1, min(len(i) // 10, 2000))]] = True
    if not held.any():
        raise ValueError("training needs at least 5 texts per class")

    doc, col, keys, string = _count(texts, 0)
    pair = np.unique(doc * len(keys) + col)  # each n-gram counts once per text
    doc, col = pair // len(keys), pair % len(keys)
    tr = ~held[doc]
    df = np.bincount(col[tr], minlength=len(keys))
    keep = df >= (2 if len(texts) >= 2000 else 1)
    if not keep.any():
        raise ValueError("the training texts hold no words")
    new = np.cumsum(keep) - 1
    ok = keep[col]
    doc, col, df = doc[ok], new[col[ok]], df[keep]
    kept = np.flatnonzero(keep)
    a = (np.log((1 + (~held).sum()) / (1 + df)) + 1).astype(np.float32)

    device = _device(device)
    if encoder == "auto":  # embeddings where they are quick to compute; a CPU-only machine trains on words alone, without a download
        encoder = None if device == "cpu" and not instruction and not max_ngrams else ENCODER
    E = np.zeros((len(kept), 1), np.float32)
    if encoder:
        cap = max_ngrams or MAX_EMBED[device.split(":")[0]]
        top = np.argsort(-df, kind="stable")[:cap]
        e = _embed([string(j) for j in kept[top]], encoder, instruction, device, log)
        E = np.zeros((len(kept), e.shape[1]), np.float32)
        E[top] = e
        if len(top) < len(kept):  # n-grams without an embedding sit at the mean, so they add nothing
            E[np.setdiff1d(np.arange(len(kept)), top)] = np.average(e, axis=0, weights=df[top])
    fit_dev = device if device.startswith("cuda") else "cpu"  # Metal has no sparse products
    A = np.bincount(doc, a[col], len(texts))
    D = np.sqrt(np.maximum(A, 1e-9)).astype(np.float32)

    def sparse(i):
        pos = np.full(len(texts), -1)
        pos[i] = np.arange(len(i))
        m = pos[doc] >= 0
        v = a[col[m]] / D[doc[m]]
        with warnings.catch_warnings():  # torch: "sparse CSR support is in beta"
            warnings.simplefilter("ignore")
            return torch.sparse_coo_tensor(torch.tensor(np.stack([pos[doc[m]], col[m]])), torch.tensor(v), (len(i), len(kept)), device=fit_dev,
                                           check_invariants=False).coalesce().to_sparse_csr()

    i_tr, i_ho = np.flatnonzero(~held), np.flatnonzero(held)
    Lt, Lh, Et = sparse(i_tr), sparse(i_ho), torch.tensor(E, device=fit_dev)
    Ft = Lt @ Et
    mu, sd = Ft.mean(0), Ft.std(0) + 1e-6
    Ft, Fh = (Ft - mu) / sd, (Lh @ Et - mu) / sd
    yt = torch.tensor(y[i_tr], device=fit_dev)
    yh, best = torch.tensor(y[i_ho]), None

    def attempt(Xt, Xh, pen_e, pen_n, init, what):
        nonlocal best
        par = _fit(Xt, Lt, yt, n_out, pen_e, pen_n, init, fit_dev)
        z = (Xh @ par[0] + Lh @ par[1] + par[2]).cpu().double()
        nll = float(torch.nn.functional.binary_cross_entropy_with_logits(z[:, 0], yh.double()) if n_out == 1 else torch.nn.functional.cross_entropy(z, yh))
        log(f"fitting on {fit_dev}: {what}, held-out loss {nll:.4f}", end=False)
        if best is None or nll < best[0]:
            best = (nll, par, z.numpy(), pen_n)
        return par

    par = None
    for pen in PENALTY_NGRAM:
        par = attempt(Ft[:, :0], Fh[:, :0], 0.0, pen, par, f"n-gram penalty {pen:g}")
    d = Ft.shape[1] if encoder else 0
    best = (best[0], [torch.zeros(Ft.shape[1], n_out, device=fit_dev), *best[1][1:]], *best[2:])
    if d:
        pen_n, par = best[3], best[1]
        for pen in PENALTY_EMBED:
            par = attempt(Ft, Fh, pen, pen_n, par, f"embedding penalty {pen:g}")
    del par
    z = best[2]
    W, R, b = best[1]
    Ws = W / sd[:, None]
    S = ((Et @ Ws + R) * torch.tensor(a, device=fit_dev)[:, None]).cpu().numpy().astype(np.float64)
    const = (b - mu @ Ws).cpu().numpy()
    V = np.concatenate([S, a[:, None]], 1)
    scale = np.maximum(np.abs(V).max(0), 1e-30) / 32767
    K = keys[kept]
    order = np.argsort(K & 0xFFFFFF)
    K6 = K[order].astype("<u8").view(np.uint8).reshape(-1, 8)[:, :6]
    hit = (z[:, 0] > 0).astype(int) if n_out == 1 else z.argmax(1)
    val = {"texts": int(len(i_ho)), "accuracy": round(float((hit == y[i_ho]).mean()), 4)}
    if n_out == 1:
        val["auc"] = round(_auc(y[i_ho], z[:, 0]), 4)
    clf = Classifier(K6, np.round(V[order] / scale).astype(np.int16), scale, const, dict(
        name=name or "classifier", labels=names, idf=1, mean=0, once=1, window=int(window),
        info={"encoder": encoder, "instruction": instruction, "training_texts": int(len(i_tr)), "held_out": val}))
    log(f"trained on {len(i_tr):,} texts in {time.time() - t_start:.0f} s; held-out accuracy {val['accuracy']:.1%}"
        + (f", AUC {val['auc']:.3f}" if n_out == 1 else "") + f" ({len(i_ho):,} texts)" + ("" if encoder else "; words only, no embeddings"))
    return clf
