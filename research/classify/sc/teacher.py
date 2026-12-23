"""Teacher for distillation into Aug-Linear: Qwen3-Embedding-0.6B (task instruction prefix, last-token pooling) + a linear
head, fully fine-tuned on one category's gold fit rows (the capped setting), epoch picked by calibration AUROC. It is also a
reference baseline (a fine-tuned small transformer; GPU inference).

  python -m sc.teacher --build-pool        once, CPU: unlabeled pool = all categories' fit texts + FineWeb 64-word windows,
                                            minus rows that nearly duplicate any category's eval rows (MinHash, as the build)
  python -m sc.teacher <cat>               fine-tune, then score cal, eval and the pool

Writes /data20/chandan.singh/cache/sc/teacher/pool.parquet, <cat>/{pool_logits,cal_scores}.npy (the soft labels that
sc.augx_fit distills from), the eval scores to base_scores<round>/teacher-<model>/<cat>.npy, the weights to
/data20/chandan.singh/models/sc_teacher<round>/teacher-<model>/<cat>.pt and results/safety<round>_cap64/teacher-<model>/<cat>.json.
"""
import argparse
import os
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from sc.augx import CATS, INSTR, load

from sc.augx import SUF
T = Path("/data20/chandan.singh/cache/sc/teacher" + SUF)
BASE = Path("/data20/chandan.singh/cache/sc/base_scores" + SUF)
RES = Path(__file__).resolve().parents[1] / "results" / f"safety{SUF}_cap64" / "teacher-0.6b"
FW = Path("/data20/chandan.singh/cache/aug-linear/fineweb_sample10bt_first100k.parquet")
CKPT = "Qwen/Qwen3-Embedding-0.6B"
# teachers: name -> (checkpoint, output dir; the 4B teacher shares the pool of T)
SAVED = Path("/data20/chandan.singh/models/sc_teacher" + SUF)  # every run saves its weights here: <name>/<cat>.pt (4B: 8 GB each)
SAVE_TO = None  # set by sc.extra_score: another path for the fitted model's weights
TEACHERS = {"0.6b": (CKPT, T), "4b": ("Qwen/Qwen3-Embedding-4B", T.with_name(T.name + "_4b"))}


def build_pool(cap=64, n_fw=200_000, seed=0):
    from sc.categories import near_dup_of_eval
    from sc.sources import norm
    fits = pd.concat([load(c, cap)[0][["text"]].assign(origin="fit:" + c) for c in CATS]).drop_duplicates("text")
    fw = pd.read_parquet(FW)
    col = "text" if "text" in fw else fw.columns[0]
    win = []
    for t in fw[col].astype(str):
        w = t.split()
        win += [" ".join(w[i:i + cap]) for i in range(0, len(w), cap) if len(w[i:i + cap]) >= 8]
    rng = np.random.default_rng(seed)
    win = [win[i] for i in rng.choice(len(win), min(n_fw, len(win)), replace=False)]
    pool = pd.concat([fits, pd.DataFrame({"text": win, "origin": "fineweb"})]).drop_duplicates("text").reset_index(drop=True)
    ev = pd.concat([load(c, cap)[2][["text"]] for c in CATS]).drop_duplicates("text")
    drop = near_dup_of_eval(pool.assign(key=pool.text.map(norm)), ev.assign(key=ev.text.map(norm)))
    print(f"pool {len(pool):,} rows, {int(drop.sum()):,} near duplicates of an eval row dropped", flush=True)
    T.mkdir(parents=True, exist_ok=True)
    pool[~drop].reset_index(drop=True).to_parquet(T / "pool.parquet")


def refilter_pool(cap=64):
    """Keep only pool rows whose text is in the current fit sets or comes from FineWeb, and filter every teacher's logits
    to the same rows (the pool was built before sources were dropped from the data; scores per row are unchanged).
    The previous files are kept as *_prefilter."""
    fits = set(pd.concat([load(c, cap)[0][["text"]] for c in CATS]).text)
    pool = pd.read_parquet(T / "pool.parquet")
    keep = (pool.origin.eq("fineweb") | pool.text.isin(fits)).values
    print(f"pool {len(pool):,} -> {int(keep.sum()):,} rows", flush=True)
    for d in {t[1] for t in TEACHERS.values()}:
        for c in CATS:
            f = d / c / "pool_logits.npy"
            if f.exists():
                q = np.load(f)
                assert len(q) == len(pool), (f, len(q), len(pool))
                os.replace(f, f.with_name("pool_logits_prefilter.npy"))
                np.save(f, q[keep])
    os.replace(T / "pool.parquet", T / "pool_prefilter.parquet")
    pool[keep].reset_index(drop=True).to_parquet(T / "pool.parquet")


class Clf(torch.nn.Module):
    def __init__(self, ckpt=CKPT):
        super().__init__()
        from transformers import AutoModel
        self.enc = AutoModel.from_pretrained(ckpt, torch_dtype=torch.bfloat16)
        self.head = torch.nn.Linear(self.enc.config.hidden_size, 1)

    def forward(self, ids, mask):
        h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state[:, -1]  # left padding: last token
        return self.head(h.float()).squeeze(-1)


def batches(tok, texts, prefix, bs, max_len=128):
    for i in range(0, len(texts), bs):
        b = tok([prefix + t for t in texts[i:i + bs]], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        yield b["input_ids"].cuda(), b["attention_mask"].cuda()


@torch.no_grad()
def predict(m, tok, texts, prefix, bs=512):
    m.eval()
    out = [m(i, a).float().cpu() for i, a in batches(tok, texts, prefix, bs)]
    return torch.cat(out).numpy() if out else np.zeros(0)


def run(cat, cap=64, epochs=2, bs=32, lr=2e-5, seed=0, model="0.6b", syn=0):
    """model "4b": Qwen3-Embedding-4B, 1 epoch by default (set by the CLI), lr 1e-5, 8-bit AdamW, gradient checkpointing."""
    from transformers import AutoTokenizer
    torch.manual_seed(seed)
    ckpt, TT = TEACHERS[model]
    name = f"teacher-{model}" + (f"-syn{syn}" if syn else "")
    tok = AutoTokenizer.from_pretrained(ckpt, padding_side="left")
    fit, cal, ev = load(cat, cap)
    if syn:  # the synthetic-pair option every method gets (sc.train.add_synth: waves <= 2, k repeats, fit split only)
        from sc.train import add_synth
        fit = add_synth(fit, cat, syn)
        fit = fit.assign(text=fit.text.map(lambda t: " ".join(str(t).split()[:cap])))
    prefix = f"Instruct: {INSTR[cat]}\nQuery:"
    m = Clf(ckpt).cuda()
    groups = [{"params": m.enc.parameters(), "lr": lr}, {"params": m.head.parameters(), "lr": 1e-3}]
    if model == "0.6b":
        opt = torch.optim.AdamW(groups, weight_decay=0.01)
    else:
        import bitsandbytes as bnb
        m.enc.gradient_checkpointing_enable()
        opt = bnb.optim.AdamW8bit(groups, weight_decay=0.01)
    steps = epochs * ((len(fit) + bs - 1) // bs)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 100) * max(0.0, 1 - s / steps))
    texts, y = list(fit.text), fit.label.values.astype(np.float32)
    best, t0 = None, time.time()
    for ep in range(epochs):
        m.train()
        perm = np.random.default_rng(seed + ep).permutation(len(texts))
        for k, (ids, am) in enumerate(batches(tok, [texts[i] for i in perm], prefix, bs)):
            yb = torch.tensor(y[perm[k * bs:(k + 1) * bs]], device="cuda")
            loss = torch.nn.functional.binary_cross_entropy_with_logits(m(ids, am), yb)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
        s_cal = predict(m, tok, list(cal.text), prefix)
        au = roc_auc_score(cal.label.values, s_cal)
        print(f"{cat} epoch {ep}: cal AUROC {au:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if best is None or au > best[0]:
            best = (au, ep, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}, s_cal)
    m.load_state_dict(best[2])
    save_to = Path(SAVE_TO or SAVED / name / f"{cat}{'' if cap == 64 else f'_cap{cap}'}.pt")  # so later test sets are scored by this same model
    save_to.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best[2], "model": model, "cat": cat, "cap": cap, "prefix": prefix, "best_epoch": best[1]}, save_to.with_suffix(".tmp"))
    os.replace(save_to.with_suffix(".tmp"), save_to)
    fit_sec = time.time() - t0
    torch.cuda.synchronize(); t1 = time.time()
    s_ev = predict(m, tok, list(ev.text), prefix)
    torch.cuda.synchronize(); ev_sec = time.time() - t1
    if syn:  # an eval-only candidate (the pool logits stay those of the plain teacher)
        _save_eval(name, cat, cap, ev, s_ev, best, fit_sec, ev_sec)
        return
    pool = pd.read_parquet(T / "pool.parquet")
    p_pool = predict(m, tok, list(pool.text), prefix)
    (TT / cat).mkdir(parents=True, exist_ok=True)
    if TT != T and not (TT / "pool.parquet").exists():
        (TT / "pool.parquet").symlink_to(T / "pool.parquet")
    np.save(TT / cat / "pool_logits.npy", p_pool.astype(np.float32))
    np.save(TT / cat / "cal_scores.npy", best[3])
    (BASE / name).mkdir(parents=True, exist_ok=True)
    np.save(BASE / name / f"{cat}.npy", s_ev.astype(np.float64))
    yv = ev.label.values
    mib = sum(len(t.encode()) for t in ev.text) / 2 ** 20
    r = {"method": name, "category": cat, "cap_words": cap, "auroc": float(roc_auc_score(yv, s_ev)),
         "auprc": float(average_precision_score(yv, s_ev)), "pos_rate": float(yv.mean()), "cal_auroc": float(best[0]),
         "epoch": best[1], "fit_sec": fit_sec, "eval_sec_gpu": ev_sec, "eval_mib": mib, "hardware": "1 H100, bf16, batch 512"}
    res = RES.with_name(name)
    res.mkdir(parents=True, exist_ok=True)
    (res / f"{cat}.json").write_text(json.dumps(r, indent=1))
    print(f"{cat}: teacher eval AUROC {r['auroc']:.4f} AUPRC {r['auprc']:.4f}; pool {len(pool):,} scored; "
          f"{mib / ev_sec:.1f} MiB/s on GPU", flush=True)


def _save_eval(name, cat, cap, ev, s_ev, best, fit_sec, ev_sec):
    (BASE / name).mkdir(parents=True, exist_ok=True)
    np.save(BASE / name / f"{cat}.npy", s_ev.astype(np.float64))
    np.save(BASE / name / f"{cat}_cal.npy", np.asarray(best[3], np.float64))
    yv = ev.label.values
    r = {"method": name, "category": cat, "cap_words": cap, "auroc": float(roc_auc_score(yv, s_ev)),
         "cal_auroc": float(best[0]), "epoch": best[1], "fit_sec": fit_sec, "eval_sec_gpu": ev_sec}
    res = RES.with_name(name)
    res.mkdir(parents=True, exist_ok=True)
    (res / f"{cat}.json").write_text(json.dumps(r, indent=1))
    print(f"{cat}: {name} eval AUROC {r['auroc']:.4f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cat", nargs="?")
    ap.add_argument("--build-pool", action="store_true")
    ap.add_argument("--refilter-pool", action="store_true")
    ap.add_argument("--model", default="0.6b", choices=list(TEACHERS))
    ap.add_argument("--syn", type=int, default=0, help="append the synthetic training pairs this many times (eval-only candidate)")
    a = ap.parse_args()
    if a.build_pool:
        build_pool()
    elif a.refilter_pool:
        refilter_pool()
    elif a.model == "0.6b":
        run(a.cat, syn=a.syn)
    else:
        run(a.cat, epochs=1, lr=1e-5, model=a.model, syn=a.syn)
