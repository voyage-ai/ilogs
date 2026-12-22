"""Fit time of Luxical-Two per task on CPU only, for Table 1: (1) embed the train texts with the frozen model (12 single-thread
processes, its faster mode in al.speed; model loading excluded), (2) train the paper's MLP head on the vectors for one seed
(al.probe with embeval: early stopping on validation; includes its scoring of validation and test). Step 2 uses the
vectors of step 1 (validation and test are embedded too, but not counted).
Usage: CUDA_VISIBLE_DEVICES= python -m al.time_luxical_fit   (pinned to 12 cores) -> results/luxical_cpu_fit.json
"""
import json
import multiprocessing as mp
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from al.tasks import SPLITS, TASKS, load_split

OUT = Path(__file__).resolve().parents[1] / "results" / "luxical_cpu_fit.json"


def embed(texts, cores, path, tmp):
    """(vectors, seconds): each process saves its part after the clock-relevant work."""
    ctx = mp.get_context("fork")
    q, go = ctx.Queue(), ctx.Event()
    parts = np.array_split(np.arange(len(texts)), len(cores))

    def work(i):
        os.sched_setaffinity(0, {cores[i]})
        import numba
        numba.set_num_threads(1)
        import luxical
        m = luxical.load_model(path)
        chunk = [texts[j] for j in parts[i]]
        m.batch_embed_texts(chunk[:200])  # warm-up
        q.put("ready")
        go.wait()
        x = m.batch_embed_texts(chunk)
        q.put("done")
        np.save(f"{tmp}/{i}.npy", np.asarray(x, np.float32))
    ps = [ctx.Process(target=work, args=(i,)) for i in range(len(cores))]
    [p.start() for p in ps]
    [q.get() for _ in ps]
    t0 = time.time()
    go.set()
    [q.get() for _ in ps]
    sec = time.time() - t0
    [p.join() for p in ps]
    assert all(p.exitcode == 0 for p in ps)
    return np.concatenate([np.load(f"{tmp}/{i}.npy") for i in range(len(cores))]), sec


def main():
    from huggingface_hub import snapshot_download
    cores = sorted(os.sched_getaffinity(0))
    path = snapshot_download("DatologyAI/luxical-two", local_files_only=True)
    data = {t: {s: load_split(t, s) for s in SPLITS} for t in TASKS}
    V = {}
    r = {"cores": len(cores), "node": os.uname().nodename, "tasks": {}}
    for t in TASKS:  # all embedding first: fork before torch starts its threads
        with tempfile.TemporaryDirectory() as tmp:
            V[t] = {s: embed(data[t][s][0], cores, path, tmp) for s in SPLITS}
        r["tasks"][t] = {"embed_sec": V[t]["train"][1]}
        print(t, r["tasks"][t], flush=True)
    import torch
    from al.probe import DEVICE, run_probe
    assert DEVICE == "cpu"
    torch.set_num_threads(len(cores))
    for t in TASKS:
        X = {s: V[t][s][0] for s in SPLITS}
        t0 = time.time()
        p = run_probe(t, X, {s: data[t][s][1] for s in SPLITS}, head="mlp", seeds=(0,), std=False)
        r["tasks"][t] |= {"mlp_sec": time.time() - t0, "epochs": p["runs"][0]["epochs"], "test": p["test"]}
        print(t, r["tasks"][t], flush=True)
        OUT.write_text(json.dumps(r, indent=1) + "\n")


if __name__ == "__main__":
    main()
