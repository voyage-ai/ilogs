"""Embed every split of the tasks with Luxical-Two (native CPU API) -> WORK/emb/luxical-two/<task>/<split>.npy.

Usage: RAYON_NUM_THREADS=32 NUMBA_NUM_THREADS=32 OMP_NUM_THREADS=32 python -m al.embed_luxical [tasks...]
"""

import json
import sys
import time

import numpy as np
from huggingface_hub import snapshot_download

import luxical
from al.tasks import SPLITS, WORK, available_tasks, load_split

name = "luxical-two"
model = luxical.load_model(snapshot_download("DatologyAI/luxical-two"))
for task in sys.argv[1:] or available_tasks():
    out = WORK / "emb" / name / task
    out.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        if (out / f"{split}.npy").exists():
            continue
        texts, _ = load_split(task, split)
        t0 = time.time()
        emb = model.batch_embed_texts(texts)
        dt = time.time() - t0
        np.save(out / f"{split}.npy", np.asarray(emb, np.float32))
        mib = sum(len(t.encode()) for t in texts) / 2**20
        print(json.dumps({"task": task, "split": split, "docs": len(texts), "sec": round(dt, 1),
                          "MiB_s": round(mib / dt, 2), "docs_s": round(len(texts) / dt)}), flush=True)
