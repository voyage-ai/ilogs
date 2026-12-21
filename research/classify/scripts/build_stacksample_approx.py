"""Approximate Kaggle StackSample (10% of SO questions, 2008-08 .. 2016-10) from the public
mikex86/stackoverflow-posts dump, writing Questions.csv / Tags.csv in StackSample's format so the
luxical repo's unmodified `evaluations.stackoverflow_tags.prepare` can consume it.

Sampling: PostTypeId == 1, Id <= 40,143,190 (last StackSample id), Id % 10 == 0 (deterministic 10%).
"""

import csv
import os
from pathlib import Path

import pyarrow.compute as pc
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

MAX_ID = 40_143_190
OUT = Path.home() / ".cache/embeval_tasks/manual/stackoverflow_stacksample"
OUT.mkdir(parents=True, exist_ok=True)

qf = open(OUT / "Questions.csv", "w", newline="", encoding="utf-8")
tf = open(OUT / "Tags.csv", "w", newline="", encoding="utf-8")
qw, tw = csv.writer(qf), csv.writer(tf)
qw.writerow(["Id", "OwnerUserId", "CreationDate", "ClosedDate", "Score", "Title", "Body"])
tw.writerow(["Id", "Tag"])
n = 0
done = False
for shard in range(58):
    path = hf_hub_download(
        "mikex86/stackoverflow-posts",
        f"stackoverflow-posts-{shard:05d}-of-00058.parquet",
        repo_type="dataset",
    )
    pf = pq.ParquetFile(path)
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=["Id", "PostTypeId", "Body", "Title", "Score", "CreationDate", "Tags"])
        ids = t["Id"]
        if pc.min(ids).as_py() > MAX_ID:
            done = True
            break
        ids_np = ids.to_numpy()
        mask = (t["PostTypeId"].to_numpy() == 1) & (ids_np <= MAX_ID) & (ids_np % 10 == 0)
        t = t.filter(mask).to_pylist()
        for r in t:
            qw.writerow([r["Id"], "", r["CreationDate"], "", r["Score"], r["Title"], r["Body"]])
            for tag in r["Tags"] or []:
                tw.writerow([r["Id"], tag])
        n += len(t)
    print(f"shard {shard}: {n:,} questions so far", flush=True)
    if done:
        break
qf.close()
tf.close()
print("done", n)
