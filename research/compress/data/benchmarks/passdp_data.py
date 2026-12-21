"""Deterministic training-only archives. Keep corpus bytes in the shared scratch cache."""
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs.minify import minify_exact

DATA = Path("/data20/chandan.singh/data/agent_logs")
CACHE = Path("/data20/chandan.singh/cache/ilogs-passdp-20261211")
OUT = ROOT / "data/benchmarks/results/passdp"
SPLITS = {"dev": (("ccbench","agent_waste"), 12_000_000),
          "gb": (("hermes_traces","bcp_search","swe_chat","fineweb_edu"), 250_000_000)}
CAP = 512 << 10


def sha(value):
    return hashlib.sha256(value).hexdigest()


def prepare(split):
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    exclude = set()
    for manifest in (ROOT / "data/benchmarks/results/train_pivots").glob("*_manifest.json"):
        for row in json.loads(manifest.read_text()):
            exclude.update((row["session_sha256"], row["content_sha256"]))
    if split == "gb":
        exclude.update((CACHE / "dev.hashes").read_text().splitlines())
    seen = set()
    stats = {}
    stream = hashlib.sha256()
    sources, goal = SPLITS[split]
    path = CACHE / (split+".bin")
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as writer:
        for source in sources:
            size = count = 0
            for root in ("p1_zip32","p1_min_tokonly","p1_min","qwen3_min","qwen3_min_tokonly"):
                files = sorted((DATA/"tokens"/root/source).glob("*.docs.npy"),
                               key=lambda p: sha(("passdp-v1/"+source+"/"+p.name).encode()))
                if files: break
            for meta in files:
                rows = np.load(meta,mmap_mode="r")
                eligible = rows[(rows["split"]==0)&(~rows["secret"].astype(bool))]
                if not len(eligible): continue
                numbers = set(map(int,eligible["row"]))
                parquet = DATA/"sessions"/source/(meta.name.removesuffix(".docs.npy")+".parquet")
                idx=0
                for batch in pq.ParquetFile(parquet).iter_batches(batch_size=16, columns=["text","session_id"]):
                    for k in range(len(batch)):
                        if idx+k not in numbers: continue
                        sid=sha(str(batch.column(1)[k].as_py()).encode())
                        if sid in seen or sid in exclude: continue
                        raw=batch.column(0)[k].as_py().encode()
                        # Cap each logical sample before minification, keeping UTF-8 text.
                        raw=raw[:CAP].decode("utf-8","ignore").encode()
                        raw=minify_exact(raw)[0]
                        raw=raw[:goal-size].decode("utf-8","ignore").encode()
                        if not raw: continue
                        h=sha(raw)
                        if h in seen or h in exclude: continue
                        seen.update((h,sid))
                        frame=struct.pack("<I",len(raw))
                        writer.write(frame); writer.write(raw)
                        stream.update(frame); stream.update(raw)
                        size+=len(raw);count+=1
                        if size==goal: break
                    idx+=len(batch)
                    if size==goal: break
                if size==goal: break
            if size!=goal: raise ValueError((source,size,goal))
            stats[source]=dict(bytes=size,documents=count)
            print(split,source,size,count,flush=True)
    os.replace(tmp,path)
    (CACHE/(split+".hashes")).write_text("\n".join(sorted(seen))+"\n")
    info=dict(split=split,sources=stats,bytes=sum(x["bytes"] for x in stats.values()),
              documents=sum(x["documents"] for x in stats.values()),sha=stream.hexdigest())
    (OUT/(split+"_input.json")).write_text(json.dumps(info,indent=2)+"\n")


def corpus(split):
    info=json.loads((OUT/(split+"_input.json")).read_text())
    texts=[]
    h=hashlib.sha256()
    with (CACHE/(split+".bin")).open("rb") as f:
        while frame:=f.read(4):
            raw=f.read(struct.unpack("<I",frame)[0])
            h.update(frame);h.update(raw);texts.append(raw.decode())
    assert h.hexdigest()==info["sha"] and len(texts)==info["documents"]
    return texts,info


if __name__=="__main__":
    for split in sys.argv[1:]: prepare(split)
