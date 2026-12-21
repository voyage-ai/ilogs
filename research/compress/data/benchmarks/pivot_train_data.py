"""Fixed train-only development and unseen-source confirmation archives."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs.minify import minify_exact

DATA = Path("/data20/chandan.singh/data/agent_logs")
OUT = ROOT / "data/benchmarks/results/train_pivots"
SETS = {"dev": (("agent_waste", "pkgforge_logs", "fineweb_edu"), 3 << 20),
        "check": (("kernelbench_hard", "rcaeval", "openresearcher"), 12 << 20)}
CAP = 256 << 10


def digest(x):
    return hashlib.sha256(x).hexdigest()


def material(split):
    sources, budget = SETS[split]
    docs, manifest, seen = [], [], set()
    for src in sources:
        roots = ("p1_zip32","p1_min_tokonly","p1_min","qwen3_min","qwen3_min_tokonly")
        shards = next(sorted((DATA/"tokens"/r/src).glob("*.docs.npy")) for r in roots
                      if (DATA/"tokens"/r/src).is_dir() and list((DATA/"tokens"/r/src).glob("*.docs.npy")))
        candidates = []
        for shard_index, f in enumerate(shards):
            # Preserve the original six-shard sample when it has candidates.
            # Some copies have only excluded rows in the first several shards.
            if shard_index >= 6 and candidates:
                break
            parquet = DATA/"sessions"/src/(f.name.removesuffix(".docs.npy")+".parquet")
            if not parquet.exists():
                continue
            meta=np.load(f,mmap_mode="r")
            for row in meta[(meta["split"]==0)&(~meta["secret"].astype(bool))]:
                i=int(row["row"]); key=int(row["sha1"])
                candidates.append((digest(f"train-pivot-v1/{src}/{key}".encode()),f.name,i,int(row["nbytes_raw"]),str(parquet),key))
        candidates.sort()
        # Load enough candidates for minification and duplicate removal. Refill deterministically if necessary.
        chosen=[]; estimate=0
        for a in candidates:
            chosen.append(a)
            estimate+=min(a[3],CAP)
            if estimate>budget*2.5: break
        groups={}
        for row in chosen:
            groups.setdefault(row[4],set()).add(row[2])
        content={}
        for f,ids in groups.items():
            idx=0
            for batch in pq.ParquetFile(f).iter_batches(batch_size=16,columns=["text","session_id"]):
                size=len(batch); match=[i for i in range(idx,idx+size) if i in ids]
                for i in match:
                    raw=batch.column(0)[i-idx].as_py().encode()
                    raw=minify_exact(raw)[0][:CAP]
                    text=raw.decode("utf-8","ignore")
                    content[(f,i)]=(text,digest(str(batch.column(1)[i-idx].as_py()).encode()))
                idx+=size
                if idx>max(ids): break
        n=0
        for _,shard,i,_,f,key in chosen:
            text,sid=content[(f,i)]
            h=digest(text.encode())
            if not text or h in seen: continue
            seen.add(h)
            docs.append(text); n+=len(text.encode())
            manifest.append({"source":src,"shard":shard,"row":i,"train_sha1":key,"session_sha256":sid,
                             "content_sha256":h,"bytes":len(text.encode())})
            if n>=budget: break
        if n<budget: raise ValueError(f"{src} only supplied {n} of {budget} requested bytes")
    return docs,manifest


if __name__=="__main__":
    split=sys.argv[1]
    docs,manifest=material(split)
    OUT.mkdir(exist_ok=True)
    out=OUT/(split+"_manifest.json")
    out.write_text(json.dumps(manifest,separators=(",",":"))+"\n")
    print(split,len(docs),sum(x["bytes"] for x in manifest),digest(out.read_bytes()))
