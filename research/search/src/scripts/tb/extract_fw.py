"""extract_fw.py SEGMENT OUT [MAX_BYTES]: segment 1..21 of FineWeb (public, sample/350BT, 15 files each) as jsonl, one page per event, at most
50 GB of text. The parquet is downloaded to OUT.dl and deleted file by file. Also writes 60 random strings of its text to out/fwq_K.json."""
import json, os, random, subprocess, sys; from multiprocessing import Pool
import orjson, pyarrow.parquet as pq
H = os.path.dirname(os.path.abspath(__file__)); k, out = int(sys.argv[1]), sys.argv[2]; top = float(sys.argv[3]) if len(sys.argv) > 3 else 50e9
NF = 15 if top > 1e9 else 1; dl = out + ".dl"; os.makedirs(out, exist_ok=True); os.makedirs(dl, exist_ok=True)
names = [f"{a:03d}_{b:05d}" for a in range(17) for b in range(30)][15 * (k - 1) :][:NF]; cap = top / NF
def one(n):
    p = f"{dl}/{n}.parquet"; url = f"https://huggingface.co/datasets/HuggingFaceFW/fineweb/resolve/main/sample/350BT/{n}.parquet"
    subprocess.run(["curl", "-sSfL", "--retry", "8", "--retry-all-errors", "--retry-delay", "10", "-C", "-", "-A", "python", "-o", p, url], check=True)
    rng = random.Random(n); z = d = 0; pick = []
    with open(f"{out}/{n}.jsonl.tmp", "wb") as g:
        for b in pq.ParquetFile(p).iter_batches(batch_size=512, columns=["id", "text"]):
            for i, t in zip(*(c.to_pylist() for c in b.columns)):
                if z >= cap: break
                g.write(orjson.dumps({"text": t, "source": "fineweb", "session": i, "line": 0}) + b"\n"); z += len(t.encode("utf-8", "replace")); d += 1
                if rng.random() < 0.002 and len(pick) < 4000: pick.append(t)
            if z >= cap: break
    os.replace(f"{out}/{n}.jsonl.tmp", f"{out}/{n}.jsonl"); os.remove(p); q = []
    for t in rng.sample(pick, min(len(pick), 200)):
        w = t.replace("\n", " \n ").split(" "); m = rng.choice((1, 2, 3, 4, 6, 8)); a = rng.randrange(max(1, len(w) - m)); s = " ".join(w[a : a + m])
        if len(s) >= 4 and "\n" not in s and s in t: q.append({"set": "searches", "q": s})
        l = rng.randrange(5, 101); a = rng.randrange(max(1, len(t) - l)); s = t[a : a + l]
        if "\n" not in s and s.isprintable(): q.append({"set": "test strings", "q": s})
    return z, d, q
with Pool(NF) as pool: r = pool.map(one, names, chunksize=1)
os.rmdir(dl); q = [x for y in r for x in y[2]]; random.Random(k).shuffle(q)
json.dump([x for s in ("searches", "test strings") for x in [y for y in q if y["set"] == s][:60]], open(f"{H}/out/fwq_{k}.json", "w"))
st = dict(bytes=sum(x[0] for x in r), docs=sum(x[1] for x in r), sessions=sum(x[1] for x in r), sources={"fineweb": sum(x[0] for x in r)}); json.dump(st, open(out + ".json", "w")); print(k, st["bytes"], st["docs"], "pages", len(names), "files", flush=True)
