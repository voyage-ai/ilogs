"""truth.py NODE BASE Q.json N SEGMENT..: ripgrep over the raw text of this node's segments (one event per line): events per segment and
seconds, for the first N searches of agents and N test strings. The first pass over the files brings them into memory if they fit."""
import glob, json, os, subprocess, sys, time; from multiprocessing import Pool
import orjson
H = os.path.dirname(os.path.abspath(__file__)); node, B, qf, N, segs = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5:]; TH = os.environ.get("THREADS", "112")
def lines(f):
    o = f.replace(".chunks/", ".lines/") + ".txt"
    with open(o + ".tmp", "wb") as g:
        for l in open(f, "rb"): g.write(orjson.loads(l)["text"].encode("utf-8", "replace").replace(b"\n", b"\x01") + b"\n")
    os.replace(o + ".tmp", o)
fs = []
for k in segs:
    os.makedirs(f"{B}/seg_{k}.lines", exist_ok=True); fs += [f for f in glob.glob(f"{B}/seg_{k}.chunks/*.jsonl") if not os.path.exists(f.replace(".chunks/", ".lines/") + ".txt")]
t = time.time(); Pool(min(int(TH), 100)).map(lines, fs, chunksize=1); print(node, "lines", round(time.time() - t), "s", flush=True)
Q = json.load(open(qf)); q = [x for x in Q if x["set"] != "test strings"][:N] + [x for x in Q if x["set"] == "test strings"][:N]; rows = []
D = [f"{B}/seg_{k}.lines" for k in segs]
for x in [q[0]] + q:
    t = time.perf_counter(); r = subprocess.run(["rg", "-c", "-F", "-a", "--no-config", "--with-filename", "-j", TH, "--", x["q"]] + D, capture_output=True); s = time.perf_counter() - t; per = {k: 0 for k in segs}
    for l in r.stdout.split(b"\n"):
        if l: f, n = l.rsplit(b":", 1); per[f.split(b"/seg_")[1].split(b".")[0].decode()] += int(n)
    rows.append(dict(s=s, per=per))
json.dump(dict(node=node, first_pass_s=rows[0]["s"], bytes=sum(os.path.getsize(f) for d in D for f in glob.glob(d + "/*")), rows=rows[1:]), open(f"{H}/out/truth_{node}.json", "w")); v = sorted(r["s"] for r in rows[1:]); print(node, "rg median %.3f s first pass %.1f s" % (v[len(v) // 2], rows[0]["s"]), flush=True)
