"""Compressed text store sweep on one built fsx index. For each config LEVEL:BLOCK:DICT_KB, fsx_ztext re-stores the text and
metadata of every shard as zstd blocks (fsx.hpp ZBlocks); then the test runs and bench_query.py --fast measures count
(early verification reads the text) and snippet latency in ram / mmap / cold with tag <tag>_z<cfg>. Records per config:
raw and stored bytes of text and metadata, compression and dictionary-training process-seconds and wall time, and the
total index size (wavelet tree, samples, offsets + stored text). Writes results/ztext/<set><tag>.json (one entry per config,
"raw" = the uncompressed store as built).
"""
import argparse, glob, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def index_bytes(idx):
    return {k: sum(os.path.getsize(f) for f in glob.glob(os.path.join(idx, "**", k), recursive=True))
        for k in ["wt.bin", "samp.bin", "marks.bin", "doff.bin", "moff.bin", "hdr.bin"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--set", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--configs", nargs="+", default=["3:16384:0", "3:65536:0", "19:65536:0", "3:4096:64", "19:16384:64"])
    ap.add_argument("--threads", type=int, default=128)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--nq_cold", type=int, default=20)
    ap.add_argument("--fsx_build_dir", default=os.environ.get("FSX_BUILD", "build_dev5"))
    a = ap.parse_args()
    exe = os.path.join(HERE, "..", "fsx", a.fsx_build_dir, "fsx_ztext")
    out_p = os.path.join(HERE, "..", "results", "ztext", f"{a.set}{a.tag}.json")
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    res = json.load(open(out_p)) if os.path.exists(out_p) else {}
    fixed = index_bytes(a.index)
    for cfg in a.configs:
        lvl, blk, dkb = cfg.split(":")
        t = time.time()
        r = subprocess.run([exe, a.index, lvl, blk, dkb, str(a.threads)], capture_output=True, text=True, check=True)
        wall = time.time() - t
        rows = [json.loads(l) for l in r.stdout.splitlines() if l.startswith("{")]
        e = {"level": int(lvl), "block": int(blk), "dict_kb": int(dkb), "wall_s": wall, "fixed": fixed}
        for kind in ["text", "meta"]:
            rk = [x for x in rows if x["kind"] == kind]
            e[kind] = {k: sum(x[k] for x in rk) for k in ["raw", "stored", "blocks", "train_s", "compress_s"]}
            e[kind]["ratio"] = e[kind]["raw"] / e[kind]["stored"]
        e["index_total"] = sum(fixed.values()) + e["text"]["stored"] + e["meta"]["stored"]
        e["index_total_raw"] = sum(fixed.values()) + e["text"]["raw"] + e["meta"]["raw"]
        print(cfg, {k: round(e[k]["ratio"], 2) for k in ["text", "meta"]}, f"wall {wall:.1f} s", flush=True)
        tag = f"{a.tag}_z{lvl}b{int(blk) // 1024}k" + (f"d{dkb}" if dkb != "0" else "")
        e["tag"] = tag
        subprocess.run([PY, os.path.join(HERE, "..", "tests", "test_fsx.py"), a.index, "100"], check=True)
        for mode in ["ram", "mmap", "cold"]:
            subprocess.run([PY, os.path.join(HERE, "bench_query.py"), "--engine", "fsx", "--index", a.index, "--set", a.set,
                            "--mode", mode, "--tag", tag, "--fast", "--queries", a.queries,
                            "--nq", str(a.nq_cold if mode == "cold" else 100)], check=True)
        res[cfg] = e
        json.dump(res, open(out_p, "w"), indent=1)
    for f in glob.glob(os.path.join(a.index, "**", "*.z*"), recursive=True):  # back to the raw store
        os.remove(f)


if __name__ == "__main__":
    main()
