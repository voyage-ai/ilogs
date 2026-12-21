"""One row per index of a set: build time, built size, search speed (from results/build, query, throughput, ztext).

  build     wall seconds on one 128-core CPU node, end to end (igm: indexing.py; fsx: prepare + build; zstd store: + fsx_ztext)
  size      index bytes as bench_query.py measured them (every file the engine maps) / text bytes, and GB
  count     mean count latency (ms) over the query lengths 5-1000 bytes (100 queries each warm in RAM, 20 cold from NVMe)
  snippet   mean latency (ms) of one snippet with +-500 bytes of context, query lengths 5-100 (warm RAM / cold)
  q/s       count throughput, 128 threads, 10k queries of 5-50 bytes (fsx: interleaved count_many_il)
Prints a markdown table and writes results/summary_<set>.json (report_02.py reads it).
Usage: python scripts/summary_table.py --set fwe
"""
import argparse, glob, json, os, statistics

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "results")
LENS = ["5", "10", "20", "50", "100", "200", "500", "1000"]  # count latency; snippets use 5-100 (their query set)
SLENS = ["5", "10", "20", "50", "100"]


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def rows(st):
    ztext = {}
    for p in glob.glob(os.path.join(R, "ztext", f"{st}*.json")):
        for cfg, e in load(p).items():
            ztext[e["tag"]] = e
    out = []
    for p in sorted(glob.glob(os.path.join(R, "query", f"*_{st}_ram.json"))):
        eng = os.path.basename(p)[: -len(f"_{st}_ram.json")]
        q = {m: load(os.path.join(R, "query", f"{eng}_{st}_{m}.json")) for m in ["ram", "cold"]}
        tag = eng[3:] if eng.startswith("fsx") else ""
        z = ztext.get(tag)
        base = tag[: tag.index("_z")] if z else tag
        b = load(os.path.join(R, "build", f"{'fsx' + base if eng.startswith('fsx') else eng}_{st}.json"))
        tp = load(os.path.join(R, "throughput", f"{eng}_{st}_ram.json"))
        text = (b or {}).get("text_bytes") or 0
        r = {"engine": eng, "build_s": (b["wall_s"] + (z["wall_s"] if z else 0)) if b else None,
             "shards": (b or {}).get("shards", 1), "split_key": (b or {}).get("split_key", ""),
             "zstd": {k: z[k] for k in ["level", "block", "dict_kb"]} if z else None,
             "index_bytes": q["ram"]["index_bytes"], "text_bytes": text,
             "size_x": q["ram"]["index_bytes"] / text if text else None}
        for m in ["ram", "cold"]:
            if q[m]:
                r[f"count_{m}_ms"] = statistics.mean(q[m]["count"][L]["mean"] for L in LENS if L in q[m]["count"]) * 1e3
                r[f"snip_{m}_ms"] = statistics.mean(q[m]["snippet"][f"{L}_500"]["mean"] for L in SLENS) * 1e3
        if tp:
            r["qps128"] = (tp.get("qps_il") or tp["qps"])["128"]
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="fwe")
    a = ap.parse_args()
    rs = rows(a.set)
    json.dump(rs, open(os.path.join(R, f"summary_{a.set}.json"), "w"), indent=1)
    f = lambda v, fmt: "" if v is None else fmt.format(v)
    print("| index | build (min) | size (x text) | size (GB) | count ram (ms) | count cold (ms) | snippet ram (ms) | snippet cold (ms) | q/s 128 thr |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rs:
        print(f"| {r['engine']} | {f(r['build_s'] and r['build_s'] / 60, '{:.1f}')} | {f(r['size_x'], '{:.2f}')} | "
              f"{r['index_bytes'] / 1e9:.1f} | {f(r.get('count_ram_ms'), '{:.3f}')} | {f(r.get('count_cold_ms'), '{:.1f}')} | "
              f"{f(r.get('snip_ram_ms'), '{:.3f}')} | {f(r.get('snip_cold_ms'), '{:.1f}')} | {f(r.get('qps128'), '{:,.0f}')} |")


if __name__ == "__main__":
    main()
