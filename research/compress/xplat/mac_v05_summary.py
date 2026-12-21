"""Summary of the ilogs-v0.5 MPS runs (results/mac_v05/<part>_<seg>[_ratio].json, xplat/mac_v05.py) next to main's H100 v1 rows
(data/benchmarks/results/vllm_long_1m/<part>__seg<seg>[_min]__Qwen3-0.6B-Base@fp8.json): per segment, per part and weighted
(enwik8 1/4, PairLogs 3/4) hours per GB = model load once + time per byte x 1e9 (as Fig. 1's v1 row), ratios (Mac: own range-coder
container; v1-layout estimate; ideal code length; H100 v1). -> results/mac_v05/summary.json"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "results", "mac_v05")
H = "/data/chandan.singh/misc/ilogs/research/compress/data/benchmarks/results/vllm_long_1m"
W = {"enwik8": 0.25, "pairlogs": 0.75}


def h100(part, seg):
    f = os.path.join(H, f"{part}__seg{seg}{'_min' if part == 'pairlogs' else ''}__Qwen3-0.6B-Base@fp8.json")
    if not os.path.exists(f):
        return None
    d = json.load(open(f)); b = d["batch"]; fs = d["files"].values(); ob = sum(f["bytes"] for f in fs)
    return dict(ratio=ob / sum(f["zipped"] for f in fs), zip_h_per_GB=(d["load_s"] + b["zip_s"] / ob * 1e9) / 3600,
                unzip_h_per_GB=(d["load_s"] + b["unzip_s"] / ob * 1e9) / 3600, roundtrip=b["roundtrip"], job=d.get("slurm_job"))


rows = []
for seg in (512, 1024, 2048, 4096, 8192):
    r = dict(segment=seg, parts={})
    for part in W:
        f = os.path.join(D, f"{part}_{seg}.json")
        if not os.path.exists(f):
            continue
        m = json.load(open(f))
        fr = os.path.join(D, f"{part}_{seg}_ratio.json")
        ra = json.load(open(fr)) if os.path.exists(fr) else m
        ld = m["load_s"]
        zf_all = ra.get("zip_forward_all_s_per_GB")
        r["parts"][part] = dict(
            mac_ratio_container=ra.get("ratio_forward_all"), mac_ratio_v1layout=ra.get("ratio_forward_all_v1layout"),
            mac_ratio_ideal=ra.get("ratio_forward_all_ideal"), mac_ratio_first_group=m["ratio_forward"],
            mac_zip_forward_h_per_GB=(zf_all or m["zip_s_per_GB"]) / 3600, mac_zip_decodepath_h_per_GB=m["zip_decodepath_s_per_GB"] / 3600,
            mac_unzip_h_per_GB=m["unzip_s_per_GB"] / 3600, mac_roundtrip_decodepath=m["roundtrip"],
            mac_forward_archive_exact_segments=m["forward_archive_exact_segments"], group_segments=m["group_segments"],
            load_s=ld, h100_v1=h100(part, seg))
    if len(r["parts"]) == 2:
        P = r["parts"]
        for k in ("mac_zip_forward_h_per_GB", "mac_zip_decodepath_h_per_GB", "mac_unzip_h_per_GB"):
            r["weighted_" + k] = sum(W[p] * P[p][k] for p in W)
        for k in ("zip_h_per_GB", "unzip_h_per_GB"):
            r["weighted_h100_" + k] = sum(W[p] * P[p]["h100_v1"][k] for p in W) if all(P[p]["h100_v1"] for p in W) else None
    rows.append(r)
json.dump(dict(note=__doc__, dtype="bfloat16", device="mps (Apple M5 Max)", rows=rows), open(os.path.join(D, "summary.json"), "w"), indent=1)
for r in rows:
    P = r["parts"]
    if len(P) < 2:
        continue
    f = lambda v: "-" if v is None else f"{v:.3f}"
    print(f"seg {r['segment']:5d} | ratio e8 mac {f(P['enwik8']['mac_ratio_container'])} v1lay {f(P['enwik8']['mac_ratio_v1layout'])} h100 {f(P['enwik8']['h100_v1']['ratio'])}"
          f" | pl mac {f(P['pairlogs']['mac_ratio_container'])} v1lay {f(P['pairlogs']['mac_ratio_v1layout'])} h100 {f(P['pairlogs']['h100_v1']['ratio'])}"
          f" | h/GB zipF {r['weighted_mac_zip_forward_h_per_GB']:.2f} zipD {r['weighted_mac_zip_decodepath_h_per_GB']:.2f} unzip {r['weighted_mac_unzip_h_per_GB']:.2f}"
          f" | H100 zip {f(r['weighted_h100_zip_h_per_GB'])} unzip {f(r['weighted_h100_unzip_h_per_GB'])}")
