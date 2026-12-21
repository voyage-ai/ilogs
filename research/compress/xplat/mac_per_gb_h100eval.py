"""Fig. 2b inputs on the H100 bench data (ilogs-main request 2026-12-10): Mac unzip per GB of the Pareto-front versions on
rate_pairlogs_64 (266 PairLogs files, 67,403,803 B) and rate_enwik8_64 (65 files, 68,142,634 B), whole files, already minified.
One GB archive per version and set, zipped on one H100 with the version's archive config (vmask, marker, gains kept always:
ILOGS_GAINS_DROP_PCT=100) on the res64 engine (xplat/scripts/iv3_h100eval.sbatch), decoded on the Mac (xplat/iv2_unzip.py).
Each row carries the raw 64 MB ratio and bench.jsonl's ratio for the same version, set and segment.

    python xplat/mac_per_gb_h100eval.py
"""
import json, os

import mac_per_gb as M

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = "/data20/chandan.singh/xplat_h100eval_index"  # runs/iv3/h100eval was deleted 2026-12-13 ~20:29 ET; restored from the Mac copies
BENCH = next((p for p in ("/data/chandan.singh/misc/ilogs/research/compress/data/benchmarks/results/v15_gb/bench.jsonl",  # main after the 2026-12-14 refactor
                          "/data/chandan.singh/misc/ilogs/research/compress/data/benchmarks/results/v15_gb/bench.jsonl") if os.path.exists(p)), None)
SETS = {"rate_pairlogs_64": ("rate_pairlogs", "266 PairLogs sessions, 67,403,803 B"), "rate_enwik8_64": ("rate_enwik8", "65 enwik8 files, 68,142,634 B"),
        "heldout_syslog": ("heldout_syslog", "194 syslog documents (heldout_engine/syslog via gb_header_probe.docs, minified), 33,804,045 B; v19.1 number transforms")}
ARMS = [  # (label, version key, segment, archive name stem, Mac batch)
    ("ilogs-gpu-v17.0-l14-s4k (v19l14_8k)", "ilogs-gpu-v17.0-l14-s4k", 4096, "v19l14_8k_s4k", 384),
    ("ilogs-gpu-v17.1-s4k (v20l14)", "ilogs-gpu-v17.1-s4k", 4096, "v20l14_s4k", 384),
    ("ilogs-gpu-v16.8-l18 @4K (v18wd_long)", "ilogs-gpu-v16.8-l18-s8k", 4096, "v18wd_long_s4k", 512),
    ("ilogs-gpu-v16.8w-l18-s8k (v18wd8k)", "ilogs-gpu-v16.8w-l18-s8k", 8192, "v18wd8k_s8k", 384),
    # exactness checks of the Pareto versions (packed vocabulary; Mac time is a side number, untuned)
    ("ilogs-gpu-v17.1p-s4k (v20l14, packed)", "ilogs-gpu-v17.1p-s4k", 4096, "v20l14p_s4k", 384),
    ("ilogs-gpu-v17.4-s4k (v24w, packed)", "ilogs-gpu-v17.4-s4k", 4096, "v24w_s4k", 384),
    ("ilogs-gpu-v17.3m-s4k (v23w_mix, packed)", "ilogs-gpu-v17.3m-s4k", 4096, "v23w_mix_s4k", 384),
    ("ilogs-gpu-v17.3-s4k (v23w_256, packed)", "ilogs-gpu-v17.3-s4k", 4096, "v23w_256_s4k", 384),
    ("ilogs-gpu-v17.5-s4k (v26s10, packed)", "ilogs-gpu-v17.5-s4k", 4096, "v26s10_s4k", 384),
    ("ilogs-gpu-v17.5f-s4k (v26s10, typed fields)", "ilogs-gpu-v17.5f-s4k", 4096, "v26s10f_s4k", 384),
    ("ilogs-gpu-v17.4p-s4k (pair_p4096, token pairs)", "ilogs-gpu-v17.4p-s4k", 4096, "pair_p4096_s4k", 384),   # with gains (main de1502d); the no-gains run: results/iv3/h100eval/pair_p4096_s4k_ng_*
    ("ilogs-gpu-v17.6-s4k (pair_v26p4096, pairs + fields + gains)", "ilogs-gpu-v17.6-s4k", 4096, "pair_v26p4096_s4k", 384),
    ("ilogs-gpu-v18.1-short-window-model (pair_v26p4096, + lnum2 side blob)", "ilogs-gpu-v18.1-short-window-model", 4096, "pair_v26p4096_v181_s4k", 384),
    ("ilogs-gpu-v18.3-short-window-model (v27g, globals 512 / 1,024)", "ilogs-gpu-v18.3-short-window-model", 4096, "v27g_s4k", 384),
    # v18.5: same archive format; Mac CPU tail as main's v18.5 defaults (fast_detok, unzip_stream worker forked during the decode)
    ("ilogs-gpu-v18.5-short-window-model (v27g, streaming CPU tail)", "ilogs-gpu-v18.5-short-window-model", 4096, "v27g_v185_s4k", 384),
    ("ilogs-gpu-v18.5-short-window-model @8K (v27g)", "ilogs-gpu-v18.5-short-window-model", 8192, "v27g_v185_s8k", 384),
    # v18.8 zipped from a HEAD snapshot of main (git archive 896d466: ilogs + data/{agent_logs,benchmarks}/*.py), $SNAP in the sbatch
    ("ilogs-gpu-v18.8-short-window-model (v28q)", "ilogs-gpu-v18.8-short-window-model", 4096, "v28q_s4k", 384),
    ("ilogs-gpu-v18.8-short-window-model @8K (v28q)", "ilogs-gpu-v18.8-short-window-model", 8192, "v28q_s8k", 384),
    # v18.9: per-KV-head windows (intv3_ref item 8), zipped from snapshot snap_5326aae
    ("ilogs-gpu-v18.9-short-window-model (kvw_A)", "ilogs-gpu-v18.9-short-window-model", 4096, "kvwA_s4k", 384),
    ("ilogs-gpu-v18.9-short-window-model @8K (kvw_A)", "ilogs-gpu-v18.9-short-window-model", 8192, "kvwA_s8k", 384),
    # v18.11: the 5K v28q-teacher heal with per-KV-head windows at 245 (kvw2_B), zipped from snapshot snap_f346d70
    ("ilogs-gpu-v18.11-short-window-model (kvw2_B)", "ilogs-gpu-v18.11-short-window-model", 4096, "kvw2B_s4k", 384),
    ("ilogs-gpu-v18.11-short-window-model @8K (kvw2_B)", "ilogs-gpu-v18.11-short-window-model", 8192, "kvw2B_s8k", 384),
    # v19: kvw16_B, no per-archive gains, zip-time copy hints; snapshot ab_snap/v19_20261212_055015; default segment 16K
    ("ilogs-gpu-v19 @8K (kvw16_B)", "ilogs-gpu-v19", 8192, "v19_s8k", 384),
    ("ilogs-gpu-v19 (kvw16_B)", "ilogs-gpu-v19", 16384, "v19_s16k", 384),
    # v19.1 = v19 + ncol / dec10 number transforms (gb_numcol, gb_fields): heldout_syslog only (where they trigger); snapshot snap_bcb124a
    ("ilogs-gpu-v19.1 (kvw16_B)", "ilogs-gpu-v19.1", 16384, "v191_s16k", 384),
    # v19.5 = v19's model at 8K, copy hints off (H100 zips from ilogs-main's snapshot ab_snap/v195a_20261212_144326; same bytes as its bench)
    ("ilogs-gpu-v19.5 @8K (kvw16_B)", "ilogs-gpu-v19.5a", 8192, "v195_s8k", 384),
    # the same archives after the Mac unzip levers (IV_HSKIP, NORMI, QKVI, ATTI, MPP8; xplat 1760796): results/mac_unzip_levers.json
    ("ilogs-gpu-v19.5 @8K (kvw16_B), mac-int32+MPP", "ilogs-gpu-v19.5a", 8192, "v195_s8k", 384, "_i32mpp"),
    # v19.7 (Fig. 1 Mac panels): the Mac's own zips (xplat/mac_zip.py, byte-identical to these H100 archives) unzipped on the Mac
    # with the current engine (results/iv3/maczip/<D>_b<B>.json, copied here as <H100 archive>_b<B>_v197.json); 8K bytes = v19.5's
    ("ilogs-gpu-v19.7 @2K (kvw16_B)", "ilogs-gpu-v19.7", 2048, "v197_s2k", 384, "_v197"),
    ("ilogs-gpu-v19.7 @4K (kvw16_B)", "ilogs-gpu-v19.7", 4096, "v197_s4k", 384, "_v197"),
    ("ilogs-gpu-v19.7 @8K (kvw16_B)", "ilogs-gpu-v19.7", 8192, "v195_s8k", 384, "_v197"),
    ("ilogs-gpu-v19.7 @16K (kvw16_B)", "ilogs-gpu-v19.7", 16384, "v197_s16k", 384, "_v197"),
    ("ilogs-gpu-v19.7-long-window-model @8K (v18wc_long)", "ilogs-gpu-v19.7-long-window-model", 8192, "v197L_s8k", 192, "_v197"),
    ("ilogs-gpu-v19.7-long-window-model @16K (v18wc_long)", "ilogs-gpu-v19.7-long-window-model", 16384, "v197L_s16k", 96, "_v197"),
    ("ilogs-gpu-v19.7-long-window-model @32K (v18wc_long)", "ilogs-gpu-v19.7-long-window-model", 32768, "v197L_s32k", 48, "_v197"),
    # v21, the final release (main snapshot ab_snap/xplat_v21_20261214_000700 = c28b08f5; H100 references iv2_make_gb --fmt0): Mac unzips of the
    # H100 archives (byte-identical to the Mac's own zips), spec 3, 1024 slots (results/iv3/h100eval/<arc>_b1024_v21.json, from the Mac's t21 chain)
    ("ilogs-gpu-v21 @4K (v7s_lr12)", "ilogs-gpu-v21", 4096, "v21_s4k", 1024, "_v21"),
    ("ilogs-gpu-v21 @8K (v7s_lr12)", "ilogs-gpu-v21", 8192, "v21_s8k", 1024, "_v21"),
    ("ilogs-gpu-v21 @16K (v7s_lr12)", "ilogs-gpu-v21", 16384, "v21_s16k", 384, "_v21"),   # 384: at 1024 the 64 MB sets have fewer segments than slots (all drain, nothing to extrapolate), as v19.7 16K
    ("ilogs-gpu-v21-long-window @8K (v7l_lr6)", "ilogs-gpu-v21-long-window", 8192, "v21l_s8k", 192, "_v21"),   # 20 layers: 192 slots (as v19.7-long at 8K)
]


def bench_ratio(ver, bset, seg):
    """bench.jsonl's ratio of the plain gains arm (no [tag]) for this version, set and segment (the first such run)."""
    for line in open(BENCH):
        d = json.loads(line)
        if d.get("version") == ver and d.get("set") == bset and d.get("segment") == seg and d.get("arm") == "gb64/192/marker/gains":
            return round(d["ratio"], 4), d.get("job")
    return None, None


def main():
    M.RUNS = RUNS
    rows = []
    for label, ver, seg, stem, B, *suf in ARMS:
        suf = suf[0] if suf else ""
        for s, (bset, desc) in SETS.items():
            arc = f"{stem}_{s}"
            log = os.path.join("..", "h100eval", f"{arc}_b{B}{suf}.json")             # results/iv3/h100eval/<arc>_b<B>.json
            if not os.path.exists(os.path.join(HERE, "results", "iv3", "h100eval", f"{arc}_b{B}{suf}.json")):
                continue
            M.SET = f"{s}: {desc} (/data20/chandan.singh/data/h100eval/{s})"
            r = M.arm(f"{label} B={B}", "gb+marker+gains", log, arc)
            if r is None:
                continue
            idx = json.load(open(os.path.join(RUNS, arc, "index.json")))
            br, job = bench_ratio(ver, bset, seg)
            lf = json.load(open(os.path.join(HERE, "results", "iv3", "h100eval", f"{arc}_b{B}{suf}.json")))
            failed = [f["name"] for f in lf["files"] if not f["ok"]]
            r.update(failed_files=failed, exact_but_old_tokenizer=failed == ["0232.txt"] and s == "rate_pairlogs_64")
            r.update(set_id=s, version_key=ver, version_label=label.split(" (")[0], segment=seg, batch=B, gains=idx.get("gains"), vmask=idx.get("vmask"),
                     gains_bytes=idx["stats"].get("gains_bytes"), h100_zip_job=idx.get("job"), h100_gpu_roundtrip=idx.get("gpu_roundtrip"),
                     bench_ratio=br, bench_job=job, ratio_minus_bench=None if br is None else round(r["ratio"] - br, 4))
            rows.append(r)
    out = os.path.join(HERE, "results", "mac_per_gb_h100eval.json")
    json.dump(dict(note="Mac (Apple M5 Max) unzip of H100 bench sets; hours_per_gb as in mac_per_gb.py; ratio = raw 64 MB archive "
                   "(gains header included once); bench_ratio = bench.jsonl's gains arm for the same version / set / segment "
                   "(those runs predate the res64 engine fix). Runs before 2026-12-10 23:50 ET used a tokenizer.json without Qwen3's added "
                   "<think> / </think> and failed only rate_pairlogs_64/0232.txt (residual tokens equal to the H100's); every PairLogs "
                   "decode was rerun with the HF backend tokenizer (2026-12-11).", runs=rows), open(out, "w"), indent=1)
    for r in rows:
        print(f"{r['version']:48s} {r['set_id']:17s} ratio {r['ratio']:7.3f} (bench {r['bench_ratio']}) tok/s {r['tok_s_excl_load']:8.1f} "
              f"h/GB {r['hours_per_gb']} exact {r['exact']} gains {r['gains']}")
    print("wrote", out)


if __name__ == "__main__":
    main()
