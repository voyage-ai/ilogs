"""Mac zip table (report 03 Sec. 7.7): one row per Mac zip (xplat/mac_zip.py on the M5 Max) of an H100 bench set, against the
H100 zip of the same version, set and segment (xplat/scripts/iv3_h100eval.sbatch). Reads results/iv3/maczip/<run>/mac_zip.json
(copied from the Mac) and /data20/chandan.singh/runs/iv3/h100eval/<arc>/index.json; writes results/mac_zip_h100eval.json.

gains: "none" (the version has no per-archive gains), "h100" (the H100 archive's gain deltas, --gains-from: the tuner is
float training, so this fixes the one float stage and compares everything else byte for byte), "mac" (tuned on the Mac by
the MPS port xplat/mac_gains.py; bytes are not expected to match). zip_s_mac excludes the model load and the reading and
minifying of the inputs (as the H100's zip_s); zip hours per GB = zip_s_mac / bytes * 1e9 / 3600 (+ the H100's gains_s for
"h100" rows in zip_h_per_gb_with_h100_gains, the stage the Mac skipped)."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
H100 = "/data20/chandan.singh/xplat_h100eval_index"  # runs/iv3/h100eval was deleted 2026-12-13 ~20:29 ET; index.json files (+ v21 archives) restored from the Mac copies
RUNS = [  # (Mac run dir, H100 archive dir, version, gains)
    ("kvw2B_s8k_rate_pairlogs_64", "kvw2B_s8k_rate_pairlogs_64", "ilogs-gpu-v18.11-short-window-model", "h100"),
    ("kvw2B_s8k_rate_enwik8_64", "kvw2B_s8k_rate_enwik8_64", "ilogs-gpu-v18.11-short-window-model", "h100"),
    ("kvw2B_s4k_rate_pairlogs_64", "kvw2B_s4k_rate_pairlogs_64", "ilogs-gpu-v18.11-short-window-model", "h100"),
    ("kvw2B_s4k_rate_enwik8_64", "kvw2B_s4k_rate_enwik8_64", "ilogs-gpu-v18.11-short-window-model", "h100"),
    ("kvw2B_s8k_rate_pairlogs_64_tune_smoke", "kvw2B_s8k_rate_pairlogs_64", "ilogs-gpu-v18.11-short-window-model", "mac (1 MB sample)"),
    ("kvw2B_s8k_rate_pairlogs_64_tune_full", "kvw2B_s8k_rate_pairlogs_64", "ilogs-gpu-v18.11-short-window-model", "mac"),
    ("v19_s8k_rate_pairlogs_64", "v19_s8k_rate_pairlogs_64", "ilogs-gpu-v19", "none"),
    ("v19_s8k_rate_enwik8_64", "v19_s8k_rate_enwik8_64", "ilogs-gpu-v19", "none"),
    ("v19_s16k_rate_pairlogs_64", "v19_s16k_rate_pairlogs_64", "ilogs-gpu-v19", "none"),
    ("v19_s16k_rate_enwik8_64", "v19_s16k_rate_enwik8_64", "ilogs-gpu-v19", "none"),
    # v19.7 (main snapshot ab_snap/v197_20261212_175416; same bytes as v19.5: the 8K H100 references are the v19.5 archives)
    ("v197_s8k_rate_pairlogs_64", "v195_s8k_rate_pairlogs_64", "ilogs-gpu-v19.7", "none"),
    ("v197_s8k_rate_enwik8_64", "v195_s8k_rate_enwik8_64", "ilogs-gpu-v19.7", "none"),
    ("v197_s2k_rate_pairlogs_64", "v197_s2k_rate_pairlogs_64", "ilogs-gpu-v19.7", "none"),
    ("v197_s2k_rate_enwik8_64", "v197_s2k_rate_enwik8_64", "ilogs-gpu-v19.7", "none"),
    ("v197_s4k_rate_pairlogs_64", "v197_s4k_rate_pairlogs_64", "ilogs-gpu-v19.7", "none"),
    ("v197_s4k_rate_enwik8_64", "v197_s4k_rate_enwik8_64", "ilogs-gpu-v19.7", "none"),
    ("v197_s16k_rate_pairlogs_64", "v197_s16k_rate_pairlogs_64", "ilogs-gpu-v19.7", "none"),
    ("v197_s16k_rate_enwik8_64", "v197_s16k_rate_enwik8_64", "ilogs-gpu-v19.7", "none"),
    ("v197L_s8k_rate_pairlogs_64", "v197L_s8k_rate_pairlogs_64", "ilogs-gpu-v19.7-long-window-model", "none"),
    ("v197L_s8k_rate_enwik8_64", "v197L_s8k_rate_enwik8_64", "ilogs-gpu-v19.7-long-window-model", "none"),
    ("v197L_s16k_rate_pairlogs_64", "v197L_s16k_rate_pairlogs_64", "ilogs-gpu-v19.7-long-window-model", "none"),
    ("v197L_s16k_rate_enwik8_64", "v197L_s16k_rate_enwik8_64", "ilogs-gpu-v19.7-long-window-model", "none"),
    ("v197L_s32k_rate_pairlogs_64", "v197L_s32k_rate_pairlogs_64", "ilogs-gpu-v19.7-long-window-model", "none"),
    ("v197L_s32k_rate_enwik8_64", "v197L_s32k_rate_enwik8_64", "ilogs-gpu-v19.7-long-window-model", "none"),
    # v21, the final release (main snapshot c28b08f5; Mac chain t21: mac_zip --fmt0, 768 slots; Mac dir intv3/v21/zip_<D> copied as maczip/<D>)
] + [(f"{c}_rate_{p}_64", f"{c}_rate_{p}_64", "ilogs-gpu-v21-long-window" if c.startswith("v21l") else "ilogs-gpu-v21", "none")
     for c in ("v21_s4k", "v21_s8k", "v21_s16k", "v21l_s8k") for p in ("pairlogs", "enwik8")]

rows = []
for run, arc, ver, gains in RUNS:
    p = os.path.join(HERE, "results", "iv3", "maczip", run, "mac_zip.json")
    if not os.path.exists(p):
        continue
    r = json.load(open(p))
    h = json.load(open(os.path.join(H100, arc, "index.json")))
    hs = h.get("stats") or {}
    gb = r["bytes"] / 1e9
    st = r.get("stages") or {}
    gi = r.get("gains_info") or {}
    dec = os.path.join(HERE, "results", "iv3", "maczip", run + "_b384.json")
    d = json.load(open(dec)) if os.path.exists(dec) else None
    rows.append(dict(
        run=run, version=ver, version_key=ver, version_label=f"{ver} @{r['segment'] // 1024}K", set=arc.split("_", 2)[2],
        segment=r["segment"], gains=gains,
        ratio_mac=r["ratio"], ratio_h100=h["ratio"], zip_identical=bool(r.get("zip_identical")),
        first_diff_offset=r.get("first_diff_offset"), archive_sha256=r["archive_sha256"], h100_archive_sha256=r.get("h100_archive_sha256"),
        model_load_s=r["model_load_s"], zip_s_mac=r["zip_s_mac"], zip_gpu_s_mac=r["zip_gpu_s"], tokens_per_s_mac=r["tokens_per_s"],
        coded_rows=r["coded_tokens"], prep_s_mac=st.get("prep_s"), gains_s_mac=round(st["gains_s"], 1) if gains.startswith("mac") and st.get("gains_s") else None,
        copy_dp_s_mac=st.get("dp_total_s"), zip_h_per_gb_mac=round(r["zip_s_mac"] / gb / 3600, 3),
        zip_s_h100=h["zip_s"], zip_gpu_s_h100=round(hs.get("zip_gpu_s", 0), 1), gains_s_h100=round(hs["gains_s"], 1) if hs.get("gains_s") else None,
        zip_h_per_gb_with_h100_gains=round((r["zip_s_mac"] + (hs.get("gains_s") or 0)) / gb / 3600, 3) if gains == "h100" else None,
        mac_vs_h100_zip=round(r["zip_s_mac"] / h["zip_s"], 1),
        heldout_gain_pct_mac=gi.get("heldout_gain_pct") if gi.get("heldout_bits_base") == gi.get("heldout_bits_base") else None,  # nan before 8ff36ff
        tune_s_mac=gi.get("tune_seconds"), guard_s_mac=gi.get("guard_seconds"), gains_sample_bytes=gi.get("sample_bytes"),
        gains_header_bytes_mac=gi.get("header_bytes"), gains_bytes_h100=hs.get("gains_bytes"), gains_net_pct_h100=hs.get("gains_net_pct"),
        mac_decode_exact=all(f["ok"] for f in d["files"]) if d else None, mac_decode_s=d.get("s") if d else None,
        hardware="Apple M5 Max (48 GB), Metal rows engine, slots %d x %d rows" % (r.get("slots", 384), r.get("rows_per_step", 4))))
json.dump(dict(rows=rows), open(os.path.join(HERE, "results", "mac_zip_h100eval.json"), "w"), indent=1)
for x in rows:
    print(f"{x['version']:38s} {x['set']:16s} {x['segment']:5d} gains {x['gains']:18s} identical {x['zip_identical']!s:5s} "
          f"ratio {x['ratio_mac']:.4f} ({x['ratio_h100']:.4f})  zip {x['zip_s_mac']:7.1f} s ({x['zip_s_h100']:.1f} H100)  "
          f"{x['zip_h_per_gb_mac']:.2f} h/GB  {x['tokens_per_s_mac']:.0f} tok/s  gains_s mac {x['gains_s_mac']} h100 {x['gains_s_h100']}")
