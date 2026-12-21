"""Fig. 2b inputs (report 01, ilogs-main): Mac unzip of one common set of archive inputs, per version and container kind, with
the phase breakdown of xplat/iv2_unzip.py (model load, parse, first step, steady phase until the decode queue first empties,
drain, copy expansion + detokenize + sha check). Reads the Mac logs copied to results/iv3/set64/ and the H100 index.json of each
archive (/data20/chandan.singh/runs/iv3/<arc>/index.json); writes results/mac_per_gb_<date>.json.

    python xplat/mac_per_gb.py 2026-12-09
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = "/data20/chandan.singh/runs/iv3"
SET = "agenttrove64: the first 1,000,000 bytes of each of 64 AgentTrove files (/data20/chandan.singh/data/agenttrove64/at_*.txt)"
ARMS = [  # (version, container, Mac log, H100 archive dir)
    ("ilogs-gpu-v14.1", "per-input", "set64_v14.1_pi.json", "v141_at64_S32768"),
    ("ilogs-gpu-v14.1", "gb", "set64_v14.1_at64gb.json", "ilogs-gpu-v14.1_at64gb"),
    ("ilogs-gpu-v15.3", "gb+marker", "set64_v15.3_at64gb.json", "ilogs-gpu-v15.3_at64gb"),
    ("ilogs-gpu-v15-l14", "gb+marker", "set64_v15-l14_at64gb.json", "ilogs-gpu-v15-l14_at64gb"),
    ("ilogs-gpu-v15.3", "per-input", "set64_v15.3_at64pi.json", "ilogs-gpu-v15.3_at64pi"),
    ("ilogs-gpu-v15-l14 @16K", "gb+marker", "set64_v15-l14_s16k_at64gb.json", "ilogs-gpu-v15-l14_s16k_at64gb"),
    ("ilogs-gpu-v15-l14 @16K B=192", "gb+marker", "set64_v15-l14_s16k_at64gb_b192.json", "ilogs-gpu-v15-l14_s16k_at64gb"),
    ("v17w @16K", "gb+marker", "set64_v17w_s16k_at64gb_b96.json", "v17w_s16k_at64gb"),
    ("ilogs-gpu-v16.5 (v18w2) @16K", "gb+marker", "set64_v18w2_s16k_at64gb_b96.json", "v18w2_s16k_at64gb"),
    ("ilogs-gpu-v16.8-l18 (v18wd_long) @8K B=192", "gb+marker", "set64_v18wd_long_s8k_at64gb_b192.json", "v18wd_long_s8k_at64gb"),
    ("ilogs-gpu-v16.8-l18 (v18wd_long) @8K B=384", "gb+marker", "set64_v18wd_long_s8k_at64gb_b384.json", "v18wd_long_s8k_at64gb"),
    ("ilogs-gpu-v16.8-l18 (v18wd_long) @8K B=288", "gb+marker", "set64_v18wd_long_s8k_at64gb_b288.json", "v18wd_long_s8k_at64gb"),
    ("ilogs-gpu-v16.8-l18 (v18wd_long) @4K B=384", "gb+marker", "set64_v18wd_long_s4k_at64gb_b384.json", "v18wd_long_s4k_at64gb"),
    ("ilogs-gpu-v16.8-l18 (v18wd_long) @4K B=512", "gb+marker", "set64_v18wd_long_s4k_at64gb_b512.json", "v18wd_long_s4k_at64gb"),
    # res64: archives re-zipped on the fixed H100 engine (main 140a8b2: int64 o / down outputs before the saturating add)
    ("v18wd8k @8K B=384 (res64)", "gb+marker", "set64_v18wd8k_s8k_at64gb_b384.json", "v18wd8k_s8k_at64gb_res64"),
    ("ilogs-gpu-v17.0-l14 (v19l14_8k) @4K B=384 (res64)", "gb+marker", "set64_v19l14_8k_s4k_at64gb_b384.json", "v19l14_8k_s4k_at64gb_res64"),
    ("ilogs-gpu-v17.1-s4k (v20l14) @4K B=384 (res64)", "gb+marker", "set64_v20l14_s4k_at64gb_b384.json", "v20l14_s4k_at64gb_res64"),
    ("ilogs-gpu-v17.0-l14 (v19l14_8k) @4K B=512 (res64)", "gb+marker", "set64_v19l14_8k_s4k_at64gb_b512.json", "v19l14_8k_s4k_at64gb_res64"),
    ("ilogs-gpu-v17.1-s4k (v20l14) @4K B=512 (res64)", "gb+marker", "set64_v20l14_s4k_at64gb_b512.json", "v20l14_s4k_at64gb_res64"),
    ("ilogs-gpu-v16.8 (v18wc_long) @8K B=192", "gb+marker", "set64_v18wc_long_s8k_at64gb_b192.json", "v18wc_long_s8k_at64gb"),
    ("ilogs-gpu-v16.8 (v18wc_long) @16K B=192", "gb+marker", "set64_v18wc_long_s16k_at64gb_b192.json", "v18wc_long_s16k_at64gb"),
]


def arm(ver, kind, log, arc):
    lf = os.path.join(HERE, "results", "iv3", "set64", log)
    if not os.path.exists(lf):
        return None
    r = json.load(open(lf))
    idx = json.load(open(os.path.join(RUNS, arc, "index.json")))
    sm, b = r["summary"], r["summary"]["batches"][0]
    if "gb" in idx:
        inb, outb = idx["bytes"], idx["archive_bytes"]
    else:
        inb, outb = sum(f["coded_bytes"] for f in idx["files"]), sum(f["blob_bytes"] for f in idx["files"])
    st, stt = b.get("steady_s"), b.get("steady_tokens")
    return dict(version=ver, container=kind, set=SET, input_bytes=inb, archive_bytes=outb, ratio=round(inb / outb, 4),
                inputs=len(r["files"]), residual_tokens=sm["coded_tokens"], exact=all(f["ok"] for f in r["files"]),
                model_load_s=sm["load_s"], selfcheck_s=sm.get("selfcheck_s"), parse_s=sm.get("phases", {}).get("parse_s"),
                engine_init_s=sm.get("phases", {}).get("engine_init_s"), first_step_s=b.get("first_step_s"),
                steady_s=st, steady_tokens=stt, steady_tok_s=round(stt / st, 1) if st and stt else None,
                drain_s=b.get("drain_s"), drain_tokens=b.get("drain_tokens"),
                expand_detok_check_s=sm.get("phases", {}).get("expand_detok_check_s"),
                unzip_s_excl_load=sm["s"], tok_s_excl_load=sm["tokens_per_s"], steps=b["steps"], slots=b["slots"], spec=b["spec"],
                zip_s_h100=idx.get("zip_s"), segments=None if "gb" in idx else None,
                tokens_per_input_byte=round(sm["coded_tokens"] / inb, 5),
                hours_per_gb=round((sm["coded_tokens"] / inb * 1e9 / (stt / st) + (b.get("drain_s") or 0) + sm["load_s"]
                                    + (sm.get("selfcheck_s") or 0) + (b.get("first_step_s") or 0)
                                    + (sm.get("phases", {}).get("expand_detok_check_s") or 0) * 1e9 / inb) / 3600, 2) if st and stt else None,  # no steady phase (fewer segments than slots): not extrapolated
                machine="Apple M5 Max (48 GB), Metal rows mode, xplat/iv2_unzip.py, default kernels (grouped + sparse P.V, RSPARSE, TGS)")


def main():
    date = sys.argv[1]
    rows = [a for a in (arm(*x) for x in ARMS) if a]
    out = os.path.join(HERE, "results", f"mac_per_gb_{date}.json")
    json.dump(dict(set=SET, note="unzip_s_excl_load = parse + decode + expand/detok/check; model load and self-check separate. "
                   "steady = from the first step until the decode queue first empties (every slot busy); drain = after. "
                   "hours_per_gb = (residual tokens per input byte x 1e9 / steady tok/s + one drain + model load + self-check + first step "
                   "+ expand/detok/check scaled per byte) / 3600.",
                   runs=rows), open(out, "w"), indent=1)
    for r in rows:
        print(r["version"], r["container"], r["ratio"], r["tok_s_excl_load"], r["steady_tok_s"], r["hours_per_gb"], r["exact"])
    print("wrote", out)


if __name__ == "__main__":
    main()
