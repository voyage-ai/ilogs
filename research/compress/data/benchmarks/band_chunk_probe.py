"""CPU estimate of the ratio cost of chunked GB archives (research/compress/ilogs_research/gb_multi.py) vs one archive (report 01c Sec. 3), no GPU.

For SET (first MB MiB) and each chunk size in CHUNKS_MB (comma list; 1000 = one archive for MB <= 954), it splits the inputs as
gb_multi.split does and runs ilogs-gpu-v19.5's zip prep per chunk (gb_archive.compress_archive(prep_only=True), stub coder of
band_probe.py), then sums per chunk: residual tokens, coded events (what the GPU codes), and the header parts that grow with the
number of chunks (vocabulary record, copy list, pair record, field side streams). The coded bits per event are not known on the
CPU: the GPU bench (band_multi_bench.py) gives them for the one-archive arm, and the estimate here scales by events.
Writes data/benchmarks/results/band/chunks_<SET>_<MB>.json.
Run: .venv/bin/python data/benchmarks/band_chunk_probe.py SET MB [CHUNKS_MB=64,128,256,1000]"""
import json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import band_probe as BP  # noqa: E402
from ilogs.archive import gb as gb_archive; from ilogs_research import gb_multi  # noqa: E402


def main(chunks_mb):
    c = BP.stub()
    texts = [d.decode("utf-8", "replace") for d in BP.GH.docs(BP.gset, int(BP.MB * (1 << 20)))]
    kw = {k: v for k, v in BP.AR.items() if k in ("vmask_min_tokens", "vmask_max_frac", "vpack", "pairs", "fields", "m_far", "m_near", "marker", "vmask")}
    r = dict(set=BP.gset, mb=BP.MB, bytes=sum(len(t.encode()) for t in texts), arms={})
    for cm in chunks_mb:
        t = time.time()
        parts = gb_multi.split(texts, int(cm * 1e6))
        tot = dict(chunks=len(parts), residual=0, events=0, mask_bytes=0, copy_bytes=0, pair_rec_bytes=0, fields_bytes=0, copies=0, prep_s=0.0)
        for ch in parts:
            S = gb_archive.compress_archive(c, [p for _, p in ch], prep_only=True, **kw)
            tot["residual"] += S["residual"]; tot["events"] += sum(len(x) for x in S["res"])
            tot["mask_bytes"] += len(S["mb"]); tot["copy_bytes"] += len(S["cb"]); tot["pair_rec_bytes"] += len(S["prec"])
            tot["fields_bytes"] += len(S["fside"]); tot["copies"] += len(S["copies"]); tot["prep_s"] += S["st"].get("prep_s", 0) + S["st"].get("copies_s", 0)
        tot["wall_s"] = round(time.time() - t, 1)
        r["arms"][str(cm)] = tot
        print(cm, tot, flush=True)
    out = ROOT / "data/benchmarks/results/band" / f"chunks_{BP.gset}_{int(BP.MB)}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, indent=1) + "\n")


if __name__ == "__main__":
    import sys as _s
    main([float(x) for x in (_s.argv[3] if len(_s.argv) > 3 else "64,128,256,1000").split(",")])
