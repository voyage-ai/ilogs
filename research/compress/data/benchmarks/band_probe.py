"""Per-band output support probe (report 01c Sec. 3, "keep long-distance copies and make the output vocabulary local"), CPU only.

For SET (first MB MB, data/benchmarks/gb_header_probe.docs) it runs ilogs-gpu-v19.5's zip prep exactly as one GB archive does
(gb_archive.compress_archive(prep_only=True): hoist, fields, tokenize, global copy parse, splice markers, token pairs, packed
vocabulary record), with a stub coder (tokenizer, hoist, segment and the int file's pair metadata; no GPU). The residual events
are the ones the coder would code. Then it groups the inputs into contiguous bands of BAND MB (16, 64, 256 and the whole
archive; inputs are kept whole, so a band ends at the first input boundary past BAND MB) and measures per band:
  support (distinct event ids = packed head columns), overlap with the previous band, mask bytes (gb_archive._vocab_enc: the
  smallest of LZ bitmap, kept-id gaps, removed-id gaps; and an XOR-with-previous-band bitmap, LZ-coded), the head rows per
  event (band support weighted by the band's events, vs the global support) and a bits proxy for removing the mass of ids that
  are in the global support but absent in the band: a calibrated model that puts on each such id its rate in the rest of the
  archive (events outside the band) would lose m = that summed rate per event, so the band saves -log2(1 - m) bits per event.
  (The exact value needs the integer head's softmax mass on those columns, a GPU engine hook; this proxy is an upper estimate
  for a model that already knows the band's domain from context.)
Writes data/benchmarks/results/band/<SET>_<MB>.json; the event stream goes to $BAND_STREAMS (default /data20/.../runs/band/streams).
Run: .venv/bin/python data/benchmarks/band_probe.py SET MB"""
import json, os, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as GH  # noqa: E402
from ilogs.archive import gb as gb_archive
from ilogs.archive import dedup as dedup_mod  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402

gset, MB = sys.argv[1], float(sys.argv[2])
VER = os.environ.get("BAND_VERSION", "ilogs-gpu-v19.5")
V = versions.VERSIONS[VER]
CO, AR = V["coder"], V["archive"]
OUT = ROOT / "data/benchmarks/results/band" / f"{gset}_{int(MB)}.json"
STREAMS = Path(os.environ.get("BAND_STREAMS", "/data20/chandan.singh/runs/band/streams"))
BANDS_MB = (16, 64, 256)


def stub():
    import ast
    from safetensors import safe_open
    from transformers import AutoTokenizer
    c = object.__new__(EngineCoder)
    c.tok = AutoTokenizer.from_pretrained(V["model"])
    c.tok._tokenizer.normalizer = None  # as EngineCoder (v17: no NFC normalizer)
    c.hoist, c.segment, c.zip_rows, c.ring_rows = CO["hoist"], CO["segment"], CO["zip_rows"], 0
    with safe_open(CO["int_model"], "pt") as f:
        meta = json.loads(f.metadata()["ilogs"])
    for k in ("pairs",):
        if isinstance(meta.get(k), str):
            meta[k] = ast.literal_eval(meta[k])
    c.eng = SimpleNamespace(V=int(meta["vocab"]), meta=meta, head_logits=None, set_pack=None)
    return c


def main():
    t0 = time.time()
    c = stub()
    texts = [d.decode("utf-8", "replace") for d in GH.docs(gset, int(MB * (1 << 20)))]
    read_s = time.time() - t0
    kw = {k: v for k, v in AR.items() if k in ("vmask_min_tokens", "vmask_max_frac", "vpack", "pairs", "fields", "m_far", "m_near", "marker", "vmask")}
    t = time.time()
    S = gb_archive.compress_archive(c, texts, prep_only=True, **kw)
    prep_wall = time.time() - t
    del texts
    ev = [np.asarray(r) for r in S["res"]]
    ne = np.array([len(e) for e in ev], dtype=np.int64)
    inb = np.array(S["in_bytes"], dtype=np.int64)
    E = np.concatenate(ev).astype(np.int64)
    Vp = len(S["present"])
    glob_cnt = np.bincount(E, minlength=Vp)
    gsupp = glob_cnt > 0
    STREAMS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(STREAMS / f"{gset}_{int(MB)}.npz", E=E.astype(np.int32), ev_offs=np.concatenate([[0], np.cumsum(ne)]), in_bytes=inb)
    r = dict(set=gset, mb=MB, version=VER, bytes=int(inb.sum()), inputs=len(ev), events=int(len(E)), residual_tokens=S["residual"],
             global_support=int(gsupp.sum()), global_mask_bytes=len(S["mb"]), prep_wall_s=round(prep_wall, 1), read_s=round(read_s, 1),
             prep_stats={k: v for k, v in S["st"].items() if k.endswith("_s") or k in ("fields_bytes", "events", "pairs_present")}, bands={})
    cum = np.concatenate([[0], np.cumsum(inb)])
    eoffs = np.concatenate([[0], np.cumsum(ne)])
    for bmb in BANDS_MB + (None,):
        if bmb is not None and bmb * (1 << 20) >= inb.sum():
            continue
        lim = bmb * (1 << 20) if bmb else None
        cuts, a = [0], 0  # input index cuts: a band ends at the first input boundary at or past lim bytes
        while a < len(inb):
            if lim is None:
                b = len(inb)
            else:
                b = int(np.searchsorted(cum, cum[a] + lim, side="left"))
                b = min(max(b, a + 1), len(inb))
            cuts.append(b); a = b
        rows, prev = [], None
        for a, b in zip(cuts[:-1], cuts[1:]):
            e = E[eoffs[a]:eoffs[b]]
            cnt = np.bincount(e, minlength=Vp)
            sup = cnt > 0
            mb, _ = gb_archive._vocab_enc(sup)
            xb = len(dedup_mod._lz(np.packbits(sup ^ prev).tobytes())) if prev is not None else None
            # bits proxy: mass of ids in the global support absent here, at their rate in the rest of the archive
            rest = glob_cnt - cnt
            n_rest = len(E) - len(e)
            m = float(rest[gsupp & ~sup].sum()) / n_rest if n_rest else 0.0
            rows.append(dict(in_bytes=int(cum[b] - cum[a]), events=int(len(e)), support=int(sup.sum()),
                             overlap_prev=int((sup & prev).sum()) if prev is not None else None,
                             new_vs_prev=int((sup & ~prev).sum()) if prev is not None else None,
                             mask_bytes=len(mb), xor_mask_bytes=xb, removed_rate=m, bits_saved_per_event=-np.log2(1 - m) if m < 1 else None))
            prev = sup
        ev_w = np.array([x["events"] for x in rows], dtype=np.float64)
        sup_a = np.array([x["support"] for x in rows], dtype=np.float64)
        bits = np.array([x["bits_saved_per_event"] for x in rows], dtype=np.float64)
        mask_tot = sum(x["mask_bytes"] for x in rows)
        r["bands"][str(bmb or "all")] = dict(
            n=len(rows), head_rows_per_event=float((sup_a * ev_w).sum() / ev_w.sum()),
            head_rows_vs_global=float((sup_a * ev_w).sum() / ev_w.sum() / gsupp.sum()),
            support_min=int(sup_a.min()), support_max=int(sup_a.max()),
            mask_bytes_total=int(mask_tot), mask_bytes_xor_total=int(rows[0]["mask_bytes"] + sum(min(x["mask_bytes"], x["xor_mask_bytes"]) for x in rows[1:])),
            mask_bytes_extra_vs_global=int(mask_tot - len(S["mb"])),
            overlap_prev_mean=float(np.mean([x["overlap_prev"] / x["support"] for x in rows[1:]])) if len(rows) > 1 else None,
            proxy_bits_saved_total_bytes=float((bits * ev_w).sum() / 8), rows=rows if len(rows) <= 80 else rows[:80])
        print(bmb, {k: v for k, v in r["bands"][str(bmb or "all")].items() if k != "rows"}, flush=True)
    r["seconds"] = round(time.time() - t0, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps({k: v for k, v in r.items() if k != "bands"}, indent=1))


if __name__ == "__main__":
    main()
