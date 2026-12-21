"""Phase 8 (B) screen on zip: (ii) GPU time of bounds_fused per 16,384 zip rows (synchronize around every call), and (i) the
coded bits of a tile-octave CDF against the current CDF on the same logits and targets.
Tile-octave CDF (a new exact format, not built): tiles of T packed columns; a tile's reference r_t = its max logit rounded up
to a multiple of O = 710 logit steps (about one octave of tab.exp_cdf = floor(2^24 e^(-d / 1024))); counts
c_j = exp_cdf[min(r_t - l_j, NT - 1)]; with R = max_t r_t and g_t = (R - r_t) / O the tile's prefix sums are shifted right by
g_t (token count = difference of shifted prefixes), then the usual quantization (_quant / _q, floor 2 per token).
Writes data/benchmarks/results/fk/bounds_probe_<set>.json. Run: .venv/bin/python data/benchmarks/fk_bounds_probe.py VERSION SET MB"""
import json, math, os, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("AB_CODE", str(ROOT))); sys.path.insert(1, str(ROOT)); sys.path.insert(2, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as G  # noqa: E402
from ilogs.archive import gb as gb_archive
from ilogs.engine import vllm_coder as vc  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine import intv2_coder as C2  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402

ver, gset, mb = sys.argv[1], sys.argv[2], float(sys.argv[3])
V = versions.VERSIONS[ver]; A = dict(V.get("archive", {})); A.pop("gains", None)
c = EngineCoder(V["model"], **V["coder"])
x = [d.decode("utf-8", "replace") for d in G.docs(gset, int(mb * (1 << 20)))]
c.decompress_many(c.compress_many(["hello\n" * 50]))
orig = vc.bounds_rows_block
assert orig is C2.bounds_fused, orig
ST = dict(t=0.0, rows=0, calls=0, n=0, cur=0.0, alt={}, rows_b=0, same=True)
O, TILES = 710, (128, 512)
PC = time.perf_counter


def timed(lg, tokens):
    torch.cuda.synchronize(); t = PC()
    r = orig(lg, tokens)
    torch.cuda.synchronize(); ST["t"] += PC() - t; ST["rows"] += int(tokens.shape[0]); ST["calls"] += 1
    return r


def qbits(P, t, e):
    """bits of targets t under prefix sums P [R, V + 1] (int64), as bounds_fused: _quant on the total, _q at t and t + 1."""
    k, Cs, Bq = C2._quant(P[:, -1:])
    lo = C2._q(P.gather(1, t[:, None]), t[:, None], k, Cs, Bq)[:, 0]
    hi = C2._q(P.gather(1, t[:, None] + 1), t[:, None] + 1, k, Cs, Bq)[:, 0]
    return lo, hi


def probe(lg, tokens):
    r = orig(lg, tokens)
    ST["n"] += 1
    if ST["n"] % 8:
        return r
    e = C2._ENG[0]
    l = (lg if lg.dtype == torch.int32 else e.last)[:256].long()
    R, Vp = l.shape
    t = C2._pk_in(tokens).long()[:R]
    tab = e.exp_cdf32.long(); NT = tab.numel()
    z = l.new_zeros(R, 1)
    P = torch.cat([z, torch.cumsum(tab[(l.amax(-1, keepdim=True) - l).clamp(max=NT - 1)], -1)], -1)
    lo, hi = qbits(P, t, e)
    w = (hi - lo).double()
    if w.min() <= 0:
        ST["same"] = False
    ST["cur"] += float(torch.log2(float(C2.TOTAL) / w.clamp(min=1)).sum()); ST["rows_b"] += R
    for T in TILES:
        nt = -(-Vp // T)
        lp = torch.nn.functional.pad(l, (0, nt * T - Vp), value=-(1 << 40)).view(R, nt, T)
        rt = -((-lp.amax(-1)) // O) * O
        g = ((rt.amax(-1, keepdim=True) - rt) // O).clamp(max=62)
        cnt = tab[(rt[:, :, None] - lp).clamp(max=NT - 1)]
        cnt = torch.where(lp > -(1 << 39), cnt, 0)
        inner = torch.cumsum(cnt, -1) >> g[:, :, None]  # shifted prefixes inside the tile (ends at the shifted tile sum)
        base = torch.cumsum(inner[:, :, -1], -1) - inner[:, :, -1]
        Pa = torch.cat([z, (base[:, :, None] + inner).view(R, nt * T)[:, :Vp]], -1)
        lo2, hi2 = qbits(Pa, t, e)
        w2 = (hi2 - lo2).double()
        a = ST["alt"].setdefault(T, dict(bits=0.0, zero=0))
        a["zero"] += int((w2 <= 0).sum())
        a["bits"] += float(torch.log2(float(C2.TOTAL) / w2.clamp(min=1)).sum())
    return r


res = dict(version=ver, set=gset, mb=mb, octave=O)
vc.bounds_rows_block = timed
torch.cuda.synchronize(); t0 = time.time(); a1 = gb_archive.compress_archive(c, x, **A); torch.cuda.synchronize()
res.update(zip_s=round(time.time() - t0, 1), zip_gpu_s=c.stats.get("zip_gpu_s"), bounds_s=round(ST["t"], 3), bounds_calls=ST["calls"], bounds_rows=ST["rows"],
           bounds_ms_per_16384_rows=round(1e3 * ST["t"] / max(ST["rows"], 1) * 16384, 3))
print("FKBND time", json.dumps(res), flush=True)
vc.bounds_rows_block = probe
a2 = gb_archive.compress_archive(c, x, **A)
vc.bounds_rows_block = orig
res.update(same_archive=a1 == a2, probe_rows=ST["rows_b"], cur_bits_per_row=ST["cur"] / max(ST["rows_b"], 1), zero_width_cur=not ST["same"],
           alt={str(T): dict(bits_per_row=v["bits"] / max(ST["rows_b"], 1), rel=v["bits"] / ST["cur"] - 1, zero_width=v["zero"]) for T, v in ST["alt"].items()})
print("FKBND bits", json.dumps({k: res[k] for k in ("same_archive", "probe_rows", "cur_bits_per_row", "alt")}), flush=True)
out = ROOT / "data/benchmarks/results/fk" / f"bounds_probe_{gset}.json"
out.write_text(json.dumps(res, indent=1) + "\n")
