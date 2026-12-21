"""(xplat copy of main's data/benchmarks/gb_zip_vs_spec.py, 2026-12-10, extended: --kb 0 = whole files, --archive-config = the
version's archive dict (vmask thresholds, marker, gains), and the per-archive gains the zip tunes are applied to the spec too.)
A GB archive's H100 zip against the spec, segment by segment: rebuilds the coder as xplat/iv2_make_gb.py does (version coder
options, --model / --int-model / --segment overrides, the same inputs and marker), runs gb_archive.compress_archive with
EngineCoder's engine forward wrapped to keep the int residual of every coded row (per segment, markers included), then
recomputes each segment with the spec (intv3_ref IntV3 on cuda, the same integer program as cpu) and reports the first
segment / position whose residual differs, and the first layer there (the per-layer residual of the spec vs a single-segment
IntV3Fast run is not needed: the engine's rows are compared directly).

    python data/benchmarks/gb_zip_vs_spec.py --version ilogs-gpu-v16.4 --files <at_*.txt> --kb 1000 --marker 151669 --segment 8192
        --model <merged> --int-model <int>/model.safetensors --out <json> [--max-segs N]
Token ids are kept in memory only; no text is printed.
"""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path("/data/chandan.singh/misc/ilogs")
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--kb", type=int, default=1000)
    ap.add_argument("--marker", type=int, default=None)
    ap.add_argument("--segment", type=int, default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--int-model", default=None)
    ap.add_argument("--no-vmask", action="store_true")
    ap.add_argument("--max-segs", type=int, default=0)
    ap.add_argument("--archive", default=None, help="the archive made by iv2_make_gb.py: its sha is compared with this run's")
    ap.add_argument("--segs-out", default=None, help="npz of every segment's coded ids (markers included), arr_<k>")
    ap.add_argument("--bounds", action="store_true", help="also compare the archive's coded (lo, hi) per row with the spec's (vmask applied)")
    ap.add_argument("--dump-rows", nargs="*", default=None, help="SEG:POS rows whose engine logits are compared column by column")
    ap.add_argument("--check-segs", nargs="*", type=int, default=None, help="only these segments in the spec pass")
    ap.add_argument("--gains-from", default=None, help="use this GB archive's gain deltas instead of tuning (tuning is not bit-reproducible)")
    ap.add_argument("--archive-config", action="store_true", help="the version's archive dict (gains, vmask thresholds, marker)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from ilogs import versions, gb_archive
    from ilogs.engine_coder import EngineCoder
    from ilogs.finetune import intv3_ref as R3
    V = versions.VERSIONS[a.version]
    kw = dict(V["coder"], **({"int_model": a.int_model} if a.int_model else {}), **({"segment": a.segment} if a.segment else {}))
    c = EngineCoder(a.model or V["model"], **kw)
    raws = [(open(f, "rb").read()[:a.kb * 1000] if a.kb else open(f, "rb").read()) for f in a.files]
    if V.get("minify"):
        from ilogs.minify import minify_exact
        raws = [minify_exact(r)[0] for r in raws]
    x = [r.decode("utf-8", "replace") for r in raws]
    c.decompress_many(c.compress_many(["hello\n" * 50]))  # warm-up as iv2_make_gb.py

    cap = dict(segs=None, calls=None, ci=0, rows={})
    bcap = dict(lo=[], hi=[], mx=[], absent_bad=[], vmask=None, rows={})
    zb = EngineCoder._zip_bounds

    def zip_bounds(self, segs):
        cap["segs"] = [np.asarray(s, dtype=np.int64) for s in segs]
        cap["calls"] = self._zip_calls([len(s) for s in segs], self.slots)
        cap["ci"] = 0
        offs = np.concatenate([[0], np.cumsum([len(q) for q in segs])]).astype(np.int64)
        bcap["ncalls"] = bcap.get("ncalls", 0) + 1
        bcap.update(lo=[], hi=[], mx=[], absent_bad=[], rows={})
        bcap.update(offs=offs, ptr=0, order=np.concatenate([np.concatenate([np.arange(offs[k] + a0, offs[k] + a0 + t) for k, a0, t in call])
                                                            for call in cap["calls"]]))
        return zb(self, segs)
    EngineCoder._zip_bounds = zip_bounds
    fwd = c.eng.forward

    def forward(tokens, slots, pos, tiles, qt=8):
        h = fwd(tokens, slots, pos, tiles, qt)
        if cap["calls"] is not None and cap["ci"] < len(cap["calls"]):
            call = cap["calls"][cap["ci"]]; cap["ci"] += 1
            r = 0
            hc = h.to(torch.int32).cpu().numpy()
            for k, s0, t in call:
                buf = cap["rows"].setdefault(k, np.zeros((len(cap["segs"][k]), 1024), np.int32))
                buf[s0:s0 + t] = hc[r:r + t]; r += t
        return h
    c.eng.forward = forward
    from ilogs import vllm_coder as vc
    brb = vc.bounds_rows_block
    want = set(tuple(int(v) for v in w.split(":")) for w in a.dump_rows) if a.dump_rows else set()

    def bounds_rows_block(lg, tg):  # --bounds: the archive's own (lo, hi), the row max used and absent-column values per row
        lo, hi = brb(lg, tg)
        if a.bounds and cap["calls"] is not None:
            e = c.eng
            tm = e.last_tmax if lg is e.last else None
            mx = (lg.amax(-1) if tm is None else tm.amax(-1))
            bcap["lo"].append(lo.cpu()); bcap["hi"].append(hi.cpu()); bcap["mx"].append(mx.cpu())
            vm = getattr(e, "vmask", None)
            if vm is not None:
                bcap["vmask"] = vm.cpu().numpy().astype(bool)
                ab = torch.nonzero(vm == 0)[:, 0]
                bcap["absent_bad"].append((lg[:, ab] != -(1 << 30)).sum(-1).cpu())
            else:
                bcap["absent_bad"].append(torch.zeros(lg.shape[0], dtype=torch.int64))
            if want:  # rows of this block = order[ptr:ptr + R] (the global row index offs[k] + position)
                o = bcap["order"][bcap["ptr"]:bcap["ptr"] + lg.shape[0]]
                for (k, p) in want:
                    hit = np.nonzero(o == bcap["offs"][k] + p)[0]
                    if hit.size:
                        bcap["rows"][(k, p)] = lg[int(hit[0])].cpu().numpy().astype(np.int64)
            bcap["ptr"] += lg.shape[0]
        return lo, hi
    vc.bounds_rows_block = bounds_rows_block
    t0 = time.time()
    gcap = {}
    sg = gb_archive._set_gains

    def set_gains(eng, deltas, sign):  # keep the tuned deltas for the spec
        if sign == 1 and deltas:
            gcap["d"] = deltas
        return sg(eng, deltas, sign)
    gb_archive._set_gains = set_gains
    if a.gains_from:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        import gb_expand
        from ilogs import dedup as Dd
        fixed = gb_expand.parse_gb(open(a.gains_from, "rb").read(), Dd, 151669)["gains"]
        gb_archive.tune_gains = lambda coder, texts, **kw: (dict(fixed), {})
        print("gains from", a.gains_from, len(fixed), "tensors", flush=True)
    ACFG = dict(V["archive"]) if a.archive_config else dict(vmask=not a.no_vmask, marker=a.marker)
    if a.archive_config:
        a.marker = ACFG.get("marker")
    blob = gb_archive.compress_archive(c, x, **ACFG)
    res = dict(version=a.version, model=a.model, int_model=a.int_model, segment=c.segment, slots=c.slots, ring_rows=c.ring_rows,
               windows=c.eng.windows, zip_s=round(time.time() - t0, 1), archive_sha256=hashlib.sha256(blob).hexdigest(), archive_bytes=len(blob),
               segments=len(cap["segs"]), calls=len(cap["calls"]), captured=len(cap["rows"]))
    if a.segs_out:  # the coded segments (token ids with markers, no text) for the Mac divergence dump
        np.savez_compressed(a.segs_out, *cap["segs"])
    if a.archive:
        res["archive_matches_file"] = hashlib.sha256(open(a.archive, "rb").read()).hexdigest() == res["archive_sha256"]
    print(json.dumps(res), flush=True)
    start = c.start
    del c
    torch.cuda.empty_cache()
    m = R3.IntV3(a.int_model or V["coder"]["int_model"], "cuda")
    if gcap.get("d"):
        from ilogs.finetune import archive_gains as AG
        AG.apply_ref(m, {n: v for n, v in gcap["d"].items() if np.any(np.asarray(v))})
        res["spec_gains_tensors"] = len(gcap["d"])
    bad = []
    bstat = dict(rows_checked=0, rows_bounds_differ=0, rows_max_differ=0, first=[], dump=[])
    n = len(cap["segs"]) if not a.max_segs else min(a.max_segs, len(cap["segs"]))
    for k in (a.check_segs if a.check_segs else range(n)):
        q = cap["segs"][k]
        if not len(q):
            continue
        ids = torch.from_numpy(np.concatenate([[start], q[:-1]])).to("cuda")
        xr = m.forward(ids[None])[0]
        sat = xr.clamp(-(1 << 31), (1 << 31) - 1).to(torch.int32).cpu().numpy()
        if a.bounds:
            o = np.argsort(bcap["order"]) if "inv" not in bcap else None
            if o is not None:
                bcap["inv"] = o; bcap["LO"] = torch.cat(bcap["lo"]).numpy()[o]; bcap["HI"] = torch.cat(bcap["hi"]).numpy()[o]
                bcap["MX"] = torch.cat(bcap["mx"]).numpy()[o]; bcap["AB"] = torch.cat(bcap["absent_bad"]).numpy()[o]
                bstat.update(rows=int(len(o)), rows_absent_not_filled=int((bcap["AB"] > 0).sum()))
            s0, s1 = bcap["offs"][k], bcap["offs"][k + 1]
            tg = torch.from_numpy(q.copy()).to("cuda")
            if a.marker is not None:
                tg[tg == a.marker] = 0  # the markers' own bounds are dropped by _zip_bounds_mk
            for c0 in range(0, len(q), 1024):
                lg = m.logits(xr[c0:c0 + 1024]).long()
                if bcap["vmask"] is not None:
                    lg[:, torch.from_numpy(~bcap["vmask"]).to("cuda")] = -(1 << 30)
                lo, hi = m.bounds(lg, tg[c0:c0 + 1024])
                mxs = lg.amax(-1).cpu().numpy()
                lo, hi = lo.cpu().numpy(), hi.cpu().numpy()
                ELO, EHI, EMX = (bcap[n][s0 + c0:s0 + c0 + len(lo)] for n in ("LO", "HI", "MX"))
                dif = np.nonzero((lo != ELO) | (hi != EHI))[0]
                bstat["rows_checked"] += len(lo); bstat["rows_bounds_differ"] += int(dif.size)
                bstat["rows_max_differ"] += int((mxs != EMX).sum())
                for j in dif[:max(0, 20 - len(bstat["first"]))]:
                    bstat["first"].append(dict(segment=k, pos=int(c0 + j), spec=[int(lo[j]), int(hi[j])], archive=[int(ELO[j]), int(EHI[j])],
                                               spec_max=int(mxs[j]), archive_max=int(EMX[j]), absent_not_filled=int(bcap["AB"][s0 + c0 + j])))
                    print("bounds", json.dumps(bstat["first"][-1]), flush=True)
                for (kk, p), er in bcap["rows"].items():  # which spec row of this segment equals the engine's row exactly
                    if kk == k:
                        hit = torch.nonzero((lg == torch.from_numpy(er).to("cuda")).all(-1))[:, 0].cpu().numpy()
                        bstat.setdefault("matches", {}).setdefault(f"{kk}:{p}", []).extend((c0 + hit).tolist())
                for (kk, p) in list(bcap["rows"]):
                    if kk == k and c0 <= p < c0 + len(lo):
                        er = bcap["rows"][(kk, p)]; sr = lg[p - c0].cpu().numpy()
                        dc = np.nonzero(er != sr)[0]
                        bstat["dump"].append(dict(segment=k, pos=p, cols_differ=int(dc.size), cols_differ_absent=int((~bcap["vmask"][dc]).sum()) if bcap["vmask"] is not None else None,
                                                  first_cols=dc[:10].tolist(), engine_vals=er[dc[:10]].tolist(), spec_vals=sr[dc[:10]].tolist(),
                                                  engine_max=int(er.max()), spec_max=int(sr.max())))
                        print("row", json.dumps(bstat["dump"][-1]), flush=True)
        d = np.nonzero((sat != cap["rows"][k]).any(-1))[0]
        if d.size:
            mk = int((q == a.marker).sum()) if a.marker is not None else 0
            bad.append(dict(segment=k, len=int(len(q)), markers=mk, positions_bad=int(d.size), first=int(d[0]), first8=d[:8].tolist(),
                            max_abs=int(np.abs(sat[d[0]].astype(np.int64) - cap["rows"][k][d[0]]).max())))
            print("bad", json.dumps(bad[-1]), flush=True)
            if len(bad) >= 8:
                break
        if k % 50 == 0:
            print("checked", k, "of", n, "bad", len(bad), round(time.time() - t0), "s", flush=True)
    res["zip_bounds_calls"] = bcap.get("ncalls")
    res.update(checked=k + 1, bad_segments=bad, **({"bounds": bstat} if a.bounds else {}))
    json.dump(res, open(a.out, "w"), indent=1)
    print("done", len(bad), "bad segments of", k + 1, flush=True)


if __name__ == "__main__":
    main()
