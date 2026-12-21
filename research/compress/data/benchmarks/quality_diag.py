"""Where does the short pair model lose quality? Three cheap diagnostics, bits per ORIGINAL byte on the held-out residual
streams of pair_eval.py (enwik8, pairlogs, agent, syslog: the GB archive's LM input at S = 4,096, splice markers in, markers not
counted). Writes data/benchmarks/results/quality_diag/.

score   one model on the sets, segments cut on the p4096_a1bg event grid ("ev": the stream packed with the dictionary as
        pair_eval --mode ev does, then cut every --seg events). A pair model codes those events; a literal model codes the
        original tokens of the SAME segments (each event segment unpacked), so a literal and a packed row see identical segment
        boundaries and original tokens, and both are divided by the set's original bytes. --cut tok instead: --seg original
        tokens per segment (pair_eval --mode tok for a literal model at --seg 4096, the sanity check).
        --qat SPEC|none overrides the checkpoint's QAT spec; --master lora_last.pt loads the run's fp32 master weights (layer
        matrices, norms, pair rows) over the merged (int8-grid) ones. Also bits per position bucket inside the segment.
int     the integer file (intv3_ref.IntV3, the coder's exact CDF, 2^30 total) on the first --max-segs ev segments of each set,
        against the QAT float forward on the same segments.
logs    D3: train-log bits per original token per 500-step bin, cosine LR schedule, eval checkpoints; D4 data mix from the log.
summary summary.json: every score run's bpb per set, the Fig. 2a weighting (geometric, 3/4 PairLogs + 1/4 enwik8; "fig2a_ratio" is
        8 / that model-only bpb, copies left out, so it is not the archive ratio), % vs pair_v26p4096 ev4096, bits per event by
        position, and for 8K rows the share of bits that positions 4,096-8,191 save against the 2,048-4,095 rate.
Jobs (2026-12-11): slurm_scripts/il02_quality_diag.sbatch, jobs 2676239-2676247 (one GPU each, 2.6 GPU-h in all).
Run (1 GPU): .venv/bin/python data/benchmarks/quality_diag.py score --model DIR --name TAG [--seg 4096 8192] [--qat none] [--master PT]
"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data/benchmarks"))
OUT = ROOT / "data/benchmarks/results/quality_diag"
DICT = "/data20/chandan.singh/models/ilogs-pairs/p4096_a1bg"
BUCKETS = [0, 64, 256, 1024, 2048, 4096, 8192, 16384]
SETS = ["enwik8", "pairlogs", "agent", "syslog"]
BITS = Path("/data20/chandan.singh/results/quality_diag_bits")  # score --save-bits output


def segments(name, tok, seg, cut, pd_model):
    """(list of int64 segments the model codes, original bytes, original tokens per segment list)."""
    import pair_eval as PE
    from ilogs_research.finetune import pairs as PP
    segs4k, nbytes = PE.stream_of(name, tok)
    stream = np.concatenate(segs4k)
    if cut == "tok":
        assert pd_model.N == 0, "--cut tok is for literal models"
        out = [stream[i:i + seg] for i in range(0, len(stream), seg)]
        return out, nbytes
    grid = PP.PairDict(DICT)
    ev, st = grid.pack(stream)
    bounds = list(range(0, len(ev), seg)) + [len(ev)]
    if pd_model.N:
        assert pd_model.sha256 == grid.sha256
        return [ev[a:b] for a, b in zip(bounds[:-1], bounds[1:])], nbytes
    stt = np.append(st, len(stream))
    return [stream[stt[a]:stt[b]] for a, b in zip(bounds[:-1], bounds[1:])], nbytes


def load_model(a):
    from ilogs_research.finetune import qwen3 as Q, pairs as PP, prepare as P
    cfg = json.loads((Path(a.model) / "config.json").read_text())
    spec = ",".join(f"{k}={v}" for k, v in cfg.get("ilogs_qat", {}).items())
    if a.qat is not None:
        spec = "" if a.qat == "none" else a.qat
    tok = P.tokenizer(a.model)
    model = Q.load(a.model, 0, 0, torch.device("cuda"), attn="fa4")
    if "e=" in spec:  # as pair_eval: the embedding's int8 rows (and model.embed_int, which the pair / marker rows round with)
        Q.embed_qat(model, dict(x.split("=") for x in spec.split(","))["e"])
    master = None
    if a.master:  # the fp32 masters the run trained (train.py: trainable_parameters() after enable_full_ft, + marker, + pair rows)
        model.enable_full_ft()
        params = model.trainable_parameters()
        st = torch.load(a.master, map_location="cpu", weights_only=False)["lora"]
        rest = st[len(params):]
        assert all(p.shape == v.shape for p, v in zip(params, st)), "master layout differs"
        with torch.no_grad():
            for p, v in zip(params, st):
                p.data.copy_(v.to(p.device))
            got = []
            if rest and tuple(rest[0].shape) == (1, model.embed.shape[1]):  # the splice marker's trained input row
                from ilogs_research.finetune.splice import MARKER
                model.enable_marker(MARKER).data.copy_(rest[0].cuda()); got.append("marker")
            for nm in ("pair_in", "pair_out"):
                t = getattr(model, nm, None)
                hit = [v for v in rest if t is not None and v.shape == t.shape]
                if hit:  # pair_in then pair_out in enable_pairs' order (same shape: take them in order)
                    v = hit[0] if nm == "pair_in" or len(hit) == 1 else hit[1]
                    t.data.copy_(v.to(t.device, t.dtype)); got.append(nm)
        for p in model.parameters():
            p.requires_grad_(False)
        master = dict(path=a.master, trunk_tensors=len(params), rest=[list(v.shape) for v in rest], pair_rows_loaded=got)
    pmeta = cfg.get("ilogs_pairs")
    pd = PP.PairDict(pmeta["path"]) if pmeta else PP.PairDict("none")
    Q.set_qat(spec or None)
    Q.MAX_UNIT = 32769
    return model, tok, pd, spec, cfg, master


def bits_of(model, e, eos):
    """(bits per label event [n] float64 numpy) of one segment: [EOS] first, markers inputs only."""
    from ilogs_research.finetune import pairs as PP
    from ilogs_research.finetune.splice import MARKER
    n = len(e)
    T = -(-(n + 1) // 128) * 128
    ids = np.full(T, eos, np.int64); ids[1:n + 1] = e
    lab = np.full(T, -100, np.int64); lab[:n] = np.where(e == MARKER, -100, e)
    pos = np.arange(T, dtype=np.int64); doc = np.zeros(T, np.int32); doc[n + 1:] = 1
    ids_t, pos_t, doc_t, lab_t = (torch.from_numpy(x)[None].cuda() for x in (ids, pos, doc, lab))
    return PP.event_bits(model, ids_t, pos_t, doc_t, lab_t, T).cpu().numpy()[:n]


def cmd_score(a):
    from ilogs_research.finetune import pairs as PP
    from ilogs_research.finetune.splice import MARKER
    model, tok, pd, spec, cfg, master = load_model(a)
    eos = tok.eos_token_id
    od = OUT / "score" / a.name
    od.mkdir(parents=True, exist_ok=True)
    for name in a.sets:
        for seg in a.seg:
            f = od / f"{name}_{a.cut}{seg}.json"
            fb = BITS / a.name / f"{name}_{a.cut}{seg}_bits.npz"  # --save-bits (il02-sink): per-event bits of every segment (outside the repo: ~30 MB each)
            if f.exists() and (not a.save_bits or fb.exists()):
                continue
            t0 = time.time()
            segs, nbytes = segments(name, tok, seg, a.cut, pd)
            bits = n_ev = n_tok = 0.0
            bb = np.zeros(len(BUCKETS) - 1); bn = np.zeros(len(BUCKETS) - 1)
            allb = []
            for e in segs:
                b = bits_of(model, e, eos)
                if a.save_bits:
                    allb.append(np.where(e == MARKER, 0.0, b).astype(np.float32))
                bits += float(b.sum())
                c = e != MARKER
                n_ev += int(c.sum()); n_tok += int(c.sum() + (e >= PP.BASE).sum())
                ix = np.searchsorted(BUCKETS, np.arange(len(e)), side="right") - 1
                np.add.at(bb, ix, b); np.add.at(bn, ix, c.astype(float))
            r = dict(model=a.model, name=a.name, set=name, cut=a.cut, seg=seg, packed=bool(pd.N), qat=spec, master=master,
                     windows=cfg.get("ilogs_windows") or cfg.get("ilogs_window"), segments=len(segs), bytes=nbytes,
                     orig_tokens=int(n_tok), events=int(n_ev), bits=round(bits, 1), bpb=round(bits / nbytes, 6),
                     by_position={f"{lo}-{hi}": dict(events=int(n_), bits_per_event=round(float(b_ / n_), 5))
                                  for lo, hi, b_, n_ in zip(BUCKETS[:-1], BUCKETS[1:], bb, bn) if n_},
                     seconds=round(time.time() - t0))
            f.write_text(json.dumps(r, indent=1) + "\n")
            if a.save_bits:
                fb.parent.mkdir(parents=True, exist_ok=True)
            if a.save_bits:  # bits per event (0 at markers) concatenated, segment lengths, marker mask
                np.savez_compressed(fb, bits=np.concatenate(allb), lens=np.array([len(e) for e in segs]),
                                    scored=np.concatenate([e != MARKER for e in segs]))
            print(name, seg, {k: r[k] for k in ("bpb", "segments", "events", "orig_tokens", "seconds")}, flush=True)


def cmd_int(a):
    """D1 integer cost: int file bits (exact coder CDF) vs QAT float bits on the same ev4096 segments."""
    from ilogs.engine.intv3_ref import IntV3
    from ilogs_research.finetune.splice import MARKER
    a.qat, a.master = None, None
    model, tok, pd, spec, cfg, _ = load_model(a)
    eos = tok.eos_token_id
    ref = IntV3(a.int, "cuda")
    res = dict(int=a.int, model=a.model, qat=spec, seg=a.seg[0], max_segs=a.max_segs, sets={})
    f = OUT / f"d1_int_{a.name}.json"
    for name in a.sets:
        t0 = time.time()
        segs, nbytes = segments(name, tok, a.seg[0], "ev", pd)
        # spread the subset over the set: every k-th segment
        k = max(1, len(segs) // a.max_segs)
        sub = segs[::k][:a.max_segs]
        bi = bq = 0.0; n = 0
        with torch.no_grad():
            for e in sub:
                bq += float(bits_of(model, e, eos).sum())
                ids = torch.from_numpy(np.concatenate([[eos], e])).cuda()
                T = len(e)
                x = ref.forward(ids[None, :T])[0]
                nxt = ids[1:T + 1]
                for c in range(0, T, 512):
                    tg = nxt[c:c + 512]
                    lo, hi = ref.bounds(ref.logits(x[c:c + 512]), tg)
                    w = (tg != MARKER).double()
                    bi += float((-(torch.log2((hi - lo).double()) - 30) * w).sum())
                n += int((e != MARKER).sum())
        res["sets"][name] = dict(segments=len(sub), of=len(segs), events=n, int_bits=round(bi, 1), qat_bits=round(bq, 1),
                                 int_vs_qat_pct=round(100 * (bi / bq - 1), 4), seconds=round(time.time() - t0))
        print(name, res["sets"][name], flush=True)
        f.write_text(json.dumps(res, indent=1) + "\n")


RUNS = "/data20/chandan.singh/runs/lp03_ft"


def cmd_logs(a):
    """D3 train curves (bits per original token of the training batches, CE part, 500-step bins) and the data mix."""
    out = {}
    for run in a.runs:
        L = [json.loads(x) for x in open(f"{RUNS}/{run}/log.jsonl")]
        args = json.loads(Path(f"{RUNS}/{run}/args.json").read_text())
        tr = [r for r in L if r.get("event") == "train"]
        data = [r for r in L if r.get("event") == "data"][-1]
        steps = args["steps"]
        bins = {}
        for r in tr:
            b = (r["step"] - 1) // 500
            bins.setdefault(b, []).append(r.get("bits_per_orig_token", r["step_bits_mean"]))  # literal runs: step_bits_mean is per token
        curve = [dict(steps=f"{500 * b}-{500 * (b + 1)}", bits_per_orig_token=round(float(np.mean(v)), 4), n=len(v)) for b, v in sorted(bins.items())]
        evals = [dict(step=r["step"], **{k: r[k] for k in ("agent_mean", "zbench_pairlogs", "zbench_pairlogs_long", "zbench_loghub", "zbench_enwik8") if k in r})
                 for r in L if r.get("event") == "eval"]
        lr = lambda s: min(1, (s + 1) / args["warmup"]) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))  # noqa: E731
        tps = data["tokens_per_step"]
        tp = data["tokens_per_source"] if isinstance(data["tokens_per_source"], dict) else eval(data["tokens_per_source"])  # noqa: S307
        gen = set(data["general"]); syslog = set(args.get("tokonly_sources") or [])
        grp = {"general text/code (fineweb, code, struct, multiling)": gen, "system logs (tokonly: clp_*, loghub-like, syslog)": syslog}
        mix = {}
        tot = sum(tp.values())
        for g, s in grp.items():
            mix[g] = dict(sources=len(s & set(tp)), tokens=int(sum(v for k, v in tp.items() if k in s)))
        other = set(tp) - gen - syslog
        mix["agent traces"] = dict(sources=len(other), tokens=int(sum(tp[k] for k in other)))
        for v in mix.values():
            v["share"] = round(v["tokens"] / tot, 4)
        out[run] = dict(start=args["model"], steps=steps, lr=args["lr"], warmup=args["warmup"], seed=args["seed"], teacher=args.get("teacher"),
                        kd_alpha=args.get("kd_alpha"), schedule="cosine from lr to 0.1 lr over --steps (restarts at every heal: LambdaLR from step 0)",
                        lr_mult_at=dict((str(s), round(lr(s), 3)) for s in (0, steps // 4, steps // 2, 3 * steps // 4, steps)),
                        tokens_per_step=tps, train_tokens_per_pass=data["train_tokens"], steps_per_pass=data["steps_per_pass"],
                        epochs_at_end=round(steps / data["steps_per_pass"], 3), general_batch_share=round(data["general_batches"] / data["batches"], 4),
                        cuts=data["cuts"], mix=mix, curve=curve, evals=evals)
    (OUT / "d3_logs.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out.items():
        print(k, v["mix"], v["epochs_at_end"])


REF = ("pair_v26p4096", 4096)


def cmd_summary(a):
    """Tables of every score run: bpb per set, the Fig. 2a weighting (geometric: 3/4 PairLogs, 1/4 enwik8), % vs REF, and
    bits per event by position bucket (averaged over the four sets, weighted by events)."""
    rows = {}
    for f in sorted((OUT / "score").glob("*/*.json")):
        r = json.loads(f.read_text())
        rows.setdefault((r["name"], r["seg"]), {})[r["set"]] = r
    pp = OUT.parents[0] / "pair_pack"  # pair_eval runs already on disk (same path, ev4096)
    for tag in ("v27g_merged_step2500",):
        for f in sorted((pp / tag).glob("*_ev4096.json")):
            r = json.loads(f.read_text())
            rows.setdefault((tag, 4096), {})[r["set"]] = dict(r, by_position={})
    def fig2a(d):
        return math.exp(0.75 * math.log(d["pairlogs"]["bpb"]) + 0.25 * math.log(d["enwik8"]["bpb"])) if all(k in d for k in ("pairlogs", "enwik8")) else None
    ref = rows[REF]
    out = []
    for (name, seg), d in sorted(rows.items()):
        e = dict(name=name, seg=seg, packed=next(iter(d.values())).get("packed", True), qat=next(iter(d.values())).get("qat"),
                 bpb={k: d[k]["bpb"] for k in SETS if k in d}, fig2a_bpb=fig2a(d))
        e["pct_vs_ref"] = {k: round(100 * (d[k]["bpb"] / ref[k]["bpb"] - 1), 3) for k in SETS if k in d and k in ref}
        if e["fig2a_bpb"] and fig2a(ref):
            e["fig2a_ratio"] = round(8 / e["fig2a_bpb"], 3)
            e["pct_vs_ref"]["fig2a"] = round(100 * (e["fig2a_bpb"] / fig2a(ref) - 1), 3)
        bk = {}
        for k in d.values():
            for b, v in (k.get("by_position") or {}).items():
                t = bk.setdefault(b, [0.0, 0])
                t[0] += v["bits_per_event"] * v["events"]; t[1] += v["events"]
        e["bits_per_event_by_position"] = {b: round(t[0] / t[1], 4) for b, t in bk.items()}
        if seg == 8192 and "4096-8192" in bk:  # what positions 4,096-8,191 (events; tokens for literal rows) gain over the 2,048-4,095 rate
            tot = sum(t[0] for t in bk.values())
            r1, r2 = bk["2048-4096"][0] / bk["2048-4096"][1], bk["4096-8192"][0] / bk["4096-8192"][1]
            e["beyond_4k_gain_pct_of_bits"] = round(100 * bk["4096-8192"][1] * (r1 - r2) / tot, 3)
        e["bits_per_orig_token_by_position_note"] = "literal rows: events are original tokens; packed rows: events"
        out.append(e)
    (OUT / "summary.json").write_text(json.dumps(dict(ref=REF, fig2a="geometric mean of bpb, 3/4 pairlogs + 1/4 enwik8 (bpb ratio 8 / that)", rows=out), indent=1) + "\n")
    for e in out:
        print(f"{e['name']:32s} {e['seg']:5d} " + " ".join(f"{k}={v:.4f}" for k, v in e["bpb"].items()) + f"  fig2a={e.get('fig2a_ratio')}  " + str(e["pct_vs_ref"]))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("score", "int"):
        p = sub.add_parser(c)
        p.add_argument("--model", required=True)
        p.add_argument("--name", required=True)
        p.add_argument("--sets", nargs="+", default=SETS)
        p.add_argument("--seg", nargs="+", type=int, default=[4096])
        if c == "score":
            p.add_argument("--cut", default="ev", choices=["ev", "tok"])
            p.add_argument("--qat", default=None)
            p.add_argument("--master", default=None)
            p.add_argument("--save-bits", action="store_true", help="also <set>_ev<seg>_bits.npz: per-event bits of every segment (il02-sink band split)")
        else:
            p.add_argument("--int", required=True)
            p.add_argument("--max-segs", type=int, default=6)
    sub.add_parser("summary")
    p = sub.add_parser("logs")
    p.add_argument("--runs", nargs="+", default=["pair_v26p4096", "v27g_heal", "v26s10_heal", "v15c_heal", "v18wc_long"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    dict(score=cmd_score, int=cmd_int, logs=cmd_logs, summary=cmd_summary)[a.cmd](a)


if __name__ == "__main__":
    main()
