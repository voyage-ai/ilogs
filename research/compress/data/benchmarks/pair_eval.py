"""Packed eval of token-pair models (research/compress/ilogs_research/finetune/pairs.py): bits per ORIGINAL byte on held-out GB residual streams.

Sets (the archive's LM input after the GB copy parse, splice marker B before the first residual token after each hole):
  enwik8, pairlogs   /data20/chandan.singh/runs/specx/streams/{set}_32_4096.npz (32 MiB of each, 4,096-token segments)
  agent, syslog      heldout_agent / heldout_syslog (heldout_sets.json): zip_tokens without dedup, then gb_archive.parse at
                     S = 4,096 (m_far 64, m_near 192) and markers, as splice_damage.py builds them
Segments: --mode tok: the archive's 4,096-residual-token segments, each packed with the canonical rule (pairs never cross a
segment or a marker); --mode ev: the residual stream re-cut into segments of 4,096 events (more original tokens each).
Each segment is one row ([EOS] first, positions = event index). Bits = -log2 q(event) over the model's whole head (V + N
rows); markers are inputs only (not counted). bits per original byte = sum of bits / the set's original bytes (copy lists
are the same for every model and are left out). events_per_token = coded events / coded original tokens.
A literal model (no ilogs_pairs in its config) is scored on the unpacked stream (--mode tok only).
--perset K: per-archive dictionaries, the K most frequent pairs of each set's own residual stream (pairs.top_pairs); the pair
rows come from the checkpoint's composer (config ilogs_pair_compose, composer.pt: compositional rows, train.py --pair-compose)
or, without one, from --init (untrained rows on the model's layers). Files then end in _perset<K>.
Run (1 GPU): .venv/bin/python data/benchmarks/pair_eval.py --model DIR --name TAG [--sets enwik8 pairlogs agent syslog] [--mode tok ev]
Writes data/benchmarks/results/pair_pack/<TAG>/<set>_<mode>4096.json (skips existing files).
"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs_research.finetune import qwen3 as Q, pairs as PP  # noqa: E402
from ilogs_research.finetune.splice import MARKER  # noqa: E402

OUT = ROOT / "data/benchmarks/results/pair_pack"
STREAMS = "/data20/chandan.singh/runs/specx/streams/{}_32_4096.npz"
S = 4096


def stream_of(name, tok):
    """(list of segments (int64 arrays, markers included), original bytes)."""
    if name in ("enwik8", "pairlogs"):
        z = np.load(STREAMS.format(name))
        info = json.loads(str(z["info"]))
        y, sg = z["y"].astype(np.int64), z["seg"]
        return np.split(y, np.flatnonzero(np.diff(sg)) + 1), int(info["bytes"])
    from ilogs_research.finetune import heldout_eval as H
    from ilogs_research.finetune.prepare_zip import zip_tokens
    from ilogs.archive.gb import parse
    sets = json.loads(H.SETS.read_text())["sets"]
    texts = [t for _, t in H.read_docs(sets["heldout_" + name]["docs"])]
    G = np.concatenate([np.asarray(zip_tokens(tok, t, 8192, 0, 0)[0], np.int64) for t in texts])
    nbytes = sum(len(t.encode("utf-8")) for t in texts)
    keep, _ = parse(G.astype(np.int32), S, 64, 192)
    first = np.zeros(len(G), bool); first[1:] = keep[1:] & ~keep[:-1]
    pos = np.flatnonzero(keep)
    at = np.flatnonzero(first[pos])
    stream = np.insert(G[keep], at, MARKER)
    return [stream[i:i + S] for i in range(0, len(stream), S)], nbytes  # S residual ids per segment (markers counted), as the npz streams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--sets", nargs="+", default=["enwik8", "pairlogs", "agent", "syslog"])
    ap.add_argument("--mode", nargs="+", default=["tok"], choices=["tok", "ev"])
    ap.add_argument("--pairs", default=None, help="score a literal checkpoint's events with this dict (no pair rows: pairs get the head rows of an untrained init)")
    ap.add_argument("--init", default=None, help="with --pairs: untrained pair rows of this init (qwen3.enable_pairs), the step-0 probe")
    ap.add_argument("--perset", type=int, default=0, help="per-archive dictionary of this many pairs per set (see above)")
    ap.add_argument("--hybrid", default=None, help="with --perset and a c1 composer model: a pair checkpoint with a trained shared dictionary "
                    "(pair_p4096/merged); pairs of the per-set dictionary that are in it take its trained int8 rows, the others c1 rows")
    ap.add_argument("--hybrid-mode", default="hybrid", choices=["hybrid", "union"],
                    help="hybrid: the set's top K pairs; union: the shared pairs present in the set first, then the set's top other pairs, K in all")
    ap.add_argument("--save-dicts", default=None, help="with --perset: write each set's dictionary to <dir>/perset<K>_<set>/pairs.npy (int packaging, rule c1)")
    a = ap.parse_args()
    from ilogs_research.finetune import prepare as P
    cfg = json.loads((Path(a.model) / "config.json").read_text())
    spec = ",".join(f"{k}={v}" for k, v in cfg.get("ilogs_qat", {}).items())
    tok = P.tokenizer(a.model)
    eos = tok.eos_token_id
    model = Q.load(a.model, 0, 0, torch.device("cuda"), attn="fa4")
    if "e=" in spec:
        Q.embed_qat(model, dict(x.split("=") for x in spec.split(","))["e"])
    pmeta = cfg.get("ilogs_pairs")
    if pmeta:
        pd = PP.PairDict(pmeta["path"])
        assert pd.sha256 == pmeta["sha256"], "dictionary changed since training"
    elif a.pairs:
        pd = PP.PairDict(a.pairs)
        model.enable_pairs(pd.pairs, a.init or "untied")
    else:
        pd = PP.PairDict("none")
    comp = None
    if cfg.get("ilogs_pair_compose"):
        cc = cfg["ilogs_pair_compose"]
        comp = PP.IntComposer(cfg["hidden_size"], cc["r"]).cuda()
        comp.load_state_dict(torch.load(Path(a.model) / cc["composer"]))
    Q.set_qat(spec or None)
    Q.MAX_UNIT = 8193 * 2
    suf = (f"_perset{a.perset}" if a.perset else "") + (f"_{a.hybrid_mode}" if a.hybrid else "")
    shared = None
    if a.hybrid:  # the shared dictionary's trained rows on the int8 grid (as the int file holds them: w m 2^E)
        from safetensors.torch import load_file
        hc = json.loads((Path(a.hybrid) / "config.json").read_text())["ilogs_pairs"]
        w8 = load_file(str(Path(a.hybrid) / "model_int8.safetensors"))
        E8 = int(w8["model.embed_tokens.weight.log2step"])
        Vh = w8["model.embed_tokens.weight.int8"].shape[0] - int(hc["n"])
        sp = np.load(Path(hc["path"]) / "pairs.npy").astype(np.int64)
        sh_out = (w8["model.embed_tokens.weight.int8"][Vh:].double() * w8["model.embed_tokens.weight.m"].reshape(-1)[Vh:, None].double() * 2.0 ** E8).float()
        sh_in = (w8["ilogs.pair_in.weight.int8"].double() * w8["ilogs.pair_in.weight.m"].reshape(-1)[:, None].double() * 2.0 ** E8).float()
        shared = dict(keys={(int(x), int(y)): i for i, (x, y) in enumerate(sp)}, out=sh_out.cuda(), inp=sh_in.cuda(), E=E8)
    od = OUT / a.name
    od.mkdir(parents=True, exist_ok=True)
    for name in a.sets:
        todo = [m for m in a.mode if not (od / f"{name}_{m}{S}{suf}.json").exists() and (m == "tok" or pd.N or a.perset)]
        if not todo:
            continue
        segs, nbytes = stream_of(name, tok)
        hy = None
        if a.perset:  # this set's own dictionary; rows from the composer (rounded once at load) or an untrained init
            if shared is not None and a.hybrid_mode == "union":
                rk = PP.top_pairs(segs, 1 << 20)
                ins = np.array([(int(x), int(y)) in shared["keys"] for x, y in rk])
                sel = np.sort(np.concatenate([np.flatnonzero(ins)[:a.perset], np.flatnonzero(~ins)[:max(0, a.perset - int(ins.sum()))]]))
                pd = PP.PairDict(None, pairs=rk[sel])
            else:
                pd = PP.PairDict(None, pairs=PP.top_pairs(segs, a.perset))
            if a.save_dicts:
                dd = Path(a.save_dicts) / f"perset{a.perset}_{name}"
                if not (dd / "pairs.npy").exists():
                    dd.mkdir(parents=True, exist_ok=True)
                    np.save(dd / "pairs.npy", pd.pairs.astype(np.int32))
                    (dd / "meta.json").write_text(json.dumps(dict(set=name, n=int(pd.N), rule="top pairs of the set's residual stream (pairs.top_pairs)",
                                                                   segments=S, sha256_pairs_i4=pd.sha256), indent=1))
            if comp is not None:
                with torch.no_grad():  # rule c1 on the exported integer weights (pairs.c1_rows), checked equal to the training forward
                    q, _, mm_, E = model.embed_int
                    pr = torch.as_tensor(pd.pairs, device="cuda")
                    u = q.long() * mm_.long()
                    cw = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in torch.load(Path(a.model) / "composer_c1.pt").items()}
                    x, w, m = PP.c1_rows(cw, u[pr[:, 0]], u[pr[:, 1]], 16 + E)
                    fin, gout = (x.double() / 2 ** 16).float(), (w * m[:, None] * 2.0 ** E).float()
                    fx, fw = PP.compose_float_rows(comp, model, pd.pairs)
                    c1_match = bool(torch.equal(fx, fin) and torch.equal(fw, gout))
                hy = None
                if shared is not None:  # rows of shared pairs from the trained checkpoint
                    assert shared["E"] == E
                    j = [shared["keys"].get((int(x), int(y)), -1) for x, y in pd.pairs]
                    hy = torch.as_tensor(np.array(j) >= 0, device="cuda")
                    jj = torch.as_tensor(np.maximum(np.array(j), 0), device="cuda")
                    fin = torch.where(hy[:, None], shared["inp"][jj], fin)
                    gout = torch.where(hy[:, None], shared["out"][jj], gout)
                model.enable_pairs(pd.pairs, "untied", rows=(fin, gout))
                model.pair_exact = True
            else:
                model.enable_pairs(pd.pairs, a.init or "untied")
        for mode in todo:
            t0 = time.time()
            if mode == "tok":
                packed = [pd.pack(t)[0] for t in segs]
            else:
                ev = pd.pack(np.concatenate(segs))[0]
                packed = [ev[i:i + S] for i in range(0, len(ev), S)]
            bits = n_ev = n_tok = n_pair = 0.0
            cls = dict(token=[0.0, 0], shared_row=[0.0, 0], composed_row=[0.0, 0])  # bits, events by the label's row kind
            for e in packed:
                n = len(e)
                T = -(-(n + 1) // 128) * 128
                ids = np.full(T, eos, np.int64); ids[1:n + 1] = e
                lab = np.full(T, -100, np.int64); lab[:n] = np.where(e == MARKER, -100, e)
                pos = np.arange(T, dtype=np.int64); doc = np.zeros(T, np.int32); doc[n + 1:] = 1
                ids_t, pos_t, doc_t, lab_t = (torch.from_numpy(x)[None].cuda() for x in (ids, pos, doc, lab))
                eb = PP.event_bits(model, ids_t, pos_t, doc_t, lab_t, T)
                bits += float(eb.sum())
                if hy is not None:
                    lt = lab_t.reshape(-1)
                    isp = lt >= PP.BASE
                    sr = isp & hy[(lt - PP.BASE).clamp(min=0, max=len(hy) - 1)]
                    for k_, msk in (("token", (lt >= 0) & ~isp), ("shared_row", sr), ("composed_row", isp & ~sr)):
                        cls[k_][0] += float(eb[msk].sum()); cls[k_][1] += int(msk.sum())
                c = e != MARKER
                n_ev += int(c.sum()); n_pair += int((e >= PP.BASE).sum()); n_tok += int(c.sum() + (e >= PP.BASE).sum())
            r = dict(model=a.model, name=a.name, set=name, mode=mode, S=S, segments=len(packed), bytes=nbytes, orig_tokens=int(n_tok),
                     events=int(n_ev), pair_events=int(n_pair), events_per_token=round(n_ev / n_tok, 5), bits=round(bits, 1),
                     bpb=round(bits / nbytes, 6), bits_per_orig_token=round(bits / n_tok, 5), dict=pd.meta(), qat=spec,
                     init=(pmeta or {}).get("init") or (a.init if a.pairs else None), seconds=round(time.time() - t0),
                     perset=a.perset, rows="c1" if (a.perset and comp is not None) else None,
                     c1_matches_training_forward=c1_match if (a.perset and comp is not None) else None,
                     **(dict(hybrid=a.hybrid, hybrid_mode=a.hybrid_mode, shared_pairs_in_dict=int(hy.sum()),
                             bits_by_class={k_: dict(bits=round(v[0], 1), events=v[1], bits_per_event=round(v[0] / max(v[1], 1), 4)) for k_, v in cls.items()})
                        if hy is not None else {}))
            (od / f"{name}_{mode}{S}{suf}.json").write_text(json.dumps(r, indent=1) + "\n")
            print(name, mode, {k: r[k] for k in ("bpb", "events_per_token", "segments", "seconds")}, flush=True)


if __name__ == "__main__":
    main()
