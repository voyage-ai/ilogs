"""Splice damage of a float coder model on held-out data (v15 item 1; the definitions of dedup_damage.py, on the frozen
held-out sets instead of training sources, with the model's QAT forward instead of the v13 integer engine).

Per set (heldout_agent, heldout_syslog: the frozen documents of heldout_sets.json, main view, in file order): every document
hoisted and tokenized as the coder does (prepare_zip.zip_tokens without dedup), concatenated into one chunk G.
  orig  G cut into S-token segments, every token scored (bits0)
  gb    ilogs v15's GB dedup: one parse over G (gb_archive.parse, m_far 64, m_near 192, segment S); the residual stream cut
        into S-token segments. --marker B: one marker token (splice.MARKER) before the first residual token after each
        hole; the marker is an input only (its own bits are not counted, positions count it). --tail K (v16 probe E, an upper
        bound): the last K removed tokens of each hole follow the marker, also inputs only (the decoder has them: copies
        are expanded from earlier text).
For each residual token: extra = its bits in gb - its bits in orig; distance after the last hole: 1 for the first residual
token after a removed run (dedup_damage.py's rule). Reports extra bits per token at distances 1..16 and in the bins 17-64,
65-256, > 256 (or no hole), the total extra bits per hole (sum of extra over all residual tokens / holes), holes per 1,000
residual tokens, and bits per byte of both streams.
Run (1 GPU): .venv/bin/python data/benchmarks/splice_damage.py --model DIR --name TAG [--marker A|B] [--S 8192 32768]
  [--windows "1:4096;0,2:256"] [--kv-share "8:1,14:6"] (untrained per-layer window override, qwen3.set_layer_windows; globals allowed) [--out DIR]
  [--k4-layers 3,10 --qat <spec>,g=k4] (QAT g=k4 on these stored layers whatever their window: K4 keys on them only)
Writes data/benchmarks/results/v15_splice/damage_<TAG>_<marker>.json (or --out).
"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs_research.finetune import heldout_eval as H, qwen3 as Q, prepare as P  # noqa: E402
from ilogs_research.finetune.prepare_zip import zip_tokens  # noqa: E402
from ilogs_research.finetune.splice import MARKER  # noqa: E402
from ilogs_research.finetune.kernels import WINDOW  # noqa: E402
from ilogs.archive.gb import parse  # noqa: E402

OUT = ROOT / "data/benchmarks/results/v15_splice"
SETS = ("heldout_agent", "heldout_syslog")
BINS = [(17, 64), (65, 256), (257, 1 << 60)]


def bits_of(model, stream, S, eos, skip=None):
    """bits per token of stream cut into S-token segments ([EOS] first in each, positions from 0); skip: tokens whose
    bits are not needed (markers) get nan."""
    out = np.full(len(stream), np.nan)
    T = -(-(S + 1) // 128) * 128
    for a in range(0, len(stream), S):
        seg = stream[a:a + S]
        n = len(seg)
        ids = np.full(T, eos, np.int64); ids[1:n + 1] = seg
        pos = np.arange(T, dtype=np.int64)
        doc = np.zeros(T, np.int32); doc[n + 1:] = 1
        ids_t, pos_t, doc_t = (torch.from_numpy(x)[None].cuda() for x in (ids, pos, doc))
        with torch.no_grad():
            h = model.hidden(ids_t, pos_t, model.make_mask(doc_t, T, pos_t))[0, :n]
            for c in range(0, n, 4096):
                lg = (h[c:c + 4096] @ model.embed.t()).float()
                y = torch.from_numpy(seg[c:c + 4096].astype(np.int64)).cuda()
                nll = torch.logsumexp(lg, -1) - lg.gather(1, y[:, None])[:, 0]
                out[a + c:a + c + len(y)] = (nll / math.log(2)).double().cpu().numpy()
    if skip is not None:
        out[skip] = np.nan
    return out


def table(rows):
    """rows: [(label, damage tag, marker, heldout name)] -> summary.json and printed lines: extra bits at distances 1, 2, 3-4,
    5-8, 9-16 (token means), extra bits per hole within the first 16 and in total, held-out bpb_copies."""
    hd = ROOT / "data/agent_logs/results/heldout"
    out = []
    for label, tag, mk, hname in rows:
        d = json.loads((OUT / f"damage_{tag}_{mk}.json").read_text())
        h = json.loads((hd / f"{hname}.json").read_text())["sets"] if (hd / f"{hname}.json").exists() else {}
        for name in SETS:
            for S, r in d["sets"][name].items():
                by = r["by_distance"]

                def mean(ks):
                    t = sum(by[k]["tokens"] for k in ks)
                    return round(sum(by[k]["tokens"] * by[k]["extra_per_token"] for k in ks) / t, 3)
                out.append(dict(model=label, marker=mk, set=name, S=int(S), holes=r["holes"],
                                d1=mean(["1"]), d2=mean(["2"]), d3_4=mean(["3", "4"]), d5_8=mean([str(k) for k in range(5, 9)]),
                                d9_16=mean([str(k) for k in range(9, 17)]), per_hole_first16=r["extra_bits_per_hole_first16"],
                                per_hole_total=r["extra_bits_per_hole"], bpb_orig=r["bpb_orig"], bpb_gb_llm=r["bpb_gb_llm"],
                                heldout_bpb_copies={k: v["bpb_copies"] for k, v in h.items() if "bpb_copies" in v}))
    (OUT / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    for o in out:
        print({k: v for k, v in o.items() if k != "heldout_bpb_copies"})


def main():
    if sys.argv[1:2] == ["--table"]:  # --table: the summary of the probe round (models of il02_v15_splice_probe.sh)
        return table([("v14.1", "v141", "A", "v141_ref"), ("v14.1", "v141", "B", "v141_ref"), ("probe none", "splicenone", "A", "splice_none"),
                      ("probe none", "splicenone", "B", "splice_none"), ("probe A", "spliceA", "A", "splice_A"), ("probe A", "spliceA", "B", "splice_A"),
                      ("probe B", "spliceB", "A", "splice_B"), ("probe B", "spliceB", "B", "splice_B")])
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--marker", default="A", choices=["A", "B"])
    ap.add_argument("--S", type=int, nargs="+", default=[8192, 32768])
    ap.add_argument("--tail", type=int, default=0, help="also feed the last K removed tokens of each hole (after the marker) as uncoded inputs")
    ap.add_argument("--windows", default=None, help="per-layer window override on stored layers 'I,J:W[;K:W]' (a global layer becomes windowed)")
    ap.add_argument("--kv-share", default=None, help="untrained cross-layer KV sharing 'R:S[,R:S]' (qwen3.set_kv_share)")
    ap.add_argument("--out", default=None, help="result dir (default results/v15_splice)")
    ap.add_argument("--k4-layers", default=None, help="stored layers 'I,J' that QAT g=k4 acts on (layer.glob = True), windowed or not")
    ap.add_argument("--qat", default=None, help="QAT spec of the forward (default: the checkpoint's ilogs_qat)")
    a = ap.parse_args()
    cfg = json.loads((Path(a.model) / "config.json").read_text())
    spec = a.qat if a.qat is not None else ",".join(f"{k}={v}" for k, v in cfg.get("ilogs_qat", {}).items())
    tok = P.tokenizer(a.model)
    eos = tok.eos_token_id
    model = Q.load(a.model, 0, 0, torch.device("cuda"), attn="fa4")
    if a.windows:
        Q.set_layer_windows(model, {int(i): int(g.split(":")[1]) for g in a.windows.split(";") for i in g.split(":")[0].split(",")})
        print("windows", model.config["ilogs_windows"], flush=True)
    if a.kv_share:
        Q.set_kv_share(model, {int(r): int(s_) for r, s_ in (x.split(":") for x in a.kv_share.split(","))})
        print("kv_share", model.config["ilogs_kv_share"], flush=True)
    if a.k4_layers:
        assert "g=k4" in spec, "--k4-layers needs g=k4 in --qat"
        for i in a.k4_layers.split(","):
            model.layers[int(i)].glob = True
    if "e=" in spec:
        Q.embed_qat(model, dict(x.split("=") for x in spec.split(","))["e"])
    Q.set_qat(spec or None)
    Q.MAX_UNIT = 32769
    sets = json.loads(H.SETS.read_text())["sets"]
    res = dict(model=a.model, name=a.name, windows=[0 if not l.window else (l.win or WINDOW) for l in model.layers], kv_heads=[l.nkv for l in model.layers], kv_share=model.config.get("ilogs_kv_share"), qat=spec, k4_layers=[i for i, l in enumerate(model.layers) if l.glob] if "g=k4" in spec else [], marker=a.marker, tail=a.tail, marker_id=MARKER if a.marker == "B" else None, dedup="gb_archive.parse m_far 64 m_near 192",
               sets={})
    for name in SETS:
        texts = [t for _, t in H.read_docs(sets[name]["docs"])]
        G = np.concatenate([np.asarray(zip_tokens(tok, t, 8192, 0, 0)[0], np.int64) for t in texts])
        nbytes = sum(len(t.encode("utf-8")) for t in texts)
        for S in a.S:
            t0 = time.time()
            keep, cp = parse(G.astype(np.int32), S, 64, 192)
            N = len(G)
            first = np.zeros(N, bool); first[1:] = keep[1:] & ~keep[:-1]
            first[0] = False
            res_ids = G[keep]
            pos = np.flatnonzero(keep)
            hole_before = first[pos]  # residual tokens that are the first after a hole
            at = np.flatnonzero(hole_before)
            if a.marker == "B" or a.tail:  # per hole: [marker] + the last --tail removed tokens, inputs only
                blk = np.stack([G[p - a.tail:p] for p in pos[at]]) if a.tail else np.zeros((len(at), 0), np.int64)
                if a.marker == "B":
                    blk = np.concatenate([np.full((len(at), 1), MARKER), blk], 1)
                obj = np.repeat(at, blk.shape[1])
                stream = np.insert(res_ids, obj, blk.ravel())
                is_mk = np.zeros(len(stream), bool); is_mk[obj + np.arange(len(obj))] = True
            else:
                stream, is_mk = res_ids, np.zeros(len(res_ids), bool)
            b0 = bits_of(model, G, S, eos)
            b = bits_of(model, stream, S, eos)[~is_mk]
            last = np.maximum.accumulate(np.where(first, np.arange(N), -1))[pos]
            dist = np.where(last >= 0, pos - last + 1, 1 << 61)
            d = b - b0[pos]
            holes = int(first.sum())
            by = {str(k): dict(tokens=int((dist == k).sum()), extra_per_token=round(float(d[dist == k].mean()), 4) if (dist == k).any() else None)
                  for k in range(1, 17)}
            for lo, hi in BINS:
                m = (dist >= lo) & (dist <= hi)
                by[f"{lo}-{hi if hi < 1 << 59 else 'inf'}"] = dict(tokens=int(m.sum()), extra_per_token=round(float(d[m].mean()), 4) if m.any() else None)
            r = dict(tokens=N, residual=int(len(res_ids)), holes=holes, holes_per_1k_residual=round(1000 * holes / len(res_ids), 3),
                     bpb_orig=round(float(b0.sum()) / nbytes, 5), bpb_gb_llm=round(float(b.sum()) / nbytes, 5),
                     removed_bits_orig=round(float(b0[~keep].sum()), 1), extra_bits_total=round(float(d.sum()), 1),
                     extra_bits_per_hole=round(float(d.sum()) / max(1, holes), 3),
                     extra_bits_per_hole_first16=round(float(d[dist <= 16].sum()) / max(1, holes), 3), by_distance=by, seconds=round(time.time() - t0))
            res["sets"].setdefault(name, {})[str(S)] = r
            print(name, S, {k: r[k] for k in ("holes", "holes_per_1k_residual", "extra_bits_per_hole", "bpb_orig", "bpb_gb_llm")},
                  {k: by[k]["extra_per_token"] for k in ("1", "2", "4", "8", "16")}, flush=True)
    out = Path(a.out) if a.out else OUT
    out.mkdir(parents=True, exist_ok=True)
    (out / f"damage_{a.name}_{a.marker}{f'_t{a.tail}' if a.tail else ''}.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
