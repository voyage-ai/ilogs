"""Segment router oracle (report 01c Sec. 2.2): route each independent 8K segment of the GB residual stream to the expensive
coder (v18wd_long, 18 layers) or a cheap one, one mode bit per segment, segments batched by mode.

Segments are built exactly as data/benchmarks/splice_damage.py builds them (marker B): every document hoisted and tokenized as
the coder does (prepare_zip.zip_tokens, no per-document dedup), concatenated into one chunk G, one gb_archive.parse over G
(m_far 64, m_near 192, segment S), one MARKER input token before the first residual token after each hole, the stream cut into
S-token segments ([EOS] first, positions from 0). Marker bits are not counted.

Sets
  heldout_agent, heldout_syslog   the frozen held-out documents (heldout_eval.read_docs), as splice_damage
  rate_pairlogs, rate_enwik8      the first 64 MiB of the gb_archive_bench sets (gb_header_probe.docs, utf-8 'replace')
  train_val                       training-side segments for the predictor: the validation units (split 1, never trained on)
                                  of v18wd_long's data cache (c8b1ca76082f4f6c.pkl), per source in cache order, up to
                                  TRAIN_SEGS segments per source (the shards are already hoisted/tokenized: no zip_tokens)

Subcommands (GPU ones run on one GPU)
  streams [SET ...]          build data/streams/<set>.npz (stream int32, is_mk bool, nbytes) under OUT (CPU)
  score TAG MODEL [--drop i,j] [--qat SPEC] [SET ...]
                             per-token bits of every set under one model (QAT float forward of splice_damage.bits_of):
                             OUT/bits/<TAG>/<set>.npy (float32 per stream position, nan at markers)
  ppmd [SET ...]             floor model: PPMd (pyppmd, order 6, 16 MiB, reset per segment) on each segment's bytes
                             (non-marker tokens' bytes): OUT/bits/ppmd/<set>_seg.npy (bits per segment)
Analysis is in oracle.py.
"""
import argparse, json, math, os, pickle, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data/benchmarks"))
OUT = Path(os.environ.get("ROUTER_OUT", "/data20/chandan.singh/router"))
S = 8192
EXPENSIVE = "/data20/chandan.singh/runs/lp03_ft/v18wd_long/merged"
CACHE = "/data20/chandan.singh/runs/lp03_ft/data_cache/c8b1ca76082f4f6c.pkl"  # v18wd_long's data cache (train.py --data-cache)
TRAIN_SEGS = 8
SETS = ("heldout_agent", "heldout_syslog", "rate_pairlogs", "rate_enwik8", "train_val")
RATE_MB = 64


def _tok():
    from ilogs_research.finetune import prepare as P
    return P.tokenizer(EXPENSIVE)


def _zt(text):
    from ilogs_research.finetune.prepare_zip import zip_tokens
    return np.asarray(zip_tokens(_tok(), text, S, 0, 0)[0], np.int64)


def splice_stream(G):
    """splice_damage's marker-B residual stream of chunk G: (stream int64, is_mk bool, holes)."""
    from ilogs.archive.gb import parse
    from ilogs_research.finetune.splice import MARKER
    keep, _ = parse(G.astype(np.int32), S, 64, 192)
    first = np.zeros(len(G), bool); first[1:] = keep[1:] & ~keep[:-1]
    res_ids = G[keep]
    at = np.flatnonzero(first[np.flatnonzero(keep)])
    stream = np.insert(res_ids, at, MARKER)
    is_mk = np.zeros(len(stream), bool); is_mk[at + np.arange(len(at))] = True
    return stream, is_mk, len(at)


def build(name):
    t0 = time.time()
    if name == "train_val":
        from ilogs_research.finetune.train import FileCorpus
        c = pickle.loads(Path(CACHE).read_bytes())
        corpus = FileCorpus(c["files"], c["counts"])
        parts, mks, src, seg_src = [], [], [], []
        for s, u, nb, cb in c["vals"]:
            G, n = [], 0
            for fid, off, ln in u.tolist():
                G.append(np.asarray(corpus.tokens(fid, off, ln), np.int64)); n += ln
                if n >= int(1.6 * TRAIN_SEGS * S):
                    break
            st, mk, _ = splice_stream(np.concatenate(G))
            nseg = min(TRAIN_SEGS, -(-len(st) // S))
            st, mk = st[:nseg * S], mk[:nseg * S]
            parts.append(st); mks.append(mk); seg_src += [s] * nseg
            print(s, len(st), nseg, flush=True)
        # each source's stream is a whole number of segments except its last one: pad the cut so segments never straddle sources
        st = np.concatenate([np.concatenate([p, np.full((-len(p)) % S, -1)]) for p in parts])
        mk = np.concatenate([np.concatenate([m, np.ones((-len(m)) % S, bool)]) for m in mks])
        np.savez(OUT / "streams" / f"{name}.npz", stream=st, is_mk=mk, nbytes=0, seg_src=np.array(seg_src))
        print(name, "segments", len(seg_src), "tokens", int((~mk).sum()), round(time.time() - t0), "s", flush=True)
        return
    if name.startswith("heldout_"):
        from ilogs_research.finetune import heldout_eval as H
        sets = json.loads(H.SETS.read_text())["sets"]
        texts = [t for _, t in H.read_docs(sets[name]["docs"])]
    else:
        import gb_header_probe as GH
        texts = [d.decode("utf-8", "replace") for d in GH.docs(name, RATE_MB << 20)]
    nbytes = sum(len(t.encode("utf-8")) for t in texts)
    with Pool(min(48, len(texts))) as pool:
        G = np.concatenate(pool.map(_zt, texts, chunksize=1))
    st, mk, holes = splice_stream(G)
    np.savez(OUT / "streams" / f"{name}.npz", stream=st, is_mk=mk, nbytes=nbytes)
    print(name, "docs", len(texts), "bytes", nbytes, "G", len(G), "stream", len(st), "holes", holes, "segments", -(-len(st) // S),
          round(time.time() - t0), "s", flush=True)


def load_stream(name):
    z = np.load(OUT / "streams" / f"{name}.npz")
    return z["stream"], z["is_mk"]


def score(tag, model_dir, drop, qat, names):
    import torch
    import torch.nn as nn
    from ilogs_research.finetune import qwen3 as Q
    cfg = json.loads((Path(model_dir) / "config.json").read_text())
    spec = qat if qat is not None else ",".join(f"{k}={v}" for k, v in cfg.get("ilogs_qat", {}).items())
    eos = _tok().eos_token_id
    model = Q.load(model_dir, 0, 0, torch.device("cuda"), attn="fa4")
    if drop:
        model.layers = nn.ModuleList([l for i, l in enumerate(model.layers) if i not in drop])
    if "e=" in spec:
        Q.embed_qat(model, dict(x.split("=") for x in spec.split(","))["e"])
    Q.set_qat(spec or None)
    Q.MAX_UNIT = 32769
    d = OUT / "bits" / tag
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps(dict(model=model_dir, drop=drop, layers=len(model.layers), qat=spec,
                                                 windows=[0 if not l.window else l.win for l in model.layers]), indent=1) + "\n")
    T = -(-(S + 1) // 128) * 128
    for name in names:
        f = d / f"{name}.npy"
        if f.exists():
            print("skip", tag, name, flush=True); continue
        stream, is_mk = load_stream(name)
        out = np.full(len(stream), np.nan, np.float32)
        t0 = time.time()
        for a in range(0, len(stream), S):
            seg = stream[a:a + S]
            seg = seg[seg >= 0]  # train_val padding
            n = len(seg)
            if n == 0:
                continue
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
                    out[a + c:a + c + len(y)] = (nll / math.log(2)).cpu().numpy()
        out[is_mk] = np.nan
        np.save(f, out)
        print(tag, name, "tokens", int((~is_mk).sum()), "bits/token", round(float(np.nanmean(out)), 4), round(time.time() - t0), "s",
              flush=True)


_BYTES = None


def _ppmd_seg(args):
    import pyppmd
    ids = args
    data = b"".join(_BYTES[i] for i in ids)
    return 8 * len(pyppmd.compress(data, max_order=6, mem_size=16 << 20)), len(data)


def ppmd(names):
    global _BYTES
    tok = _tok()
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))  # GPT-2 byte-level alphabet
    cs = bs + [256 + k for k in range(256 - len(bs))]
    bs = bs + [b for b in range(256) if b not in bs]
    dec = {chr(c): b for b, c in zip(bs, cs)}
    _BYTES = []
    for i in range(len(tok)):
        t = tok.convert_ids_to_tokens(i)
        try:
            _BYTES.append(bytes(dec[ch] for ch in t))
        except (KeyError, TypeError):  # special tokens: their literal text
            _BYTES.append((t or "").encode())
    d = OUT / "bits" / "ppmd"
    d.mkdir(parents=True, exist_ok=True)
    for name in names:
        stream, is_mk = load_stream(name)
        segs = [stream[a:a + S][~is_mk[a:a + S]] for a in range(0, len(stream), S)]
        t0 = time.time()
        with Pool(64) as pool:
            r = np.array(pool.map(_ppmd_seg, [s.tolist() for s in segs], chunksize=4), np.int64)
        np.save(d / f"{name}_seg.npy", r[:, 0].astype(np.float64))
        np.save(d / f"{name}_segbytes.npy", r[:, 1])
        print("ppmd", name, "segments", len(segs), "bits/token", round(r[:, 0].sum() / sum(len(s) for s in segs), 4),
              "bytes", int(r[:, 1].sum()), "cpu s", round(time.time() - t0), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--drop", default="")
    ap.add_argument("--qat", default=None)
    a = ap.parse_intermixed_args()
    (OUT / "streams").mkdir(parents=True, exist_ok=True)
    if a.cmd == "streams":
        for n in a.rest or SETS:
            build(n)
    elif a.cmd == "score":
        tag, model = a.rest[:2]
        score(tag, model, [int(x) for x in a.drop.split(",") if x], a.qat, a.rest[2:] or SETS)
    elif a.cmd == "ppmd":
        ppmd(a.rest or SETS)


if __name__ == "__main__":
    main()
