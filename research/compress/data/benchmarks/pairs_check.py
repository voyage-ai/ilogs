"""Unit check of token-pair packing (ilogs/archive/pairs.py) on real GB residual streams, CPU only: tokenize SET's first MB megabytes
(the v17.4 tokenizer, no hoist), run the GB copy parse (64/192, 4K segments) and the splice-marker rule, then for each
dictionary (shared 4,096 / 16,384, per-archive 4,096) and each segment mode (tokens, events) check, for every segment:
  - expand(events) == residual tokens (per input and whole stream), with markers and tails;
  - a pair never spans an input end, a marker or (seg tokens) a segment cut;
  - every segment holds <= 4,096 positions (events + markers), and token-mode event cuts map back to today's token cuts;
  - the vectorized greedy equals the reference loop (data/benchmarks/pair_dict.pack) on every region;
  - marker event positions from the header record (unzip_mk) equal the zip side's; the record decodes to the same dict.
Writes data/benchmarks/results/pair_dict/check_<SET>_<MB>.json.
Run: .venv/bin/python data/benchmarks/pairs_check.py SET MB"""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as GH  # noqa: E402
from ilogs.archive import gb as GA
from ilogs.archive import pairs as P  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

gset, mb = sys.argv[1], float(sys.argv[2])
SEG, MODEL = 4096, "/data20/chandan.singh/runs/lp03_ft/v24w_heal/merged"


class PD:  # the reference loop of data/benchmarks/pair_dict.pack (that module parses argv on import)
    @staticmethod
    def pack(t, code):
        out, i, n = [], 0, len(t)
        t = t.tolist()
        while i < n:
            c = code.get((t[i], t[i + 1])) if i + 1 < n else None
            if c is None:
                out.append(t[i]); i += 1
            else:
                out.append(c); i += 2
        return out


class Stub:  # what zip_side needs of the coder: segment and _mk_cuts
    segment = SEG
    eng = None
    _mk_cuts = EngineCoder._mk_cuts


t0 = time.time()
tok = AutoTokenizer.from_pretrained(MODEL)
fast = tok._tokenizer; fast.normalizer = None
x = [d.decode("utf-8", "replace") for d in GH.docs(gset, int(mb * (1 << 20)))]
ids = [e.ids for e in fast.encode_batch(x, add_special_tokens=False)]
counts = np.array([len(i) for i in ids]); offs = np.concatenate([[0], np.cumsum(counts)])
G = np.concatenate([np.asarray(i, dtype=np.int32) for i in ids])
keep, copies = GA.parse(G, SEG, 64, 192)
mk = GA.markers(keep, offs)
resn = [G[offs[k]:offs[k + 1]][keep[offs[k]:offs[k + 1]]] for k in range(len(counts))]
R = np.concatenate(resn).astype(np.int64)
print(f"{gset}: {len(x)} inputs, {len(G)} tokens, residual {len(R)}, markers {sum(map(len, mk))}, prep {time.time() - t0:.1f}s", flush=True)
out = dict(set=gset, mb=mb, inputs=len(x), tokens=int(len(G)), residual=int(len(R)), markers=int(sum(map(len, mk))), arms={})
DICTS = {"shared4096": "/data20/chandan.singh/models/ilogs-pairs/p4096_a1bg/pairs.npy",
         "shared16384": "/data20/chandan.singh/models/ilogs-pairs/p16384_a1bg/pairs.npy", "archive4096": "archive"}
for dname, dpath in DICTS.items():
    for seg in ("tokens", "events"):
        t = time.time()
        opt = dict(dict=dpath, n=16384 if "16384" in dname else 4096, seg=seg, rule="a")
        evs, emk, ecuts, pairs, rule, rec, st = P.zip_side(Stub(), opt, resn, mk, [len(r) for r in resn])
        ts = time.time() - t
        code = {(int(a), int(b)): P.BASE + i for i, (a, b) in enumerate(pairs)}
        nseg = bad = 0
        maxpos = 0
        for k, r in enumerate(resn):
            e = evs[k]
            assert np.array_equal(P.expand(e, pairs), r), (dname, seg, k)
            m_t = np.asarray(mk[k], dtype=np.int64)
            cuts = ecuts[k] if ecuts is not None else EngineCoder._mk_cuts(Stub(), len(e), np.asarray(emk[k]))
            if ecuts is not None:  # token cuts of today, mapped back
                tc = Stub()._mk_cuts(len(r), m_t)
                wid = np.concatenate([[0], np.cumsum(1 + (e >= P.BASE))])
                assert np.array_equal(wid[np.asarray(cuts)], tc), (dname, seg, k)
            em = np.asarray(emk[k], dtype=np.int64)
            wid = np.concatenate([[0], np.cumsum(1 + (e >= P.BASE))])
            assert np.array_equal(wid[em], m_t), (dname, seg, k)  # each event marker sits at its token position
            for a, b in zip(cuts[:-1], cuts[1:]):
                nseg += 1
                npos = (b - a) + int(((em >= a) & (em < b)).sum())
                maxpos = max(maxpos, npos)
                bad += npos > SEG
                # reference loop on every region of this segment (regions split at markers inside it)
                ta, tb = wid[a], wid[b]
                bnd = [ta] + [int(v) for v in m_t if ta < v < tb] + [tb]
                ref = []
                for u, v in zip(bnd[:-1], bnd[1:]):
                    ref += PD.pack(r[u:v], code)
                assert ref == e[a:b].tolist() or seg == "events", (dname, seg, k, a)
            if seg == "events":  # whole input between markers
                bnd = [0] + m_t.tolist() + [len(r)]
                ref = []
                for u, v in zip(bnd[:-1], bnd[1:]):
                    ref += PD.pack(r[u:v], code)
                assert ref == e.tolist(), (dname, seg, k)
        pairs2, seg2, rule2, mkp = P.decode_record(rec)
        assert np.array_equal(pairs2, pairs) and seg2 == seg and rule2 == rule
        um = P.unzip_mk(mk, mkp)
        assert all(np.array_equal(a, b) for a, b in zip(um, emk))
        assert bad == 0, bad
        ev = sum(map(len, evs))
        out["arms"][f"{dname}/{seg}"] = dict(segments=nseg, max_positions=maxpos, events=int(ev), saved_pct=round(100 * (1 - ev / len(R)), 2),
                                             record_bytes=len(rec), zip_side_s=round(ts, 2), ok=True)
        print(dname, seg, out["arms"][f"{dname}/{seg}"], flush=True)
p = ROOT / "data/benchmarks/results/pair_dict" / f"check_{gset}_{int(mb)}.json"
p.write_text(json.dumps(out, indent=1))
print("all checks passed", p)
