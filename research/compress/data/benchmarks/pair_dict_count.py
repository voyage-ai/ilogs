"""Larger pair dictionaries and 3-token units: offline event counts on the 64 MB rate sets (CPU only; feasibility for ilogs-main).

Dictionary rule (mirror of data/benchmarks/pair_dict.py, the builder of p4096_a1bg): 250 chunks of 1M tokens at linspace
offsets of corpus_a1bg (ngram_index's training-split corpus: cache units with the val split excluded, then every unit with
> 1% of its 32-token windows among the eval texts' fingerprints dropped; eval texts = all of rate_pairlogs, all of
rate_enwik8, agenttrove64; research/compress/ilogs_research/specx/ngram_index.filter_eval). Count every adjacent pair with both ids in 0 .. 151642 (unit
separators -1 and ids >= SPECIAL excluded), rank by raw count desc, ties by key asc (np.unique + stable argsort); dictionary
N = the top N. No merge iteration (not BPE): counts are of the unpacked corpus.

Packing (mirror of ilogs/archive/pairs.py _pack1): one pass left to right over the residual stream; a unit never crosses a region
start (input start, splice marker) or covers an id >= SPECIAL. Variants:
  P<N>        pairs only, greedy (at i: pair -> emit, skip 2; else token).
  P<N>+T<M>   N pairs + M triples (top raw 3-gram counts of the same sample, same filter); greedy longest match: at i a
              triple (t[i], t[i+1], t[i+2]) in the dictionary -> skip 3, else a pair -> skip 2, else a token.
  MIX<N>      one N-unit dictionary of pairs and triples ranked together by count x (length - 1) (tokens a use saves); same
              longest-match packing.
  P4096+L<M>  pairs of pairs: pack with P4096, then a second greedy pass over the events with the top M event pairs of the
              4,096-packed sample (50 chunks, at least one side a pair id; ids >= SPECIAL and < BASE never; region starts mapped
              to event coordinates); units of 3 or 4 tokens (data/benchmarks/pack_probe.py level2).
Streams: /data20/chandan.singh/runs/pack/streams/<set>.npz written by pack_probe.py (v19 residual before pair packing: hoist,
fields auto+lnum2, copy parse 48/128, splice markers; no zip-time copy hints).
Also per variant: head columns present (distinct event ids: the coder's packed vocabulary), new rows vs P4096 (embed + out)
in MB and % parameters, and head-GEMM MACs per event vs the 14-layer body.
Run: .venv/bin/python data/benchmarks/pair_dict_count.py  -> results/pair_dict/count.json (+ count_table.md)
"""
import json
import time
from pathlib import Path

import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parents[2]
CORPUS = "/data20/chandan.singh/runs/ngram_index/corpus_a1bg.npy"
STREAMS = "/data20/chandan.singh/runs/pack/streams/{}.npz"
PD = "/data20/chandan.singh/models/ilogs-pairs"
OUT = ROOT / "data/benchmarks/results/pair_dict"
CACHE = Path("/data20/chandan.singh/runs/pack/pair_dict_count")
BASE, SPECIAL = 151936, 151643
SETS = ("rate_pairlogs", "rate_enwik8", "heldout_agent", "heldout_syslog")
SAMPLE, CHUNK = 250_000_000, 1_000_000
D, LAYERS, FF, NQ, NKV, HD = 1024, 14, 3072, 16, 8, 128  # kvw16_B (v19) config.json
PARAMS_V19 = 384_205_312  # kvw16_B merged model.safetensors (tied embed/head 156,032 rows incl. 4,096 pair out rows + pair_in)
INT_MB_V19 = 401.6  # ilogs-int-v3-kvw16_B tensors (head.w int8 [151680, 1024] + pair in/out int8 + int32 scales)


def sample_chunks():
    c = np.load(CORPUS, mmap_mode="r")
    for s in np.linspace(0, len(c) - CHUNK, SAMPLE // CHUNK).astype(np.int64):
        yield np.asarray(c[s:s + CHUNK], dtype=np.int64)


def ngram_counts():
    """(pair keys, counts), (triple keys, counts) over the sample; keys a<<20|b and a<<40|b<<20|c."""
    f = CACHE / "counts.npz"
    if f.exists():
        z = np.load(f)
        return (z["pk"], z["pc"]), (z["tk"], z["tc"])
    pk, tk = [], []
    for x in sample_chunks():
        ok = (x >= 0) & (x < SPECIAL)
        o2 = ok[:-1] & ok[1:]
        pk.append(((x[:-1] << 20) | x[1:])[o2])
        o3 = o2[:-1] & ok[2:]
        tk.append(((x[:-2] << 40) | (x[1:-1] << 20) | x[2:])[o3])
    pu, pc = np.unique(np.concatenate(pk), return_counts=True)
    del pk
    tu, tc = np.unique(np.concatenate(tk), return_counts=True)
    del tk
    keep = tc >= 50  # tail never reaches a 65K dictionary
    tu, tc = tu[keep], tc[keep]
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(f, pk=pu, pc=pc, tk=tu, tc=tc)
    return (pu, pc), (tu, tc)


def top(keys, cnt, n, w=1):
    o = np.argsort(-(cnt.astype(np.int64) * w), kind="stable")[:n]  # keys sorted asc, so ties by key asc
    return keys[o], cnt[o]


def to_pairs(k):
    return np.stack([k >> 20, k & 0xFFFFF], 1).astype(np.int32)


@njit(cache=True)
def _hash_build(keys, vals, bits):
    size = 1 << bits
    hk = np.full(size, -1, np.int64); hv = np.zeros(size, np.int64)
    for j in range(len(keys)):
        s = ((keys[j] * np.int64(-7046029254386353131)) >> 20) & (size - 1)
        while hk[s] != -1 and hk[s] != keys[j]:
            s = (s + 1) & (size - 1)
        if hk[s] == -1:
            hk[s] = keys[j]; hv[s] = vals[j]
    return hk, hv


@njit(cache=True)
def _find(hk, hv, k):
    m = len(hk) - 1
    s = ((k * np.int64(-7046029254386353131)) >> 20) & m
    while hk[s] != -1:
        if hk[s] == k:
            return hv[s]
        s = (s + 1) & m
    return -1


@njit(cache=True)
def _pack3(t, ok, ph, pv, th, tv, use_t):
    """greedy longest match; ok[i]: (t[i], t[i+1]) may be packed. Event ids: pair rank -> BASE + rank, triple rank r ->
    BASE + NP + r (NP passed via tv values already offset). Returns events."""
    n = len(t)
    ev = np.empty(n, np.int64)
    i = m = 0
    while i < n:
        r = -1
        if use_t and i + 2 < n and ok[i] and ok[i + 1]:
            r = _find(th, tv, (t[i] << 40) | (t[i + 1] << 20) | t[i + 2])
            if r >= 0:
                ev[m] = r; m += 1; i += 3
                continue
        if i + 1 < n and ok[i]:
            r = _find(ph, pv, (t[i] << 20) | t[i + 1])
        if r >= 0:
            ev[m] = r; m += 1; i += 2
        else:
            ev[m] = t[i]; m += 1; i += 1
    return ev[:m]


def table(keys, ids):
    bits = 1
    while (1 << bits) < 4 * max(len(keys), 1):
        bits += 1
    return _hash_build(np.asarray(keys, np.int64), np.asarray(ids, np.int64), bits)


def pack(t, ok, pkeys, tkeys=None, tids=None, base=BASE):
    ph, pv = table(pkeys, base + np.arange(len(pkeys)))
    if tkeys is None or not len(tkeys):
        th, tv = table(np.zeros(0, np.int64), np.zeros(0, np.int64)); use = False
    else:
        th, tv = table(tkeys, tids); use = True
    return _pack3(t, ok, ph, pv, th, tv, use)


def packable(t, starts):
    ok = (t[:-1] < SPECIAL) & (t[1:] < SPECIAL)
    s = np.asarray(starts, np.int64); s = s[(s >= 1) & (s < len(t))]
    ok[s - 1] = False
    return np.concatenate([ok, [False]])


def l2_dict(p4k_keys):
    f = CACHE / "l2.npy"
    if f.exists():
        return np.load(f)
    c = np.load(CORPUS, mmap_mode="r")
    keys = []
    for s in np.linspace(0, len(c) - CHUNK, 50).astype(np.int64):
        x = np.asarray(c[s:s + CHUNK], dtype=np.int64)
        x = x[x >= 0]  # as pack_probe.level2 (P.packable(x, []) on the raw chunk; separators are rare)
        ev = pack(x, packable(x, []), p4k_keys)
        okev = ~((ev >= SPECIAL) & (ev < BASE))
        o2 = okev[:-1] & okev[1:] & ((ev[:-1] >= BASE) | (ev[1:] >= BASE))
        keys.append(((ev[:-1] << 20) | ev[1:])[o2])
    u, cnt = np.unique(np.concatenate(keys), return_counts=True)
    k, _ = top(u, cnt, 16384)
    np.save(f, k)
    return k


def pack_l2(ev, est, l2k, nl):
    """second greedy pass over events with event-pair keys l2k[:nl]; est = region starts in event coordinates."""
    ok = ~((ev >= SPECIAL) & (ev < BASE))
    ok2 = ok[:-1] & ok[1:]
    s = est[(est >= 1) & (est < len(ev))]
    ok2[s - 1] = False
    ok2 = np.concatenate([ok2, [False]])
    return pack(ev, ok2, l2k[:nl], base=BASE + 4096)  # second-level ids BASE + 4096 + rank


def macs_body(ctx):
    """linear MACs per event of the 14 layers + attention score/value MACs at mean attended context ctx."""
    lin = LAYERS * (D * (NQ + 2 * NKV) * HD + NQ * HD * D + 3 * D * FF)
    att = LAYERS * 2 * NQ * HD * ctx
    return lin, att


WINDOWS = [53, 117, 53, 512, 53, 117, 53, 53, 53, 53, 1024, 53, 117, 53]  # kvw16_B ilogs_windows (upper bound on attended keys)
PP = ROOT / "data/benchmarks/results/pair_pack"
RUNS = Path("/data20/chandan.singh/runs/lp03_ft")


def heal_ref():
    """bits per original byte vs v24w (tok4096 baseline) of the pair heals, from pair_eval results, plus wall time and steps
    from the training logs (1 node, 8 GPUs; T 16,512 x B 3 x 8 per step)."""
    def bpb(tag, key):
        f = PP / tag / f"{key}.json"
        return json.loads(f.read_text())["bpb"] if f.exists() else None
    out = {}
    for tag in ("v24w_p4096_init_untied", "pair_smoke_p4096_s100", "pair_p4096_step2000", "pair_p4096",
                "pair_p16384_step2000", "pair_p16384", "pair_v26p4096", "pair_ctrl"):
        row = {}
        for s in ("pairlogs", "enwik8", "agent", "syslog"):
            b0 = bpb("v24w", f"{s}_tok4096")
            for seg in ("tok4096", "ev4096"):
                b = bpb(tag, f"{s}_{seg}")
                if b and b0:
                    row[f"{s}_{seg}"] = round(100 * (b / b0 - 1), 2)
        out[tag] = row
    for run in ("pair_p4096", "pair_p16384", "pair_v26p4096", "pair_ctrl"):
        L = [json.loads(x) for x in open(RUNS / run / "log.jsonl") if '"time_et"' in x]
        tr = [x for x in L if x.get("event") == "train"]
        a = json.load(open(RUNS / run / "args.json"))
        from datetime import datetime
        t = lambda x: datetime.strptime(x["time_et"], "%Y-%m-%d %H:%M:%S")  # noqa: E731
        out[run + "_train"] = dict(steps=a["steps"], T=a["T"], B=a["B"], lr=a["lr"], pair_lr_mult=a.get("pair_lr_mult"),
                                   init_from=a.get("pair_init_from"), tokens_seen=tr[-1]["tokens_seen"],
                                   wall_h=round((t(L[-1]) - t(tr[0])).total_seconds() / 3600, 2), tok_s_gpu=round(tr[-1]["tok_s_gpu"]))
    return out


def main():
    t0 = time.time()
    (pu, pc), (tu, tc) = ngram_counts()
    P64, _ = top(pu, pc, 65536)
    res = dict(rule="pair_dict.py mirror: 250 x 1M linspace chunks of corpus_a1bg, raw adjacent counts, ids < 151643",
               sample_pairs=int(pc.sum()), sample_triples_ge50=int(tc.sum()), check={})
    for n in (4096, 16384, 65536):  # mirror must reproduce the shipped dictionaries
        ref = np.load(f"{PD}/p{n}_a1bg/pairs.npy")
        res["check"][f"p{n}_equal"] = bool(np.array_equal(ref, to_pairs(P64[:n])))
    T16, _ = top(tu, tc, 16384)
    # mixed: pairs and triples by count x (len - 1)
    allk = np.concatenate([pu, tu]); allc = np.concatenate([pc, 2 * tc.astype(np.int64)])
    istri = np.concatenate([np.zeros(len(pu), bool), np.ones(len(tu), bool)])
    mix_o = np.argsort(-allc, kind="stable")
    l2k = l2_dict(P64[:4096])
    variants = {}
    for n in (4096, 8192, 16384, 32768, 65536):
        variants[f"P{n}"] = dict(units=n, pairs=P64[:n], triples=None)
    for np_, nt in ((4096, 4096), (8192, 8192), (4096, 12288)):
        variants[f"P{np_}+T{nt}"] = dict(units=np_ + nt, pairs=P64[:np_], triples=T16[:nt])
    for n in (8192, 16384):
        sel = mix_o[:n]
        variants[f"MIX{n}"] = dict(units=n, pairs=allk[sel][~istri[sel]], triples=allk[sel][istri[sel]])
    for nl in (4096, 12288):
        variants[f"P4096+L{nl}"] = dict(units=4096 + nl, pairs=P64[:4096], triples=None, l2=nl)
    out = {}
    for s in SETS:
        z = np.load(STREAMS.format(s))
        R, st = z["R"].astype(np.int64), z["starts"]
        ok = packable(R, st)
        r = dict(residual=int(len(R)), tokens_present=int(len(np.unique(R))), v={})
        for name, v in variants.items():
            tk = v["triples"]
            tids = None if tk is None else BASE + len(v["pairs"]) + np.arange(len(tk))
            ev = pack(R, ok, v["pairs"], tk, tids)
            if "l2" in v:
                # region starts -> event coordinates: start position minus the tokens absorbed before it
                isp = ev >= BASE
                w = 1 + isp.astype(np.int64)
                tokpos = np.concatenate([[0], np.cumsum(w)])[:-1]  # token position of each event
                est = np.searchsorted(tokpos, st)
                ev = pack_l2(ev, est, l2k, v["l2"])
            nev = len(ev)
            up = ev[ev >= BASE]
            r["v"][name] = dict(events=int(nev), units_used=int(len(np.unique(up))),
                                head_cols=int(len(np.unique(ev))))
        out[s] = r
        print(s, round(time.time() - t0), flush=True)
    res["sets"] = out
    # costs
    lin, _ = macs_body(0)
    res["model"] = dict(d=D, layers=LAYERS, ff=FF, body_linear_macs=lin, params_v19=PARAMS_V19, int_mb_v19=INT_MB_V19,
                        head_macs_full_p4096=D * (BASE + 4096), note="attention MACs at context c: 2*16*128*c per layer")
    rows = {}
    for name, v in variants.items():
        add = v["units"] - 4096
        rows[name] = dict(units=v["units"], new_rows=2 * add, params_add=2 * add * D,
                          params_pct=round(100 * 2 * add * D / PARAMS_V19, 2),
                          int8_mb_add=round(2 * add * (D + 4) / 2 ** 20, 2), bf16_mb_add=round(2 * add * D * 2 / 2 ** 20, 2),
                          head_full_macs=D * (BASE + v["units"]),
                          head_full_vs_p4096_pct_of_step=round(100 * D * add / (lin + D * (BASE + 4096)), 2))
    res["rows"] = rows
    att = 2 * NQ * HD * sum(WINDOWS)
    res["model"]["attention_macs_ub"] = att
    for s_ in SETS:  # per-event MACs (body linear + attention upper bound + head over present columns) and total vs P4096
        r = out[s_]; e4 = r["v"]["P4096"]["events"]; c4 = lin + att + D * r["v"]["P4096"]["head_cols"]
        for name, v in r["v"].items():
            c = lin + att + D * v["head_cols"]
            v["head_pct_of_event"] = round(100 * D * v["head_cols"] / c, 1)
            v["macs_per_event_vs_p4096_pct"] = round(100 * (c / c4 - 1), 2)
            v["total_macs_vs_p4096_pct"] = round(100 * (v["events"] * c / (e4 * c4) - 1), 2)
            cf, cf4 = lin + att + D * (BASE + variants[name]["units"]), lin + att + D * (BASE + 4096)
            v["total_macs_full_head_vs_p4096_pct"] = round(100 * (v["events"] * cf / (e4 * cf4) - 1), 2)
    res["heal_ref"] = heal_ref()
    res["seconds"] = round(time.time() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "count.json").write_text(json.dumps(res, indent=1) + "\n")
    # table
    L = ["| variant | units | " + " | ".join(f"{s} events (vs tok / vs P4096)" for s in SETS) + " | head cols PairLogs | MACs/GB vs P4096 PairLogs (present / full head) | +params | +int8 MB |",
         "|" + "---|" * (len(SETS) + 6)]
    for name in variants:
        cells = []
        for s in SETS:
            e = out[s]["v"][name]["events"]; R = out[s]["residual"]; e4 = out[s]["v"]["P4096"]["events"]
            cells.append(f"{e:,} ({100 * (1 - e / R):.2f}% / {100 * (1 - e / e4):+.2f}%)")
        rw = rows[name]
        L.append(f"| {name} | {rw['units']:,} | " + " | ".join(cells) +
                 f" | {out['rate_pairlogs']['v'][name]['head_cols']:,} | {out['rate_pairlogs']['v'][name]['total_macs_vs_p4096_pct']:+.2f}% / "
                 f"{out['rate_pairlogs']['v'][name]['total_macs_full_head_vs_p4096_pct']:+.2f}% | {rw['params_pct']}% | {rw['int8_mb_add']} |")
    (OUT / "count_table.md").write_text("\n".join(L) + "\n")
    print(json.dumps(res["check"]), "\n".join(L), sep="\n")


if __name__ == "__main__":
    main()
