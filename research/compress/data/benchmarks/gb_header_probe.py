"""v16 per-GB header probe (CPU only, no model): how much each header idea could cut the tokens the LLM must decode in a
1 GB chunk. Writes data/benchmarks/results/v16_gb/<set>.json.

Sets (sessions from /data20/chandan.singh/data/agent_logs/sessions, in file order, minified exactly as the coder does):
  agenttrove, swe_smith (agent traces), clp_logs (the CLP system-log sources together, about 700 MB).
Measures on the p1 tokens (/data20/chandan.singh/models/ilogs-tok-p1):
  tokenize   : tokens, bytes per token, wall time and MB/s (HF tokenizers, encode_batch, all cores)
  vocab      : distinct ids in the GB and per 64 MB slice; ids covering 99% / 99.9% of tokens
  merges     : a token-level BPE post-pass on freed ids (rounds of the top-K adjacent pairs, greedy non-overlapping
               left to right, exactly invertible): tokens left after 1K..32K new ids
  dedup      : share of bytes in lines (>= 48 B) that repeat an earlier line: within the same session vs anywhere in the GB
  copy       : share of tokens whose preceding n tokens (n = 16, 32) occurred before and were followed by the same token
               (an induction / copy proxy for near-zero-bit tokens): earlier occurrence within 32K tokens vs anywhere
  spans      : share of bytes and tokens in high-entropy spans (hex >= 16, UUID, base64 >= 24, digit runs >= 6)
Run: .venv/bin/python data/benchmarks/gb_header_probe.py SET [GB]
"""
import json, os, re, sys, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs_research.minify import minify_exact  # noqa: E402

S = Path("/data20/chandan.singh/data/agent_logs/sessions")
SETS = {"agenttrove": ["agenttrove"], "swe_smith": ["swe_smith"],
        "clp_logs": ["clp_cockroachdb", "clp_elasticsearch", "clp_spark_events", "clp_hive", "clp_postgresql", "clp_hadoop_part1"]}
TOK = "/data20/chandan.singh/models/ilogs-tok-p1/tokenizer.json"


HELDOUT = Path("/data20/chandan.singh/data/heldout_engine")  # held-out engine sets (heldout_agent, heldout_syslog): not in any training mix


TEMPLATE_OVERLAP = ("otrf_security", "logdx_ci", "cowrie")  # syslog sources that share templates with trained sources


def _heldout(sub):
    clean = sub.endswith("_clean")  # heldout_syslog_clean: without the template-overlap sources
    sub = sub[:-len("_clean")] if clean else sub
    d = HELDOUT / sub
    pq_files = sorted(d.glob("part-*.parquet"))
    if pq_files:
        for f in pq_files:
            for b in pq.ParquetFile(f).iter_batches(columns=["text"], batch_size=256):
                yield from (t.encode() for t in b.column(0).to_pylist() if t)
        return
    for f in sorted(x for x in d.rglob("*") if x.is_file() and not x.name.startswith("manifest")):
        if clean and any(t in f.name for t in TEMPLATE_OVERLAP):
            continue
        yield f.read_bytes()


PAIRLOGS = "/data20/chandan.singh/data/pairlogs/sessions"
LOGHUB = "/data20/chandan.singh/data/loghub"  # t1/ and rate/ of data/loghub/make_sets.py
LOGHUB_GB = {"gb_loghub": "gb", "rate_loghubgb": "ratesub", "t1_loghubgb": "t1sub"}  # data/loghub/make_gb.py (01c release gate)
BLIND_RA = "/data20/chandan.singh/data/blind_ra"  # fresh_<agent>: 01c Sec. 6.1 blind cohort (data/agent_logs/blind_select.py)
AGENT_SETS = {f"{p}_{k}": v for p in ("t1", "rate") for k, v in (("opencode", "OpenCode"), ("claudecode", "Claude Code"), ("codex", "Codex"))}


def _agent_of(name):
    """the session's agent (first JSONL line of the PairLogs conversion: {"type": "session", "agent": ...})"""
    import json as _j
    from pathlib import Path as _P
    f = _P(PAIRLOGS) / (_P(name).stem + ".jsonl")
    with open(f) as h:
        return _j.loads(h.readline()).get("agent")


def docs(name, LIMIT):
    n = 0
    if name in ("rate_enwik8", "rate_pairlogs", "gb_enwik9"):  # big enough to keep every slot busy: the steady rates behind per-GB estimates
        from pathlib import Path as _P
        if name in ("rate_enwik8", "gb_enwik9"):  # enwik8 = the first 10^8 bytes of enwik9, cut into 1 MB inputs at line ends (Table 1's
            # input size); gb_enwik9 = all 10^9 bytes, cut the same way: a real 1 GB archive to check the per-GB estimates against
            raw = open("/data20/chandan.singh/hutter/enwik9/enwik9", "rb").read(10 ** 8 if name == "rate_enwik8" else 10 ** 9)
            chunks, i = [], 0
            while i < len(raw):
                j = raw.rfind(b"\n", i, i + (1 << 20)) + 1 or min(len(raw), i + (1 << 20))
                chunks.append(raw[i:j]); i = j
        else:  # all PairLogs sessions (OpenCode, Claude Code, Codex), one input each
            chunks = [f.read_bytes() for f in sorted(_P("/data20/chandan.singh/data/pairlogs/sessions").glob("*.jsonl"))]
        for raw in chunks:
            x = minify_exact(raw)[0]
            yield x
            n += len(x)
            if n >= LIMIT:
                return
        return
    if name == "xcode":  # held-out source code, never in a bench table (generalization timing, overlap levers 2026-12-13):
        # /data20/.../h100eval/x1_code (4 x 256 KB GitHub files) + /data20/.../heldout code files (C/C++/Go/Java/JS/TS 0.5 MB each,
        # networkx / numpy / pandas / sympy sources 3.6-7.7 MB each), about 28 MB in 14 inputs
        from pathlib import Path as _P
        fs = sorted(_P("/data20/chandan.singh/data/h100eval/x1_code").glob("*.txt")) + sorted(_P("/data20/chandan.singh/data/heldout").glob("code*.txt"))
        for f in fs:
            x = minify_exact(f.read_bytes())[0]
            yield x
            n += len(x)
            if n >= LIMIT:
                return
        return
    if name == "xmultiling":  # held-out multilingual text (/data20/.../h100eval/x2_multiling, 4 x 256 KB), never in a bench table
        from pathlib import Path as _P
        for f in sorted(_P("/data20/chandan.singh/data/h100eval/x2_multiling").glob("*.txt")):
            x = minify_exact(f.read_bytes())[0]
            yield x
            n += len(x)
            if n >= LIMIT:
                return
        return
    if name in ("t1_loghub", "rate_loghub"):  # Loghub 2.0, 14 systems, never fine-tuned on (data/loghub/make_sets.py): t1 = 384 KiB
        # per system (one input each), rate = 64 MiB of other text from the same systems in 1 MiB inputs
        from pathlib import Path as _P
        for f in sorted((_P(LOGHUB) / name.split("_")[0]).glob("*.log")):
            x = minify_exact(f.read_bytes())[0]
            yield x
            n += len(x)
            if n >= LIMIT:
                return
        return
    if name in LOGHUB_GB:  # the real 10^9-byte Loghub archive and its stratified 64 MiB / 6 MB subsets (data/loghub/make_gb.py)
        from pathlib import Path as _P
        for f in sorted((_P(LOGHUB) / "gb" / LOGHUB_GB[name]).glob("*.log")):
            x = minify_exact(f.read_bytes())[0]
            yield x
            n += len(x)
            if n >= LIMIT:
                return
        return
    if name.startswith("fresh_"):  # whole never-trained researcharena sessions of one agent, in manifest order
        # fresh_clean_<agent>: without sessions whose sampled windows are >= 5% rare training text (a copy: codex/006 is 74%, in
        # aos_bench); fresh_lowov: every agent's sessions under 1% (data/agent_logs/results/blind_ra_overlap.json)
        from pathlib import Path as _P
        import json as _j
        if name.startswith(("fresh_clean_", "fresh_lowov")):
            ov = _j.load(open(_P(__file__).resolve().parents[1] / "agent_logs/results/blind_ra_overlap.json"))["sessions"]
            thr, ag = (0.05, name[len("fresh_clean_"):]) if name.startswith("fresh_clean_") else (0.01, None)
            fs = [_P(BLIND_RA) / k for k in sorted(ov) if ov[k]["rare_share"] < thr and (ag is None or k.startswith(ag + "/"))]
        else:
            fs = sorted((_P(BLIND_RA) / name[len("fresh_"):]).glob("*.json"))
        for f in fs:
            x = minify_exact(f.read_bytes())[0]
            yield x
            n += len(x)
            if n >= LIMIT:
                return
        return
    if name in AGENT_SETS:  # one agent of PairLogs: t1_<agent> = its PairLogsLong 1 MB files (Table 1); rate_<agent> = all its sessions
        agent = AGENT_SETS[name]
        if name.startswith("t1_"):
            from long_bench import inputs
            raws = [v for k, v in inputs("pairlogs", "1m").items() if _agent_of(k) == agent]
        else:
            from pathlib import Path as _P
            raws = (f.read_bytes() for f in sorted(_P(PAIRLOGS).glob("*.jsonl")) if _agent_of(f.name) == agent)
        for raw in raws:
            x = minify_exact(raw)[0]
            yield x
            n += len(x)
            if n >= LIMIT:
                return
        return
    if name.startswith("t1_"):  # report 01 Table 1's inputs: one part's 1 MB files (long_bench.inputs(part, "1m"))
        from long_bench import inputs
        for raw in inputs(name[3:], "1m").values():
            x = minify_exact(raw)[0]
            yield x
            n += len(x)
            if n >= LIMIT:
                return
        return
    if name.startswith("heldout_"):
        for raw in _heldout(name[len("heldout_"):]):
            x = minify_exact(raw)[0]
            yield x
            n += len(x)
            if n >= LIMIT:
                return
        return
    for src in SETS[name]:
        for f in sorted((S / src).glob("part-*.parquet")):
            for b in pq.ParquetFile(f).iter_batches(columns=["text"], batch_size=256):
                for t in b.column(0).to_pylist():
                    if not t:
                        continue
                    raw = t.encode()
                    x = minify_exact(raw)[0]
                    yield x
                    n += len(x)
                    if n >= LIMIT:
                        return


def main():
    name = sys.argv[1]
    LIMIT = int(float(sys.argv[2] if len(sys.argv) > 2 else 1) * (1 << 30))
    t0 = time.time()
    D = list(docs(name, LIMIT))
    nbytes = sum(map(len, D))
    res = dict(set=name, sources=SETS[name], docs=len(D), bytes=nbytes, read_s=round(time.time() - t0, 1))
    print(name, res, flush=True)

    # --- tokenize (pieces of <= 64 KB cut at newlines, as the coder does)
    tok = Tokenizer.from_file(TOK)
    pieces, doc_of = [], []
    for i, d in enumerate(D):
        s = d.decode("utf-8", "surrogateescape") if False else d.decode("utf-8", "replace")
        for j in range(0, len(s), 1 << 16):
            pieces.append(s[j:j + (1 << 16)]); doc_of.append(i)
    t0 = time.time()
    enc = tok.encode_batch(pieces, add_special_tokens=False)
    tsec = time.time() - t0
    lens = np.array([len(e.ids) for e in enc], np.int64)
    ids = np.fromiter((i for e in enc for i in e.ids), np.int32, count=int(lens.sum()))
    doc_tok = np.repeat(np.array(doc_of, np.int32), lens)
    del enc
    N = len(ids)
    res["tokenize"] = dict(tokens=N, bytes_per_token=round(nbytes / N, 3), seconds=round(tsec, 1),
                           mb_s=round(nbytes / tsec / 1e6, 1), threads=os.cpu_count())
    print("tokenize", res["tokenize"], flush=True)

    # --- active vocabulary
    cnt = np.bincount(ids, minlength=110784)
    srt = np.sort(cnt)[::-1]
    cum = np.cumsum(srt) / N
    slice_tok = max(1, int(N * (64 << 20) / nbytes))
    per = [int(len(np.unique(ids[i:i + slice_tok]))) for i in range(0, N, slice_tok)]
    res["vocab"] = dict(distinct=int((cnt > 0).sum()), of=110760, cover99=int(np.searchsorted(cum, 0.99) + 1),
                        cover999=int(np.searchsorted(cum, 0.999) + 1), per_64mb_median=int(np.median(per)), per_64mb_max=max(per),
                        singletons=int((cnt == 1).sum()))
    print("vocab", res["vocab"], flush=True)


    # --- token-level merges on freed ids
    def merge_round(t, k, nid):
        p = t[:-1].astype(np.int64) << 20 | t[1:]
        u, c = np.unique(p, return_counts=True)
        top = u[np.argsort(c)[::-1][:k]]
        m = np.isin(p, top)
        # greedy left to right among runs of marked positions: keep even offsets in each run
        idx = np.flatnonzero(m)
        if not len(idx):
            return t, 0
        run_start = np.r_[True, np.diff(idx) != 1]
        rs = np.maximum.accumulate(np.where(run_start, idx, 0))
        keep = idx[((idx - rs) % 2) == 0]
        newid = nid + np.searchsorted(np.sort(top), p[keep]).astype(np.int64)
        out = t.astype(np.int64)
        out[keep] = newid
        dele = np.ones(len(t), bool); dele[keep + 1] = False
        return out[dele], len(keep)


    steps, t, nid, added = {}, ids.astype(np.int64), 1 << 20, 0
    t0 = time.time()
    for k in (1024, 1024, 2048, 4096, 8192, 16384):
        t, _ = merge_round(t, k, nid)
        nid += k; added += k
        steps[added] = dict(tokens=int(len(t)), saved=round(1 - len(t) / N, 4))
        print("merges", added, steps[added], flush=True)
    res["merges"] = dict(rounds=steps, seconds=round(time.time() - t0, 1),
                         note="ids freed by pruning: 151,936 - 110,760 = 41,176; a 32K-id list costs 256 KB of header per GB")
    del t

    # --- line dedup: within session vs anywhere in the GB
    seen_g, rep_doc, rep_g, line_bytes = set(), 0, 0, 0
    for d in D:
        seen_d = set()
        for ln in d.split(b"\n"):
            if len(ln) < 48:
                continue
            h = hash(ln)
            line_bytes += len(ln)
            if h in seen_d:
                rep_doc += len(ln)
            if h in seen_g:
                rep_g += len(ln)
            seen_d.add(h); seen_g.add(h)
    res["dedup"] = dict(min_line=48, within_session=round(rep_doc / nbytes, 4), anywhere_gb=round(rep_g / nbytes, 4),
                        long_line_bytes=round(line_bytes / nbytes, 4))
    print("dedup", res["dedup"], flush=True)
    del seen_g


    # --- copy proxy: preceding n tokens seen before and followed by the same token
    def copy_share(n):
        x = ids.astype(np.uint64)
        h = np.zeros(N, np.uint64)
        P = np.uint64(0x9E3779B97F4A7C15)
        for j in range(1, n + 1):  # hash of ids[i-n:i]
            h[n:] = (h[n:] ^ x[n - j:N - j]) * P
            h[n:] ^= h[n:] >> np.uint64(29)
        pos = np.arange(n, N)
        hh = h[n:]
        o = np.lexsort((pos, hh))
        hs, ps = hh[o], pos[o]
        same = np.r_[False, hs[1:] == hs[:-1]]
        prev = np.r_[0, ps[:-1]]
        hit = same & (ids[ps] == ids[prev])
        d = ps - prev
        return {"anywhere_gb": round(float(hit.sum()) / N, 4),
                **{f"within_{w // 1024}k": round(float((hit & (d <= w)).sum()) / N, 4) for w in (8192, 32768)}}


    res["copy"] = {}
    for n in (16, 32):
        res["copy"][n] = copy_share(n)
        print("copy", n, res["copy"][n], flush=True)

    # --- high-entropy spans
    SP = re.compile(rb"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|\b[0-9a-fA-F]{16,}\b|[A-Za-z0-9+/]{24,}={0,2}|\d{6,}")
    sb, samples = 0, []
    for d in D:
        for m in SP.finditer(d):
            sb += m.end() - m.start()
            if len(samples) < 200000:
                samples.append(m.group().decode())
    st = sum(len(e.ids) for e in tok.encode_batch(samples, add_special_tokens=False))
    sbytes = sum(map(len, samples))
    res["spans"] = dict(bytes_share=round(sb / nbytes, 4), est_token_share=round(sb * (st / max(sbytes, 1)) / N, 4),
                        bytes_per_token_in_spans=round(sbytes / max(st, 1), 2))
    print("spans", res["spans"], flush=True)

    out = ROOT / "data/benchmarks/results/v16_gb"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / f"{name}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
