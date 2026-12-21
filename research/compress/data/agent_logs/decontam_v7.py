"""Decontamination filters of mix v7 (2026-12-13, il02-gen; approved by ilogs-main after the uncapped DEV-panel leak
audit, data/benchmarks/results/gen_panel/leak_audit_full.json). targets / scan = the dry run (counts, exclude lists, cut spans);
build / verify (il02-v7data, user-approved) write the v7 sources hcompany_cu_dc (drop_any) and posttrainbench_dc, swe_chat_dc,
naturebench_dc (cut_any) as NEW directories of tokens/qwen3_zip32 (the v6 shards are only read; prepare_zip is unchanged, so the
v4 / v5 / v6 outputs stay byte-identical; this module is separate from agent_train_xfilter.py on purpose).

Windows: ALL 32-token windows (the eval_overlap.fingerprints hash without its 1/16 sampling) of the minified training text
(tokens/qwen3_min or qwen3_min_tokonly, every document of the source, both splits).
Filters
  loghub    source hcompany_cu (agent traces that open Loghub files). Target: every Loghub file held
            (/data20/chandan.singh/data/loghub/raw/*.txt, the 8 MB prefixes, and raw_gb/*.txt, the GB-archive inputs), raw text
            and minify_exact text. Rule: drop a document that shares ANY window with the target.
  ra        sources posttrainbench, swe_chat, naturebench (agent sessions in the same harnesses as ResearchArena). Target: every
            document of the tokenizer-only source researcharena (all splits) and the blind cohort files
            (/data20/chandan.singh/data/blind_ra, minify_exact). Rules reported side by side:
              drop_any   drop a document with any shared window
              drop_rare  drop a document with a shared window that is rare in the target (in <= BOILER = 20 researcharena
                         documents; common windows are harness boilerplate: system prompts, tool schemas)
              cut_any / cut_rare   keep the document, cut every matched window plus MARGIN tokens on each side
Residual check: the leak audit's own measure (1/16-sampled panel windows of the matching DEV domain: loghub for hcompany_cu,
ra_blind for the ra sources) on what each option keeps (kept documents; for cut options, windows wholly inside kept spans).
Commands
  targets                 -> OUTD/loghub_full.npy, OUTD/ra_full.npy + ra_df.npy (sorted unique hashes, researcharena doc counts)
  scan                    -> data/benchmarks/results/gen_panel/decontam_v7_dryrun.json (+ .md table), OUTD/<rule>_exclude.json
  build                   -> tokens/qwen3_zip32/<source>_dc (from the v6 zip32 shards; see _build_shard),
                             data/agent_logs/results/mix_v7_decontam_build.json (docs / tokens removed per source)
  prune                   -> drops the _dc documents that still hit the target in zip32 tokens ('pruned' in the build json)
  verify                  -> data/agent_logs/results/mix_v7_decontam_verify.json: residual overlap, every training window of the
                             _dc shards (and of the v6 shards for reference) vs the sampled and the full DEV-panel windows
Run: slurm_scripts/il02_gen_decontam.sbatch (CPU, one node at most; CMDS="build prune verify" for mix v7)
"""
import argparse, glob, hashlib, json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

_HERE = str(Path(__file__).resolve().parent)
sys.path[:] = [p for p in sys.path if p and str(Path(p).resolve()) != _HERE]  # the script dir's profile.py shadows the stdlib one
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from ilogs_research.finetune import data as D  # noqa: E402
import cProfile  # noqa: E402,F401  (stdlib profile now, before data/agent_logs (its profile.py) is on sys.path; torch._dynamo imports it later)
sys.path.append(_HERE)
import eval_overlap as E  # noqa: E402

TOK = Path("/data20/chandan.singh/data/agent_logs/tokens")
OUTD = Path("/data20/chandan.singh/data/agent_logs/decontam_v7")
RES = REPO / "data/benchmarks/results/gen_panel"
PANEL = Path("/data20/chandan.singh/results/gen_panel/leak_full/panel_fps.npz")
LOGHUB = Path("/data20/chandan.singh/data/loghub")
BLIND = Path("/data20/chandan.singh/data/blind_ra")
SOURCES = {"hcompany_cu": "loghub", "posttrainbench": "ra", "swe_chat": "ra", "naturebench": "ra"}
BOILER, MARGIN, N = 20, 64, 32


def full_hashes(t):
    """eval_overlap.fingerprints' window hash for every window (no sampling): (hashes uint64 [n - 31])."""
    n = len(t) - N + 1
    if n <= 0:
        return np.zeros(0, np.uint64)
    t = np.asarray(t).astype(np.uint64)
    h = np.zeros(n, np.uint64)
    with np.errstate(over="ignore"):
        for j in range(N):
            h += t[j:j + n] * E.K[j]
        h ^= h >> np.uint64(29)
        h *= np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(32)
    return h


def root_of(s):
    return next(TOK / r for r in ("qwen3_min", "qwen3_min_tokonly") if (TOK / r / s).is_dir())


def _text_hashes(job):
    """unique full window hashes of bytes [a, b) of a file (b = None: to the end), raw and minify_exact text."""
    import general2 as G
    from ilogs_research.finetune.prepare import pieces
    from ilogs_research.minify import minify_exact
    path, a, b = job
    with open(path, "rb") as f:
        f.seek(a); raw = f.read() if b is None else f.read(b - a)
    tok = G.tokenizer()
    out = []
    for txt in {raw.decode("utf-8", "replace"), minify_exact(raw)[0].decode("utf-8", "replace")}:
        for p in pieces(txt):
            out.append(np.unique(full_hashes(np.asarray(tok(p, add_special_tokens=False)["input_ids"], np.uint32))))
    return np.unique(np.concatenate(out)) if out else np.zeros(0, np.uint64)


def chunks(path, size=8 << 20):
    """(path, a, b) newline-aligned byte ranges of about size bytes."""
    n = Path(path).stat().st_size
    out, a = [], 0
    with open(path, "rb") as f:
        while a < n:
            b = min(n, a + size)
            if b < n:
                f.seek(b); line = f.readline(); b += len(line)
            out.append((path, a, b)); a = b
    return out


def _shard_doc_hashes(base):
    """concatenated per-document unique full hashes of one token shard (each document counted once per hash)."""
    d = np.load(base + ".docs.npy")
    t = np.memmap(base + ".bin", dtype=np.uint32, mode="r")
    return np.concatenate([np.unique(full_hashes(t[o:o + n])) for o, n in zip(d["offset"], d["ntok"])] or [np.zeros(0, np.uint64)])


def cmd_targets(a):
    OUTD.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    files = sorted(glob.glob(str(LOGHUB / "raw" / "*.txt"))) + sorted(glob.glob(str(LOGHUB / "raw_gb" / "*.txt")))
    with Pool(a.procs) as p:
        lh = np.unique(np.concatenate(p.map(_text_hashes, [c for f in files for c in chunks(f)], chunksize=1)))
    np.save(OUTD / "loghub_full.npy", lh)
    print(f"loghub: {len(files)} files, {len(lh):,} unique windows ({time.time() - t0:.0f} s)", flush=True)
    bases = [f[:-len(".docs.npy")] for f in sorted(glob.glob(str(root_of("researcharena") / "researcharena" / "part-*.docs.npy")))]
    blind = sorted(glob.glob(str(BLIND / "*" / "*.json")))
    with Pool(a.procs) as p:
        parts = p.map(_shard_doc_hashes, bases, chunksize=1) + p.map(_text_hashes, [(f, 0, None) for f in blind], chunksize=1)  # a blind file = one document
    h, df = np.unique(np.concatenate(parts), return_counts=True)
    np.save(OUTD / "ra_full.npy", h); np.save(OUTD / "ra_df.npy", np.minimum(df, 65535).astype(np.uint16))
    meta = dict(loghub_files=[dict(file=f, sha256=hashlib.sha256(open(f, "rb").read()).hexdigest()) for f in files],
                loghub_windows=int(len(lh)), ra_shards=len(bases), blind_files=len(blind), ra_windows=int(len(h)),
                ra_rare_windows=int((df <= BOILER).sum()), seconds=round(time.time() - t0))
    (OUTD / "targets_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print({k: v for k, v in meta.items() if k != "loghub_files"}, flush=True)


_T = {}


def _target(kind):
    if kind not in _T:
        if kind == "loghub":
            _T[kind] = (np.load(OUTD / "loghub_full.npy", mmap_mode="r"), None)
        else:
            _T[kind] = (np.load(OUTD / "ra_full.npy", mmap_mode="r"), np.load(OUTD / "ra_df.npy", mmap_mode="r"))
        z = np.load(PANEL)
        dom = "loghub" if kind == "loghub" else "ra_blind"
        _T[kind + "_panel"] = np.unique(np.concatenate([z[f"h{i}"] for i, k in enumerate(z["keys"]) if str(k).startswith(dom + "/")]))
    return _T[kind]


def member(arr, h):
    i = np.minimum(np.searchsorted(arr, h), len(arr) - 1)
    return np.asarray(arr[i]) == h, i


def cut_kept(n, pos):
    """bool [n] tokens kept after cutting each matched window start in pos (window + MARGIN each side)."""
    keep = np.ones(n, bool)
    if len(pos):
        delta = np.zeros(n + 1, np.int64)
        np.add.at(delta, np.maximum(pos - MARGIN, 0), 1)
        np.add.at(delta, np.minimum(pos + N + MARGIN, n), -1)
        keep = np.cumsum(delta[:n]) == 0
    return keep


def _scan_shard(args):
    src, kind, base = args
    tgt, df = _target(kind)
    panel = _T[kind + "_panel"]
    d = np.load(base + ".docs.npy")
    t = np.memmap(base + ".bin", dtype=np.uint32, mode="r")
    rows = []
    for k, (o, n) in enumerate(zip(d["offset"], d["ntok"])):
        x = np.asarray(t[o:o + n])
        h = full_hashes(x)
        m, i = member(tgt, h)
        pos_any = np.nonzero(m)[0]
        pos_rare = pos_any[np.asarray(df[i[pos_any]]) <= BOILER] if df is not None else pos_any
        pp, ph = E.fingerprints(x)  # the audit's sampled windows matching the DEV panel domain
        pm = member(panel, ph)[0]
        ppos = pp[pm]
        r = dict(sha1=int(d["sha1"][k]), split=int(d["split"][k]), ntok=int(n), any=int(len(pos_any)), rare=int(len(pos_rare)), panel=int(len(ppos)))
        for nm, pos in (("any", pos_any), ("rare", pos_rare)):
            keep = cut_kept(int(n), pos)
            r[f"cut_{nm}_removed"] = int((~keep).sum())
            if len(ppos):  # panel windows wholly inside kept tokens
                cs = np.concatenate([[0], np.cumsum(~keep)])
                r[f"cut_{nm}_panel_left"] = int(((cs[np.minimum(ppos + N, n)] - cs[ppos]) == 0).sum())
            else:
                r[f"cut_{nm}_panel_left"] = 0
        rows.append(r)
    return src, rows


def cmd_scan(a):
    t0 = time.time()
    jobs = [(s, kind, f[:-len(".docs.npy")]) for s, kind in SOURCES.items() for f in sorted(glob.glob(str(root_of(s) / s / "part-*.docs.npy")))]
    jobs.sort(key=lambda j: -Path(j[2] + ".bin").stat().st_size)
    per = {s: [] for s in SOURCES}
    with Pool(a.procs) as p:
        for s, rows in p.imap_unordered(_scan_shard, jobs, chunksize=1):
            per[s] += rows
    out = dict(label="dry run for mix v7 (nothing reads these lists yet)", window="all 32-token windows (eval_overlap hash, no sampling)",
               boiler=BOILER, margin=MARGIN, residual="1/16-sampled DEV panel windows (loghub domain for hcompany_cu, ra_blind for the ra sources)",
               sources={})
    md = ["| source | target | option | docs removed | tokens removed | share of tokens | panel windows before | after |", "|---|---|---|---|---|---|---|---|"]
    for s, rows in per.items():
        kind = SOURCES[s]
        T = sum(r["ntok"] for r in rows); P = sum(r["panel"] for r in rows)
        opts = {}
        rules = [("drop_any", "any")] + ([("drop_rare", "rare")] if kind == "ra" else [])
        for nm, key in rules:
            drop = [r for r in rows if r[key] > 0]
            opts[nm] = dict(docs_removed=len(drop), docs_share=round(len(drop) / len(rows), 5), tokens_removed=sum(r["ntok"] for r in drop),
                            tokens_share=round(sum(r["ntok"] for r in drop) / T, 5), panel_left=sum(r["panel"] for r in rows if r[key] == 0))
            (OUTD / f"{s}_{nm}_exclude.json").write_text(json.dumps(sorted(r["sha1"] for r in drop)) + "\n")
        for key in (["any", "rare"] if kind == "ra" else ["any"]):
            rem = sum(r[f"cut_{key}_removed"] for r in rows)
            opts[f"cut_{key}"] = dict(docs_touched=sum(1 for r in rows if r[key] > 0), tokens_removed=rem, tokens_share=round(rem / T, 5),
                                      panel_left=sum(r[f"cut_{key}_panel_left"] for r in rows))
        out["sources"][s] = dict(target=kind, docs=len(rows), tokens=T, panel_windows_before=P, options=opts)
        for nm, v in opts.items():
            md.append(f"| {s} | {kind} | {nm} | {v.get('docs_removed', v.get('docs_touched'))}{'' if 'docs_removed' in v else ' touched'} | "
                      f"{v['tokens_removed'] / 1e6:.1f}M | {100 * v['tokens_share']:.2f}% | {P} | {v['panel_left']} |")
        print(s, out["sources"][s], flush=True)
    out["seconds"] = round(time.time() - t0)
    (RES / "decontam_v7_dryrun.json").write_text(json.dumps(out, indent=1) + "\n")
    (RES / "decontam_v7_dryrun.md").write_text("Decontamination dry run for mix v7 (data/agent_logs/decontam_v7.py; counts only). "
                                               f"Cut options remove each matched window plus {MARGIN} tokens per side. 'panel windows' = the leak "
                                               "audit's sampled DEV-panel windows found in the source (before) and in what the option keeps (after).\n\n"
                                               + "\n".join(md) + "\n")


ZIP = TOK / "qwen3_zip32"
MIN_PIECE = 64  # kept spans shorter than this many minified tokens are dropped too (counted as removed)
DC = "_dc"  # mix v7 source <s>_dc = source s after this filter (data.sess_dir maps it to sessions/<s>)


def _token_bytes(tok):
    """[vocab] bytes of every token id (byte-level BPE alphabet inverted; added tokens: their content as UTF-8)."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))  # GPT-2 bytes_to_unicode
    cs, k = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + k); k += 1
    inv = {chr(c): b for b, c in zip(bs, cs)}
    added = {i: t.content for i, t in tok.added_tokens_decoder.items()}
    out = []
    for i in range(len(tok)):
        if i in added:
            out.append(added[i].encode("utf-8")); continue
        t = tok.convert_ids_to_tokens(i)
        out.append(bytes(inv[c] for c in t) if t is not None else b"")
    return out


_TB = {}


def _build_shard(args):
    """One tokens/qwen3_zip32/<src> shard -> tokens/qwen3_zip32/<src>_dc/<same name>. hcompany_cu: documents of the drop_any list
    left out (other documents copied as they are). ra sources (cut_any): a document with no full window in researcharena + blind
    cohort is copied as it is; otherwise its minified tokens (tokens/qwen3_min(_tokonly), same sha1) lose every matched window plus
    MARGIN tokens per side, in documents that v6 hoisted widened to whole lines (partial lines at a cut edge go too, so JSON lines
    stay whole and hoist still applies; in the others a span that does not end at a newline gets one); the kept spans of >= MIN_PIECE tokens, joined in order, are the document's new text, which goes through
    prepare_zip.zip_tokens with the parent's (S, m_far, m_near) (a first version made every span its own document: dedup and
    hoist then lost the session's repeats, +27% residual tokens for swe_chat); sha1 of the new text, parent's split / secret /
    row / agentic. Returns per-shard counts."""
    import hashlib, os
    from ilogs_research.finetune import prepare as P
    from ilogs_research.finetune.prepare_zip import zip_tokens
    from ilogs_research.finetune.data import ZDOC
    src, base = args
    kind = SOURCES[src]
    out_base = str(ZIP / (src + DC) / Path(base).name)
    z = np.load(base + ".docs.npy")
    zt = np.memmap(base + ".bin", dtype=np.uint32, mode="r")
    st = dict(docs_in=len(z), docs_dropped=0, docs_cut=0, pieces=0, pieces_dropped_short=0, min_tokens_in=int(z["ntok_min"].sum()),
              min_tokens_removed=0, zip_tokens_in=int(z["ntok"].sum()), zip_tokens_out=0,
              train=dict(docs_in=int((z["split"] == 0).sum()), zip_tokens_in=int(z["ntok"][z["split"] == 0].sum()), zip_tokens_out=0, min_tokens_removed=0))
    if kind == "loghub":
        drop = set(json.loads((OUTD / f"{src}_drop_any_exclude.json").read_text()))
    else:
        tgt, _ = _target(kind)
        mb = root_of(src) / src / Path(base).name
        md = np.load(str(mb) + ".docs.npy")
        mt = np.memmap(str(mb) + ".bin", dtype=np.uint32, mode="r")
        by_sha = {int(h): k for k, h in enumerate(md["sha1"])}
        if "tok" not in _TB:
            _TB["tok"] = P.tokenizer(sorted(glob.glob(P.MODEL + "/*/"))[0])
            _TB["bytes"] = _token_bytes(_TB["tok"])
        tok, tb = _TB["tok"], _TB["bytes"]
    rows, chunks_out, off = [], [], 0
    for k in range(len(z)):
        r = z[k]
        x = np.asarray(zt[r["offset"]:r["offset"] + r["ntok"]])
        tr = int(r["split"]) == 0
        if kind == "loghub":
            if int(r["sha1"]) in drop:
                st["docs_dropped"] += 1; st["min_tokens_removed"] += int(r["ntok_min"])
                if tr:
                    st["train"]["min_tokens_removed"] += int(r["ntok_min"])
                continue
            pieces = [(r, x)]
        else:
            j = by_sha[int(r["sha1"])]
            m = np.asarray(mt[md["offset"][j]:md["offset"][j] + md["ntok"][j]])
            pos = np.nonzero(member(tgt, full_hashes(m))[0])[0]
            if not len(pos):
                pieces = [(r, x)]
            else:
                st["docs_cut"] += 1
                keep = cut_kept(len(m), pos)
                e = np.diff(np.concatenate([[0], keep.astype(np.int8), [0]]))
                runs = list(zip(np.nonzero(e == 1)[0], np.nonzero(e == -1)[0]))
                nl = np.array([b"\n" in tb[i] for i in m.tolist()], bool)  # tokens holding a newline
                lines = bool(r["hoisted"])  # whole lines only where hoist applied in v6 (JSON lines; elsewhere it costs 5x the tokens)
                kept_tok = []  # lines: a span not at the document's start begins after its first newline token, one not at
                for a0, b0 in runs:  # the end stops after its last (cut edges mid-line drop the partial lines)
                    if lines and a0 > 0:
                        w = np.nonzero(nl[a0:b0])[0]
                        if not len(w):
                            continue
                        a0 = a0 + int(w[0]) + 1
                    if lines and b0 < len(m):
                        w = np.nonzero(nl[a0:b0])[0]
                        if not len(w):
                            continue
                        b0 = a0 + int(w[-1]) + 1
                    if b0 - a0 >= MIN_PIECE:
                        kept_tok.append((a0, b0))
                    else:
                        st["pieces_dropped_short"] += 1
                kept_n = int(sum(b0 - a0 for a0, b0 in kept_tok))
                removed = len(m) - kept_n
                pieces = []
                if kept_n:  # the kept lines, in order, as one document (so hoist and dedup see the session as in v6)
                    texts = [b"".join(tb[i] for i in m[a0:b0].tolist()).decode("utf-8", "ignore") for a0, b0 in kept_tok]  # 'ignore': a
                    text = "".join(t if t.endswith("\n") or k == len(texts) - 1 else t + "\n" for k, t in enumerate(texts))  # cut edge may split a character; spans end at a newline
                    S, mf, mn = int(r["seg"]), int(r["m_far"]), int(r["m_near"])
                    res, n_full, hoisted, ncp, cpb = zip_tokens(tok, text, S, mf, mn)
                    h = hashlib.sha1(text.encode("utf-8", "replace")).digest()
                    q = r.copy()
                    nb = len(text.encode("utf-8"))
                    q["sha1"] = int.from_bytes(h[:8], "little", signed=True); q["nbytes"] = nb
                    q["ntok_full"], q["ntok_min"], q["hoisted"], q["n_copies"], q["copy_bytes"] = n_full, kept_n, hoisted, ncp, cpb
                    if len(res):
                        pieces.append((q, res.astype(np.uint32)))
                        st["pieces"] += len(kept_tok)
                else:
                    st["docs_dropped"] += 1
                st["min_tokens_removed"] += removed
                if tr:
                    st["train"]["min_tokens_removed"] += removed
        for q, t in pieces:
            q = q.copy()
            q["offset"], q["ntok"] = off, len(t)
            rows.append(q); chunks_out.append(t); off += len(t)
            st["zip_tokens_out"] += len(t)
            if tr:
                st["train"]["zip_tokens_out"] += len(t)
    os.makedirs(os.path.dirname(out_base), exist_ok=True)
    with open(out_base + ".bin.part", "wb") as f:
        for t in chunks_out:
            np.asarray(t, np.uint32).tofile(f)
    os.replace(out_base + ".bin.part", out_base + ".bin")
    d = np.zeros(len(rows), ZDOC)
    for i, q in enumerate(rows):
        d[i] = q
    st["dup_sha1_rows"] = int(len(d) - len(np.unique(d["sha1"])))  # duplicates already in the v6 shard (copied as they were)
    np.save(out_base + ".docs.tmp.npy", d)
    os.replace(out_base + ".docs.tmp.npy", out_base + ".docs.npy")
    return src, st


def cmd_build(a):
    """mix v7 sources: tokens/qwen3_zip32/<s>_dc for the four SOURCES (new directories; the v6 shards are only read)."""
    t0 = time.time()
    jobs = [(s, f[:-len(".docs.npy")]) for s in SOURCES for f in sorted(glob.glob(str(ZIP / s / "part-*.docs.npy")))]
    for s in SOURCES:
        assert not (ZIP / (s + DC)).exists() or a.force, f"{ZIP / (s + DC)} exists (--force to rebuild)"
    jobs.sort(key=lambda j: -Path(j[1] + ".bin").stat().st_size)
    tot = {s: {} for s in SOURCES}

    def add(acc, st):
        for k, v in st.items():
            if isinstance(v, dict):
                add(acc.setdefault(k, {}), v)
            else:
                acc[k] = acc.get(k, 0) + v
    with Pool(a.procs) as p:
        for s, st in p.imap_unordered(_build_shard, jobs, chunksize=1):
            add(tot[s], st)
    out = dict(rule=dict(hcompany_cu="drop_any (documents sharing any 32-token window with any Loghub file held)",
                         ra=f"cut_any: every window matched in researcharena + blind cohort cut with {MARGIN} tokens per side, cut edges "
                            f"widened to whole lines in documents v6 hoisted (else a newline joins the spans), kept spans >= {MIN_PIECE} tokens joined in order as the document's text (one document per "
                            "session, prepare_zip.zip_tokens with the parent's dedup setting); pieces = kept spans"),
               root=str(ZIP), sources=tot, seconds=round(time.time() - t0))
    (REPO / "data/agent_logs/results/mix_v7_decontam_build.json").write_text(json.dumps(out, indent=1) + "\n")
    for s, v in tot.items():
        print(s, v, flush=True)


_PF = {}


def _panel_full():
    """{domain: sorted unique hashes of EVERY 32-token window of the panel's scored texts} for loghub and ra_blind
    (gen_panel_leak_full.panel_texts, tokenized as general2.token_fps: newline-aligned pieces)."""
    if not _PF:
        sys.path.insert(0, str(REPO / "data/benchmarks"))
        import gen_panel_leak_full as GL
        import general2 as G
        from ilogs_research.finetune.prepare import pieces
        tok = G.tokenizer()
        acc = {"loghub": [], "ra_blind": []}
        for (dom, _), texts in GL.panel_texts().items():
            if dom in acc:
                for t in texts:
                    ids = np.concatenate([np.asarray(tok(p, add_special_tokens=False)["input_ids"], np.uint32) for p in pieces(t)])
                    acc[dom].append(np.unique(full_hashes(ids)))
        for dom, v in acc.items():
            _PF[dom] = np.unique(np.concatenate(v))
        np.savez(OUTD / "panel_full.npz", **_PF)
    return _PF


def _verify_shard(args):
    """Counts of the training windows (split 0, not secret, every window) of one shard that hit: the leak audit's sampled DEV-panel
    hashes of the matching domain, every DEV-panel window of that domain, and the full filter target."""
    src, base = args
    kind = SOURCES[src.removesuffix(DC)]
    dom = "loghub" if kind == "loghub" else "ra_blind"
    if "pf" not in _TB:
        z = np.load(OUTD / "panel_full.npz"); _TB["pf"] = {k: z[k] for k in z.files}
    tgt, _ = _target(kind)
    panel_s, panel_f = _T[kind + "_panel"], _TB["pf"][dom]
    d = np.load(base + ".docs.npy")
    t = np.memmap(base + ".bin", dtype=np.uint32, mode="r")
    r = dict(docs=0, tokens=0, windows=0, panel_sampled=0, panel_all=0, target=0, docs_hit_target=0)
    for o, n, sp, sec in zip(d["offset"], d["ntok"], d["split"], d["secret"]):
        if sp != 0 or sec or n == 0:
            continue
        h = full_hashes(np.asarray(t[o:o + n]))
        r["docs"] += 1; r["tokens"] += int(n); r["windows"] += len(h)
        r["panel_sampled"] += int(member(panel_s, h)[0].sum())
        r["panel_all"] += int(member(panel_f, h)[0].sum())
        k = int(member(tgt, h)[0].sum()); r["target"] += k; r["docs_hit_target"] += k > 0
    return src, r


def cmd_verify(a):
    """Residual overlap of the v7 sources (tokens/qwen3_zip32/<s>_dc, what training reads) and, for reference, of their v6 shards."""
    t0 = time.time()
    _panel_full()
    names = [s + DC for s in SOURCES] + ([] if a.v7_only else list(SOURCES))
    jobs = [(s, f[:-len(".docs.npy")]) for s in names for f in sorted(glob.glob(str(ZIP / s / "part-*.docs.npy")))]
    jobs.sort(key=lambda j: -Path(j[1] + ".bin").stat().st_size)
    tot = {s: {} for s in names}
    with Pool(a.procs) as p:
        for s, r in p.imap_unordered(_verify_shard, jobs, chunksize=1):
            for k, v in r.items():
                tot[s][k] = tot[s].get(k, 0) + v
    out = dict(rule="every 32-token window of every training document (split 0, not secret) of tokens/qwen3_zip32/<source>; hits on: "
               "panel_sampled = the leak audit's 1/16-sampled DEV-panel hashes of the matching domain (gen_panel_leak_full method; "
               "loghub for hcompany_cu, ra_blind for the ra sources), panel_all = every window of those panel texts, target = the "
               "filter's full target (all Loghub files held / researcharena + blind cohort)",
               panel_windows={k: int(len(v)) for k, v in _PF.items()}, sources=tot, seconds=round(time.time() - t0))
    (REPO / "data/agent_logs/results/mix_v7_decontam_verify.json").write_text(json.dumps(out, indent=1) + "\n")
    for s, v in tot.items():
        print(s, v, flush=True)


def _prune_shard(args):
    """Drop the documents of one <s>_dc shard (ra sources) that still share a full window with the target in zip32 tokens (hoist,
    re-tokenization and dedup can rejoin matched text); the shard is rewritten in place (it is this module's own output)."""
    import os
    src, base = args
    tgt, _ = _target(SOURCES[src.removesuffix(DC)])
    d = np.load(base + ".docs.npy")
    t = np.memmap(base + ".bin", dtype=np.uint32, mode="r")
    keep = np.array([not member(tgt, full_hashes(np.asarray(t[o:o + n])))[0].any() for o, n in zip(d["offset"], d["ntok"])], bool)
    st = dict(docs_dropped=int((~keep).sum()), train_docs_dropped=int((~keep & (d["split"] == 0)).sum()),
              zip_tokens_dropped=int(d["ntok"][~keep].sum()), train_zip_tokens_dropped=int(d["ntok"][~keep & (d["split"] == 0)].sum()),
              min_tokens_dropped=int(d["ntok_min"][~keep].sum()), train_min_tokens_dropped=int(d["ntok_min"][~keep & (d["split"] == 0)].sum()))
    if keep.all():
        return src, st
    nd = d[keep].copy()
    if not len(nd):  # every document dropped: no shard (np.memmap cannot map an empty file)
        del t
        os.remove(base + ".bin"); os.remove(base + ".docs.npy")
        return src, st
    with open(base + ".bin.part", "wb") as f:
        off = 0
        for k in np.nonzero(keep)[0]:
            np.asarray(t[d["offset"][k]:d["offset"][k] + d["ntok"][k]]).tofile(f)
        nd["offset"] = np.concatenate([[0], np.cumsum(nd["ntok"])[:-1]]) if len(nd) else nd["offset"]
    del t
    os.replace(base + ".bin.part", base + ".bin")
    np.save(base + ".docs.tmp.npy", nd)
    os.replace(base + ".docs.tmp.npy", base + ".docs.npy")
    return src, st


def cmd_prune(a):
    """After build: drop the _dc documents of the ra sources that still hit the target in zip32 tokens (adds 'pruned' to the build json)."""
    jobs = [(s + DC, f[:-len(".docs.npy")]) for s, k in SOURCES.items() if k == "ra" for f in sorted(glob.glob(str(ZIP / (s + DC) / "part-*.docs.npy")))]
    jobs.sort(key=lambda j: -Path(j[1] + ".bin").stat().st_size)
    tot = {s + DC: {} for s, k in SOURCES.items() if k == "ra"}
    with Pool(a.procs) as p:
        for s, st in p.imap_unordered(_prune_shard, jobs, chunksize=1):
            for k, v in st.items():
                tot[s][k] = tot[s].get(k, 0) + v
    f = REPO / "data/agent_logs/results/mix_v7_decontam_build.json"
    out = json.loads(f.read_text())
    out["pruned"] = dict(rule="after the cut: _dc documents with any full 32-token window in the target, in zip32 tokens, dropped", sources=tot)
    f.write_text(json.dumps(out, indent=1) + "\n")
    print(tot, flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("targets", "scan", "build", "prune", "verify"):
        q = sub.add_parser(c); q.add_argument("--procs", type=int, default=64)
        if c == "build":
            q.add_argument("--force", action="store_true")
        if c == "verify":
            q.add_argument("--v7-only", action="store_true")
    a = ap.parse_args()
    dict(targets=cmd_targets, scan=cmd_scan, build=cmd_build, prune=cmd_prune, verify=cmd_verify)[a.cmd](a)


if __name__ == "__main__":
    main()
