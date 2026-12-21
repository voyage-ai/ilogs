"""FINAL v1: the frozen held-out test set (data/benchmarks/results/fable_overfit_critique.md Sec. 3). Run once, CPU only, by a
session that does no tuning. Nobody runs a coder on these files except at a scheduled look (data/benchmarks/final_ledger.md).

Pool: the tokenizer-only sources (data/agent_logs/catalog.py TOKENIZER_ONLY) that are in no training mix (catalog.SOURCES,
GENERAL, GENERAL2, heldout_eval SYSLOG_TRAIN_V6, AGENT_TRAIN_V5, AGENT_TRAIN_V6) and no held-out set (heldout_eval AGENT,
SYSLOG), minus
  - the DEV type panel's sources (critique rows 5 and 7: DEV_SOURCES), so DEV and FINAL share no source;
  - agenttrove (source of the AgentTrove64 eval set, DEV);
  - near-copies of a training or held-out source and benchmark-canary sets (NEAR_COPY, as listed in catalog.py / heldout_eval.py);
  - sources without built sessions.
The pool is split by a seeded shuffle: the first half is FINAL v1, the second half is the reserve for FINAL v2 (names only;
nothing is read from reserve sources).
v1 content, under OUT (/data20/chandan.singh/data/final_eval_v1/):
  sources/<source>.txt   whole non-secret sessions of each v1 source in seeded order that passed the per-session audit, up to
                         PER_SOURCE bytes, type 'agent' or 'syslog' (LOG_LIKE)
  synthetic/...          the adversarial generators of type_panel/build.py (binary-ish, very repetitive, short / tier edges)
                         with a new seed, built from v1 source text (not from DEV text)
  gb/agent_gb.txt        one real archive of up to 1e9 bytes: every other unique whole session that passed the audit (candidates
                         water-filled to 2.5 GB over the v1 sources), shuffled, never padded by repeats
There is no dated (post-freeze download) part in v1; it is planned for v2.
Writes data/benchmarks/final_manifest.json (per file: path, type, source, bytes, sha256; the reserve; sha of the ordered
manifest). No text, no statistics of the text.
Run (CPU): final_eval_build.py cand (candidate whole sessions, CAND) -> type_panel/leak.py --final-sessions (per-session audit,
FLAGS) -> final_eval_build.py finalize (FINAL v1 from the sessions that passed) -> type_panel/leak.py (file-level audit of DEV + FINAL).
"""
import hashlib, json, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "data/benchmarks/type_panel")]; sys.path.append(str(ROOT / "data/agent_logs"))  # appended: its profile.py must not shadow the stdlib
import build as B  # noqa: E402  (type_panel/build.py: sessions(), cut(), synthetic generators)

OUT = Path("/data20/chandan.singh/data/final_eval_v1")
MAN = ROOT / "data/benchmarks/final_manifest.json"
SEED = 20261213_2  # not the DEV seed
PER_SOURCE = 3 * B.MB
GB = 10**9
DEV_SOURCES = ["zeek_iscx2017", "proxy_http_traces", "clp_hadoop_part1", "nebius_openhands", "openhands_evals", "swarmworld_repl",
               "amongus_x", "deepresearchgym_logs"]
NEAR_COPY = ["agenttrove", "nebius_sweagent", "swesmith_rs", "tau2_monte", "tau2_uq", "wmo_tau", "tau_bench_hist", "inferencebench",
             "openrsi_logs", "agentnative", "pupno_rebench", "apex_tb21", "tb21_qwen", "tb2_yoonholee", "mirl_tb", "dataclaw_march",
             "dataclaw_more", "codex_personal_pom", "liveclaw", "mustier_pi", "nemotron_terminal", "nemotron_terminal_pivot"]
LOG_LIKE = {"security_small", "yunjue", "ocel_agent_traces", "deepresearchgym_logs", "cam_lds", "lo2_sample", "multisource_openstack",
            "ctu_hornet65", "cyberlab_honeynet"}


def pool():
    import catalog as C
    from ilogs_research.finetune import heldout_eval as H
    used = set(C.SOURCES) | set(getattr(C, "GENERAL", {})) | set(getattr(C, "GENERAL2", {})) | set(H.SYSLOG_TRAIN_V6) | \
        set(H.AGENT_TRAIN_V5) | set(H.AGENT_TRAIN_V6)
    held = set(H.AGENT) | set(H.SYSLOG)
    untouched = sorted(set(C.TOKENIZER_ONLY) - used - held)
    built = [s for s in untouched if list((B.SESS / s).glob("part-*.parquet"))]
    cand = [s for s in built if s not in DEV_SOURCES and s not in NEAR_COPY]
    return untouched, built, cand


CAND = Path("/data20/chandan.singh/data/final_eval_v1_cand")  # candidate sessions (stage 1), audited per session by leak.py
FLAGS = Path("/data20/chandan.singh/runs/type_panel/final_cand_flags.json")  # per-session audit result (no text)
CAND_GB = int(2.5 * GB)


def split():
    untouched, built, cand = pool()
    order = sorted(cand)
    random.Random(SEED).shuffle(order)
    return untouched, built, sorted(order[: (len(order) + 1) // 2]), sorted(order[(len(order) + 1) // 2:])


def stage_cand():
    """stage 1: candidate whole sessions of the v1 sources (water-filled to CAND_GB), one file per source + byte ranges"""
    import pyarrow.parquet as pq
    _, _, v1, _ = split()
    CAND.mkdir(parents=True, exist_ok=True)
    avail = {}
    for s in v1:
        avail[s] = sum(sum(pq.ParquetFile(f).read(columns=["n_bytes"]).column("n_bytes").to_pylist())
                       for f in sorted((B.SESS / s).glob("part-*.parquet")))
    caps, rem, srcs = {}, CAND_GB, sorted(v1, key=lambda s: avail[s])
    for i, s in enumerate(srcs):  # water-filling: small sources whole, the rest share what is left
        caps[s] = min(avail[s], int(rem / (len(srcs) - i)))
        rem -= caps[s]
    index, seen = {}, set()
    for s in v1:
        docs = B.sessions(s, max(caps[s], 2 * PER_SOURCE), max_doc=64 * B.MB, seed=f"{SEED}:cand:{s}", as_list=True) if caps[s] else []
        rng, a, buf = [], 0, []
        for d in docs:
            b = d.encode()
            h = hashlib.sha256(b).digest()
            if h in seen:  # unique whole sessions only
                continue
            seen.add(h); buf.append(b); rng.append((a, a + len(b))); a += len(b)
        (CAND / f"{s}.txt").write_bytes(b"".join(buf))
        index[s] = rng
        print(s, len(rng), "sessions", a, "bytes", flush=True)
    (CAND / "index.json").write_text(json.dumps(dict(caps=caps, sessions=index)))


def synthetic_png(seed, w=512, h=384):
    """a deterministic grayscale PNG (smooth random walk rows) made with zlib; no file read"""
    import struct, zlib
    r = random.Random(seed)
    rows, v = [], [r.randrange(256) for _ in range(w)]
    for _ in range(h):
        v = [max(0, min(255, x + r.randrange(-6, 7))) for x in v]
        rows.append(b"\x00" + bytes(v))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(b"".join(rows), 9)) + chunk(b"IEND", b""))


def stage_finalize():
    """stage 2: build FINAL v1 from the candidate sessions that passed the per-session audit"""
    import io, zipfile
    assert not MAN.exists(), f"{MAN} exists: FINAL v1 is frozen (draw v2 instead)"
    untouched, built, v1, reserve = split()
    idx = json.loads((CAND / "index.json").read_text())
    flags = json.loads(FLAGS.read_text())
    B.OUT, B.files = OUT, []
    clean, audit = {}, {}
    for s in v1:
        raw = (CAND / f"{s}.txt").read_bytes()
        ok = [raw[a:b].decode() for k, (a, b) in enumerate(idx["sessions"][s]) if not flags["drop"][s][k]]
        audit[s] = dict(candidates=len(idx["sessions"][s]), clean=len(ok))
        clean[s] = ok
    rng = random.Random(f"{SEED}:files")
    texts, used = {}, {}
    for s in v1:  # per-source files: clean sessions in candidate (seeded) order up to PER_SOURCE
        out, n = [], 0
        for d in clean[s]:
            if n + len(d.encode()) > PER_SOURCE:
                continue
            out.append(d); n += len(d.encode())
        used[s] = set(range(len(out)))
        if out:
            texts[s] = "".join(out)
            B.put("sources", f"{s}.txt", texts[s], s, f"{len(out)} whole sessions (each passed the per-session audit)")
            B.files[-1]["type"] = "syslog" if s in LOG_LIKE else "agent"
    agent_src = [s for s in texts if s not in LOG_LIKE]
    big = sorted(texts, key=lambda s: -len(texts[s]))
    base = B.cut("".join(texts[s] for s in agent_src), 2 * B.MB)
    z = io.BytesIO()
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for s in big[:4]:
            zf.writestr(f"{s}.txt", texts[s][: 400_000])
    B.binaryish(SEED, "synthetic", base=base, blobs=(synthetic_png(SEED), z.getvalue()), ca=False)
    logsrc = [s for s in big if s in LOG_LIKE] or big
    B.repetitive(SEED, "synthetic", block=texts[logsrc[0]], block_src=logsrc[0])
    allb = "".join(texts[s] for s in big).encode()
    allb = allb * (1 + (46 * B.MB) // max(1, len(allb)))  # only for byte cuts above the clean total (log_32MiB +-1)
    B.t_short(SEED, "synthetic", bases=dict(code=allb[: 6 * B.MB], chat=allb[6 * B.MB: 12 * B.MB], log=allb[12 * B.MB: 46 * B.MB]))
    for f in B.files:
        if f["file"].startswith("synthetic/"):
            f["type"] = "synthetic"
    # the real GB archive: every remaining clean session, unique, shuffled, never padded by repeats
    rest = [d for s in v1 for k, d in enumerate(clean[s]) if k not in used.get(s, set())]
    random.Random(f"{SEED}:gb").shuffle(rest)
    gb = B.cut("".join(rest), GB)
    B.put("gb", "agent_gb.txt", gb, "+".join(s for s in v1 if clean[s]), f"clean whole sessions of the v1 sources not in sources/, up to 1e9 bytes")
    B.files[-1]["type"] = "gb_agent"
    entries = [{k: f[k] for k in ("file", "type", "source", "bytes", "sha256")} for f in B.files]
    msha = hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()
    MAN.write_text(json.dumps(dict(
        what="FINAL v1 (fable_overfit_critique.md Sec. 3). Frozen: never used to choose anything; looks only per final_ledger.md",
        root=str(OUT), seed=SEED, built_by="final_eval_build.py cand + leak.py --final-sessions + final_eval_build.py finalize",
        audit_rule=flags["rule"], session_audit=audit, untouched_sources=untouched, built_untouched=built,
        excluded_dev_sources=DEV_SOURCES, excluded_near_copies=NEAR_COPY, v1_sources=v1, reserve_sources_v2=reserve,
        files=entries, manifest_sha256=msha, dated_part="none in v1 (planned for v2)",
        history="first draw (2026-12-13 03:36 ET, whole files) failed the audit (50 of 70 files over the window rule); rebuilt from "
                "per-session audited candidates before any look"), indent=1) + "\n")
    print("manifest", msha, len(entries), "files", sum(e["bytes"] for e in entries), "bytes")


if __name__ == "__main__":
    {"cand": stage_cand, "finalize": stage_finalize}[sys.argv[1]]()
