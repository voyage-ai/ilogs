"""Held-out evaluation of a coder model (report 02 Sec. 7): bits per byte on text that neither training nor the report 01
benchmarks use, so models and hyperparameters are not chosen on enwik8 slices or PairLogsLong.

Sets (all through the ilogs-gpu-v6 LM input: corpus minify -> hoist 64 -> tokenize -> dedup 48/192 at S = 8,192 on the
whole document -> uniform segments; prepare_zip.zip_tokens):
  heldout_agent   agent traces of tokenizer-only sources (catalog.TOKENIZER_ONLY: downloaded for tokenizer statistics, never
                  trained on), AGENT below: different kinds, none a copy or extension of a training source.
  heldout_syslog  system and security logs (SYSLOG below), a type the training mix lacks; nothing derived from Loghub
                  (a report 01 benchmark).
  fineweb_val     FineWeb-Edu validation-split pages (split 1 of tokens/qwen3_min/fineweb_edu; never trained on).
  heldout_code    Python source (numpy, sympy, pandas, networkx): /data20/chandan.singh/data/heldout/code_*.py.txt.
  heldout_code2   non-Python source (JavaScript, TypeScript, Java, C, C++, Go, Rust; 2026-12-08), one file per language,
                  cut from a stackv2 shard no training source reads: /data20/chandan.singh/data/heldout/code2_*.txt
                  (data/agent_logs/heldout_code2.py; zero-tolerance overlap test there, then the file-set test here).
  heldout_json    MongoDB sample collections as JSON lines: /data20/chandan.singh/data/mongodb_sample/collections/*.jsonl
                  (files of at least MIN_FILE bytes). The three file sets are files, not sessions: the first 2 x MAX_BYTES bytes of
                  each file are frozen (file, sha1 of those bytes) and pass the same overlap test. Eval only, never trained on.
Two views of the same frozen documents, per model:
  main            S = 8,192 (ilogs-gpu-v6), each document cut at MAX_BYTES: bpb, bpb_copies, bits per token, per source.
  by_position     S = 32,768 (dedup 48/192 at that S), each document cut at 2 x MAX_BYTES: bits per token by the token's
                  position in its segment, buckets [0,512) [512,1K) [1K,2K) [2K,4K) [4K,8K) [8K,16K) [16K,32K). A model
                  fine-tuned on short units loses in the late buckets (ilogs-main ctx_probe, 2026-12-07).
Sampling (seeded): per source, documents in seeded order (not secret-flagged, at least MIN_TOK tokens) until the source's
token budget; a document counts and is scored only up to MAX_BYTES of its minified text (cut at a line end), so one huge
log file cannot fill a set. A sampled document is dropped when it shares a sha1 with a training document, any sampled
32-token window (eval_overlap.fingerprints) with a report 01 eval file, or at least MAX_SHARED (1%) of its windows, and at
least 2, with the training token root tokens/qwen3_min as rare windows (found in at most BOILER training sessions; more =
boilerplate such as system prompts). Every scanned candidate's counts are stored (sets[...]["scan"]), so the rule can be
changed without another scan; the mean shared share of the kept documents is reported.
The sample is frozen in data/agent_logs/results/heldout_sets.json (source, shard, row, sha1, bytes used; no text): built
the first time, reused afterwards, so every model is scored on identical text. A set missing from the file is built and
added (fineweb_val only with --build-fineweb, after the FineWeb rebuild and its Wikipedia audit).

Output per model: data/agent_logs/results/heldout/<name>.json with, per set and per source, bits per byte (LM bits /
minified bytes), bpb_copies ((LM bits + 8 x copy-list bytes) / minified bytes), bits per coded token, and the secondary
(benchmark, not held out) sets zbench_enwik8 and zbench_pairlogs_long of train.py, with the same two views.
Run (1 GPU): .venv/bin/python -m ilogs_research.finetune.heldout_eval --models [name=]DIR ... [--build-only] [--build-fineweb]
"""
import argparse, datetime, glob, hashlib, json, math, os, sys, time, zlib
from multiprocessing import Pool
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from ilogs_research.finetune import data as D
from ilogs_research.finetune import qwen3 as Q  # before prepare: it puts data/agent_logs on sys.path, whose profile.py would shadow the stdlib module torch needs
from ilogs_research.finetune import prepare as P
from ilogs_research.finetune.prepare_zip import zip_tokens

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "data" / "agent_logs" / "results"
SETS = RES / "heldout_sets.json"
TOKONLY = D.TOKONLY_ROOT
V6 = (8192, 48, 192)
MIN_TOK, MAX_BYTES, BOILER = 2000, 256_000, 20
MAX_SHARED = 0.01  # a document is dropped when this share of its sampled 32-token windows is rare training text
# tokenizer-only agent sources, one per kind. Left out on purpose: agentlogs_rest (rest of the training source agentlogs),
# nebius_* (copies), dataclaw_march / dataclaw_more / codex_personal_pom (DataClaw exports, as the training dataclaw_*),
# agentnative (PostTrainBench runs, as posttrainbench), pupno_rebench (SWE-rebench in pi, as pi_glm_rebench), liveclaw
# (OpenClaw, as wildclaw), mustier_pi (pi sessions, as pi_sessions), apex_tb21 / tb21_qwen / mirl_tb (benchmark canaries).
AGENT = ["openhands_feedback", "ranga_codex", "yasha_cc", "swe_smith", "toucan", "tau2_results", "betterwright", "harvey_glm",
         "swarmworld", "distdebug", "tales_cc", "researcharena"]
# System / security logs are split by SOURCE (2026-12-07: system logs become training data for ilogs-lm-0.03). None is
# derived from Loghub. Held out (never trained on; used when sessions/<source> exists, round 6 is still being built):
# log types the training group also has (database server logs: clp_postgresql; Hive text logs; Windows / Sysmon / Zeek:
# otrf_security; microservice RCA: nezha_rca; CI failures: logdx_ci; Apache access / auth.log: elastic_examples_logs) and
# types it lacks (Linux auditd: attackmate_robotdog and part of elastic_examples_logs; SSH honeypot sessions: cowrie_honeypot,
# ctu_honey_llm).
SYSLOG = ["cowrie_honeypot", "ctu_honey_llm", "otrf_security", "attackmate_robotdog", "elastic_examples_logs", "logdx_ci", "nezha_rca",
          "clp_postgresql", "clp_hive"]
# Training group: the system-log sources a training mix may use (import this list; every other syslog-type tokenizer-only
# source added later must go to one of the two lists before it is used). No auditd and no SSH honeypot source here.
SYSLOG_TRAIN = ["clp_elasticsearch", "clp_cockroachdb", "clp_spark_events", "anomod", "rcaeval", "trainticket_anomalies", "lo2v2_logs",
                "otel_demo", "logchunks", "edr_telemetry", "webserver_logs_id", "azure_sentinel_samples", "freellms_honeypot"]
# Round 7 (2026-12-08, approved by ilogs-main; data/agent_logs/results/syslog_candidates.md): classic system logs, built with
# build.py's caps and strict eval filter. A separate list so mix v2 (and v14) keep SYSLOG_TRAIN exactly; mix v3 uses this one.
# Not here: clp_hadoop_part1 (keeps report 01's HDFS_2k benchmark clean), NASA / ClarkNet HTTP (awaiting the user).
SYSLOG_TRAIN_R7 = ["clp_openstack", "pkgforge_logs", "witfoo_syslog", "beats_fixtures"]
SYSLOG_TRAIN_V3 = SYSLOG_TRAIN + SYSLOG_TRAIN_R7
AGENT_TRAIN = []  # tokenizer-only agent sources that go into training: none (they would have to leave AGENT)
assert not set(SYSLOG) & set(SYSLOG_TRAIN_V3) and not set(AGENT) & set(AGENT_TRAIN)
# Mix v5 (2026-12-12, corpus ~2x): tokenizer-only agent sources promoted to training (catalog.TRAIN_V5 has the licence evidence).
# Kept apart from AGENT_TRAIN so the frozen heldout_sets.json split is unchanged (none of them is a held-out source). Built into
# tokens/qwen3_zip32 by prepare_zip --tokonly-train after data/agent_logs/agent_train_xfilter.py (strict eval / held-out filter).
# Not promoted: agenttrove (source of the AgentTrove64 eval set), swarmworld_repl (copy of held-out swarmworld), nebius_*
# (copies of swe_rebench_lb), tb2_yoonholee / tb21_qwen / apex_tb21 (benchmark canaries), amongus_x (card: no deception
# training), cogym_real / agenttracer / security_small (CC-BY-SA parts), deepswe_failed / openhands_evals / openhands_qwen8b
# (licence tag without a card), ultradata_agent (card: aggregated upstream licences, some samples carry
# no training rights), nemotron_terminal (dropped after the filter: all its scanned documents share windows with AgentTrove64,
# 5,553 of them rare ones, so it is too close to that eval set); after the build, harness_gen, hivetrace, efflora_runs,
# nocode_trajs (0-21% of tokens in sessions with tool calls, so data.Corpus would drop most) and agentnative (1M tokens left after
# the eval filter); freeinference (message text not verified), web-research sets (Wikipedia pages in tool output).
AGENT_TRAIN_V5 = ["agentlogs_rest", "netpreme_cc", "jackrong_cc", "pngwn_pi", "opencode_rollouts", "agentcap",
                  "nanoswe", "complexity_trap", "sweagent_rl", "coderforge", "multi_swe_trajs", "mini_coder_400k",
                  "tracetrial", "cooperbench_trajs", "cooperbench_qwen9b", "muse_glimmer", "si2ca", "ciabench",
                  "kwai_minisweplus", "open_swe", "nemotron_swe", "lego_review",
                  "mas_sys", "aos_bench", "redline_codex"]
assert not set(AGENT_TRAIN_V5) & set(AGENT + SYSLOG + SYSLOG_TRAIN_V3) and "agenttrove" not in AGENT_TRAIN_V5
import catalog as _catalog  # noqa: E402  (data/agent_logs is on sys.path since the prepare import)
assert list(_catalog.TRAIN_V5) == AGENT_TRAIN_V5, "catalog.TRAIN_V5 (read by prepare_zip) and AGENT_TRAIN_V5 differ"
# Mix v6 (2026-12-13, corpus 2x v5): 48 more tokenizer-only agent sources (catalog.TRAIN_V6: licence re-check in
# data/agent_logs/results/agent_train_v6_licences.json; why others were left out in the catalog.TRAIN_V6_CANDIDATES comment).
# None is a held-out source or a near-copy of one; researcharena (blind test cohort) is also an xfilter target for these.
AGENT_TRAIN_V6 = list(_catalog.TRAIN_V6)
# Mix v6 syslog (2026-12-13): three more system-log sources (catalog.R6 clp_mongodb, catalog.R8 secrepo_logs / splunk_attack_data),
# none of them a held-out type (no auditd, no SSH-honeypot sessions, no Windows event logs)
SYSLOG_TRAIN_V6 = SYSLOG_TRAIN_V3 + ["clp_mongodb", "secrepo_logs", "splunk_attack_data"]
assert not set(SYSLOG) & set(SYSLOG_TRAIN_V6) and "clp_hadoop_part1" not in SYSLOG_TRAIN_V6
assert not set(AGENT_TRAIN_V6) & set(AGENT + SYSLOG + SYSLOG_TRAIN_V3 + AGENT_TRAIN_V5) and not {"agenttrove", "researcharena"} & set(AGENT_TRAIN_V6)
BUDGET = {"heldout_agent": 1_800_000, "heldout_syslog": 1_600_000, "fineweb_val": 1_000_000}  # minified tokens per set
FILES = {"heldout_code": "/data20/chandan.singh/data/heldout/code_*.py.txt",
         "heldout_json": "/data20/chandan.singh/data/mongodb_sample/collections/*.jsonl",
         # 2026-12-08: non-Python code from the reserved stackv2 shard 763 (data/agent_logs/heldout_code2.py), a guard for code_python
         "heldout_code2": "/data20/chandan.singh/data/heldout/code2_*.txt"}
MIN_FILE = 200_000
LONG = (32768, 48, 192)
BUCKETS = [0, 512, 1024, 2048, 4096, 8192, 16384, 32768]


def now():
    return datetime.datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M:%S ET")


def cut(text, max_bytes=MAX_BYTES):
    """The text up to max_bytes UTF-8 bytes, ending at a line end when there is one."""
    b = text.encode("utf-8")
    if len(b) <= max_bytes:
        return text
    b = b[:max_bytes]
    k = b.rfind(b"\n")
    return (b[:k + 1] if k > 0 else b).decode("utf-8", "ignore")


def shards(root, source):
    """[(shard name, docs)] of a source whose session shard exists."""
    out = []
    for f in sorted(glob.glob(str(root / source / "part-*.docs.npy"))):
        name = Path(f).name[: -len(".docs.npy")]
        if (D.SESS_ROOT / source / (name + ".parquet")).exists():
            out.append((name, np.load(f)))
    return out


def candidates(root, sources, budget, seed, over=3):
    """Per source, documents in seeded order until `over` x the source's budget: [(source, shard, doc index, record)]."""
    out, per = [], budget // max(1, len(sources))
    for s in sources:
        rng = np.random.default_rng([seed, zlib.crc32(s.encode())])
        rows = [(name, i, d[i]) for name, d in shards(root, s) for i in np.nonzero(~d["secret"] & (d["ntok"] >= MIN_TOK))[0]]
        got = 0
        for k in rng.permutation(len(rows)):
            if got >= over * per:
                break
            name, i, r = rows[k]
            out.append((s, name, int(i), r))
            got += min(int(r["ntok"]), MAX_BYTES // 4)
    return out, per


def eval_fp(procs, files=False):
    """Fingerprints of every report 01 eval file (cached). files: without the held-out code / JSON files themselves, which
    report 01 also scores (for the file sets, which would otherwise match their own text)."""
    sys.path.insert(0, str(REPO / "data" / "agent_logs"))
    import eval_overlap as EO
    cache = Path("/data20/chandan.singh/data/agent_logs/logs") / ("heldout_eval_fp_nofiles.npy" if files else "heldout_eval_fp.npy")
    if cache.exists():
        return np.load(cache)
    own = {str(Path(f).resolve()) for g in FILES.values() for f in glob.glob(g)} if files else set()
    with Pool(procs) as p:
        ev = np.unique(np.concatenate(p.map(_file_fp, sorted(f for f in map(str, EO.eval_files()) if str(Path(f).resolve()) not in own), chunksize=1)))
    np.save(cache, ev)
    return ev


def overlap(toks, shas, procs, files=False):
    """Which candidates (token arrays of what is scored, text sha1 or None) overlap training or the report 01 eval
    files: ({index: reason}, counts)."""
    sys.path.insert(0, str(REPO / "data" / "agent_logs"))
    import catalog, eval_overlap as EO
    tok = P.tokenizer(sorted(glob.glob(P.MODEL + "/*/"))[0])
    fps = [np.unique(EO.fingerprints(np.asarray(t, np.uint32))[1]) for t in toks]
    train_sha = np.concatenate([d["sha1"] for s in catalog.SOURCES for _, d in shards(D.TOK_ROOT, s)])
    ev = eval_fp(procs, files)  # windows of every report 01 eval file
    efp = str(Path("/data20/chandan.singh/data/agent_logs/logs") / f".heldout_fp_{os.getpid()}_{int(time.time())}.npy")
    np.save(efp, np.unique(np.concatenate(fps)))
    bases = [str(D.TOK_ROOT / s / name) for s in sorted(catalog.SOURCES) for name, _ in shards(D.TOK_ROOT, s)]
    with Pool(procs) as p:
        res = p.map(EO.scan, [(b, efp) for b in bases], chunksize=1)
    Path(efp).unlink()
    seen = {}  # fingerprint -> training sessions holding it
    for base, d, h in res:
        for di, hi in set(zip(d.tolist(), h.tolist())):
            seen.setdefault(hi, set()).add((base, di))
    rare = np.array([h for h, v in seen.items() if len(v) <= BOILER], np.uint64)
    scan = [dict(windows=len(f), train_windows=int(np.isin(f, rare).sum()), eval_windows=int(np.isin(f, ev).sum()),
                 sha1_in_training=bool(sha is not None and np.isin(sha, train_sha))) for f, sha in zip(fps, shas)]
    return scan, dict(training_shards=len(bases), windows_tested=int(sum(map(len, fps))), windows_in_training=len(seen),
                      boilerplate_windows=len(seen) - len(rare))


def verdict(x):
    """Why a scanned candidate is dropped (None: kept). A report 01 eval window or a training sha1 always drops it; shared
    rare training windows drop it from MAX_SHARED of its windows (and at least 2): one quoted library file or prompt line
    in a long session is not the session, but real coding sessions would all go under a zero-tolerance rule."""
    if x["sha1_in_training"]:
        return "sha1"
    if x["eval_windows"]:
        return "eval_window"
    if x["train_windows"] >= max(2, MAX_SHARED * x["windows"]):
        return "train_window"
    return None


def _file_fp(f):
    sys.path.insert(0, str(REPO / "data" / "agent_logs"))
    import eval_overlap as EO
    tok = P.tokenizer(sorted(glob.glob(P.MODEL + "/*/"))[0])
    ids = np.concatenate([np.asarray(tok(x, add_special_tokens=False)["input_ids"], np.uint32)
                          for x in P.pieces(open(f, encoding="utf-8", errors="replace").read())] or [np.zeros(0, np.uint32)])
    return np.unique(EO.fingerprints(ids)[1])


def file_text(path, max_bytes):
    """The coder's text of the first max_bytes of a file (minify_exact, cut at a line end) and the sha1 of those bytes."""
    from ilogs_research.minify import minify_exact
    raw = open(path, "rb").read(max_bytes)
    k = raw.rfind(b"\n")
    raw = raw[:k + 1] if k > 0 else raw
    return minify_exact(raw)[0].decode("utf-8", "ignore"), int.from_bytes(hashlib.sha1(raw).digest()[:8], "little", signed=True)


_FB = {}


def build(name, a):
    """Sample one set: its frozen description (docs as (source, shard, row, sha1, bytes used))."""
    sys.path.insert(0, str(REPO / "data" / "agent_logs"))
    import catalog
    if name == "fineweb_val":
        D.check_no_wikipedia()
        ov = REPO / "data" / "agent_logs" / "eval_overlap.json"
        excl = np.array(json.loads(ov.read_text())["exclude_sha1"], np.int64)
        rows = [(n, i, d[i]) for n, d in shards(D.TOK_ROOT, "fineweb_edu")
                for i in np.nonzero((d["split"] == 1) & ~d["secret"] & (d["ntok"] > 0) & ~np.isin(d["sha1"], excl))[0]]
        rng, got, docs = np.random.default_rng([a.seed, 3]), 0, []
        for k in rng.permutation(len(rows)):
            if got >= BUDGET[name]:
                break
            n, i, r = rows[k]
            docs.append(dict(source="fineweb_edu", shard=n, row=int(r["row"]), sha1=int(r["sha1"]), max_bytes=MAX_BYTES))
            got += min(int(r["ntok"]), MAX_BYTES // 4)
        return dict(root="tokens/qwen3_min (validation split)", sources=["fineweb_edu"], docs=docs, validation_pages=len(rows))
    if name in FILES:  # the file sets are tested in one scan of the training root (cached for the other set)
        if not _FB:
            tok = P.tokenizer(sorted(glob.glob(P.MODEL + "/*/"))[0])
            files = [(n, f) for n in FILES for f in sorted(glob.glob(FILES[n])) if Path(f).stat().st_size >= MIN_FILE]
            tx = [file_text(f, 2 * MAX_BYTES) for _, f in files]
            toks = [np.asarray(tok(t, add_special_tokens=False)["input_ids"], np.uint32) for t, _ in tx]
            scan, stats = overlap(toks, [None] * len(files), a.procs, files=True)
            for n in FILES:
                ks = [k for k, (m, _) in enumerate(files) if m == n]
                sc = [dict(scan[k], source=Path(files[k][1]).name, file=files[k][1], sha1=tx[k][1], dropped=verdict(scan[k])) for k in ks]
                _FB[n] = dict(root=FILES[n], sources=[x["source"] for x in sc if not x["dropped"]], candidates=len(ks),
                              scan_stats=dict(stats, note="counts are over both file sets"), scan=sc,
                              docs=[dict(source=x["source"], file=x["file"], sha1=x["sha1"], max_bytes=MAX_BYTES) for x in sc if not x["dropped"]])
        return _FB[name]
    want = AGENT if name == "heldout_agent" else SYSLOG
    assert all(s in catalog.TOKENIZER_ONLY and s not in catalog.SOURCES for s in want)
    srcs = [s for s in want if shards(TOKONLY, s)]
    cands, per = candidates(TOKONLY, srcs, BUDGET[name], a.seed)
    toks = []  # the scored prefix of each candidate (2 x MAX_BYTES is at most MAX_BYTES // 2 tokens), from the tokenizer-only shards
    for s, n, i, r in cands:
        t = np.memmap(str(TOKONLY / s / n) + ".bin", dtype=np.uint32, mode="r")
        toks.append(np.asarray(t[int(r["offset"]):int(r["offset"]) + min(int(r["ntok"]), MAX_BYTES // 2)]))
    scan, stats = overlap(toks, [r["sha1"] for *_, r in cands], a.procs)
    sc = [dict(scan[k], source=s, shard=n, row=int(r["row"]), sha1=int(r["sha1"]), tokens=min(int(r["ntok"]), MAX_BYTES // 4),
               dropped=verdict(scan[k])) for k, (s, n, i, r) in enumerate(cands)]
    return dict(root="tokens/qwen3_min_tokonly", sources=srcs, missing_sources=[s for s in want if s not in srcs],
                kinds={s: catalog.TOKENIZER_ONLY[s][0] for s in srcs}, candidates=len(cands), per_source_budget=per,
                scan_stats=stats, scan=sc, docs=pick(sc, per))


SENS = [0.0, 0.001, 0.01, 0.05]  # thresholds of the sensitivity check (share of a doc's windows that are rare training text)


def kept_at(x, t):
    """Would the rule keep a scanned candidate at threshold t (t = 0: no shared rare window at all)?"""
    return not x["sha1_in_training"] and not x["eval_windows"] and (x["train_windows"] == 0 if t == 0 else x["train_windows"] < max(2, t * x["windows"]))


def pick(scan, per, band=False):
    """The frozen docs of a session set: kept candidates in sampling order until each source's token budget.
    band: instead the candidates dropped at MAX_SHARED that the loosest SENS threshold keeps (scored for the sensitivity
    check only, never part of the set)."""
    docs, got = [], {}
    for x in scan:
        if (not (x["dropped"] == "train_window" and kept_at(x, max(SENS))) if band else x["dropped"]) or got.get(x["source"], 0) >= per:
            continue
        docs.append(dict(source=x["source"], shard=x["shard"], row=x["row"], sha1=x["sha1"], max_bytes=MAX_BYTES))
        got[x["source"]] = got.get(x["source"], 0) + x["tokens"]
    return docs


def load_sets(a):
    global SETS
    SETS = Path(a.sets)
    sets = json.loads(SETS.read_text()) if SETS.exists() else dict(
        params=dict(seed=a.seed, min_tokens=MIN_TOK, max_bytes=MAX_BYTES, boilerplate_sessions=BOILER, window=32, sample=16,
                    budget_minified_tokens=BUDGET, pipeline="corpus minify, hoist 64, dedup 48/192, S 8192, uniform cuts"), sets={})
    split = dict(agent_heldout=AGENT, agent_train=AGENT_TRAIN, syslog_heldout=SYSLOG, syslog_train=SYSLOG_TRAIN,
                 eval_only_files=FILES, note="split by source; the train lists are the only tokenizer-only sources a training mix may use")
    new = sets.get("split") != split
    sets["split"] = split
    for name, v in sets["sets"].items():  # a source that moved to a training group leaves the frozen sample
        keep = [d for d in v["docs"] if "file" in d or d["source"] not in SYSLOG_TRAIN + AGENT_TRAIN]
        if len(keep) != len(v["docs"]):
            v["docs"], v["sources"], new = keep, [s for s in v["sources"] if s not in SYSLOG_TRAIN + AGENT_TRAIN], True
    v = sets["sets"].get("heldout_agent")
    if v and "scan" in v and "sensitivity_docs" not in v:
        v["sensitivity_docs"], new = pick(v["scan"], v["per_source_budget"], band=True), True
    for name in list(BUDGET) + list(FILES):
        if name not in sets["sets"] and (a.build_only or a.only) and (name != "fineweb_val" or a.build_fineweb) and (not a.only or name in a.only):
            # evaluation runs never build: a registered but unfrozen set (e.g. one being built by another job) is skipped,
            # since building scans every training shard (tens of minutes) and concurrent writers would race on SETS
            t0 = time.time()
            sets["sets"][name] = dict(build(name, a), built=now())
            new = True
            print(f"built {name}: {len(sets['sets'][name]['docs'])} docs, {time.time() - t0:.0f} s", flush=True)
            SETS.write_text(json.dumps(sets, indent=1) + "\n")
    if new and (a.build_only or a.only):
        SETS.write_text(json.dumps(sets, indent=1) + "\n")
    return sets


def read_docs(docs, mult=1):
    """Minified text of each frozen document (sha1 checked), cut at mult x its max_bytes: [(source, text)]."""
    import pyarrow.parquet as pq
    by, out = {}, []
    for d in docs:
        if "file" in d:
            text, sha = file_text(d["file"], 2 * d["max_bytes"])
            if sha != d["sha1"]:
                raise RuntimeError(f"{d['file']}: sha1 differs from the frozen sample")
            out.append((d["source"], cut(text, mult * d["max_bytes"])))
        else:
            by.setdefault((d["source"], d["shard"]), []).append(d)
    for (s, shard), ds in sorted(by.items()):
        f = pq.ParquetFile(D.SESS_ROOT / s / (shard + ".parquet"))
        md = f.metadata
        starts = np.cumsum([0] + [md.row_group(g).num_rows for g in range(md.num_row_groups)])
        for d in sorted(ds, key=lambda d: d["row"]):
            g = int(np.searchsorted(starts, d["row"], side="right")) - 1
            text = P.minify(f.read_row_group(g, columns=["text"]).column("text")[d["row"] - int(starts[g])].as_py())[0]
            sha = int.from_bytes(hashlib.sha1(text.encode("utf-8", "replace")).digest()[:8], "little", signed=True)
            if sha != d["sha1"]:
                raise RuntimeError(f"{s}/{shard} row {d['row']}: sha1 differs from the frozen sample (the source was rebuilt)")
            out.append((s, cut(text, mult * d["max_bytes"])))
    return out


def add_multiling(a, budget=600_000):
    """A sets file for evals that must show the multilingual cost (e.g. a pruned vocabulary): the frozen sets plus
    multiling_val, validation-split pages of multiling_fw2 (split 1 of tokens/qwen3_min; never trained on) sampled like
    fineweb_val. Written to a.add_multiling; the frozen sets file is not touched. Use it with --sets."""
    sets = json.loads(Path(a.sets).read_text())
    rows = [(n, d[i]) for n, d in shards(D.TOK_ROOT, "multiling_fw2") for i in np.nonzero((d["split"] == 1) & ~d["secret"] & (d["ntok"] > 0))[0]]
    rng, got, docs = np.random.default_rng([a.seed, 4]), 0, []
    for k in rng.permutation(len(rows)):
        if got >= budget:
            break
        n, r = rows[k]
        docs.append(dict(source="multiling_fw2", shard=n, row=int(r["row"]), sha1=int(r["sha1"]), max_bytes=MAX_BYTES))
        got += min(int(r["ntok"]), MAX_BYTES // 4)
    read_docs(docs)  # the sha1 of every page must match the session shards
    sets["sets"]["multiling_val"] = dict(root="tokens/qwen3_min (validation split)", sources=["multiling_fw2"], docs=docs, validation_pages=len(rows), built=now())
    Path(a.add_multiling).write_text(json.dumps(sets, indent=1) + "\n")
    print(f"multiling_val: {len(docs)} of {len(rows)} validation pages, about {got:,} tokens -> {a.add_multiling}")


def units_of(tok, texts, setting=V6):
    """Coder LM input of texts: (segments, bytes, copy bytes)."""
    segs, nb, cb = [], 0, 0
    for t in texts:
        ids, _, _, _, c = zip_tokens(tok, t, *setting)
        segs += [ids[s:s + setting[0]] for s in range(0, len(ids), setting[0])]
        nb += len(t.encode("utf-8")); cb += c
    return segs, nb, cb


def table(names, base=None):
    """Print the result files of several models side by side (first name, or the one called base, is the reference)."""
    R = {n: json.loads((RES / "heldout" / f"{n}.json").read_text()) for n in names}
    r0, base = R[names[0]], base or next((n for n in names if n.startswith("base")), names[0])
    print("MAIN (S 8192): bits per minified byte incl. copies | bits per token")
    for s, v in r0["sets"].items():
        print(f"{s:16s}", " ".join(f"{n}={R[n]['sets'][s]['bpb_copies']:.4f}|{R[n]['sets'][s]['bits_per_token']:.3f}" for n in names),
              "tokens", v["tokens"], "docs", v["docs"])
    for s in r0.get("secondary", {}):
        print(f"{s:16s}", " ".join(f"{n}={R[n]['secondary'][s]['bpb_copies']:.4f}" for n in names))
    print("BY POSITION (S 32768): bits per token")
    for s in list(r0["sets"]) + list(r0.get("secondary", {})):
        g = lambda n: (R[n]["sets"].get(s) or R[n]["secondary"][s])["by_position"]
        for b, x in g(names[0])["buckets"].items():
            if x["tokens"]:
                print(f"{s:16s} {b:12s}", " ".join(f"{n}={g(n)['buckets'][b]['bits_per_token']:.3f}" for n in names), "tokens", x["tokens"])
    if all("by_segment" in R[n]["sets"][s] for n in names for s in r0["sets"]):
        print("BY SEGMENT LENGTH (same 512 KB per doc): bits per minified byte incl. copies")
        for s in r0["sets"]:
            for S_ in r0["sets"][s]["by_segment"]:
                print(f"{s:16s} S={S_:6s}", " ".join(f"{n}={R[n]['sets'][s]['by_segment'][S_]:.4f}" for n in names))
    S = {n: R[n].get("sensitivity_heldout_agent") for n in names}
    if all(S.values()):
        print("SENSITIVITY (heldout_agent, bits per byte incl. copies, by overlap threshold)")
        for t in S[names[0]]:
            x = S[names[0]][t]
            print(f"t={t:6s} docs {x['docs']:3d} sources {x['sources']:2d}", " ".join(f"{n}={S[n][t]['bpb_copies']}" for n in names))
        lo, hi = str(SENS[1]), str(SENS[-1])
        rank = lambda t: sorted(names, key=lambda n: S[n][t]["bpb_copies"])
        gap = lambda n, t: S[n][t]["bpb_copies"] / S[base][t]["bpb_copies"] - 1
        print(f"ranking at {lo}: {rank(lo)}; at {hi}: {rank(hi)}; ranking moves: {rank(lo) != rank(hi)}")
        for n in names:  # leakage flag: the gap to the base moves by more than 1 point between the 0.1% and 5% thresholds
            d = gap(n, hi) - gap(n, lo)
            print(f"{n:16s} gap to {base} at {lo}: {gap(n, lo):+.2%}, at {hi}: {gap(n, hi):+.2%}, moves {d:+.2%}", "FLAG" if abs(d) > 0.01 else "ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=[], help="HF model dirs, optionally name=dir (default name: the dir's name, or its parent's for .../merged)")
    ap.add_argument("--build-only", action="store_true", help="only sample and freeze the sets (CPU)")
    ap.add_argument("--build-fineweb", action="store_true", help="also build fineweb_val if it is not frozen yet")
    ap.add_argument("--procs", type=int, default=64)
    ap.add_argument("--sets", default=str(SETS), help="the frozen sample file (default: data/agent_logs/results/heldout_sets.json)")
    ap.add_argument("--only", nargs="*", help="build only these missing sets")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--T", type=int, default=16512)
    ap.add_argument("--B", type=int, default=2)
    ap.add_argument("--tokenizer", default=None, help="tokenizer dir for the evaluation (default: the base model's; a pruned vocabulary needs its own, "
                    "with models whose embedding rows were remapped by research/compress/ilogs_research/vocab_prune.py)")
    ap.add_argument("--add-multiling", default=None, help="write a copy of the frozen sets plus multiling_val (validation pages of multiling_fw2) to this path and exit")
    ap.add_argument("--qat", default=None, help="score with fake-quantized K / V (qwen3.set_qat spec, e.g. k=fp8,v=fp8,w=int8)")
    ap.add_argument("--stride", type=int, default=0, help="strided global memory in the non-windowed layers (qwen3.STRIDE; flex, eval only)")
    ap.add_argument("--stride-near", type=int, default=0, help="dense recent span D of the strided layers (default: the last s keys)")
    ap.add_argument("--qk-dims", default=None, help="q/k head dims kept after RoPE, e.g. 0:32,64:96 (qwen3.QK_DIMS; eval only)")
    ap.add_argument("--no-sens", action="store_true", help="skip the overlap-threshold sensitivity sets")
    ap.add_argument("--no-seg", action="store_true", help="skip the by-segment-length view (S 8,192 / 16,384 on 512 KB per doc)")
    ap.add_argument("--kl-ref", default=None, help="also report KL(ref || model) in bits per token on the main view (ref: an HF model dir)")
    ap.add_argument("--main-only", action="store_true", help="only the main view of the frozen sets (no position buckets, secondary sets or sensitivity)")
    ap.add_argument("--table", nargs="*", help="only print the stored results of these model names side by side")
    a = ap.parse_args()
    if a.table:
        return table(a.table)
    if a.add_multiling:
        return add_multiling(a)
    sets = load_sets(a)
    if a.build_only or not a.models:
        for k, v in sets["sets"].items():
            sc = v.get("scan", [])
            why = {w: sum(1 for x in sc if x["dropped"] == w) for w in ("sha1", "eval_window", "train_window")}
            print(k, len(v["docs"]), "docs of", len(sc), "scanned; dropped", why, "; sources", len({d["source"] for d in v["docs"]}))
        return
    import torch
    from ilogs_research.finetune.qwen3 import fused_ce, load
    from ilogs_research.finetune.train import BENCH, SegCorpus, seg_rows
    tok = P.tokenizer(a.tokenizer or sorted(glob.glob(P.MODEL + "/*/"))[0])
    eos = tok.eos_token_id
    segsets = {}  # (set, S) -> (segments, bytes, copy bytes): by_segment view
    groups, longs = {}, {}  # (set, source) -> (segments, bytes, copy bytes, docs); set -> the same at S = 32,768
    for name, v in sets["sets"].items():
        by = {}
        for s, t in read_docs(v["docs"]):
            by.setdefault(s, []).append(t)
        for s, ts in by.items():
            groups[(name, s)] = (*units_of(tok, ts), len(ts))
        long_texts = [t for _, t in read_docs(v["docs"], 2)]
        longs[name] = (*units_of(tok, long_texts, LONG), len(v["docs"]))
        for S in (8192, 16384):  # the same text (512 KB per doc) at the coder's other segment lengths
            segsets[(name, S)] = units_of(tok, long_texts, (S, 48, 192))
    for name in ("bench_enwik8", "bench_pairlogs_long"):  # secondary: benchmark sets, not held out (same as train.py's zbench_*)
        raws = [open(f, "rb").read() for f in BENCH[name]]
        segs, nb, cb, _ = D.zip_units(tok, raws)
        groups[("secondary", "z" + name)] = (segs, nb, cb, len(raws))
        segs, nb, cb, _ = D.zip_units(tok, raws, S=LONG[0])
        longs["z" + name] = (segs, nb, cb, len(raws))
    sens = []  # heldout_agent per document (frozen docs and the 1-5% band): (scan record, segments, bytes, copy bytes)
    v = sets["sets"].get("heldout_agent", {})
    if "scan" in v:
        rec = {x["sha1"]: x for x in v["scan"]}
        docs = v["docs"] + v.get("sensitivity_docs", [])
        for d, (_, t) in zip(sorted(docs, key=lambda d: (d["source"], d["shard"], d["row"])), read_docs(docs)):
            sens.append((rec[d["sha1"]], *units_of(tok, [t])))
    dev = torch.device("cuda")
    (RES / "heldout").mkdir(exist_ok=True)
    Q.set_qat(a.qat)
    Q.QK_DIMS = [tuple(int(x) for x in r.split(":")) for r in a.qk_dims.split(",")] if a.qk_dims else None
    sens = [] if a.no_sens else sens
    segsets = {} if a.no_seg else segsets
    edges = torch.tensor(BUCKETS[1:-1], device=dev)
    model_embed = None
    if a.main_only:
        longs, sens, segsets = {}, [], {}
        groups = {k: v for k, v in groups.items() if k[0] != "secondary"}
    TL = 32896  # one row holds one [EOS] + 32,768-token segment

    ref = Q.no_qat(load(a.kl_ref, 0, 0, dev, attn="fa4")) if a.kl_ref else None
    kl = [0.0]  # KL(ref || model) bits summed over the tokens scored since it was last reset (main view only)

    def add_kl(h, hr, lab, chunk=2048):
        h, hr = h.reshape(-1, h.shape[-1])[lab.reshape(-1) >= 0], hr.reshape(-1, hr.shape[-1])[lab.reshape(-1) >= 0]
        for i in range(0, len(h), chunk):
            ls = torch.log_softmax((h[i:i + chunk] @ model_embed.t()).float(), -1)
            lr = torch.log_softmax((hr[i:i + chunk] @ ref.embed.t()).float(), -1)
            kl[0] += float((lr.exp() * (lr - ls)).sum()) / math.log(2)

    def run(model, segs, T, B, buckets=False):
        """(bits, tokens) of the segments, or per position bucket ([bits], [tokens])."""
        nonlocal model_embed
        model_embed = model.embed
        Q.MAX_UNIT = 8193 if T <= 16512 else 32769
        u, rows = seg_rows(segs, T)
        c = SegCorpus(segs)
        bits, ntok = np.zeros(len(BUCKETS) - 1), np.zeros(len(BUCKETS) - 1)
        with torch.no_grad():
            for s in range(0, len(rows), B):
                rs = rows[s:s + B]
                arr = [D.make_row(c, u, x, T, eos) for x in rs + [[]] * (B - len(rs))]
                ids, pos, doc, lab = (torch.from_numpy(np.stack(x)).to(dev) for x in zip(*arr))
                h = model.hidden(ids, pos, model.make_mask(doc.to(torch.int32), T, pos))
                if not buckets:
                    bits[0] += float(fused_ce(h, model.embed, lab)) / math.log(2)
                    if ref is not None:
                        add_kl(h, ref.hidden(ids, pos, ref.make_mask(doc.to(torch.int32), T)), lab)
                    continue
                bk = torch.bucketize(pos, edges, right=True)  # the label at a row index is the token at that segment position
                for b in range(len(BUCKETS) - 1):
                    lb = torch.where(bk == b, lab, torch.full_like(lab, -100))
                    n = int((lb >= 0).sum())
                    if n:
                        bits[b] += float(fused_ce(h, model.embed, lb)) / math.log(2); ntok[b] += n
        return (bits, ntok) if buckets else (float(bits[0]), int(u[:, 2].sum()))

    for spec in a.models:
        name, path = spec.split("=", 1) if "=" in spec else (None, spec)
        path, _, keep = path.partition("@")  # DIR@keep.json: the model with only these layers (pruned, as stored: no healing)
        p = Path(path)
        name = name or (p.parent.name if p.name == "merged" else p.name)
        model = load(path, 0, 0, dev, attn="fa4", keep=json.loads(Path(keep).read_text())["keep"] if keep else None)
        if a.stride:
            model.stride, model.stride_near = a.stride, a.stride_near
        t0, res, pos = time.time(), {}, {}
        for key, (segs, nb, cb, nd) in groups.items():
            kl[0] = 0.0
            bits, nt = run(model, segs, a.T, a.B)
            res[key] = dict(bits=bits, bytes=nb, copy_bytes=cb, tokens=nt, docs=nd, kl=kl[0])
        for key, (segs, nb, cb, nd) in longs.items():
            bits, nt = run(model, segs, TL, 1, buckets=True)
            pos[key] = dict(S=LONG[0], bytes=nb, copy_bytes=cb, tokens=int(nt.sum()), docs=nd,
                            bpb_copies=round((bits.sum() + 8 * cb) / nb, 5), bits_per_token=round(bits.sum() / max(1, nt.sum()), 5),
                            buckets={f"{BUCKETS[b]}-{BUCKETS[b + 1]}": dict(bits_per_token=round(bits[b] / nt[b], 5) if nt[b] else None, tokens=int(nt[b]))
                                     for b in range(len(BUCKETS) - 1)})

        byseg = {}
        for (sname, S), (segs, nb, cb) in segsets.items():
            bits, _ = run(model, segs, TL, 1, buckets=True)
            byseg.setdefault(sname, {})[str(S)] = round((bits.sum() + 8 * cb) / nb, 5)

        def score(rs):
            b, nb, cb, nt = (sum(r[k] for r in rs) for k in ("bits", "bytes", "copy_bytes", "tokens"))
            return dict(bpb=round(b / nb, 5), bpb_copies=round((b + 8 * cb) / nb, 5), bits_per_token=round(b / nt, 5), tokens=nt,
                        bytes=nb, copy_bytes=cb, docs=sum(r["docs"] for r in rs),
                        **(dict(kl_ref_bits_per_token=round(sum(r["kl"] for r in rs) / nt, 5)) if ref is not None else {}))
        out = dict(model=str(path), name=name, **(dict(qat=a.qat) if a.qat else {}), **(dict(stride=model.stride, stride_near=model.stride_near) if getattr(model, "stride", 0) else {}), **(dict(qk_dims=a.qk_dims) if a.qk_dims else {}), **(dict(keep=keep) if keep else {}), **(dict(kl_ref=a.kl_ref) if a.kl_ref else {}), layers=model.config["num_hidden_layers"], kv_heads=model.config["num_key_value_heads"], **(dict(kv_heads_per_layer=model.config["ilogs_kv_heads"]) if model.config.get("ilogs_kv_heads") else {}),
                   evaluated=now(), seconds=round(time.time() - t0),
                   sets_file=str(SETS.relative_to(REPO)) if SETS.is_relative_to(REPO) else str(SETS), sets_sha1=hashlib.sha1(SETS.read_bytes()).hexdigest()[:12], sets={}, secondary={})
        for sname in sets["sets"]:
            ks = [k for k in res if k[0] == sname]
            per = {k[1]: score([res[k]]) for k in ks}
            out["sets"][sname] = dict(score([res[k] for k in ks]),  # pooled over the set's bytes
                                      source_mean_bpb_copies=round(float(np.mean([v["bpb_copies"] for v in per.values()])), 5),
                                      **(dict(by_position=pos[sname]) if sname in pos else {}), sources=per,
                                      **(dict(by_segment=dict(byseg[sname], **{str(LONG[0]): pos[sname]["bpb_copies"]})) if sname in byseg else {}))
        out["secondary"] = {k[1]: dict(score([res[k]]), by_position=pos[k[1]]) for k in res if k[0] == "secondary"}
        if sens:  # held-out agent bits per byte if the overlap rule had another threshold (docs scored: frozen + 1-5% band)
            per_doc = [(x, run(model, segs, a.T, a.B)[0], nb, cb) for x, segs, nb, cb in sens]
            out["sensitivity_heldout_agent"] = {
                str(t): (lambda ds: dict(docs=len(ds), sources=len({x["source"] for x, *_ in ds}),
                                         bpb_copies=round(sum(b + 8 * cb for _, b, _, cb in ds) / sum(nb for _, _, nb, _ in ds), 5) if ds else None))(
                    [d for d in per_doc if kept_at(d[0], t)]) for t in SENS}
        (RES / "heldout" / f"{name}.json").write_text(json.dumps(out, indent=1) + "\n")
        print(json.dumps(dict(name=name, layers=out["layers"], seconds=out["seconds"],
                              **{k: (v["bpb_copies"], v["bits_per_token"]) for k, v in out["sets"].items()},
                              **{k: v["bpb_copies"] for k, v in out["secondary"].items()})), flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
