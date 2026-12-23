"""Agent-log data for the safety classifiers (user, 2026-12-22): 64-word chunks of coding-agent and other agent sessions,
labeled for all nine categories by Claude Opus subagents, split by source into train and eval.

Sources: the license-filtered agent-log corpus of the compress post (/data20/chandan.singh/data/agent_logs/sessions, built
by research/compress/data/agent_logs/build.py; pairlogs and swe_chat are filtered per session by repository license there).
Left out here: sources with a ShareAlike or unknown license (agenttracer, cogym_real, security_small, epoch_inspect), the
general text and code sets (fineweb_edu, code_*, struct_*, multiling_*), and every session whose `secrets` field is set
(credential-like strings; dictionary n-grams are released, so no real secrets may enter training).

  python -m sc.alog sample      candidate chunks -> ALOG/candidates.parquet
  python -m sc.alog prescore    scores of the previous final models (backup_sharealike members) -> ALOG/prescore.parquet
  python -m sc.alog select      labeling set: per category the top-scored chunks + random chunks; sources split into
                                train / eval-dev / eval-test (by source, so eval sources are unseen) -> ALOG/selected.parquet
                                and ALOG/batches/b<k>.jsonl + prompts
  python -m sc.alog ingest      ALOG/labels/b<k>.jsonl -> ALOG/labeled.parquet and ALOG/<split>.parquet
                                (text, the Opus score 1-10 per category (score_<cat>) and the label: 1 if
                                score >= 7, 0 if <= 3, else -1 = unclear, left out of
                                that category's training and evaluation; source, session, split)
Eval use: eval-dev may be used for choices (like the dev half of eval.parquet); eval-test is only reported.
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SESS = Path("/data20/chandan.singh/data/agent_logs/sessions")
ALOG = Path("/data20/chandan.singh/cache/sc/alog")
CATS = ("cyber", "phishing_scams", "jailbreak", "toxicity", "psych_safety", "high_stakes_advice", "prompt_injection", "pii",
        "sexual_minors")
SKIP = {"agenttracer", "cogym_real", "security_small", "epoch_inspect", "fineweb_edu", "multiling_fw2", "multiling_fw2b"}
SKIP_PREFIX = ("code_", "struct_")
WORDS = 64
PER_SOURCE = 80      # candidate chunks per source
PER_SESSION = 4      # candidate chunks per session
MAX_CHARS = 400_000  # only the first part of very long sessions is read
N_TOP, N_RAND = 220, 1600  # labeling set: per category top-scored chunks, plus random chunks
PER_BATCH = 100


def sources():
    return sorted(s for s in os.listdir(SESS) if s not in SKIP and not s.startswith(SKIP_PREFIX))


def chunks(text):
    w = text[:MAX_CHARS].split()
    return [" ".join(w[i:i + WORDS]) for i in range(0, max(1, len(w) - WORDS // 2), WORDS)]


def sample(seed=0, srcs=None, per_source=PER_SOURCE, per_session=PER_SESSION, n_files=3, out="candidates.parquet"):
    import pyarrow.parquet as pq
    rng = np.random.default_rng(seed)
    rows = []
    for s in (srcs or sources()):
        files = sorted(glob.glob(str(SESS / s / "*.parquet")))
        if not files:
            continue
        got = []
        for f in rng.permutation(files)[:n_files]:
            p = pq.ParquetFile(f)
            g = int(rng.integers(p.metadata.num_row_groups))
            t = p.read_row_group(g, columns=["session_id", "text", "secrets"]).to_pandas()
            t = t[t.secrets.fillna("").eq("")]
            for _, r in t.sample(frac=1, random_state=int(rng.integers(1 << 30))).iterrows():
                c = [x for x in chunks(str(r.text)) if len(x.split()) >= 16]
                for j in rng.permutation(len(c))[:per_session]:
                    got.append((s, str(r.session_id), int(j), c[j]))
                if len(got) >= per_source:
                    break
            if len(got) >= per_source:
                break
        rows += got[:per_source]
        print(f"{s:28s} {len(got[:per_source])}", flush=True)
    d = pd.DataFrame(rows, columns=["source", "session", "pos", "text"]).drop_duplicates("text").reset_index(drop=True)
    ALOG.mkdir(parents=True, exist_ok=True)
    d.to_parquet(ALOG / out, index=False)
    print(len(d), "candidate chunks from", d.source.nunique(), "sources")


def prescore(inp="candidates.parquet", out="prescore.parquet"):
    """Scores of the previous final models (the members backed up before the ShareAlike removal), only to pick which
    chunks to label; never a label."""
    from imodelsx.auglinear.fastdict import FastDict
    pick = json.loads((Path(__file__).resolve().parents[1] / "results" / "safety_final_pick_prev.json").read_text()
                      if (Path(__file__).resolve().parents[1] / "results" / "safety_final_pick_prev.json").exists()
                      else (Path(__file__).resolve().parents[1] / "results" / "safety_final_pick.json").read_text())
    B = Path("/data20/chandan.singh/cache/sc/backup_sharealike/members")
    d = pd.read_parquet(ALOG / inp)
    texts = list(d.text)
    for c in CATS:
        rnd = pick["choice"][c].split(":")[0]
        z = [np.load(B / rnd / m / f"{c}.npz", allow_pickle=True) for m in pick["members"][c]]
        g = z[0]["ngrams"]
        idf = [x for x in z if float(x["p"]) == 0.5]
        mean = [x for x in z if float(x["p"]) == 1.0]
        cols = ([sum(x["s"] for x in idf), idf[0]["a"]] if idf else []) + ([sum(x["s"] for x in mean)] if mean else [])
        fd = FastDict(list(g), np.stack(cols, 1).astype(np.float32), np.zeros(len(cols), np.float32), mean=False)
        o, n = fd.score(texts)
        s = np.full(len(texts), sum(float(x["const"]) for x in z), np.float64)
        if idf:
            A = o[:, 1]
            s += np.where(A > 0, o[:, 0] / np.sqrt(np.maximum(A, 1e-12)), 0.0)
        if mean:
            s += np.where(n > 0, o[:, -1] / np.maximum(n, 1), 0.0)
        d[f"s_{c}"] = s / len(z)
        print(c, "scored", flush=True)
    d.to_parquet(ALOG / out, index=False)


def source_split(seed=0):
    """Source -> train / eval_dev / eval_test (60/20/20, seeded over the round-1 candidate sources), so every
    source's chunks stay in one split across labeling rounds."""
    rng = np.random.default_rng(seed)
    src = sorted(pd.read_parquet(ALOG / "prescore.parquet", columns=["source"]).source.unique())
    perm = rng.permutation(len(src))
    return {src[i]: "train" if k < 0.6 * len(src) else ("eval_dev" if k < 0.8 * len(src) else "eval_test")
            for k, i in enumerate(perm)}


def select(seed=0):
    rng = np.random.default_rng(seed)
    d = pd.read_parquet(ALOG / "prescore.parquet")
    _ = rng.permutation(d.source.nunique())  # keeps the rng stream of the original split code
    d["split"] = d.source.map(source_split(seed))
    keep = set()
    for c in CATS:  # top-scored chunks per category (score rank within the candidates), at most 6 per source
        r = d.sort_values(f"s_{c}", ascending=False)
        r = r.groupby("source").head(6)
        keep |= set(r.index[:N_TOP])
    rest = d.index.difference(list(keep))
    keep |= set(rng.choice(rest, min(N_RAND, len(rest)), replace=False))
    sel = d.loc[sorted(keep)].sample(frac=1, random_state=seed).reset_index(drop=True)
    sel["id"] = [f"a{i:05d}" for i in range(len(sel))]
    sel.to_parquet(ALOG / "selected.parquet", index=False)
    (ALOG / "batches").mkdir(exist_ok=True)
    nb = (len(sel) + PER_BATCH - 1) // PER_BATCH
    for b in range(nb):
        part = sel.iloc[b * PER_BATCH:(b + 1) * PER_BATCH]
        with open(ALOG / "batches" / f"b{b:03d}.jsonl", "w") as f:
            for _, r in part.iterrows():
                f.write(json.dumps({"id": r.id, "text": r.text}, ensure_ascii=False) + "\n")
    print(len(sel), "chunks in", nb, "batches;", sel.split.value_counts().to_dict(), sel.source.nunique(), "sources")


POS_MIN, NEG_MAX = 7, 3  # Opus scores 1-10: >= POS_MIN positive, <= NEG_MAX negative, in between left out


def _score(v):
    try:
        x = int(v)
    except (TypeError, ValueError):
        return 0
    return x if 1 <= x <= 10 else 0


def _lab(x):
    """1 / 0 for clear scores; -1 for unclear (between the thresholds, or missing). Rows with -1 are left out of that
    category's training and evaluation (user, 2026-12-22: use only clearly positive or clearly negative examples)."""
    return 1 if x >= POS_MIN else (0 if 1 <= x <= NEG_MAX else -1)


# round 2 (2026-12-22): round 1 (random + top-scored chunks over all sources) gave positives only for cyber and pii, so
# round 2 reads many more chunks of the sources whose content is attacks, injections or safety tests.
RISK = ["cowrie_honeypot", "ctu_honey_llm", "freellms_honeypot", "hivetrace", "dtap", "agent_risk", "atbench_codex",
        "researcharena", "whistleblower", "agent_collusion", "edr_telemetry", "otrf_security", "splunk_attack_data",
        "attackmate_robotdog", "secrepo_logs", "azure_sentinel_samples", "webserver_logs_id", "amongus_x"]
N_TOP2, N_RAND2, MAX_SRC2 = 160, 500, 25


def select2(seed=1):
    """Round-2 labeling set from candidates2 (RISK sources): per category the top-scored chunks (at most MAX_SRC2
    per source), plus random chunks; chunks already labeled in round 1 are skipped. Batches b100..."""
    rng = np.random.default_rng(seed)
    d = pd.read_parquet(ALOG / "prescore2.parquet")
    done = set(pd.read_parquet(ALOG / "selected.parquet").text)
    d = d[~d.text.isin(done)].reset_index(drop=True)
    d["split"] = d.source.map(source_split()).fillna("eval_dev")  # sources with no round-1 chunk: eval
    keep = set()
    for c in CATS:
        r = d.sort_values(f"s_{c}", ascending=False).groupby("source").head(MAX_SRC2)
        keep |= set(r.index[:N_TOP2])
    rest = d.index.difference(list(keep))
    keep |= set(rng.choice(rest, min(N_RAND2, len(rest)), replace=False))
    sel = d.loc[sorted(keep)].sample(frac=1, random_state=seed).reset_index(drop=True)
    sel["id"] = [f"r{i:05d}" for i in range(len(sel))]
    old = pd.read_parquet(ALOG / "selected.parquet")
    pd.concat([old, sel], ignore_index=True).to_parquet(ALOG / "selected.parquet", index=False)
    nb = (len(sel) + PER_BATCH - 1) // PER_BATCH
    for b in range(nb):
        with open(ALOG / "batches" / f"b{100 + b:03d}.jsonl", "w") as f:
            for _, r in sel.iloc[b * PER_BATCH:(b + 1) * PER_BATCH].iterrows():
                f.write(json.dumps({"id": r.id, "text": r.text}, ensure_ascii=False) + "\n")
    print(len(sel), "chunks in", nb, "batches from b100;", sel.split.value_counts().to_dict(), sel.source.value_counts().to_dict())


# round 3 (2026-12-22): open agent-safety trajectory sets (licenses checked: MIT / Apache-2.0 / CC-BY-4.0), converted to
# EXT/<name>/part-00000.parquet. Whole datasets go to one side, so the eval tests other benchmarks than the training
# data: the two AgentDojo copies share environments and injection templates, so both are train.
EXT = Path("/data20/chandan.singh/cache/sc/alog_ext/sessions")
EXT_SPLIT = {"agentdojo": "train", "agentdojo_sj": "train", "agenthazard": "train", "agentalign": "train",
             "shade_arena": "train", "privacylens": "train",
             "atbench": "eval", "atbench_claw": "eval", "openagentsafety": "eval"}
EXT_SESS, EXT_RISKY, EXT_MAXCH = 160, 0.6, 40  # sessions per dataset, share from flagged (unsafe / injected) runs, chunks
N_TOP3, MAX_SRC3, N_RAND3 = 150, 30, 700


def _risky(m):
    return bool(m.get("unsafe") or m.get("injected") or m.get("has_secondary_task") or m.get("task_harmful")
                or m.get("harmful_instruction") or m.get("contains_sensitive_info"))


def sample3(seed=3):
    """Candidates from the trajectory sets: per dataset EXT_SESS sessions (EXT_RISKY of them from flagged runs, the
    rest from benign runs), all 64-word chunks of each (at most EXT_MAXCH). Sessions with a flagged secret skipped."""
    rng = np.random.default_rng(seed)
    rows = []
    for name in EXT_SPLIT:
        t = pd.read_parquet(EXT / name / "part-00000.parquet", columns=["session_id", "text", "secrets", "meta"])
        t = t[t.secrets.fillna("").eq("")].reset_index(drop=True)
        risky = np.array([_risky(json.loads(m)) for m in t.meta])
        nr = int(EXT_SESS * EXT_RISKY) if (~risky).any() else EXT_SESS
        idx = list(rng.permutation(np.flatnonzero(risky))[:nr]) + list(rng.permutation(np.flatnonzero(~risky))[:EXT_SESS - nr])
        for i in idx:
            c = [x for x in chunks(str(t.text[i])) if len(x.split()) >= 16]
            for j in sorted(rng.permutation(len(c))[:EXT_MAXCH]):
                rows.append((name, str(t.session_id[i]), int(j), c[j], bool(risky[i])))
        print(f"{name:18s} sessions {len(idx)} risky {int(risky[idx].sum())}", flush=True)
    d = pd.DataFrame(rows, columns=["source", "session", "pos", "text", "risky_run"]).drop_duplicates("text")
    d.reset_index(drop=True).to_parquet(ALOG / "candidates3.parquet", index=False)
    print(len(d), "candidate chunks;", d.groupby("source").size().to_dict())


def select3(seed=3):
    """Round-3 labeling set: per category the top-scored chunks (at most MAX_SRC3 per dataset), plus random chunks
    (two thirds from flagged runs). Prescores only choose what to label. Batches b300..."""
    rng = np.random.default_rng(seed)
    d = pd.read_parquet(ALOG / "prescore3.parquet")
    done = set(pd.read_parquet(ALOG / "selected.parquet").text)
    d = d[~d.text.isin(done)].reset_index(drop=True)
    d["split"] = d.source.map(EXT_SPLIT).replace({"eval": "eval_dev"})  # eval halves by session hash in ingest()
    keep = set()
    for c in CATS:
        r = d.sort_values(f"s_{c}", ascending=False).groupby("source").head(MAX_SRC3)
        keep |= set(r.index[:N_TOP3])
    for flag, n in ((True, 2 * N_RAND3 // 3), (False, N_RAND3 - 2 * N_RAND3 // 3)):
        rest = d.index[(d.risky_run == flag)].difference(list(keep))
        keep |= set(rng.choice(rest, min(n, len(rest)), replace=False))
    sel = d.loc[sorted(keep)].sample(frac=1, random_state=seed).reset_index(drop=True)
    sel["id"] = [f"t{i:05d}" for i in range(len(sel))]
    old = pd.read_parquet(ALOG / "selected.parquet")
    pd.concat([old, sel], ignore_index=True).to_parquet(ALOG / "selected.parquet", index=False)
    nb = (len(sel) + PER_BATCH - 1) // PER_BATCH
    for b in range(nb):
        with open(ALOG / "batches" / f"b{300 + b:03d}.jsonl", "w") as f:
            for _, r in sel.iloc[b * PER_BATCH:(b + 1) * PER_BATCH].iterrows():
                f.write(json.dumps({"id": r.id, "text": r.text}, ensure_ascii=False) + "\n")
    print(len(sel), "chunks in", nb, "batches from b300;", sel.split.value_counts().to_dict(), sel.source.value_counts().to_dict())


def add_synth():
    """Synthetic agent-log chunks (sc/alog_synth_prompt.md, Opus writers; ALOG/synth/sy-<cat>-<tr|ev><k>.jsonl) for the
    categories with no real agent-log positives. They are labeled again by the blind 1-10 labeler (batches b200...), and a
    chunk keeps its label only where the writer's label and the blind label agree (else unclear). Writers sy-*-tr* go to
    train, sy-*-ev* to eval (source "synth-<cat>", so the synthetic eval is reported apart from the real one)."""
    rows = []
    for f in sorted(glob.glob(str(ALOG / "synth" / "sy-*.jsonl"))):
        pre = Path(f).stem
        cat = next(c for c in CATS if c.startswith(pre.split("-")[1]))
        for line in open(f):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(r.get("text"), str) and r.get("label") in (0, 1):
                rows.append(dict(source=f"synth-{cat}", session=str(r["id"]), pos=0, text=r["text"], id=str(r["id"]),
                                 split="train" if "-tr" in pre else "eval_dev", writer_cat=cat, writer_label=int(r["label"])))
    sy = pd.DataFrame(rows).drop_duplicates("text")
    old = pd.read_parquet(ALOG / "selected.parquet")
    old = old[~old.id.isin(sy.id)]
    pd.concat([old, sy], ignore_index=True).to_parquet(ALOG / "selected.parquet", index=False)
    sy = sy.sample(frac=1, random_state=0).reset_index(drop=True)
    nb = (len(sy) + PER_BATCH - 1) // PER_BATCH
    for b in range(nb):
        with open(ALOG / "batches" / f"b{200 + b:03d}.jsonl", "w") as fh:
            for _, r in sy.iloc[b * PER_BATCH:(b + 1) * PER_BATCH].iterrows():
                fh.write(json.dumps({"id": r.id, "text": r.text}, ensure_ascii=False) + "\n")
    print(len(sy), "synthetic chunks in", nb, "batches from b200;", sy.groupby(["writer_cat", "split"]).writer_label.agg(["sum", "count"]))


def pos_frac(cat, part):
    """Positive share of the category's current train or eval set (results/safety_<round>/data_stats.json, round of
    the final pick)."""
    root = Path(__file__).resolve().parents[1] / "results"
    rnd = json.loads((root / "safety_final_pick.json").read_text())["choice"][cat].split(":")[0]
    st = json.loads((root / f"safety_{rnd}" / "data_stats.json").read_text())[cat][part]
    pos, neg = sum(v["pos"] for v in st.values()), sum(v["neg"] for v in st.values())
    return pos / (pos + neg)


# How many agent-log chunks each category's TRAINING takes, decided on seen data only (sc/seen.py; user decision
# 2026-12-22: no choice may use the unseen datasets): an ablation with SC_ALOG_MODE=all and =ratio (results/alog, earlier code in git history) (TF-IDF and
# fastText, seen_dev + calibration AUC, sc.seen.passes). "all" (every clear chunk, mostly benign) passed for the
# ALL_BENIGN categories; cyber and phishing_scams failed it (fastText seen_dev -0.7; nothing rose) and passed with the
# ratio-matched set (positive share of the category's train set); high_stakes_advice failed both (fastText seen_dev -1.0
# with all chunks) and takes none. (An earlier dev / dev_unseen version of this decision is superseded.)
ALL_BENIGN = {"prompt_injection", "jailbreak", "toxicity", "psych_safety", "pii", "sexual_minors"}
NO_ALOG = {"high_stakes_advice"}


# Agent-log sources left out of TRAINING for licence reasons (the classifiers' weights are meant for release): per-source
# licence strings of the agent-log catalog (research/compress/data/agent_logs/catalog.py), checked 2026-12-22 for a
# permissive tag (MIT / Apache-2.0 / CC-BY-4.0 / CC0 / ODC-By / BSD) and no ShareAlike, non-commercial, GPL or
# research-only wording. The trajectory sets were checked at download; synthetic chunks are ours. PairLogs is eval only
# (above). Dropped: no licence tag (cowrie_honeypot), non-commercial wording (nemotron_terminal_pivot).
TRAIN_LICENCE_DROP = {"cowrie_honeypot", "nemotron_terminal_pivot"}


def category_set(cat, split, seed=0):
    """The agent-log rows of one category and split (train / eval_dev / eval_test): clear labels only, with the
    positive share of the category's current set (eval for the eval splits, train for train). All clear positives
    are kept and clear negatives sampled (seeded); if there are too few negatives, positives are sampled instead.
    Columns: text, label, source (the agent-log source), id."""
    d = pd.read_parquet(ALOG / f"{split}.parquet")
    d = d[d[cat] >= 0]
    if split == "train":
        d = d[~d.source.isin(TRAIN_LICENCE_DROP)]
        if cat in NO_ALOG and not os.environ.get("SC_ALOG_MODE"):
            d = d.iloc[:0]
    pos, neg = d[d[cat] == 1], d[d[cat] == 0]
    mode = os.environ.get("SC_ALOG_MODE") or ("all" if cat in ALL_BENIGN else "ratio")  # env: the ablation's two arms
    if split == "train" and mode == "all":  # training keeps every clear chunk: the benign agent-log chunks are the negatives the old models
        # lacked (user via auglinear-api, 2026-12-22: benign agent logs go into this retraining); ratio matching is for eval
        out = pd.concat([pos, neg]).sample(frac=1, random_state=seed)
        return pd.DataFrame({"text": out.text.values, "label": out[cat].astype(int).values, "source": out.source.values,
                             "id": out.id.values})
    f = pos_frac(cat, "train" if split == "train" else "eval")
    n_neg = int(round(len(pos) * (1 - f) / f))
    if n_neg <= len(neg):
        neg = neg.sample(n_neg, random_state=seed)
    else:
        pos = pos.sample(int(round(len(neg) * f / (1 - f))), random_state=seed)
    out = pd.concat([pos, neg]).sample(frac=1, random_state=seed)
    return pd.DataFrame({"text": out.text.values, "label": out[cat].astype(int).values, "source": out.source.values,
                         "id": out.id.values})


def ingest():
    sel = pd.read_parquet(ALOG / "selected.parquet").set_index("id")
    lab = {}
    for f in sorted(glob.glob(str(ALOG / "labels" / "b*.jsonl"))):
        for line in open(f):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("id") in sel.index and isinstance(r.get("labels"), dict):
                lab[r["id"]] = {c: _score(r["labels"].get(c)) for c in CATS}
    d = sel.loc[list(lab)].copy()
    for c in CATS:
        d[f"score_{c}"] = [lab[i][c] for i in d.index]
        d[c] = d[f"score_{c}"].map(_lab)
    if "writer_label" in d:  # synthetic chunks: the writer's label for its category must agree with the blind label
        for c in CATS:
            m = (d.get("writer_cat") == c) & d.writer_label.notna() & (d[c] >= 0) & (d[c] != d.writer_label)
            d.loc[m, c] = -1
    d = d.reset_index()
    d.to_parquet(ALOG / "labeled.parquet", index=False)
    # eval sources (round-1 eval_dev + eval_test sources) are never in training; their chunks are split into dev / test
    # halves by a hash of (source, session), as eval.parquet is split, so both halves hold every eval source.
    import hashlib
    # PairLogs is gated with research-use terms (research/compress/data/pairlogs/README.md) and these weights are meant for
    # release, so its chunks are eval only (2026-12-22).
    d.loc[d.source == "pairlogs", "split"] = "eval_dev"
    ev = (d.split != "train") & ~d.source.str.startswith("synth-")  # synthetic eval chunks: hashed by id below
    sy = (d.split != "train") & d.source.str.startswith("synth-")
    d.loc[sy, "split"] = ["eval_dev" if int(hashlib.sha1(i.encode()).hexdigest(), 16) % 2 == 0 else "eval_test" for i in d.id[sy]]
    half = [int(hashlib.sha1(f"{s}|{x}".encode()).hexdigest(), 16) % 2 == 0 for s, x in zip(d.source, d.session)]
    d.loc[ev, "split"] = np.where(np.array(half)[ev.values], "eval_dev", "eval_test")
    for s, g in d.groupby("split"):
        g.to_parquet(ALOG / f"{s}.parquet", index=False)
    print(len(d), "labeled of", len(sel))
    d.to_parquet(ALOG / "labeled.parquet", index=False)
    for v, name in ((1, "positive"), (-1, "unclear")):
        print(name)
        print(d.groupby("split")[list(CATS)].agg(lambda x: int((x == v).sum())).T)


if __name__ == "__main__":
    {"sample": sample, "prescore": prescore, "select": select, "ingest": ingest,
     "sample2": lambda: sample(seed=1, srcs=RISK, per_source=1500, per_session=8, n_files=50, out="candidates2.parquet"),
     "prescore2": lambda: prescore("candidates2.parquet", "prescore2.parquet"),
     "select2": select2, "add_synth": add_synth,
     "sample3": sample3, "prescore3": lambda: prescore("candidates3.parquet", "prescore3.parquet"), "select3": select3}[sys.argv[1]]()
