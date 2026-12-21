"""Licence re-check of the tokenizer-only agent sources proposed for promotion to training in mix v6 (catalog.TRAIN_V6_CANDIDATES;
2026-12-13, user: "scale up the data by doubling it again then train on that").

For every Hugging Face repo of a source (catalog.R5 / R6 record): the licence tag on the Hub API must be in download.PERMISSIVE
minus ODC-By / PDDL / CDLA (mix v5's list: Apache-2.0, MIT, BSD, ISC, CC0, CC-BY); the repo must be public and not gated; the
card (README.md) must not hold download.CANARY text (canary GUID, "do not train") nor the NO_GO wordings below (non-commercial,
ShareAlike, research-only, no-training requests), nor name ResearchArena / aisa-group (the blind test cohort and its authors).
A source passes when all its repos pass. Output: results/agent_train_v6_licences.json (per repo: tag, gated, card flags).
Run: env -u HF_HUB_CACHE HF_HOME=/data20/chandan.singh/.cache/huggingface .venv/bin/python data/agent_logs/agent_train_v6_licences.py
"""
import json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import catalog  # noqa: E402
import download as DL  # noqa: E402

OK_TAGS = {"mit", "mit-0", "apache-2.0", "bsd", "bsd-2-clause", "bsd-3-clause", "isc", "cc0-1.0", "cc-by-4.0", "cc-by-3.0"}
NO_GO = re.compile(r"non-?commercial|share-?alike|CC-BY-SA|CC-BY-NC|research (purposes )?only|for research use only|"
                   r"not (be )?used (to|for) train|do not train|must not be used for training|no training", re.I)
COHORT = re.compile(r"ResearchArena|aisa-group", re.I)


def check(api, repo):
    from huggingface_hub import hf_hub_download
    try:
        info = api.dataset_info(repo)
    except Exception as e:
        return dict(ok=False, why=f"info: {type(e).__name__}")
    tags = sorted(t.split(":", 1)[1].lower() for t in (info.tags or []) if t.startswith("license:"))
    out = dict(licence=tags, gated=bool(info.gated), private=bool(info.private), sha=info.sha)
    try:
        card = open(hf_hub_download(repo, "README.md", repo_type="dataset", revision=info.sha)).read()
    except Exception:
        card = ""
    out["card_chars"] = len(card)
    flags = []
    if DL.CANARY.search(card) and "mcphunt" not in repo:  # mcphunt's "canary" tokens are planted data-flow markers (as download.r5_check)
        flags.append("canary / no-training")
    flags += sorted({m.group(0).lower() for m in NO_GO.finditer(card)})
    if COHORT.search(card):
        flags.append("names ResearchArena / aisa-group")
    out["card_flags"] = flags
    why = []
    if not tags or not set(tags) <= OK_TAGS:
        why.append(f"licence tag {tags or 'none'}")
    if out["gated"] or out["private"]:
        why.append("gated / private")
    if flags:
        why.append("card: " + "; ".join(flags))
    out["ok"], out["why"] = not why, "; ".join(why)
    return out


def main():
    from huggingface_hub import HfApi
    api = HfApi()
    res = {}
    for s in catalog.TRAIN_V6_CANDIDATES:
        rec = catalog.R5.get(s) or catalog.R6.get(s)
        repos = rec[0] if isinstance(rec[0], list) else []
        per = {r: check(api, r) for r in repos}
        res[s] = dict(repos=per, ok=bool(per) and all(v["ok"] for v in per.values()),
                      why="; ".join(f"{r}: {v['why']}" for r, v in per.items() if not v["ok"]) or ("no HF repo" if not per else ""))
        print(s, "ok" if res[s]["ok"] else "FAIL " + res[s]["why"][:300], flush=True)
    (HERE / "results" / "agent_train_v6_licences.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"{sum(v['ok'] for v in res.values())} of {len(res)} sources pass")


if __name__ == "__main__":
    main()
