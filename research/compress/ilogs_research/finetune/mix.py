"""The training mix of ilogs-lm-0.03 (report 02 Sec. 7): token caps per source that give each domain its share.

Prints shell assignments for slurm_scripts/il02_heal.sbatch: SOURCES, GENERAL (the sources that get general rows),
TOKONLY (read from tokens/qwen3_min_tokonly) and CAPS (JSON, training tokens per source). A domain's tokens are split over
its sources in proportion to what each has (training split), so a small source is used whole before a big one is.
Run: eval "$(.venv/bin/python -m ilogs_research.finetune.mix --tokens 0.8e9)"   [--skip code]  [--shares '{"agent": 0.35, ...}']  [--version v2]
Versions (--version; the default v1 is the mix of the step 2 runs, unchanged):
  v1  code = code_permissive only
  v2  (2026-12-08) code = code_python + code_permissive: the 15% code share is water-filled over the two, so each gets half
      (7.5%) unless code_python runs out (then it is used whole and code_permissive takes the rest)
  v3  (2026-12-08) v2 + classic system logs: syslog = heldout_eval.SYSLOG_TRAIN_V3 (SYSLOG_TRAIN + the round 7 sources
      clp_openstack, pkgforge_logs, witfoo_syslog, beats_fixtures; CAM-LDS and Multi-source dropped 2026-12-09, Zenodo 403; unbuilt ones are
      skipped), shares syslog 0.10 -> 0.14 and agent 0.35 -> 0.31 (data/agent_logs/results/syslog_candidates.md).
      Full Qwen3 vocabulary roots (--tok-prefix qwen3): the round 7 sources exist only in tokens/qwen3_min_tokonly
  v4  (2026-12-11, v28q heal) v3's sources, shares reweighted toward the eval domains: agent 0.50, syslog 0.20, and the general
      domains 0.30 in v3's proportions (prose 0.109, code 0.082, structured 0.055, multilingual 0.055). v3 realised 30.9 / 14.0 / 55.1
  v5  (2026-12-12, corpus ~2x; run at --tokens 11.8e9 = 2x v28q's 5.9e9) v4's shares and other domains; agent = the 40
      catalog.SOURCES + the 25 promoted tokenizer-only agent sources heldout_eval.AGENT_TRAIN_V5 (tokens/qwen3_zip32, built by
      slurm_scripts/il02_data_v5.sbatch after the strict eval / held-out filter data/agent_logs/agent_train_xfilter.py).
      Water-filling over 65 agent sources keeps each v4 source near its v4 cap (94M at 5.9e9 -> 108M at 11.8e9) while the new
      sources add the rest: after data.Corpus's filters 5.81B agent tokens, 3.22B from v4's sources and 2.59B new. code_python is
      used whole (331M of code's 965M; 50% in v4). qwen3 roots only: --tok-prefix p1 needs retok.py of the 25 new sources first
  v6  (2026-12-13, corpus 2x v5; run at --tokens 23.6e9) v4's shares; agent = v5's 65 sources + the 48 promoted tokenizer-only agent
      sources heldout_eval.AGENT_TRAIN_V6 (tokens/qwen3_zip32, slurm_scripts/il02_data_v6_agent.sbatch after
      agent_train_xfilter.py --version v6); code = code_python + code_python2 (more stackv2 Python) + code_permissive; multilingual =
      multiling_fw2 + multiling_fw2b (more FineWeb-2 row groups); built by il02_data_v6_general.sbatch; syslog =
      heldout_eval.SYSLOG_TRAIN_V6 (SYSLOG_TRAIN_V3 + clp_mongodb, secrepo_logs, splunk_attack_data). New sources live in their
      own directories, so v1-v5 read the same shards as before. Agent sources are water-filled on the tokens data.Corpus keeps
      (sessions with tool calls, or a NO_TOOLS_OK source; shards whose session file exists), so the agent share is met after its
      filters; the other domains count as before. At 23.6e9: agent 11.80B over 101 sources with tokens (cap 202M, top-5 8.6%),
      syslog 4.72B over 20 (cap 316M, top-5 33.5%), code_python + code_python2 used whole (904M of code's 1,931M), multilingual
      643M from each FineWeb-2 source, no source read more than once. Seed-54 4K-unit cache (il02_prn.sh): 23.46B tokens,
      lp03_ft/data_cache/88beefce6d03bef1.pkl (job 2679803); data/agent_logs/results/mix_v6_summary.json
  v7  (2026-12-13, user-approved decontamination; run at --tokens 23.6e9 or 11.8e9) v6's shares and sources with four agent sources
      replaced in place by their decontaminated versions (V7_SUB; tokens/qwen3_zip32/<s>_dc, data/agent_logs/decontam_v7.py build):
      hcompany_cu_dc = hcompany_cu without the documents sharing any 32-token window with a Loghub file we hold; posttrainbench_dc,
      swe_chat_dc, naturebench_dc = every window matched in researcharena + the blind cohort cut out with 64 tokens per side
      (whole lines in documents v6 hoisted), the kept spans joined as the session's text, re-zipped, and documents that still
      share a window with the target in zip32 tokens dropped. Training tokens v6 -> v7: 170.4M -> 164.6M, 363.8M -> 359.5M,
      338.2M -> 194.7M, 42.1M -> 30.6M; every window of the four vs the DEV panel (sampled and all) and the target: 0.
      Water-filled on kept tokens as v6. Counts: data/agent_logs/results/mix_v7_decontam_{build,verify}.json. 4K-unit caches
      (il02_prn.sh): 11.8e9 seed 60 d4bf3411b65ff3e6 (11.72B tokens), 23.6e9 seed 61 2e27cfe76eba515d (23.46B); long-window
      (il02_v15_heal.sh, CUTS=logu:512:32768) 11.8e9 seed 62 1d0489bab3632d78 (11.71B)
"""
import argparse, glob, json, sys
from pathlib import Path

import numpy as np

from ilogs_research.finetune import data as D
from ilogs_research.finetune.prune_scan import DOMAINS

REPO = Path(__file__).resolve().parents[2]
SHARES = {"agent": 0.35, "prose": 0.20, "code": 0.15, "structured": 0.10, "syslog": 0.10, "multilingual": 0.10}
AGENT_KIND = ("agent", "syslog")  # domains packed as agent rows; the others are general rows
VERSIONS = {"v1": {}, "v2": {"code": ["code_python", "code_permissive"]},  # domain -> sources, replacing prune_scan.DOMAINS
            "v3": {"code": ["code_python", "code_permissive"], "syslog": "SYSLOG_TRAIN_V3"}}
VERSIONS["v4"] = VERSIONS["v3"]
VERSIONS["v5"] = dict(VERSIONS["v4"], agent="AGENT_V5")  # AGENT_V5 = sorted(catalog.SOURCES) + heldout_eval.AGENT_TRAIN_V5
VERSION_SHARES = {"v3": dict(SHARES, agent=0.31, syslog=0.14)}
VERSION_SHARES["v4"] = dict({k: round(v * 0.30 / 0.55, 4) for k, v in VERSION_SHARES["v3"].items() if k not in AGENT_KIND}, agent=0.50, syslog=0.20)  # default shares of a version (else SHARES)
VERSION_SHARES["v5"] = VERSION_SHARES["v4"]
VERSIONS["v6"] = dict(VERSIONS["v5"], agent="AGENT_V6", code=["code_python", "code_python2", "code_permissive"],
                      multilingual=["multiling_fw2", "multiling_fw2b"], syslog="SYSLOG_TRAIN_V6")  # AGENT_V6 = AGENT_V5 + heldout_eval.AGENT_TRAIN_V6
VERSION_SHARES["v6"] = VERSION_SHARES["v4"]
# v7 (2026-12-13): v6 with the decontaminated sources of data/agent_logs/decontam_v7.py build substituted in place (same order)
V7_SUB = {"hcompany_cu": "hcompany_cu_dc", "posttrainbench": "posttrainbench_dc", "swe_chat": "swe_chat_dc", "naturebench": "naturebench_dc"}
VERSIONS["v7"] = dict(VERSIONS["v6"], agent="AGENT_V7")
VERSION_SHARES["v7"] = VERSION_SHARES["v4"]
KEPT_COUNT = {"v6", "v7"}  # versions whose agent sources count only the tokens data.Corpus keeps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=float, required=True, help="training tokens of the run (steps x B x T x GPUs)")
    ap.add_argument("--shares", default=None, help="JSON {domain: share}; default SHARES")
    ap.add_argument("--skip", nargs="*", default=[], help="domains to leave out (the others are rescaled)")
    ap.add_argument("--agent-root", default="qwen3_zip32")
    ap.add_argument("--version", default="v1", choices=list(VERSIONS), help="mix version (VERSIONS); v1 = step 2 runs")
    ap.add_argument("--tok-prefix", default="qwen3", help="token roots of another tokenizer (retok.py): qwen3_* roots become "
                    "<prefix>_*, e.g. p1 (pruned vocabulary: p1_zip32, p1_min, p1_min_tokonly); caps then count its tokens")
    a = ap.parse_args()
    sys.path.insert(0, str(REPO / "data" / "agent_logs"))
    import catalog
    from ilogs_research.finetune import heldout_eval as H
    shares = {k: v for k, v in (json.loads(a.shares) if a.shares else VERSION_SHARES.get(a.version, SHARES)).items() if k not in a.skip}
    tot = sum(shares.values())
    sources, general, tokonly, caps, got = [], [], [], {}, {}
    for dom, share in shares.items():
        root, srcs = DOMAINS[dom]
        srcs = VERSIONS[a.version].get(dom, srcs)
        root = D.TOK_ROOT.parent / (a.agent_root if dom == "agent" else root).replace("qwen3", a.tok_prefix, 1)
        srcs = (sorted(catalog.SOURCES) if srcs is None else sorted(catalog.SOURCES) + H.AGENT_TRAIN_V5 if srcs == "AGENT_V5"
                else sorted(catalog.SOURCES) + H.AGENT_TRAIN_V5 + H.AGENT_TRAIN_V6 if srcs == "AGENT_V6"
                else [V7_SUB.get(s, s) for s in sorted(catalog.SOURCES) + H.AGENT_TRAIN_V5 + H.AGENT_TRAIN_V6] if srcs == "AGENT_V7"
                else getattr(H, srcs) if isinstance(srcs, str) else srcs)  # SYSLOG_TRAIN(_V3)
        kept = a.version in KEPT_COUNT and dom == "agent"
        have = {}
        for s in srcs:
            n = 0
            for f in glob.glob(str(root / s / "part-*.docs.npy")):
                if kept and not (D.sess_dir(s) / (Path(f).name[: -len(".docs.npy")] + ".parquet")).exists():
                    continue  # stale shard: data.Corpus skips it
                d = np.load(f)
                m = (d["split"] == 0) & ~d["secret"]
                if kept:
                    m &= (d["ntok"] > 0) & (d["agentic"] | (s in D.NO_TOOLS_OK))
                n += int(d["ntok"][m].sum())
            if n:
                have[s] = n
        want, left = share / tot * a.tokens, dict(have)
        while left and want > 0:  # water-filling: equal tokens per source until a source runs out
            per = want / len(left)
            small = {s: n for s, n in left.items() if n <= per}
            if not small:
                caps.update({s: int(per) for s in left}); want = 0
                break
            for s, n in small.items():
                caps[s] = n; want -= n; del left[s]
        got[dom] = sum(caps[s] for s in have)
        sources += list(have)
        general += [] if dom in AGENT_KIND else list(have)
        tokonly += list(have) if "tokonly" in str(root) else []
    print(f"SOURCES=\"{' '.join(sources)}\"; GENERAL=\"{' '.join(general)}\"; TOKONLY=\"{' '.join(tokonly)}\"; CAP_UNITS=1; CAPS='{json.dumps(caps)}'")
    print("# tokens per source:", {s: f"{n / 1e6:.1f}M" for s, n in caps.items() if s in H.SYSLOG_TRAIN_V6}, file=sys.stderr) if a.version in ("v3", "v4", "v5", "v6", "v7") else None
    print("# tokens per domain:", {k: f"{v / 1e6:.0f}M ({v / max(1, sum(got.values())):.0%})" for k, v in got.items()}, file=sys.stderr)


if __name__ == "__main__":
    main()
