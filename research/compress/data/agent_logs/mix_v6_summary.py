"""Mix v6 summary (2026-12-13): per-domain tokens of mix v5 (11.8e9) and v6 (23.6e9), the new sources (licence, tokens built, eval-filter
drops, v6 cap), water-filling concentration (cap, top-5 share) per domain. Counts only. Output: results/mix_v6_summary.json.
Run: .venv/bin/python data/agent_logs/mix_v6_summary.py
"""
import json, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if p and Path(p).resolve() != HERE]  # the script dir's profile.py would shadow the stdlib module torch imports
REPO = HERE.parents[1]
PY = str(REPO / ".venv" / "bin" / "python")


def mix(version, tokens):
    r = subprocess.run([PY, "-m", "ilogs_research.finetune.mix", "--version", version, "--tokens", str(tokens)], cwd=REPO, capture_output=True,
                       text=True, check=True, env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"})
    line = [l for l in r.stdout.splitlines() if l.startswith("SOURCES=")][0]
    env = {}
    for part in line.split("; "):
        k, v = part.split("=", 1)
        env[k] = v.strip("'\"")
    return json.loads(env["CAPS"]), env["SOURCES"].split(), env["GENERAL"].split()


def main():
    from ilogs_research.finetune import heldout_eval as H
    from ilogs_research.finetune.prune_scan import DOMAINS
    from ilogs_research.finetune import mix as M
    sys.path.insert(0, str(HERE))
    import catalog
    out = {"versions": {}}
    for v, t in (("v5", 11.8e9), ("v6", 23.6e9)):
        caps, _, _ = mix(v, t)
        dom = {}
        for d in M.VERSION_SHARES[v]:
            srcs = M.VERSIONS[v].get(d, DOMAINS[d][1])
            srcs = (sorted(catalog.SOURCES) if srcs is None else sorted(catalog.SOURCES) + H.AGENT_TRAIN_V5 if srcs == "AGENT_V5"
                    else sorted(catalog.SOURCES) + H.AGENT_TRAIN_V5 + H.AGENT_TRAIN_V6 if srcs == "AGENT_V6"
                    else getattr(H, srcs) if isinstance(srcs, str) else srcs)
            c = sorted((caps[s] for s in srcs if s in caps), reverse=True)
            dom[d] = dict(tokens=sum(c), sources=len(c), cap=c[0] if c else 0, top5_share=round(sum(c[:5]) / max(1, sum(c)), 4))
        out["versions"][v] = dict(tokens=t, domains=dom, caps=caps)
    caps6 = out["versions"]["v6"]["caps"]
    lic = json.loads((HERE / "results" / "agent_train_v6_licences.json").read_text())
    xf = json.loads((HERE / "results" / "agent_train_v6_xfilter.json").read_text())["sources"]
    new = {}
    for s in H.AGENT_TRAIN_V6:
        new[s] = dict(domain="agent", licence=catalog.TRAIN_V6[s][0], evidence="HF API tag + card (agent_train_v6_licences.json)",
                      repos=len(lic[s]["repos"]), docs_scanned=xf[s]["docs_scanned"], eval_filter_dropped=xf[s]["docs_dropped"],
                      v6_tokens=caps6.get(s, 0))
    for s in ("clp_mongodb", "secrepo_logs", "splunk_attack_data"):
        b = HERE / "results" / "syslog_build" / f"{s}.json"
        st = json.loads(b.read_text()) if b.exists() else {}
        new[s] = dict(domain="syslog", licence=catalog.TOKENIZER_ONLY[s][2], evidence=catalog.TOKENIZER_ONLY[s][1],
                      build_filter=st, v6_tokens=caps6.get(s, 0))
    g = json.loads((HERE / "general2_filter.json").read_text())
    for s, d in (("code_python2", "code"), ("multiling_fw2b", "multilingual")):
        new[s] = dict(domain=d, licence=catalog.GENERAL2[s][2], evidence=catalog.GENERAL2[s][1], fingerprint=g[s]["fingerprint"],
                      train_tokens=g[s]["tokens"]["train_tokens"], v6_tokens=caps6.get(s, 0))
    out["new_sources"] = new
    out["dropped_at_licence_check"] = {s: v["why"] for s, v in lic.items() if not v["ok"]} | {"deepswe_kimi": "MIT tag, empty card"}
    (HERE / "results" / "mix_v6_summary.json").write_text(json.dumps(out, indent=1) + "\n")
    for v in ("v5", "v6"):
        print(v, {d: (round(x["tokens"] / 1e6), x["sources"], round(x["cap"] / 1e6), x["top5_share"]) for d, x in out["versions"][v]["domains"].items()})


if __name__ == "__main__":
    main()
