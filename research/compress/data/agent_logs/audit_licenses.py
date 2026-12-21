"""Licence audit of the agent-log sources (report 02): for every Hugging Face source in catalog.SOURCES, read the licence
tag, gating and the licence / terms / usage lines of the dataset card (README), and save them for a manual verdict.
Writes data/agent_logs/license_audit_raw.json. Run: .venv/bin/python data/agent_logs/audit_licenses.py
"""
import json, os, re, subprocess, sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

HERE = Path(__file__).resolve().parent
RAW = Path("/data20/chandan.singh/data/agent_logs/raw")
sys.path.insert(0, str(HERE))
import catalog as C  # noqa: E402

KEY = re.compile(r"licen[cs]e|commercial|non-commercial|noncommercial|research (use|purposes)|terms|permission|canary|"
                 r"copyright|cc[- ]by|apache|mit\b|odc|attribution|redistribut|gated|consent", re.I)


def main():
    api = HfApi()
    out = {}
    for s, (kind, url, lic, *_rest) in C.SOURCES.items():
        repo = url.split("huggingface.co/datasets/")[-1].strip("/")
        r = dict(repo=repo, catalog_licence=lic)
        if "github.com/" in url:  # GitHub source: the repository's detected licence
            gh = url.split("github.com/")[-1].strip("/")
            r.update(repo=gh, hf_license=subprocess.run(["gh", "api", f"repos/{gh}", "--jq", ".license.spdx_id"], capture_output=True, text=True).stdout.strip().lower())
            out[s] = r; print(f"{s:18s} github={r['hf_license']}"); continue
        multi = RAW / s
        if "/" not in repo and multi.is_dir():  # several repos of one author (moltbook): the licence of each downloaded repo
            r["repos"] = {d.replace("__", "/"): (api.dataset_info(d.replace("__", "/")).card_data or {}).get("license") for d in sorted(os.listdir(multi))}
            r["hf_license"] = sorted(set(map(str, r["repos"].values())))
            out[s] = r; print(f"{s:18s} repos={r['hf_license']}"); continue
        try:
            info = api.dataset_info(repo)
            card = info.card_data.to_dict() if info.card_data else {}
            r.update(hf_license=card.get("license"), license_name=card.get("license_name"), license_link=card.get("license_link"),
                     gated=info.gated, tags=[t for t in (info.tags or []) if t.startswith("license:")])
            readme = Path(hf_hub_download(repo, "README.md", repo_type="dataset")).read_text(errors="replace")
            lines = [l.strip() for l in readme.splitlines() if KEY.search(l)]
            r["card_lines"] = [l[:300] for l in lines][:40]
            files = [f for f in api.list_repo_files(repo, repo_type="dataset") if re.search(r"licen[cs]e|terms|notice", f, re.I)]
            r["licence_files"] = files
            for f in files[:2]:
                r[f"file:{f}"] = Path(hf_hub_download(repo, f, repo_type="dataset")).read_text(errors="replace")[:1500]
        except Exception as e:  # noqa: BLE001
            r["error"] = repr(e)[:300]
        out[s] = r
        print(f"{s:18s} hf={r.get('hf_license')!s:14s} gated={r.get('gated')!s:6s} files={r.get('licence_files')}")
    (HERE / "license_audit_raw.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
