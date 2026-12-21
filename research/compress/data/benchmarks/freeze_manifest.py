"""Freeze record for a version before it is scored on new data (report 01c Sec. 6: record model and code hashes, score weights,
ratio guardrail and tie rule before opening the new corpus).

Writes data/benchmarks/results/freeze/<out>.json with: the git commit (and the commit that defined the version), the
versions.py entry, sha256 of the int model file, the HF model dir's safetensors and the shared pair dictionary, every ILOGS_*
engine env default found in ilogs/ at that commit, the score J and the decision rules.
Run: .venv/bin/python data/benchmarks/freeze_manifest.py ilogs-gpu-v19.9 v19_9_manifest [--defined-at 7540e74]
"""
import argparse, hashlib, json, re, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("version"); ap.add_argument("out"); ap.add_argument("--defined-at", default=None)
    a = ap.parse_args()
    head = git("rev-parse", "HEAD").strip()
    from ilogs_research.versions import VERSIONS
    from safetensors import safe_open
    V = VERSIONS[a.version]
    # the entry's source text at HEAD (comments included)
    src = git("show", f"HEAD:research/compress/ilogs_research/versions.py")
    lines = src.splitlines(keepends=True)
    i = next(n for n, l in enumerate(lines) if l.lstrip().startswith(f'"{a.version}":'))
    b = i
    while lines[b - 1].lstrip().startswith("#"):  # its comment block
        b -= 1
    e = i + 1
    while not lines[e].lstrip().startswith(('"', "#", "}")):
        e += 1
    entry_src = "".join(lines[b:e])
    intf = V["coder"]["int_model"]
    meta = json.loads(safe_open(intf, "pt").metadata()["ilogs"])
    pd = meta.get("pairs", {})
    hf = Path(V["model"])
    # ILOGS_* env defaults at HEAD (os.environ.get("ILOGS_X", default)); no default = unset (feature off or auto)
    env = {}
    for f in git("ls-tree", "-r", "--name-only", "HEAD", "ilogs").split():
        if f.endswith(".py"):
            for m in re.finditer(r'environ\.get\(\s*"(ILOGS_[A-Z0-9_]+)"\s*(?:,\s*([^)]+?))?\s*\)', git("show", f"HEAD:{f}")):
                env.setdefault(m.group(1), (m.group(2) or "<unset>").strip())
    dirty = git("status", "--short", "ilogs", "data/benchmarks/gb_archive_bench.py", "data/benchmarks/gb_header_probe.py")
    man = dict(
        version=a.version, frozen_at=time.strftime("%Y-%m-%d %H:%M %Z"), git_commit=head,
        version_defined_at_commit=a.defined_at,
        commits_since_definition=(git("log", "--format=%h %s", f"{a.defined_at}..HEAD", "--", "ilogs").splitlines() if a.defined_at else None),
        note=("Runs use a clean copy of ilogs/ at git_commit (git archive), not the working tree; commits after the defining commit "
              "only add default-off flags, ablation entries, the API and v19.10 candidates, so v19.9 archives are unchanged."),
        working_tree_dirty_at_freeze=dirty.splitlines(),
        versions_entry=V, versions_entry_source=entry_src,
        files=dict(
            int_model=dict(path=intf, sha256=sha256(intf)),
            hf_model_safetensors=dict(path=str(hf / "model.safetensors"), sha256=sha256(hf / "model.safetensors")),
            hf_model_int8_embedding=dict(path=str(hf / "model_int8.safetensors"), sha256=sha256(hf / "model_int8.safetensors")),
            hf_tokenizer=dict(path=str(hf / "tokenizer.json"), sha256=sha256(hf / "tokenizer.json")),
            pair_dictionary=dict(path=str(Path(pd["dict_path"]) / "pairs.npy"), sha256=sha256(Path(pd["dict_path"]) / "pairs.npy"),
                                 int_meta_dict_sha256=pd.get("dict_sha256"), n=pd.get("n"), base=pd.get("base"), rule=pd.get("rule"),
                                 used_rows=V["archive"]["pairs"]["n"]),
        ),
        int_model_meta={k: meta[k] for k in ("format", "source_sha256", "kept_layers", "windows", "head_windows", "window_sinks", "d_block") if k in meta},
        engine_env_defaults=dict(sorted(env.items())),
        benchmark_env=dict(GB_FMT0="1 for per-GB curve benches (1 GB archives are above compact_max_bytes; small sets scored in the v2 layout)",
                           segment=V["coder"]["segment"], copy_thresholds="48/128 (m_far/m_near)", marker=V["archive"].get("marker")),
        score=dict(J="1.2 * zip_minutes_per_GB + unzip_minutes_per_GB", units="minutes per decimal GB (10^9 bytes), one H100, model load once",
                   ratio="input bytes / all archive bytes (headers, bitmap, dictionaries charged)"),
        ratio_guardrail=dict(max_relative_ratio_loss=0.005, rule="a candidate may lose at most 0.5% relative ratio vs the matched reference on each workload"),
        tie_rule=dict(rule=("candidates are tied when the paired 95% CI of the relative J difference lies inside +-1% and both clear the "
                            "ratio guardrail; among ties compare 1.2 Z + U in seconds on matched cold archives of exactly 10,000,000 bytes "
                            "(fresh processes, identical cache policy, start-up, load, capture, header and drain charged once; warm shown separately)"),
                      ci="paired 95%", band=0.01, tiebreak_bytes=10_000_000),
        source="report 01c Secs. 5, 6, 6.1 (reports/01c_codex_plan.html)",
    )
    out = ROOT / "data/benchmarks/results/freeze" / f"{a.out}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(man, indent=1, default=str) + "\n")
    print(out)


if __name__ == "__main__":
    main()
