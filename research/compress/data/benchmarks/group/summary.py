"""Group model pilot: bits ratio vs v18wd_long per run / step / set, and the position-in-group profile
(data/benchmarks/results/group/<run>/<set>_step<N>.json from research/compress/ilogs_research/finetune/group_model.py eval).
Run: .venv/bin/python data/benchmarks/group/summary.py [--profile RUN STEP] [--note]
  --note: writes results/group/NOTE.md from NOTE_text.md (this directory) with the tables filled in"""
import glob, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results/group"
SETS = ("heldout_agent", "heldout_syslog")
rows = {}
for f in glob.glob(str(RES / "*/heldout_*_step*.json")):
    d = json.loads(Path(f).read_text())
    rows.setdefault((d["run"], d["step"]), {})[d["set"]] = d

ARMS = [  # run, design, B, head, body, local
    ("group_b16_r256", "pooled", 16, "rank 256", "frozen", "2 x 256"),
    ("group_b8_r256", "pooled", 8, "rank 256", "frozen", "2 x 256"),
    ("group_b16_r128_ft", "pooled", 16, "rank 128", "full-FT 1e-5", "2 x 256"),
    ("group_b32_r128_ft", "pooled", 32, "rank 128", "full-FT 1e-5", "2 x 256"),
    ("group_b16_fh_ft", "pooled", 16, "full 1024", "full-FT 1e-5", "2 x 256"),
    ("group_st2_b4_fh", "stale hidden", 4, "full 1024", "frozen", "2 x 256"),
    ("group_st2_b8_fh", "stale hidden", 8, "full 1024", "frozen", "2 x 256"),
    ("group_st2_b16_fh", "stale hidden", 16, "full 1024", "frozen", "2 x 256"),
    ("group_mtp_b4", "MTP local", 4, "full 1024", "frozen", "1 x 1024 (body top layer)"),
    ("group_mtp_b2", "MTP local", 2, "full 1024", "frozen", "1 x 1024 (body top layer)"),
]


def last_step(run):
    st = [s for (r, s), v in rows.items() if r == run and all(k in v for k in SETS)]
    return max(st) if st else None


def profile(run, st, name):
    d = rows[(run, st)][name]
    return [v["bits_group"] / max(v["bits_base"], 1e-9) for v in d["by_j"].values()]


def table():
    out = ["| run | design | B | head | body | local | step | agent | syslog |", "|---|---|---|---|---|---|---|---|---|"]
    for run, design, B, head, body, local in ARMS:
        for (r, st), s in sorted(rows.items()):
            if r == run and all(k in s for k in SETS):
                out.append(f"| {run} | {design} | {B} | {head} | {body} | {local} | {st} | {s[SETS[0]]['bits_ratio']:.3f} | {s[SETS[1]]['bits_ratio']:.3f} |")
    return "\n".join(out)


def profiles():
    out = []
    for run, *_ in ARMS:
        st = last_step(run)
        if st is None:
            continue
        for name in SETS:
            out.append(f"- {run} step {st} {name.split('_')[1]}: " + " ".join(f"{x:.2f}" for x in profile(run, st, name)))
    return "\n".join(out)


def main():
    if "--note" in sys.argv:
        text = (HERE / "NOTE_text.md").read_text()
        (RES / "NOTE.md").write_text(text.replace("{TABLE}", table()).replace("{PROFILES}", profiles()))
        print("wrote", RES / "NOTE.md")
        return
    print(table())
    if "--profile" in sys.argv:
        run, st = sys.argv[sys.argv.index("--profile") + 1], int(sys.argv[sys.argv.index("--profile") + 2])
        for k in SETS:
            print(k, " ".join(f"{j}:{x:.2f}" for j, x in enumerate(profile(run, st, k))))


if __name__ == "__main__":
    main()
