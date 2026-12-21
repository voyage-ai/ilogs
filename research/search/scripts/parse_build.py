"""Collect one build's numbers into results/build/<engine>_<set>.json: step wall times (from the build log), total wall time
and peak RSS (/usr/bin/time -v; peak of the largest single process), peak disk use (du samples every 5 s), final index
files and their sizes, and text bytes n (size of the concatenated text, header excluded)."""
import argparse, json, os, re


def main():
    ap = argparse.ArgumentParser()
    for k in ("engine", "set", "log", "time", "du", "index"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--cpus", type=int, required=True)
    a = ap.parse_args()
    log = open(a.log).read()
    tv = open(a.time).read()
    wall = re.search(r"Elapsed \(wall clock\) time.*: (.*)", tv).group(1).strip().split(":")
    wall_s = sum(float(x) * 60 ** i for i, x in enumerate(reversed(wall)))
    rss_kb = int(re.search(r"Maximum resident set size \(kbytes\): (\d+)", tv).group(1))
    du = [l.split() for l in open(a.du) if l.strip()]
    steps = {}
    if a.engine.startswith("igm"):
        # Step 2 runs twice (data, then meta); cpp_indexing (sdsl wavelet tree + SA/ISA samples) is the remainder
        mode = "data"
        for l in log.splitlines():
            m = re.search(r"Step ([\d.]+) \(([\w-]+)\): Done\. Took ([\d.]+) seconds", l)
            if m:
                key = f"{m.group(1)} {m.group(2)}" + ("" if m.group(1) == "1" else f" [{mode}]")
                steps[key] = float(m.group(3))
                if m.group(1) == "2":
                    mode = "meta"
        top = steps.get("1 prepare", 0) + steps.get("2 build_sa_bwt [data]", 0) + steps.get("2 build_sa_bwt [meta]", 0)
        steps["3 cpp_indexing (sdsl csa_wt)"] = wall_s - top
        n = max(int(x[2]) for x in du) - 8 if du and len(du[0]) > 2 else None
    else:
        for l in log.splitlines():
            m = re.search(r"^\[step\] (.+?): ([\d.]+) s", l)
            if m:
                steps[m.group(1)] = float(m.group(2))
        m = re.search(r"text_bytes (\d+)", log)
        n = int(m.group(1)) if m else None
    files = {f: os.path.getsize(os.path.join(a.index, f)) for f in sorted(os.listdir(a.index))}
    res = dict(engine=a.engine, set=a.set, host=os.uname().nodename, cpus=a.cpus, wall_s=wall_s, peak_rss_gb=rss_kb / 1e6,
               peak_disk_gb=max(int(x[1]) for x in du) / 1e9 if du else None, text_bytes=n, steps=steps, files=files)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "build", f"{a.engine}_{a.set}.json")
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
