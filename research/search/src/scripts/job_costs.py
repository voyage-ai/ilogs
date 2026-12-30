"""Record the cost of every report-01 Slurm job (name starts with ilfs01 or ilfs02) from sacct into results/jobs.json:
job id, name, node, state, start/end (ET), elapsed hours, CPUs and GPUs allocated (GPUs from the GPUS map). Rerun after jobs finish.
  .venv/bin/python scripts/job_costs.py
"""

import json, os, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
# GPUs per job: this cluster's sacct does not report gres (AllocTRES has no gres/gpu), so they are listed from the
# sbatch/srun commands (the GPU smoke tests asked for 1); every other job ran with --gres=gpu:0
GPUS = {
    "2711284": 1,
    "2711286": 1,
    "2711287": 1,
    "2711289": 1,
    "2711292": 8,
    "2711295": 6,
    "2711297": 6,
    "2711358": 6,
    "2711360": 4,
    "2711461": 4,
}


def main():
    out = subprocess.run(
        [
            "sacct",
            "-u",
            os.environ["USER"],
            "-S",
            "2026-12-19",
            "-X",
            "-P",
            "-n",
            "-o",
            "JobID,JobName,NodeList,State,Start,End,ElapsedRaw,AllocTRES",
        ],
        capture_output=True,
        text=True,
        env=dict(os.environ, TZ="America/New_York"),
        check=True,
    ).stdout
    jobs = []
    for line in out.splitlines():
        jid, name, node, state, start, end, el, tres = line.split("|")
        if not name.startswith(("ilfs01", "ilfs02", "ilal02")) or int(el or 0) == 0:
            continue
        t = dict(kv.split("=", 1) for kv in tres.split(",") if "=" in kv)
        jobs.append(
            dict(
                id=jid,
                name=name,
                node=node,
                state=state.split()[0],
                start=start,
                end=end,
                hours=int(el) / 3600,
                cpus=int(t.get("cpu", 0)),
                gpus=GPUS.get(jid, 0),
            )
        )
    json.dump(jobs, open(os.path.join(HERE, "..", "results", "jobs.json"), "w"), indent=1)
    print(
        len(jobs),
        "jobs,",
        f"{sum(j['hours'] for j in jobs):.2f} node-hours,",
        f"{sum(j['hours'] * j['gpus'] for j in jobs):.2f} GPU-hours",
    )


if __name__ == "__main__":
    main()
