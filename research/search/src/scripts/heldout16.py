"""Export only aggregate results of the release check. Run with the gate output folder as argument."""
import json
from pathlib import Path
from statistics import mean, median, quantiles
import sys


def release_check(folder):
    def load(name):
        return json.loads((folder / f"{name}.json").read_text())

    def timings(xs):
        return dict(median_ms=median(xs), p99_ms=quantiles(xs, n=100, method="inclusive")[98], mean_ms=mean(xs))

    data = {}
    for name in ("usual", "short", "long", "stream"):
        a = load(f"{name}.ask")
        if a["lost"] or a["bad"] or a["not_asked"] or len(set(a["right"].values())) != 1:
            raise ValueError(f"Inspect incomplete or different answers in {name}")
        old, new = [], []
        for samples in a["times"].values():
            for _, t1, t2, t3 in samples:
                old.append((t1 + t2) / 2)
                new.append(t3)
        mix = dict(comparisons=len(new), python_queries=a["truth"], python_checks=a["right"]["new"],
                   v15=timings(old), v16=timings(new))
        if name != "stream":
            builds = [load(f"{name}.{label}.build") for label in ("old", "again", "new")]
            if any(b["error"] for b in builds) or len({(b["text"], b["events"]) for b in builds}) != 1:
                raise ValueError(f"Inspect build inputs in {name}")
            mix.update(text=builds[0]["text"], events=builds[0]["events"])
            for b in builds:
                b["size"] = sum(b["files"].values())
            for key in ("wall", "cpu", "size"):
                mix["v15"][key] = mean(b[key] for b in builds[:2])
                mix["v16"][key] = builds[2][key]
            mix["controls_s"] = [b["wall"] for b in builds[:2]]
        else:
            stream = load("stream.adds")
            subset = a["times"]["text|count|16 threads"]
            mix["text_count_16"] = dict(n=len(subset), p99_ms=[
                quantiles([row[i] for row in subset], n=100, method="inclusive")[98] for i in (1, 2, 3)
            ])
            mix["files"] = len(stream["adds"][0])
            if len({len(r) for r in stream["adds"]}) != 1:
                raise ValueError("Unequal stream lengths")
            mix["v15"].update(wall=mean(sum(x) for x in stream["adds"][:2]), size=mean(stream["size"][:2]))
            mix["v16"].update(wall=sum(stream["adds"][2]), size=stream["size"][2])
        data[name] = mix
    return data


if __name__ == "__main__":
    print(json.dumps(release_check(Path(sys.argv[1])), indent=2))
