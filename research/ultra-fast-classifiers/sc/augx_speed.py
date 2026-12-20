"""Speed and exactness of a folded Aug-Linear dictionary from sc.augx_fit --save-dict: imodelsX FastDict (Numba hash
lookup) with two values per n-gram (score s_g, weight a_g) in sum mode; score = const + sum / (weight sum)^p.
Checks the lookup reproduces the fitted model's eval scores, then times scoring the category's eval texts on this
process's CPUs (best of 3, after a warm-up).
Usage: python -m sc.augx_speed <variant>@<tag> <category>   -> results/safety_augx/<variant>@<tag>/<category>.json gains speed
"""
import json
import sys
import time

import numpy as np

from sc.augx import load
from sc.augx_fit import DICTS, RES


def main(name, cat):
    from imodelsx.auglinear.fastdict import FastDict
    z = np.load(DICTS / name / f"{cat}.npz", allow_pickle=True)
    grams = list(z["ngrams"])
    fd = FastDict(grams, np.stack([z["s"], z["a"]], 1).astype(np.float32), np.zeros(2, np.float32), mean=False)
    p, const = float(z["p"]), float(z["const"])
    _, _, ev = load(cat, 64)
    texts = list(ev.text)

    def score(t):
        o = fd.score(t)[0]
        den = np.maximum(o[:, 1], 1e-6) ** p
        return np.where(o[:, 1] > 0, const + o[:, 0] / den, const)
    s = score(texts)
    ref = z["eval_scores"]
    err = float(np.max(np.abs(s - ref)))
    score(texts[:200])
    ts = []
    for _ in range(3):
        t0 = time.time()
        score(texts)
        ts.append(time.time() - t0)
    mib = sum(len(t.encode()) for t in texts) / 2**20
    f = RES / name / f"{cat}.json"
    r = json.loads(f.read_text())
    r.update({"dict_entries": len(grams), "dict_max_abs_err": err, "speed_mib_s": mib / min(ts), "speed_eval_mib": mib})
    f.write_text(json.dumps(r, indent=1))
    print(f"{name} {cat}: {len(grams):,} entries, max |lookup - model| {err:.2e}, {mib / min(ts):.0f} MiB/s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
