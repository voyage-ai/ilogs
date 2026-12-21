"""Shared data for report 01 Sec. 2 (Tables 5-6, Fig. 3), read per dataset (data/benchmarks/datasets.py, sets SETS_10K): the CPU
timing results (data/benchmarks/results/timing/<set>.json) plus Qwen3-0.6B on one GPU from the vLLM coder
(results/vllm_zip/qwen3-0.6b_seg8192/<set>.json), merged per file as method GPU. A dataset is in Sec. 2 when its timing file
exists; drop or add a dataset in datasets.py without rerunning the others. EXTRA_SETS (datasets.EXTRA_SETS_10K, e.g. enwik8 with
classical and GPT-2 only) are loaded as well and shown as their own row group (XGROUPS), outside the means and Fig. 3."""
import json
from pathlib import Path

from datasets import DATASETS, EXTRA_SETS_10K, SETS_10K, paths, split

RES = Path("data/benchmarks/results")


def _jobs(ids):
    return ", ".join(sorted({str(i) for i in ids if i}))


SETS = [s for s in SETS_10K if (RES / "timing" / f"{s}.json").exists()]
EXTRA_SETS = [s for s in EXTRA_SETS_10K if (RES / "timing" / f"{s}.json").exists()]
TS = {s: json.loads((RES / "timing" / f"{s}.json").read_text()) for s in SETS + EXTRA_SETS}
ZS = {s: json.loads(p.read_text()) for s in SETS if (p := RES / "vllm_zip/qwen3-0.6b_seg8192" / f"{s}.json").exists()}
T = {"env": {**TS[SETS[0]]["env"], "slurm_job": _jobs(t["env"]["slurm_job"] for t in TS.values())}, "llm_load_s": TS[SETS[0]]["llm_load_s"],
     "rows": [r for s in SETS + EXTRA_SETS for r in TS[s]["rows"]]}
Z = {"config": next(iter(ZS.values()))["config"] if ZS else {"gpu": "&ndash;", "vllm": "&ndash;"}, "slurm_job": _jobs(z["slurm_job"] for z in ZS.values()) or None}
CLASSICAL = ["gzip -9", "xz -9e", "brotli -q11", "PPMd o32", "zstd -19 + dict", "paq8px -8L", "paq8px -8LT"]
CPU = ["GPT-2", "SmolLM2-135M", "Qwen3-0.6B"]
MATCH = ["GPT-2 + match", "SmolLM2-135M + match"]  # the token match model (match=True): report 01 Sec. 1.6 ablation, not in Sec. 2
GPU = "Qwen3-0.6B, GPU"
ILOGS = CPU + [GPU]
GROUPS = [(DATASETS[split(s)[0]][0], [p.name for p in paths(s)]) for s in SETS]
XGROUPS = [(DATASETS[split(s)[0]][0], [p.name for p in paths(s)]) for s in EXTRA_SETS]
# Table 5 shows each extra dataset as category rows (geometric means over the category's inputs), not one row per input
XCATS = {"enwik8": [("enwik8", [f"enwik8_{k}.xml" for k in range(8)])]}
XCAT_GROUPS = [(DATASETS[split(s)[0]][0], XCATS[split(s)[0]]) for s in EXTRA_SETS]
SHORT = {"Apache_2k.log": "Apache", "HDFS_2k.log": "HDFS", "Linux_2k.log": "Linux", "OpenSSH_2k.log": "OpenSSH",
         "swe_chat_claude_code.jsonl": "Claude Code", "swe_chat_codex.jsonl": "Codex",
         "pairlogs_opencode.jsonl": "OpenCode", "pairlogs_cursor.jsonl": "Cursor",
         **{f"enwik8_{k}.xml": f"slice {k}" for k in range(8)}}
NAME = {"loghub": "Loghub", "swe_chat": "SWE-chat", "pairlogs": "PairLogs", "enwik8": "enwik8"}
GROUP_SHORT = [NAME[split(s)[0]] for s in SETS]
NUM = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}


def rows():
    """{file: row} with every method's {bytes, zip_s, unzip_s, roundtrip}; GPU merged from the vLLM run."""
    gpu = {r["file"]: r for z in ZS.values() for r in z["files"]}
    out = {}
    for r in T["rows"]:
        r = dict(r)
        g = gpu.get(r["file"])
        if g and "error" not in g:
            r[GPU] = dict(bytes=g["zipped"], zip_s=g["zip_s"], unzip_s=g["unzip_s"], roundtrip=g["roundtrip"])
        out[r["file"]] = r
    return out


def files():
    return [f for _, fs in GROUPS for f in fs]


def n_inputs():
    return NUM.get(len(files()), str(len(files())))


# ---- time per MB / GB (report 01 Table 6, Fig. 3 use per GB) ----------------------------------------------------------------------------
# Each method's time for 1 MB is estimated as a fixed cost paid once plus a per-byte (classical) or per-row (ilogs) cost
# fitted on two input sizes measured in the same kind of job:
#   classical: per file, the 10 KB cut (results/timing/<set>-10k.json) and the whole sample file (results/timing_full/,
#     24 KB to 288 KB): t(n) = F + r n with F >= 0 (process start, paq8px -8LT's dictionary pre-training), so
#     t(1 MB) = F + r 1e6; F is paid once, never scaled up.
#   ilogs on CPU: the 10 KB cuts plus one 100 KB input per dataset (results/timing_long/). The coder's work is replayed
#     for the input's token count with its window / keep rebuild schedule (ilogs/cpu/prefill.py): zip runs every fed row
#     through a forward, rebuilt history included; unzip decodes the fed rows one at a time and prefills the rebuilt history.
#     A row at context length c costs a + b c (attention grows with c), fitted per dataset (non-negative least squares on
#     relative error). Unzip's rebuild prefills are priced with zip's (a, b) since they are the same batched forward.
#     t(1 MB) = model load (once) + the replayed cost for 1e6 bytes at the 100 KB input's tokens per byte.
#   ilogs on GPU: throughput of the longest vLLM run per dataset (Loghub whole files, chat sessions: 0.9 MB to 1.6 MB,
#     segments batched), scaled to 1 MB, plus engine load once.
MB, GB = 1_000_000, 1_000_000_000
WINDOW = {"GPT-2": 1024, "SmolLM2-135M": 8192, "Qwen3-0.6B": 40960}  # the codec default: the model's position limit
BASE = {"GPT-2 + match": "GPT-2", "SmolLM2-135M + match": "SmolLM2-135M"}


def schedule(n, window):
    """Fed rows of one input of n tokens: (new rows, sum of their contexts, rebuild rows, sum of rebuild contexts)."""
    keep = 3 * window // 4
    tri = lambda m: m * (m - 1) // 2  # noqa: E731  sum of contexts 0..m-1
    first = min(n, window)
    new, cnew, reb, creb = first, tri(first), 0, 0
    left = n - first
    while left > 0:
        k = min(left, window - (keep - 1))
        reb += keep - 1; creb += tri(keep - 1)
        new += k; cnew += k * (keep - 1) + tri(k)
        left -= k
    return new, cnew, reb, creb


def _nnls2(X, y):
    """min sum((X @ [a, b] - y) / y)^2 with a, b >= 0, for two columns."""
    w = [[x / t for x in row] for row, t in zip(X, y)]
    yw = [1.0] * len(y)
    def ls(cols):
        if len(cols) == 1:
            c = cols[0]
            num = sum(r[c] * v for r, v in zip(w, yw)); den = sum(r[c] ** 2 for r in w)
            out = [0.0, 0.0]; out[c] = max(num / den, 0.0); return out
        s00 = sum(r[0] ** 2 for r in w); s11 = sum(r[1] ** 2 for r in w); s01 = sum(r[0] * r[1] for r in w)
        t0 = sum(r[0] * v for r, v in zip(w, yw)); t1 = sum(r[1] * v for r, v in zip(w, yw))
        det = s00 * s11 - s01 ** 2
        return [(t0 * s11 - t1 * s01) / det, (t1 * s00 - t0 * s01) / det] if det > 0 else [-1, -1]
    ab = ls([0, 1])
    if min(ab) >= 0:
        return ab
    cands = [ls([0]), ls([1])]
    err = lambda p: sum(((p[0] * r[0] + p[1] * r[1]) - 1) ** 2 for r in w)  # noqa: E731
    return min(cands, key=err)


def _load_dir(sub):
    d = RES / sub
    return {p.stem: json.loads(p.read_text()) for p in sorted(d.glob("*.json")) if not p.stem.endswith(".partial")} if d.exists() else {}


LONG_OF = {"loghub": "loghub", "swe_chat_long": "swe_chat", "pairlogs_long": "pairlogs", "enwik8": "enwik8"}  # timing_long dataset -> Sec. 2 dataset
GPU_SETS = {"loghub": "loghub-full", "swe_chat": "swe_chat-sessions", "pairlogs": "pairlogs-sessions"}  # vLLM runs of ~1 MB


def _dataset_of(set_id, mapping=None):
    """Sec. 2 dataset of a result's set id, matched exactly (datasets.split); None for other sets (e.g. *_min ablations)."""
    try:
        ds = split(set_id)[0]
    except (ValueError, KeyError):
        return None
    return (mapping or {d: d for d in ("loghub", "swe_chat", "pairlogs", "enwik8")}).get(ds)


def per_size(nbytes=MB):
    """{(dataset, method): {"zip": s, "unzip": s, "fixed": s, "how": str}} for an input of nbytes, each 10k set in Sec. 2."""
    full, long = _load_dir("timing_full"), _load_dir("timing_long")
    out = {}
    for s in SETS + EXTRA_SETS:
        ds = _dataset_of(s)
        rows10 = TS[s]["rows"]
        fullrows = {r["file"]: r for k, t in full.items() if _dataset_of(k) == ds for r in t["rows"]}
        for m in CLASSICAL:
            ests = {"zip": [], "unzip": [], "fixed": []}
            for r in rows10:
                if not r.get(m):
                    continue
                g = fullrows.get(r["file"], {})
                for k in ("zip", "unzip"):
                    t1, n1 = r[m][f"{k}_s"], r["bytes"]
                    if g.get(m) and g["bytes"] > n1:
                        t2, n2 = g[m][f"{k}_s"], g["bytes"]
                        rate = max((t2 - t1) / (n2 - n1), 0.0); F = t1 - rate * n1
                        if F < 0:
                            F, rate = 0.0, t2 / n2
                    else:  # no second size yet: no fixed cost separated (upper bound)
                        F, rate = 0.0, t1 / n1
                    ests[k].append(F + rate * nbytes)
                    if k == "zip":
                        ests["fixed"].append(F)
            if ests["zip"]:
                out[(ds, m)] = {k: sum(v) / len(v) for k, v in ests.items()} | {"how": "two sizes" if fullrows else "10 KB only"}
        lrows = [r for k, t in long.items() if _dataset_of(k, LONG_OF) == ds for r in t["rows"]]
        lload = next((t["llm_load_s"] for k, t in long.items() if _dataset_of(k, LONG_OF) == ds), {})
        for m in CPU + MATCH:
            W = WINDOW[BASE.get(m, m)]
            pts = [(r[m]["tokens"], r[m]["zip_s"], r[m]["unzip_s"], r["bytes"]) for r in rows10 + lrows if r.get(m)]
            if not pts:
                continue
            fz = [schedule(n, W) for n, *_ in pts]
            az, bz = _nnls2([[f[0] + f[2], f[1] + f[3]] for f in fz], [p[1] for p in pts])
            ures = [p[2] - (az * (f[2]) + bz * f[3]) for p, f in zip(pts, fz)]
            au, bu = _nnls2([[f[0], f[1]] for f in fz], [max(u, 1e-9) for u in ures])
            ref = max(pts, key=lambda p: p[3])  # tokens per byte of the longest input
            n = round(ref[0] / ref[3] * nbytes)
            new, cnew, reb, creb = schedule(n, W)
            L = lload or T["llm_load_s"]
            load = max(L.get(m) or 0.0, L.get(BASE.get(m, m)) or 0.0)  # the cold load (a "+ match" run reuses cached weights)
            out[(ds, m)] = {"zip": load + az * (new + reb) + bz * (cnew + creb),
                            "unzip": load + au * new + bu * cnew + az * reb + bz * creb,
                            "fixed": load, "tokens": n, "fit": (az, bz, au, bu),
                            "how": "10 KB + 100 KB" if lrows else "10 KB only"}
        gz = _load_dir("vllm_zip/qwen3-0.6b_seg8192")
        big = gz.get(GPU_SETS.get(ds)) or gz.get(s)  # the ~1 MB run; the 10 KB run (latency bound) only until it exists
        if big:
            b = big["batch"]
            out[(ds, GPU)] = {"zip": big["load_s"] + b["zip_s"] * nbytes / b["bytes"], "unzip": big["load_s"] + b["unzip_s"] * nbytes / b["bytes"],
                              "fixed": big["load_s"], "how": f"{big['data']} ({b['bytes'] / MB:.2f} MB)"}
    return out


def per_mb():
    return per_size(MB)


def per_gb():
    """Time per GB (report 01 Table 6, Fig. 3): the same estimate for 1e9 bytes (fixed cost still paid once)."""
    return per_size(GB)
