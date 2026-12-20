"""Summarize the Aug-Linear improvement rounds: per variant (and encoder tag), mean over categories of eval AUROC / AUPRC,
calibration AUROC, and AUROC on unseen-source rows, next to the capped baselines (results/safety_cap64).
Usage: python -m sc.augx_summary [--per-cat]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"
CATS = ["cyber", "phishing_scams", "jailbreak", "toxicity", "psych_safety", "high_stakes_advice", "prompt_injection", "pii",
        "sexual_minors"]


def main(per_cat=False):
    rows = []
    for m in ("tfidf", "fasttext", "luxical-two", "auglinear-0.6b-full"):
        rs = {c: json.loads((ROOT / "safety_cap64" / m / f"{c}.json").read_text()) for c in CATS
              if (ROOT / "safety_cap64" / m / f"{c}.json").exists()}
        rows.append((f"[base] {m}", {c: (r["auroc"], r["auprc"], None, None) for c, r in rs.items()}))
    for d in sorted((ROOT / "safety_augx").glob("*")):
        rs = {}
        for c in CATS:
            f = d / f"{c}.json"
            if f.exists():
                r = json.loads(f.read_text())
                u = r.get("eval_unseen") or {}
                rs[c] = (r["eval"]["auroc"], r["eval"]["auprc"], r["cal_auroc"], u.get("auroc"))
        rows.append((d.name, rs))
    print(f"{'variant':32s} {'n':>2s} {'AUROC':>6s} {'AUPRC':>6s} {'cal':>6s} {'unseen':>6s}" + ("  " + " ".join(c[:6] for c in CATS) if per_cat else ""))
    for name, rs in rows:
        if not rs:
            continue
        mean = lambda i: (sum(v[i] for v in rs.values() if v[i] is not None) / max(1, sum(v[i] is not None for v in rs.values())))
        line = f"{name:32s} {len(rs):2d} {100 * mean(0):6.1f} {100 * mean(1):6.1f} " + \
               (f"{100 * mean(2):6.1f}" if any(v[2] for v in rs.values()) else "     -") + " " + \
               (f"{100 * mean(3):6.1f}" if any(v[3] for v in rs.values()) else "     -")
        if per_cat:
            line += "  " + " ".join(f"{100 * rs[c][0]:6.1f}" if c in rs else "     -" for c in CATS)
        print(line)


if __name__ == "__main__":
    main("--per-cat" in sys.argv)
