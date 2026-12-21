"""Preprocessing round 4 (2026-12-12): CPU estimate of a numeric-field side stream on a pre_score.py capture of v19.
Every number literal (NUM_RE: optional sign, digits, optional fraction, not part of a word, version or IP) is a candidate.
Per number: model bits, events and simulated steps of the residual events whose first token ends inside it (copied tokens
are free and stay free), and an ideal adaptive side-coder cost under a column context (key = the up to 6 bytes before the
number with digit runs folded to '#', plus the number's index in its line): an op symbol per key (repeat of the key's last
value / new), then the shape (sign, integer and fraction digit counts) per key, then the digits either as a delta from the
key's last value (bucket + raw bits) or as literal digits (log2 10 each), whichever is cheaper (+1 bit). A removed number
leaves one placeholder event: a hit (0.3 bits, 1/8 step) when the key's previous number was removed too, else a miss (3 bits).
Rules compared: every number; floats with >= F fraction digits; numbers of >= D digits; per-key gates that need no model.
Run: .venv/bin/python data/benchmarks/pre_numest.py SET [SET ...]  -> data/benchmarks/results/pre/numest_<SET>.json
"""
import collections, json, math, re, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import pre_profile as PP  # noqa: E402

NUM_RE = re.compile(rb"(?<![\w.\-+])-?\d+(?:\.\d+)?(?![\w.])")
CTX_RE = re.compile(rb"\d+")
L10 = math.log2(10)


def ac(cnt, tot, nsym):  # adaptive (KT-like) cost of a symbol seen cnt times out of tot, nsym possible symbols
    return -math.log2((cnt + 0.5) / (tot + 0.5 * nsym))


def spans(x):
    """per number: (byte start, end, text, key, bits, events, steps)"""
    cum, bits, ft = x["cum"], x["bits"], x["first_tok"]
    elast = cum[ft + 1] - 1  # last byte of each event's first token
    hit = bits < 1
    cost = np.where(hit, 1 / 8, 1.0)
    cb = np.concatenate([[0.0], np.cumsum(bits)]); cc = np.concatenate([[0.0], np.cumsum(cost)])
    out = []
    off = 0
    for buf in x["bufs"]:
        for line_start, line in _lines(buf):
            k = 0
            for m in NUM_RE.finditer(line):
                a, b = off + line_start + m.start(), off + line_start + m.end()
                ctx = CTX_RE.sub(b"#", line[max(0, m.start() - 12):m.start()])[-6:]
                key = ctx + bytes([min(k, 63)])
                i0, i1 = np.searchsorted(elast, a), np.searchsorted(elast, b)
                out.append((a, b, m.group(), key, cb[i1] - cb[i0], int(i1 - i0), cc[i1] - cc[i0]))
                k += 1
        off += len(buf)
    return out


def _lines(buf):
    p = 0
    for line in buf.split(b"\n"):
        yield p, line
        p += len(line) + 1


def shape(s):
    neg = s.startswith(b"-")
    s = s[1:] if neg else s
    ip, _, fp = s.partition(b".")
    return (neg, len(ip), len(fp) if b"." in s else -1), ip, fp


def side_costs(sp, take):
    """ideal side bits per taken number (np array), sequential over the archive in order."""
    last, ops, shp, buck = {}, collections.defaultdict(lambda: [0, 0]), collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    shtot = collections.Counter()
    bits = np.zeros(len(sp))
    for i, (a, b, s, key, *_r) in enumerate(sp):
        if not take[i]:
            continue
        o = ops[key]
        rep = last.get(key) == s
        c = ac(o[0] if rep else o[1], o[0] + o[1], 2)
        o[0 if rep else 1] += 1
        if not rep:
            sh, ip, fp = shape(s)
            c += ac(shp[key][sh], shtot[key], 32); shp[key][sh] += 1; shtot[key] += 1
            nd = len(ip) + max(len(fp), 0)
            lit = L10 * nd - (L10 - math.log2(9) if len(ip) > 1 else 0)
            dl = math.inf
            pv = last.get(key)
            if pv is not None:
                psh, pip, pfp = shape(pv)
                if psh[2] == sh[2]:
                    v = int(ip + (fp if fp else b"")) * (-1 if sh[0] else 1)
                    w = int(pip + (pfp if pfp else b"")) * (-1 if psh[0] else 1)
                    d = v - w
                    bl = abs(d).bit_length()
                    bk = buck[key]
                    dl = ac(bk[bl], sum(bk.values()), 64) + max(bl - 1, 0) + (1 if d else 0)
                    bk[bl] += 1
            c += min(lit, dl) + 1
        bits[i] = c
        last[key] = s
    return bits


def evaluate(sp, take, tag):
    mb = np.array([r[4] for r in sp]); me = np.array([r[5] for r in sp]); ms = np.array([r[6] for r in sp])
    sb = side_costs(sp, take)
    keys = [r[3] for r in sp]
    prev_taken, ph_bits, ph_steps = {}, 0.0, 0.0
    for i, k in enumerate(keys):
        if take[i]:
            h = prev_taken.get(k, False)
            ph_bits += 0.3 if h else 3.0; ph_steps += 1 / 8 if h else 1.0
        prev_taken[k] = bool(take[i])
    t = np.asarray(take, bool)
    return dict(rule=tag, numbers=int(t.sum()), model_bits=float(mb[t].sum()), side_bits=float(sb.sum()), ph_bits=ph_bits,
                events_removed=int(me[t].sum()), ph_events=int(t.sum()), steps_removed=float(ms[t].sum()), ph_steps=ph_steps)


def run(gset):
    x = PP.load(gset, 64, "base", PP.D)
    sp = spans(x)
    tot_bits, tot_ev = float(x["bits"].sum()), len(x["bits"])
    cost = np.where(x["bits"] < 1, 1 / 8, 1.0); tot_steps = float(cost.sum())
    arch_bits = None
    for line in open(ROOT / "data/benchmarks/results/pre/score.jsonl"):
        r = json.loads(line)
        if r["set"] == gset and r["variant"] == "base" and r.get("version") == "ilogs-gpu-v19":
            arch_bits = 8 * r["arch_bytes"]
    sh = [shape(r[2]) for r in sp]
    nd = np.array([s[0][1] + max(s[0][2], 0) for s in sh]); fr = np.array([s[0][2] for s in sh])
    rules = [("all", np.ones(len(sp), bool))]
    for F in (3, 4, 6, 8):
        rules.append((f"frac>={F}", fr >= F))
    for D in (4, 6, 8, 10):
        rules.append((f"digits>={D}", nd >= D))
    # per-key gate (no model): a key qualifies when it has >= 64 numbers whose mean digit count is >= D after repeats
    keys = [r[3] for r in sp]
    kd = collections.defaultdict(list)
    for k, n in zip(keys, nd):
        kd[k].append(n)
    for D in (4, 6, 8):
        good = {k for k, v in kd.items() if len(v) >= 64 and np.mean(v) >= D}
        rules.append((f"key:mean_digits>={D}", np.array([k in good for k in keys])))
    out = dict(set=gset, numbers=len(sp), total_bits=tot_bits, arch_bits=arch_bits, total_events=tot_ev, total_steps=tot_steps, rules=[])
    for tag, take in rules:
        r = evaluate(sp, take, tag)
        r["ratio_pct"] = round(100 * (arch_bits / (arch_bits - r["model_bits"] + r["side_bits"] + r["ph_bits"]) - 1), 2) if arch_bits else None
        r["events_pct"] = round(-100 * (r["events_removed"] - r["ph_events"]) / tot_ev, 2)
        r["steps_pct"] = round(-100 * (r["steps_removed"] - r["ph_steps"]) / tot_steps, 2)
        out["rules"].append(r)
        print(f"{gset:15s} {tag:22s} n={r['numbers']:8d} model {r['model_bits']/8e3:8.0f} KB side {r['side_bits']/8e3:8.0f} KB ph {r['ph_bits']/8e3:6.0f} KB  ratio {r['ratio_pct']:+6.2f}%  events {r['events_pct']:+6.2f}%  steps {r['steps_pct']:+6.2f}%", flush=True)
    json.dump(out, open(ROOT / f"data/benchmarks/results/pre/numest_{gset}.json", "w"), indent=1)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run(s)
