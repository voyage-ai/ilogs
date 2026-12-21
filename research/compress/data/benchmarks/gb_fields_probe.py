"""GB-level field / preprocessing probe (report 01b Table 0b, header levers): which residual tokens of a GB archive fall in
typed fields (timestamps, UUIDs, hex, base64, numbers, paths, JSON keys, whitespace), and, with model bits from
gb_fields_score.py, how many LLM bits and simulated unzip rounds they take.

CPU part (no model): hoist + tokenize (the v17.4 tokenizer, Qwen3) + the GB copy parse (64 far / 192 near at 4K), then each
residual token is labelled by the class of the regex span holding its first character.
Run: .venv/bin/python data/benchmarks/gb_fields_probe.py SET [MB]   (texts cached by gb_fields_score.py or read here)
"""
import json, pickle, re, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
from ilogs.archive import gb as gb_archive
from ilogs.archive import hoist as hoist_mod  # noqa: E402

CACHE = Path("/data20/chandan.singh/runs/gbfields")
TOKJ = "/data20/chandan.singh/runs/lp03_ft/v24w_heal/merged/tokenizer.json"

# order matters: earlier classes win where spans overlap
from ilogs.archive.fields import TS_RE, HEX_RE  # noqa: E402

CLASSES = [  # ts and hex are exactly the fields ilogs/archive/fields.py extracts
    ("ts", TS_RE.pattern),
    ("hex", HEX_RE.pattern),
    ("b64", r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{24,}={0,2}(?![A-Za-z0-9+/_-])"),
    ("hex8", r"\b(?:0x)?[0-9a-fA-F]*\d[0-9a-fA-F]*[a-fA-F][0-9a-fA-F]*\b|\b[0-9a-fA-F]*[a-fA-F][0-9a-fA-F]*\d[0-9a-fA-F]*\b"),
    ("num", r"\d+(?:\.\d+)?"),
    ("path", r"(?:[A-Za-z]:)?(?:/[\w.@+-]+){2,}/?"),
    ("key", r'"[A-Za-z_][\w-]*":'),
    ("ws", r"(?:\\n|\\t|\n|\t| {2,})+"),
]
NAMES = [c for c, _ in CLASSES] + ["other"]


def load_texts(gset, mb=64):
    f = CACHE / f"{gset}_{mb}.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    import gb_header_probe as G
    x = [d.decode("utf-8", "replace") for d in G.docs(gset, int(mb * (1 << 20)))]
    CACHE.mkdir(parents=True, exist_ok=True); pickle.dump(x, open(f, "wb"))
    return x


def char_class(text):
    """uint8 [len(text)]: class index of each character (len(CLASSES) = other)."""
    lab = np.full(len(text), len(CLASSES), dtype=np.uint8)
    for k in range(len(CLASSES) - 1, -1, -1):  # later classes first, earlier ones overwrite
        for m in re.finditer(CLASSES[k][1], text):
            hexok = CLASSES[k][0] != "hex8" or m.end() - m.start() >= 8
            if hexok:
                lab[m.start():m.end()] = k
    return lab


def analyze(gset, mb=64):
    texts = load_texts(gset, mb)
    from transformers import AutoTokenizer
    from ilogs.engine.vllm_coder import VllmCoder
    tok = AutoTokenizer.from_pretrained(str(Path(TOKJ).parent))._tokenizer  # with the added tokens (<think>), as the coder
    t = time.time()
    H = [hoist_mod.hoist(x, 64)[0] for x in texts]
    ids, cls, counts = [], [], []
    for h in H:
        parts = VllmCoder._text_chunks(h, max(1, len(h) // (1 << 16)))
        lab = char_class(h)
        enc = tok.encode_batch(parts, add_special_tokens=False)
        base, n = 0, 0
        for p, e in zip(parts, enc):
            ids.extend(e.ids); n += len(e.ids)
            st = np.array([o[0] for o in e.offsets], dtype=np.int64) + base
            cls.append(lab[np.minimum(st, max(len(h) - 1, 0))])
            base += len(p)
        counts.append(n)
    G = np.asarray(ids, dtype=np.int32); C = np.concatenate(cls)
    keep, copies = gb_archive.parse(G, 4096, 64, 192)
    out = dict(set=gset, mb=mb, bytes=sum(len(x.encode()) for x in texts), tokens=int(len(G)), residual=int(keep.sum()),
               copies=int(len(copies)), prep_s=round(time.time() - t, 1), cls={})
    for k, nme in enumerate(NAMES):
        m = C == k
        out["cls"][nme] = dict(tok_pct=round(100 * m.mean(), 2), res_pct=round(100 * (m & keep).sum() / keep.sum(), 2))
    np.savez_compressed(CACHE / f"{gset}_{mb}_prep.npz", G=G, C=C, keep=keep, copies=copies, counts=np.asarray(counts))
    return out


if __name__ == "__main__":
    gset = sys.argv[1]; mb = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    print(json.dumps(analyze(gset, mb), indent=1))


def rounds(hit, seglens, depth=7):
    """simulated unzip slot-steps: per segment, a step commits a run of up to `depth` hits plus one more token."""
    n, steps, a = 0, 0, 0
    miss = ~hit
    for L in seglens.tolist():
        m = miss[a:a + L]
        # tokens committed per step: up to depth hits then the next token; count steps greedily
        idx = np.flatnonzero(m)
        prev = 0
        for i in idx.tolist() + [L]:
            run = i - prev  # hits before this miss (or the end)
            steps += run // (depth + 1) + (1 if i < L else (1 if run % (depth + 1) else 0))
            prev = i + 1
        a += L
    return steps


def class_bits(gset, mb=64):
    """per class: share of residual tokens, LLM bits and misses (bits >= 1) on the base archive."""
    P = np.load(CACHE / f"{gset}_{mb}_prep.npz")
    S = np.load(CACHE / f"score_{gset}_{mb}_base.npz")
    C, keep, bits = P["C"][P["keep"]], P["keep"], S["bits"]
    assert len(C) == len(bits), (len(C), len(bits))
    miss = bits >= 1
    out = {}
    for k, nme in enumerate(NAMES):
        m = C == k
        out[nme] = dict(res_pct=round(100 * m.mean(), 2), bits_pct=round(100 * bits[m].sum() / bits.sum(), 2),
                        miss_pct=round(100 * (m & miss).sum() / miss.sum(), 2), bits_per_tok=round(float(bits[m].mean()), 2) if m.any() else None)
    return out


def seglens_of(P, seg=4096):
    keep, counts = P["keep"], P["counts"]
    offs = np.concatenate([[0], np.cumsum(counts)])
    out = []
    for k in range(len(counts)):
        n = int(keep[offs[k]:offs[k + 1]].sum())
        out += [seg] * (n // seg) + ([n % seg] if n % seg else [])
    return np.asarray(out, dtype=np.int64)


def removal_gain(gset, mb=64, classes=("ts",)):
    """idealized: drop the residual tokens of these classes (placeholders free), keep every other token's hit flag; simulated
    slot-steps before and after, and the LLM bits on the removed tokens (KB)."""
    P = np.load(CACHE / f"{gset}_{mb}_prep.npz")
    S = np.load(CACHE / f"score_{gset}_{mb}_base.npz")
    C, bits = P["C"][P["keep"]], S["bits"]
    sl = seglens_of(P)
    assert sl.sum() == len(bits)
    hit = bits < 1
    r0 = rounds(hit, sl)
    rm = np.isin(C, [NAMES.index(c) for c in classes])
    sid = np.repeat(np.arange(len(sl)), sl)[~rm]
    sl2 = np.bincount(sid, minlength=len(sl)); sl2 = sl2[sl2 > 0]
    r1 = rounds(hit[~rm], sl2)
    return dict(classes=classes, tok_pct=round(100 * rm.mean(), 2), steps_pct=round(100 * (r0 - r1) / r0, 2),
                llm_kb=round(float(bits[rm].sum()) / 8000, 1), base_kb=round(float(bits.sum()) / 8000, 1))


def dedup_gain(gset, mb=64, m_far=32, m_near=96, hole_bits=44):
    """lower GB copy thresholds on the base archive's tokens: newly copied residual tokens, their LLM bits and hits, simulated
    slot-steps saved, and the net bytes (LLM bits saved - copy-list growth - hole_bits per new copy for splice damage)."""
    from ilogs.archive import dedup as dedup_mod
    P = np.load(CACHE / f"{gset}_{mb}_prep.npz")
    S = np.load(CACHE / f"score_{gset}_{mb}_base.npz")
    G, keep0, bits = P["G"], P["keep"], S["bits"]
    keep1, cp1 = gb_archive.parse(G, 4096, m_far, m_near)
    newc = keep0 & ~keep1  # residual before, copied now
    gone = newc[keep0]
    sl = seglens_of(P)
    hit = bits < 1
    r0 = rounds(hit, sl)
    sid = np.repeat(np.arange(len(sl)), sl)[~gone]
    sl2 = np.bincount(sid, minlength=len(sl)); sl2 = sl2[sl2 > 0]
    r1 = rounds(hit[~gone], sl2)
    cb0 = len(dedup_mod.encode_copies_cols(P["copies"])); cb1 = len(dedup_mod.encode_copies_cols(cp1))
    net = bits[gone].sum() / 8 - (cb1 - cb0) - hole_bits / 8 * (len(cp1) - len(P["copies"]))
    return dict(m_far=m_far, m_near=m_near, tok_pct=round(100 * gone.mean(), 2), steps_pct=round(100 * (r0 - r1) / r0, 2),
                new_copies=int(len(cp1) - len(P["copies"])), llm_kb=round(float(bits[gone].sum()) / 8000, 1),
                list_kb=round((cb1 - cb0) / 1000, 1), net_kb=round(float(net) / 1000, 1), base_kb=round(float(bits.sum()) / 8000, 1))


def variant_steps(gset, var, mb=64):
    """simulated slot-steps (hit = bits < 1, depth 7) of a scored variant against the base archive of the same set."""
    def steps(v):
        S = np.load(CACHE / f"score_{gset}_{mb}_{v}.npz")
        sl = S["seglens"] if "seglens" in S else seglens_of(np.load(CACHE / f"{gset}_{mb}_prep.npz"))
        return rounds(S["bits"] < 1, sl), len(S["bits"]), float(S["bits"].sum())
    r0, n0, b0 = steps("base"); r1, n1, b1 = steps(var)
    return dict(set=gset, variant=var, steps_pct=round(100 * (r1 - r0) / r0, 2), res_pct=round(100 * (n1 - n0) / n0, 2),
                llm_bits_pct=round(100 * (b1 - b0) / b0, 2))


def summary(out=ROOT / "data/benchmarks/results/gb_fields/summary.json"):
    """every scored variant against its base (latest score.jsonl line per set and variant): ratio change, residual tokens,
    LLM bits, simulated slot-steps, side bytes as a share of the archive."""
    rows = {}
    for line in open(ROOT / "data/benchmarks/results/gb_fields/score.jsonl"):
        r = json.loads(line); rows[(r["set"], r["variant"])] = r
    res = []
    for (s, v), r in sorted(rows.items()):
        b = rows.get((s, "base"))
        if v == "base" or b is None:
            continue
        d = variant_steps(s, v)
        res.append(dict(set=s, variant=v, ratio=round(r["ratio"], 4), base_ratio=round(b["ratio"], 4),
                        ratio_pct=round(100 * (r["ratio"] / b["ratio"] - 1), 2), side_pct_of_archive=round(100 * r["side_bytes"] / r["arch_bytes"], 2),
                        residual_pct=d["res_pct"], llm_bits_pct=d["llm_bits_pct"], steps_pct=d["steps_pct"],
                        copies=r["copies"], base_copies=b["copies"], job=r["job"]))
    json.dump(res, open(out, "w"), indent=1)
    return res
