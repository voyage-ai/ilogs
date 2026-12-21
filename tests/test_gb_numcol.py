"""CPU round trips of the numeric-column side stream (ilogs/archive/numcol.py, gb_xforms kind "ncol") and the dec10 hex literals
(ilogs/archive/fields.py), alone and through the
gb_fields side blob with the batch restore and the streaming Restorer. Run: .venv/bin/python tests/test_gb_numcol.py [SET ...]"""
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ilogs.archive import fields as gb_fields
from ilogs.archive import numcol as gb_numcol
from ilogs.archive import hoist  # noqa: E402


def synth(seed=0, n=3000):
    rnd = random.Random(seed)
    lines = []
    for i in range(n):
        v = rnd.random() * 10 ** rnd.randint(0, 6)
        w = -rnd.random() * 100
        r = rnd.choice([repr(v), repr(w), f"{v:.17f}", "0.12345678901234567", "1" * 20 + ".1234567", "a1.2345678901234567",
                        "1.2345678901234567.5", "-x", "٣.١٢٣٤٥٦٧٨٩٠١٢٣٤٥", "1.234567890123456e-05", "+1.234567890123456789"])
        lines.append(f"{i},{r},{repr(v)}{rnd.choice([',', ' ', '', 'x', '.', ')'])}{repr(w)}")
    return ["\n".join(lines[:n // 2]), repr(1 / 3) + "\n" + "\n".join(lines[n // 2:]), "", "no numbers here"]


def check(texts, kinds=("auto", "lnum2", "ncol")):
    t2, side = gb_fields.extract(texts, kinds)
    assert gb_fields.restore(t2, side) == texts
    r = gb_fields.Restorer(side)
    assert [r.one(x) for x in t2] == texts
    o, raw = gb_numcol.extract(texts)
    assert (gb_numcol.restore(o, raw) if raw else o) == texts
    return sum(map(len, texts)) - sum(map(len, t2)), len(side)


if __name__ == "__main__":
    gb_numcol.MIN_COUNT = 8
    print("synthetic", check(synth()), check(synth() + ["x " + "1234567890" * 3 + " " + "0123456789" * 2 + " deadbeef" * 3], ("auto", "lnum2", "ncol", "dec10")))
    gb_numcol.MIN_COUNT = 256
    sys.path.insert(0, str(ROOT / "research" / "compress" / "data" / "benchmarks"))  # the research sets
    from gb_fields_probe import load_texts
    for s in sys.argv[1:]:
        t = [hoist.hoist(x, 64)[0] for x in load_texts(s, 64)]
        print(s, "ncol", check(t), "ncol+dec10", check(t, ("auto", "lnum2", "ncol", "dec10")), "dec10", check(t, ("auto", "lnum2", "dec10")),
              "base", check(t, ("auto", "lnum2")))
    print("ok")
