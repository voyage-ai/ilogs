"""Small deterministic raw-text and direct literal oracles covering archive cutoffs."""

from pathlib import Path
import os, sys, json, tempfile, random, subprocess, struct

engine = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(engine / "ilogs_search/builders"), str(engine / "ilogs_search"), str(engine)]
import add
from search import Search


def run(path):
    inp = path / "events.jsonl"
    rng = random.Random(342)
    long = ["alpha", "gamma", "12345", "lambda", "repeat", "word", "ERROR", "path", "on device", "ALPHA a b", "log."]
    lengths = [
        1,
        2,
        3,
        4,
        15,
        31,
        32,
        33,
        47,
        48,
        49,
        64,
        127,
        128,
        129,
        255,
        256,
        257,
        511,
        512,
        513,
        1023,
        1024,
        1025,
        2047,
        2048,
        2049,
        4095,
        4096,
        4097,
        8191,
        8192,
        8193,
        16383,
        16384,
        16385,
        32767,
        32768,
        32769,
        65535,
        65536,
        65537,
    ]
    events = []
    corpus = [" ".join(rng.choice(long) for _ in range(n // 3 + 2))[: n - 1] for n in lengths]
    for i in range(2200):
        x = rng.choice(corpus) if i % 3 == 0 else " ".join(rng.choice(long) for _ in range(rng.randint(9, 58)))
        if i % 31 == 0:
            x += " Å中é ▩\n"
        if i % 19 == 0:
            x += "\tafter end"
        events.append(x)
    for z in (31, 32, 33, 255, 256, 257):
        for j in range(z):
            events.append("fine boundary%d end%d" % (z, j % 7))
    for i in range(500):
        prefix = "LONG_PREFIX %d " % (i % 5) + "sample " * 40
        suffix = "end of template " * 9
        events.append(prefix + str(i) + suffix)
        if i % 11 == 0:
            events.append(events[-1])
    events += [corpus[27], corpus[-4], corpus[-1], corpus[-1], corpus[0]]
    with inp.open("w") as f:
        for i, x in enumerate(events):
            print(json.dumps(dict(text=x, source=["local", "remote"][i % 2])), file=f)
    indexes = []
    for v in ("base", "pack"):
        dst = path / v
        os.environ.pop("ILOGS_EVENT_ARCHIVE", None)
        if v == "pack":
            os.environ.update(ILOGS_EVENT_ARCHIVE="1")
        add.build([str(inp)], str(dst), 8, several=True)
        subprocess.run([engine / "ilogs_search/build/ilogs_check", dst, "8"], check=True, capture_output=True)
        indexes.append(dst)
    raw = (indexes[0] / "text.bin").read_bytes()
    from archived import raw_input

    with raw_input(str(indexes[1])) as unpacked:
        assert (Path(unpacked) / "text.bin").read_bytes() == raw
    print("offline restore ok", len(raw), flush=True)
    binary = engine / "ilogs_search/build/ilogs_ztext"
    for args in (["unpack", indexes[1], inp], [indexes[1], "1", "1024", "0", "2", "text"]):
        p = subprocess.run([binary, *args], capture_output=True)
        assert p.returncode != 0
    probe = path / "tiny.jsonl"
    with probe.open("w") as f:
        for i in range(2800):
            print(json.dumps(dict(text="word_%07d" % i)), file=f)
    add.build([str(probe)], str(path / "fallback"), 8, several=True)
    raw_file = path / "fallback" / "text.bin"
    assert raw_file.exists() and not raw_file.is_symlink() and not list((path / "fallback").glob("packed.*"))
    subprocess.run([engine / "ilogs_search/build/ilogs_check", path / "fallback", "4"], check=True, capture_output=True)
    print("incompressible fallback ok", flush=True)
    # Search the engine-normalized text. Parsing of escaped JSON and empty
    # records belongs to the importer and is intentionally not re-specified.
    docs = raw.split(b"\xff")[1:]
    eix = (indexes[1] / "text.eix").read_bytes()
    assert len(eix) == 40 + 8 * len(docs)
    _, n, m, size, total = struct.unpack_from("<5Q", eix)
    assert n == len(raw) and m == len(docs)
    entries = struct.unpack_from("<%dQ" % m, eix, 40)
    comp = sum(bool(k >> 40) for k in entries)
    aliases = m - len(set(entries))
    assert comp and aliases
    probes = set()
    for z in (31, 32, 33, 255, 256, 257):
        probes.add(("boundary%d " % z).encode())
    for e in rng.sample(docs, 220):
        if not e:
            continue
        for length in (4, 8, 16, 31, 32, 33, 47, 48, 63, 128, 511, 1024):
            if len(e) < length:
                continue
            start = rng.randint(0, len(e) - length)
            x = e[start : start + length]
            if all(c in range(32, 127) for c in x):
                probes.add(x)
                probes.add(x[:-1] + b"~")
    expected = {q: [i for i, b in enumerate(docs) if q in b] for q in probes}
    ident = None
    reads = [(rng.randrange(len(raw)), rng.choice(lengths)) for _ in range(1900)]
    for ram in (True, False):
        for dst in indexes:
            s = Search(str(dst), ram=ram, threads=1)
            ref = (s.ix.contents, s.ix.copy_marks)
            if ident is None:
                ident = ref
            assert ref == ident
            assert s.ix.text_slice(0, 0, len(raw)) == raw
            for a, k in reads:
                k = min(k, len(raw) - a)
                assert s.ix.text_slice(0, a, k) == raw[a : a + k]
            for q, docs0 in expected.items():
                ans = s.raw(text=q, count=True, limit=10)
                assert int(ans["events"]) == len(docs0), (dst.name, ram, len(q), len(docs0), ans["events"])
                assert list(map(int, ans["top"])) == docs0[::-1][:10]
            print(
                dst.name,
                ram,
                "raw",
                len(raw),
                "stored",
                len(eix) + size,
                "compressed",
                comp,
                "aliases",
                aliases,
                "slices",
                len(reads),
                "queries",
                len(expected),
                flush=True,
            )
            del s


with tempfile.TemporaryDirectory() as temp:
    run(Path(temp))
