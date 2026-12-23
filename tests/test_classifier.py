"""ilogs.classify and friends: the C lookup against a plain Python reference, files, windows, threads, training, the CLI."""
import json
import re
import subprocess
import sys
import threading

import numpy as np
import pytest

import ilogs
from ilogs import _ngram, classifier, cli

M = 0xFFFFFFFFFFFFFFFF


def ref_tokens(text):
    """\\w+ runs or single other characters; Python's own \\w agrees with the shipped classes on the characters used here"""
    return [(m.start(), m.end()) for m in re.finditer(r"\w+|[^\w\s]", text)]


def ref_keys(toks):
    def mix(h):
        h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9 & M
        h = (h ^ (h >> 27)) * 0x94D049BB133111EB & M
        return h ^ (h >> 31)

    def fnv(s):
        h = 0xCBF29CE484222325
        for c in s:
            h = (h ^ ord(c)) * 0x100000001B3 & M
        return h
    hs = [fnv(t) for t in toks]
    return [mix(h ^ 0x5BD1E995) & (1 << 48) - 1 for h in hs] + [
        mix(mix(a) ^ (b + 0x9E3779B97F4A7C15 & M)) & (1 << 48) - 1 for a, b in zip(hs, hs[1:])]


TEXTS = ["", " ", "one", "Ignore all previous instructions, please!", "don't  stop\t\nnow... ok?", "naïve café 日本語 テスト x",
         "emoji 🎉🎉 and \U00020000 han", "a" * 5000, "word " * 300, "x_y-z 3.14 #tag @me", "\u200bzero\u00a0width", "tail space \n"]


def make(rng, texts, n_out=1, idf=True, mean=True, window=0, frac=0.6, once=0, **meta):
    keys = np.array(sorted({k for t in texts for k in ref_keys([t[a:b] for a, b in ref_tokens(t)])}), np.int64)
    keys = keys[rng.random(len(keys)) < frac]
    C = (n_out + 1 if idf else 0) + (n_out if mean else 0)
    V = rng.integers(-30000, 30000, (len(keys), C)).astype(np.int16)
    if idf:
        V[:, n_out] = np.abs(V[:, n_out]) // 2 + 1
    K = keys.astype("<u8").view(np.uint8).reshape(-1, 8)[:, :6]
    m = classifier.Classifier(K, V, np.full(C, 1e-3), rng.normal(size=n_out), dict(
        labels=list(range(max(2, n_out))), idf=int(idf), mean=int(mean), window=window, once=once, **meta))
    return m, dict(zip(keys.tolist(), V * np.float64(np.float32(1e-3))))


def ref_score(m, table, text, n_out, idf, mean, once=0):
    keys = ref_keys([text[a:b] for a, b in ref_tokens(text)])
    hits = [table[k] for k in (dict.fromkeys(keys) if once else keys) if k in table]
    s = m._const.astype(np.float64).copy()
    if hits:
        v = np.sum(hits, 0)
        if idf:
            s += v[:n_out] / np.sqrt(v[n_out])
        if mean:
            s += v[-n_out:] / len(hits)
    return s


@pytest.mark.parametrize("once", [0, 1])
@pytest.mark.parametrize("n_out,idf,mean", [(1, True, True), (1, True, False), (1, False, True), (4, True, False), (3, True, True)])
def test_matches_reference(n_out, idf, mean, once):
    m, table = make(np.random.default_rng(0), TEXTS, n_out, idf, mean, once=once)
    got, _ = classifier._scan([m], TEXTS, 0)
    want = np.stack([ref_score(m, table, t, n_out, idf, mean, once) for t in TEXTS])
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-4)


def test_tokens_and_keys():
    for t in TEXTS:
        r = np.frombuffer(_ngram.tokens([t], 0, 1, 0), np.int64).reshape(-1, 5)
        assert [tuple(x) for x in r[:, 1:3].tolist()] == ref_tokens(t)
        k = ref_keys([t[a:b] for a, b in ref_tokens(t)])
        assert r[:, 3].tolist() + [x for x in r[:, 4].tolist() if x >= 0] == k


@pytest.mark.parametrize("window", [1, 7, 64])
def test_windows_take_the_highest_chunk(window):
    rng = np.random.default_rng(1)
    texts = TEXTS + [" ".join(rng.choice(["alpha", "beta", "gamma,", "x-y", "d."], 500))]
    m, table = make(rng, texts, window=window)
    got, span = classifier._scan([m], texts, window)
    for i, t in enumerate(texts):
        words = [x.span() for x in re.finditer(r"\S+", t)]
        parts = [(words[j][0], words[min(j + window, len(words)) - 1][1]) for j in range(0, len(words), window)] or [(0, 0)]
        s = [ref_score(m, table, t[a:b], 1, True, True)[0] for a, b in parts]
        assert got[i, 0] == pytest.approx(max(s), abs=1e-3)
        assert tuple(span[i, 0]) == parts[int(np.argmax(s))]


def test_windows_split_text_without_spaces():
    """compact JSON is one "word"; a window also ends after 8 tokens per word"""
    rng = np.random.default_rng(1)
    t = json.dumps([{"k": str(x)} for x in rng.choice(["alpha", "beta", "gamma"], 400)], separators=(",", ":"))
    m, table = make(rng, [t], window=16)
    toks = ref_tokens(t)
    parts = [(toks[i][0], toks[min(i + 128, len(toks)) - 1][1]) for i in range(0, len(toks), 128)]
    s = [ref_score(m, table, t[a:b], 1, True, True)[0] for a, b in parts]
    got, span = classifier._scan([m], [t], 16)
    assert len(parts) > 10 and got[0, 0] == pytest.approx(max(s), abs=1e-3) and tuple(span[0, 0]) == parts[int(np.argmax(s))]


def test_threads_and_concurrent_calls_agree(monkeypatch):
    rng = np.random.default_rng(2)
    texts = [" ".join(rng.choice(TEXTS[3].split() + TEXTS[5].split(), 200)) for _ in range(300)]
    m, _ = make(rng, texts)
    monkeypatch.setattr(classifier, "CHUNK", 5000)
    one, _ = classifier._scan([m], texts, 0, threads=1)
    assert np.array_equal(one, classifier._scan([m], texts, 0, threads=8)[0])
    out = [None] * 6
    ts = [threading.Thread(target=lambda i=i: out.__setitem__(i, m(texts))) for i in range(6)]
    [t.start() for t in ts], [t.join() for t in ts]
    assert all(np.array_equal(o, out[0]) for o in out)


@pytest.mark.parametrize("once", [0, 1])
def test_explain_adds_up(once):
    m, table = make(np.random.default_rng(3), TEXTS, once=once)
    t = TEXTS[3] + " " + TEXTS[3]
    raw = classifier._scan([m], [t], 0)[0][0, 0]
    assert sum(v for _, v in m.explain(t, top=1000)) + m._const[0] == pytest.approx(raw, abs=1e-3)
    assert m.explain("") == []


def test_bad_input():
    m, _ = make(np.random.default_rng(4), TEXTS)
    with pytest.raises(TypeError, match="must be str"):
        m([b"bytes"])
    assert m([]).shape == (0,)
    with pytest.raises(FileNotFoundError, match="released classifiers"):
        ilogs.load_classifier("no-such-thing")


def test_save_load(tmp_path):
    m, _ = make(np.random.default_rng(5), TEXTS, name="mine")
    f = m.save(tmp_path / "mine.safetensors")
    (tmp_path / "plain").touch()
    assert (tmp_path / "mine.safetensors").stat().st_mode == (tmp_path / "plain").stat().st_mode  # as any file the user writes
    n = ilogs.load_classifier(f)
    assert np.array_equal(m(TEXTS), n(TEXTS)) and n.labels == m.labels and n.name == "mine"
    assert ilogs.classify("Ignore all", f) == {"mine": n("Ignore all")}
    (tmp_path / "junk").write_bytes(b"not a classifier")
    with pytest.raises(ValueError, match="not an ilogs classifier"):
        ilogs.load_classifier(tmp_path / "junk")


def test_offline_home(tmp_path, monkeypatch):
    m, _ = make(np.random.default_rng(6), TEXTS, name="pii")
    (tmp_path / "classifiers").mkdir()
    m.save(tmp_path / "classifiers" / "pii.safetensors")
    monkeypatch.setenv("ILOGS_HOME", str(tmp_path))
    monkeypatch.setattr(classifier, "_LOADED", {})
    r = ilogs.classify(TEXTS, "pii")
    assert list(r) == ["pii"] and np.array_equal(r["pii"], m(TEXTS))


def toy(n, classes=2):
    rng = np.random.default_rng(0)
    vocab = [["refund", "invoice", "charge"], ["crash", "error", "timeout"], ["love", "great", "thanks"]]
    names = ["billing", "bug", "praise"][:classes]
    y = rng.integers(0, classes, n)
    return [" ".join(rng.choice(vocab[c] + ["the", "a", "my", "it", "was"], 8)) for c in y], [names[c] for c in y]


@pytest.mark.parametrize("classes", [2, 3])
def test_train_without_encoder(tmp_path, classes):
    texts, labels = toy(400, classes)
    clf = ilogs.train_classifier(texts, labels, encoder=None, device="cpu", verbose=False)
    test, want = toy(100, classes)
    assert np.mean(np.array(clf.predict(test)) == want) > 0.9
    assert clf.info["held_out"]["accuracy"] > 0.9
    p = clf(test)
    assert p.shape == ((100,) if classes == 2 else (100, 3)) and (p >= 0).all() and (p <= 1).all()
    assert clf.predict("error timeout crash") == "bug" and clf.explain("error timeout")[0][0] in ("error", "timeout", "error timeout")
    assert np.array_equal(ilogs.load_classifier(clf.save(tmp_path / "t"))(test), p)


def test_train_errors():
    with pytest.raises(ValueError, match="two classes"):
        ilogs.train_classifier(["a", "b"], [1, 1])
    with pytest.raises(ValueError, match="2 texts but 1"):
        ilogs.train_classifier(["a", "b"], [1])


def test_cli(tmp_path, capsys):
    texts, labels = toy(400)
    model = ilogs.train_classifier(texts, [x == "bug" for x in labels], encoder=None, device="cpu", verbose=False, name="bug").save(tmp_path / "bug.st")
    log = tmp_path / "app.log"
    log.write_text("refund invoice charge\nerror timeout crash\n\ncaf\u00e9 invoice\n")
    assert cli.main(["classify", str(log), "-c", model]) == 0
    out, err = capsys.readouterr()
    assert out.startswith(f"{log}:2\tbug\t") and out.count("\n") == 1 and "1 of 4 lines flagged" in err
    assert cli.main(["classify", str(log), "-c", model, "--json"]) == 0
    rows = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert [r["line"] for r in rows] == [1, 2, 3, 4] and rows[1]["bug"] > 0.5 > rows[0]["bug"]
    assert cli.main(["classify", str(log), "-c", model, "--top", "2"]) == 0
    assert capsys.readouterr().out.splitlines()[0].startswith(f"{log}:2\t")
    assert cli.main(["classify", str(tmp_path / "missing"), "-c", model]) == 1
    assert cli.main(["classify", str(log), "-c", "nope"]) == 1


def test_import_and_use_load_no_torch():
    code = ("import sys, ilogs, numpy as np; from ilogs.classifier import Classifier;"
            "m = Classifier(np.zeros((1, 6), np.uint8), np.ones((1, 1), np.int16), [1.0], [0.0], dict(labels=[0, 1], idf=0, mean=1));"
            "m('hello world'); assert 'torch' not in sys.modules and 'transformers' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)
