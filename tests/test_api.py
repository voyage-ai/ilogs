"""The public API (ilogs/api.py, ilogs/cli.py) on CPU: container, frames, non-UTF-8 patches, checks and the command line.
The model coder is replaced by an identity fake, so these tests need no GPU or weights; the GPU round trip of the real
coder is the integration test at the end (skipped without CUDA and the default coder's weights)."""
import io
import os
from pathlib import Path

import pytest

import ilogs
from ilogs import api, cli


@pytest.fixture
def fake(monkeypatch):
    """the model coder as the identity (UTF-8 bytes of the text), counting calls"""
    from ilogs.archive import gb as gb_archive
    calls = []
    monkeypatch.setattr(api, "_coder", lambda name: (None, {}))
    monkeypatch.setattr(api, "_ids", lambda name: (b"W" * 8, b"T" * 8))
    monkeypatch.setattr(api, "_env_text", lambda: "test env")
    monkeypatch.setattr(gb_archive, "compress_archive", lambda c, texts, **o: calls.append(texts) or texts[0].encode("utf-8"))
    monkeypatch.setattr(gb_archive, "decompress_archive", lambda c, b: [bytes(b).decode("utf-8")])
    monkeypatch.setattr(api, "SMALL", 0)  # keep the model frame even when xz is smaller
    return calls


CASES = [b"", b"plain text\n", "héllo wörld   <|endoftext|>\r\n﻿".encode(), b"\x00" * 10,
         b"log line \xff\xfe stray bytes\n" + b"x" * 1000, bytes(range(256)) * 4, b"tail \xe2\x82"]


@pytest.mark.parametrize("data", CASES)
def test_roundtrip(fake, data):
    blob = ilogs.compress(data)
    assert ilogs.decompress(blob) == data
    i = ilogs.info(blob)
    assert i["raw_bytes"] == len(data)
    assert i["coder"] == (api.DEFAULT_CODER if "model" in i["modes"] else None)  # no coder id without model frames
    assert i["model"] == ("default (imodels/ilogs-lm)" if "model" in i["modes"] else None)  # what users see


def test_modes(fake):
    assert ilogs.info(ilogs.compress(b"text\n"))["modes"] == ["model"]
    assert ilogs.info(ilogs.compress(b"a \xff b" + b"c" * 500))["modes"] == ["model"]  # one stray byte: PUA text, not xz
    assert ilogs.info(ilogs.compress(bytes(range(256)) * 4))["modes"] == ["xz"]  # mostly not UTF-8
    assert ilogs.info(ilogs.compress(b""))["modes"] == ["stored"]


def test_xz_pick(fake, monkeypatch):
    """archive option xz_pick: a frame goes to LZMA2 only when that beats the model frame; xz_pick never reaches gb_archive"""
    from ilogs.archive import gb as gb_archive
    seen = []
    monkeypatch.setattr(gb_archive, "compress_archive", lambda c, texts, **o: seen.append(o) or texts[0].encode("utf-8"))
    monkeypatch.setattr(api, "SMALL", 1 << 10)
    monkeypatch.setattr(api, "XZ_SAMPLE", (4, 1 << 10))
    rep = b"the same log line again\n" * 2000  # identity "model" frame is ~48 KB, LZMA2 far smaller
    for opts, mode in (({}, "model"), ({"xz_pick": True}, "xz")):
        monkeypatch.setattr(api, "_coder", lambda name, o=opts: (None, dict(o)))
        for data in (rep, rep[:3000]):  # sampled (> 4 x 1 KiB) and exact (<= 4 KiB) paths
            blob = ilogs.compress(data)
            assert ilogs.decompress(blob) == data and ilogs.info(blob)["modes"] == [mode]
    assert all("xz_pick" not in o for o in seen)
    monkeypatch.setattr(api, "XZ_COMMIT", 1e9)  # sample never close enough: the whole-frame run is abandoned
    assert ilogs.info(ilogs.compress(rep))["modes"] == ["model"]


def test_small_header(fake, monkeypatch):
    """a tiny input costs at most 16 bytes more than xz (here: 6-byte header + 7-byte frame header + stored bytes)"""
    import lzma
    monkeypatch.setattr(api, "SMALL", 64 << 10)  # the shipped choice: the smaller of model and xz / stored
    for d in (b"", b"x", b"0123456789", b"some log line\n" * 7):
        blob = ilogs.compress(d)
        assert ilogs.decompress(blob) == d and len(blob) <= len(lzma.compress(d, preset=9 | lzma.PRESET_EXTREME)) + 16
    assert api._read_header(io.BytesIO(api._header("research-coder-x"))) == "research-coder-x"  # unregistered: named


def test_old_formats_refused(fake):
    """archives of unreleased research builds (formats 2 and 3) get a clear error"""
    import struct
    import zlib
    d = b"old archive text\n"
    for old in (api.MAGIC + bytes([3, 0]) + b"\x02" + api._varint(len(d)) + struct.pack("<I", zlib.crc32(d)) + api._varint(len(d)) + d,
                api.MAGIC + bytes([2, 4]) + b"name"):
        with pytest.raises(ilogs.FormatError, match="unreleased research build"):
            ilogs.decompress(old)


def test_pua_text(fake):
    d = b"ab\xffcd" + b"e" * 300 + "\ue0ff".encode() + b"\xc3"  # 2 stray bytes and a character from the PUA range
    blob = ilogs.compress(d)
    (text,) = fake[-1]
    assert text == "ab\ue0ffcd" + "e" * 300 + "\ue0ee\ue083\ue0bf" + "\ue0c3" and text.encode("utf-8")
    assert ilogs.decompress(blob) == d and ilogs.info(blob)["modes"] == ["model"]
    n = len(fake)
    binary = bytes(range(128, 256)) * 3 + b"text" * 100  # 45% non-UTF-8: xz, the model is not called
    assert ilogs.decompress(ilogs.compress(binary)) == binary and len(fake) == n
    edge = b"\xff" * 5 + b"a" * 95  # exactly MAX_PUA: still the model
    assert ilogs.decompress(ilogs.compress(edge)) == edge and len(fake) == n + 1


def test_reserved_field(fake):
    """model frames keep a reserved varint that must be 0"""
    data = b"abcd tail"
    payload = b"W" * 8 + b"T" * 8 + api._varint(3) + b"env" + api._varint(1) + data
    hdr, frame = api._header(api.DEFAULT_CODER), api._frame(data, api.MODEL, payload)
    with pytest.raises(ilogs.FormatError, match="reserved"):
        ilogs.decompress(hdr + frame[0] + frame[1])


def test_frames(fake, monkeypatch):
    monkeypatch.setattr(api, "FRAME", 64)
    data = b"".join(b"line %d of the log\n" % i for i in range(40)) + b"no newline " * 20
    blob = ilogs.compress(data)
    i = ilogs.info(blob)
    assert i["frames"] > 5 and ilogs.decompress(blob) == data
    assert all(t[0].endswith("\n") for t in fake if "\n" in t[0])  # a frame ends at a newline when its window has one


def test_str_input(fake):
    assert ilogs.decompress(ilogs.compress("café")) == "café".encode()


def test_corruption(fake):
    blob = bytearray(ilogs.compress(b"some text\n"))
    with pytest.raises(ilogs.FormatError):
        ilogs.decompress(b"nope")
    with pytest.raises(ilogs.FormatError):
        ilogs.decompress(bytes(blob[:-3]))
    blob[-1] ^= 1
    with pytest.raises(ilogs.FormatError):
        ilogs.decompress(bytes(blob))
    newer = bytearray(blob)
    newer[4] = api.FORMAT + 1
    with pytest.raises(ilogs.FormatError, match="upgrade"):
        ilogs.info(bytes(newer))


def test_malformed(fake):
    """every damaged archive raises FormatError (never IndexError, LZMAError, UnicodeDecodeError), with bounded memory"""
    import lzma
    import struct
    import zlib
    good = ilogs.compress(b"line one\nline two\n" * 20)
    hdr = api._header(api.DEFAULT_CODER)
    bomb = lzma.compress(b"\0" * (50 << 20))
    bad = [b"", b"ILGZ", good[:7], good[:-1], api.MAGIC + bytes([api.FORMAT, 3]) + b"\xff\xfe\xfd",
           hdr + b"\x01\x05" + struct.pack("<I", 0) + b"\x03abc",  # xz frame that is not xz
           hdr + b"\x01\x01" + struct.pack("<I", zlib.crc32(b"\0")) + api._varint(len(bomb)) + bomb,  # bomb
           hdr + b"\x07\x01" + struct.pack("<I", 0) + b"\x00",  # unknown mode
           hdr + b"\x01" + b"\xff" * 12,  # endless varint
           hdr + b"\x01" + api._varint(api.FRAME + 1) + struct.pack("<I", 0) + b"\x00"]
    for b in bad:
        with pytest.raises(ilogs.FormatError):
            ilogs.decompress(b)


def test_malformed_headers(fake):
    """headers and frame modes 2 (stored) / 3 (raw LZMA2): damage raises FormatError with bounded memory"""
    import lzma
    import struct
    import zlib
    h0 = api.MAGIC + bytes([api.FORMAT, api.NO_CODER])
    hid = api._header(api.DEFAULT_CODER)
    l2bomb = lzma.compress(b"\0" * (50 << 20), format=lzma.FORMAT_RAW, filters=api._L2)
    fr = lambda mode, n, crc, p: bytes([mode]) + api._varint(n) + struct.pack("<I", crc) + api._varint(len(p)) + p
    bad = [h0 + fr(3, 1, zlib.crc32(b"\0"), l2bomb),  # raw LZMA2 inflating far past the declared length
           h0 + fr(3, 5, 0, b"\xff\xff\xff"),  # not LZMA2
           h0 + fr(2, 5, zlib.crc32(b"abcde"), b"abcd"),  # stored frame shorter than declared
           h0 + fr(2, 3, 0, b"abc"),  # stored frame with a wrong CRC
           h0 + fr(0, 3, zlib.crc32(b"abc"), b"abc"),  # model frame without a coder
           api.MAGIC + bytes([api.FORMAT, 200]) + fr(2, 1, zlib.crc32(b"a"), b"a"),  # unknown coder id
           api.MAGIC + bytes([api.FORMAT, api.NAMED]),  # named coder, name missing
           api.MAGIC + bytes([api.FORMAT, api.NAMED, 5]) + b"ab",  # named coder, name truncated
           api.MAGIC + bytes([api.FORMAT + 1, 1])]  # newer format
    for b in bad:
        with pytest.raises(ilogs.FormatError):
            ilogs.decompress(b)
    assert ilogs.decompress(hid + fr(2, 3, zlib.crc32(b"abc"), b"abc")) == b"abc"  # stored frame under a coder id


def test_coder_ids_registry():
    """CODER_IDS is append-only: the 1.0 ids keep their names (archives store only the id); the API ships these coders only"""
    assert api.CODER_IDS[1] == "ilogs-gpu-v21.1" == api.DEFAULT_CODER and api.CODER_IDS[2] == "ilogs-gpu-v21-long-window" == api.LONG_CODER
    assert len(set(api.CODER_IDS.values())) == len(api.CODER_IDS) and api.NO_CODER not in api.CODER_IDS
    assert api.NAMED not in api.CODER_IDS and set(api.HUB) == set(api.SELFTEST) == set(api.CODERS)


def test_research_coders_need_flag(monkeypatch):
    monkeypatch.delenv("ILOGS_RESEARCH", raising=False)
    with pytest.raises(ValueError, match="ships"):
        api._paths("ilogs-gpu-v20.2")


def test_versions_released_only():
    """ilogs/versions.py holds the released coders only, naming weight directories (part of the fingerprint), not paths"""
    from ilogs.versions import VERSIONS
    assert tuple(VERSIONS) == api.CODERS or set(VERSIONS) >= set(api.CODERS)  # research coders appear once ilogs_research is imported
    for name in api.CODERS:
        v = VERSIONS[name]
        if Path(v["model"]).is_absolute():
            continue  # the research registry (ilogs_research.versions) gives local paths
        assert v["model"] == "merged" and v["coder"]["int_model"].split("/")[0] == api.HUB[name][0].split("/")[1]


def test_coder_mismatch(fake, monkeypatch):
    blob = ilogs.compress(b"text from another install\n" * 10)
    assert ilogs.info(blob)["written_by"] == ["test env"] and ilogs.info(blob)["weights"] == [(b"W" * 8).hex()]
    monkeypatch.setattr(api, "_ids", lambda name: (b"X" * 8, b"T" * 8))
    with pytest.raises(ilogs.CoderMismatch, match="weights"):
        ilogs.decompress(blob)


def test_verify_catches_engine_fault(fake, monkeypatch):
    from ilogs.archive import gb as gb_archive
    monkeypatch.setattr(gb_archive, "decompress_archive", lambda c, b: [bytes(b).decode("utf-8")[:-1]])
    with pytest.raises(RuntimeError, match="did not decode"):
        ilogs.compress(b"hello world\n" * 10, verify=True)
    ilogs.compress(b"hello world\n" * 10)  # default: no decode, the archive is returned


def test_research_flags(monkeypatch):
    monkeypatch.setenv("ILOGS_HEAD_WINDOWS", "1")
    monkeypatch.delenv("ILOGS_RESEARCH", raising=False)
    with pytest.raises(RuntimeError, match="research flags"):
        api._check_env()
    monkeypatch.setenv("ILOGS_RESEARCH", "1")
    api._check_env()
    monkeypatch.delenv("ILOGS_HEAD_WINDOWS"); monkeypatch.delenv("ILOGS_RESEARCH")
    monkeypatch.setenv("ILOGS_GPU_GB", "8")  # a memory cap does not change bytes: allowed
    api._check_env()


def test_fork_guard(monkeypatch):
    inherited = ("c", object(), {}, -1)  # loaded by another pid
    monkeypatch.setattr(api, "_cur", inherited)
    monkeypatch.setattr(api, "_orphans", [])
    with pytest.raises(RuntimeError, match="fork"):
        api._coder("c")
    assert api._cur is None and api._orphans == [inherited]  # kept alive: collecting it would run the parent's cleanup


def test_short_reads(fake, monkeypatch):
    class Trickle(io.RawIOBase):
        def __init__(self, b):
            self.b = io.BytesIO(b)

        def read(self, n=-1):
            return self.b.read(min(n, 7) if n and n > 0 else 7)
    monkeypatch.setattr(api, "FRAME", 100)
    data = b"".join(b"row %d\n" % i for i in range(200))
    assert b"".join(api._chunks(Trickle(data))) == data


def test_progress(fake, monkeypatch, tmp_path):
    monkeypatch.setattr(api, "FRAME", 100)
    data = b"".join(b"line %d of the log\n" % i for i in range(60))
    seen = []
    blob = ilogs.compress(data, progress=lambda d, t: seen.append((d, t)))
    assert seen[0] == (0, len(data)) and seen[-1] == (len(data), len(data)) and len(seen) > 5
    assert all(a[0] < b[0] for a, b in zip(seen, seen[1:]))  # strictly increasing
    seen.clear()
    assert ilogs.decompress(blob, progress=lambda d, t: seen.append((d, t))) == data
    assert seen[0] == (0, len(data)) and seen[-1] == (len(data), len(data))
    src = tmp_path / "a.log"; src.write_bytes(data); seen.clear()
    dst = ilogs.compress_file(src, progress=lambda d, t: seen.append((d, t)))
    assert seen[-1] == (len(data), len(data)); seen.clear()
    ilogs.decompress_file(dst, tmp_path / "b.log", progress=lambda d, t: seen.append((d, t)))
    assert seen[-1] == (len(data), len(data)) and (tmp_path / "b.log").read_bytes() == data


def test_progress_engine_hook(fake, monkeypatch):
    """a coder with the engine hook: progress inside a frame, never past the frame, hook cleared afterwards"""
    from ilogs.archive import gb as gb_archive

    class C:
        progress = None
    c = C()
    monkeypatch.setattr(api, "_coder", lambda name: (c, {}))
    def comp(coder, texts, **o):
        for k in range(5 if coder.progress else 0):  # the engine calls the hook only when it is set
            coder.progress(k, 4)  # k = 4 and the overshoot: capped at the frame
        return texts[0].encode()
    monkeypatch.setattr(gb_archive, "compress_archive", comp)
    seen = []
    data = b"x" * 1000 + b"\n"
    ilogs.compress(data, progress=lambda d, t: seen.append(d))
    assert seen == [0, 250, 500, 750, 1001] and c.progress is None
    ilogs.compress(data)  # without a callback the hook stays None
    assert c.progress is None


def test_cli_bar(capsys):
    from ilogs.cli import Bar
    b = Bar("ilogs: x", enabled=False)  # not a terminal: draws nothing
    b(0, 10); b(10, 10); b.close()
    assert capsys.readouterr().err == ""
    b = Bar("ilogs: x", enabled=True); b.t0 -= 5
    b(0, 100); b.t_draw = 0; b(40, 100); b.t_draw = 0; b(50, 100); b.close()
    err = capsys.readouterr().err
    assert "starting" in err and "50%" in err and "left" in err and err.endswith("\r\033[K")


def test_pua_fuzz():
    import random
    rng = random.Random(0)
    pieces = [b"a", b"\n", "\u00e9".encode(), "\u65e5".encode(), "\U0001f680".encode(), b"\xff", b"\xc3", b"\xe2\x82",
              b"\x00", b"\xed\xa0\x80", "\ue080".encode(), "\ue0ff".encode(), "\ue07f".encode(), "\ue100".encode()]
    for _ in range(2000):
        d = b"".join(rng.choice(pieces) for _ in range(rng.randint(0, 40))) + b"x" * rng.choice([0, 500])
        text, nbad = api._pua(d)
        assert api._unpua(text) == d
        text.encode("utf-8")  # no surrogates left: valid UTF-8 text
        assert nbad == sum(0xdc80 <= ord(c) <= 0xdcff for c in d.decode("utf-8", "surrogateescape"))


def test_selftest_entries():
    """each stored self-test entry still matches its version (else a redefined version silently loses its check)"""
    for name, (ident, shas) in api.SELFTEST.items():
        assert len(ident) == 16 and all(len(h.removesuffix("+xz")) == 16 for h in shas), name
        assert all(not h.endswith("+xz") for h in shas[:-1]), name  # the xz pick's entry, when there is one, is the last
        try:
            api._paths(name)
        except FileNotFoundError:
            continue  # weights not on this machine
        assert api._identity(name) == ident, f"{name} changed since its self-test hashes were measured: re-measure them"


def test_selftest_text_fixed():
    t = api._selftest_text()
    assert len(t) > 15000 and t == api._selftest_text() and "\u65e5" in t


def test_files(fake, tmp_path):
    src = tmp_path / "app.log"
    src.write_bytes(b"x = 1\n" * 100)
    dst = ilogs.compress_file(src)
    assert dst.name == "app.log.ilog" and src.exists()
    with pytest.raises(FileExistsError):
        ilogs.compress_file(src)
    src.rename(tmp_path / "orig.log")
    out = ilogs.decompress_file(dst)
    assert out == src and out.read_bytes() == (tmp_path / "orig.log").read_bytes()
    assert not list(tmp_path.glob("*.part"))
    assert ilogs.info(dst)["raw_bytes"] == 600


def test_cli(fake, tmp_path, capsys):
    f = tmp_path / "a.txt"
    f.write_bytes(b"hello\n" * 50)
    assert cli.main([str(f), "-v"]) == 0 and (tmp_path / "a.txt.ilog").exists() and f.exists()
    assert cli.main([str(f)]) == 1  # output exists: an error message, not a traceback
    assert "exists" in capsys.readouterr().err
    assert cli.main(["-l", str(tmp_path / "a.txt.ilog")]) == 0
    assert "ratio" in capsys.readouterr().out
    assert cli.main(["-t", str(tmp_path / "a.txt.ilog")]) == 0
    os.remove(f)
    assert cli.main(["-d", "--rm", str(tmp_path / "a.txt.ilog")]) == 0
    assert f.read_bytes() == b"hello\n" * 50 and not (tmp_path / "a.txt.ilog").exists()
    assert cli.main([str(tmp_path / "missing")]) == 1


def test_package_is_self_contained():
    """every module ilogs imports from itself exists in the package, and no ilogs module imports the research code
    (ilogs_research), except api._versions's optional registry hook for ILOGS_RESEARCH=1"""
    import ast
    root = Path(__file__).resolve().parents[1]
    bad = []
    for f in sorted((root / "ilogs").rglob("*.py")):
        if "__pycache__" in f.parts:
            continue
        rel = f.relative_to(root).with_suffix("")
        base = list(rel.parts[:-1])  # the package a relative import starts from
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    parts = base[:len(base) - node.level + 1] + (node.module.split(".") if node.module else [])
                    targets = [".".join(parts)] if node.module else [".".join(parts + [a.name]) for a in node.names]
                else:
                    targets = [node.module or ""]
            elif isinstance(node, ast.Import):
                targets = [a.name for a in node.names]
            else:
                continue
            for t in targets:
                if t.startswith("ilogs_research"):
                    if not (f.name == "api.py" and t == "ilogs_research.versions"):
                        bad.append(f"{rel}:{node.lineno} imports {t}")
                elif t.startswith("ilogs.") and t.split(".")[-1] != "__version__":
                    src = root / Path(*t.split("."))
                    if not (src.with_suffix(".py").exists() or (src / "__init__.py").exists()
                            or any(src.parent.glob(src.name + ".*.so")) or src.parent.joinpath(src.name).exists()):
                        bad.append(f"{rel}:{node.lineno} imports missing {t}")
    assert not bad, "\n".join(bad)


def test_import_is_light():
    import subprocess
    import sys
    code = "import sys, ilogs; print('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip() == "False"


def _gpu_ready():
    try:
        import torch
        api._paths(api.DEFAULT_CODER)
        return torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > api.MIN_FREE_GB * 2**30
    except Exception:
        return False


@pytest.mark.integration
@pytest.mark.skipif(not _gpu_ready(), reason="needs CUDA and the default coder's weights")
def test_gpu_roundtrip():
    data = "".join(f'{{"step": {i}, "tool": "bash", "cmd": "ls -la /tmp/{i % 7}"}}\n' for i in range(3000)).encode()
    blob = ilogs.compress(data)
    assert ilogs.decompress(blob) == data and ilogs.info(blob)["modes"] == ["model"] and len(blob) < len(data) / 5


def test_hub_layout_links_back(tmp_path, monkeypatch):
    """a flat Hub download is linked under the original directory names (part of the archive fingerprint); bad weights fail"""
    import hashlib
    monkeypatch.setenv("ILOGS_HOME", str(tmp_path / "home"))
    snap = tmp_path / "snap"
    (snap / "pairs" / "p1").mkdir(parents=True)
    for f in api.FLAT:
        (snap / f).write_bytes(f.encode())
    (snap / "pairs" / "p1" / "pairs.npy").write_bytes(b"p")
    sha = hashlib.sha256(b"model.safetensors").hexdigest()
    imodel = Path("/x/ilogs-int-v3-abc/model.safetensors")
    b = api._home() / imodel.parent.name
    m, i, p = api._link_flat(snap, sha, "merged", imodel, b)
    assert m.name == "merged" and i.parent.name == "ilogs-int-v3-abc" and (m / "tokenizer.json").read_bytes() == b"tokenizer.json"
    assert i.read_bytes() == b"model.safetensors" and (p / "p1" / "pairs.npy").read_bytes() == b"p"
    assert api._link_flat(snap, sha, "merged", imodel, b) == (m, i, p)  # idempotent
    with pytest.raises(RuntimeError, match="sha256"):
        api._link_flat(snap, "0" * 64, "merged", imodel, tmp_path / "other")


def test_dangling_bundle_and_unwritable_hub_cache(tmp_path, monkeypatch):
    """a bundle whose links point at deleted files counts as missing (so the Hub is tried); if that download fails on an
    unwritable Hugging Face cache, the error names both the dangling bundle and HF_HOME"""
    import huggingface_hub
    monkeypatch.setenv("ILOGS_HOME", str(tmp_path / "home"))
    name = api.DEFAULT_CODER
    b = api._home() / api.HUB[name][0].split("/")[1]
    (b / "merged").mkdir(parents=True)
    for f in api.FLAT[1:]:
        (b / "merged" / f).symlink_to(tmp_path / "gone" / f)

    def denied(*a, **k):
        raise PermissionError(13, "Permission denied", "/shared/hub/.locks/x")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", denied)
    with pytest.raises(FileNotFoundError, match=r"links to deleted files.*HF_HOME"):
        api._paths(name)


def test_friendly_coder_names():
    """users pass and see "default" / "long" or the Hugging Face names; the internal ids still work and stay in archives"""
    for name in ("default", "imodels/ilogs-lm", api.DEFAULT_CODER):
        assert api.coder_id(name) == api.DEFAULT_CODER
    for name in ("long", "imodels/ilogs-lm-long", api.LONG_CODER):
        assert api.coder_id(name) == api.LONG_CODER
    assert api.coder_label(api.DEFAULT_CODER) == "default (imodels/ilogs-lm)"
    assert api.coder_label("long") == "long (imodels/ilogs-lm-long)"
    assert api.CODER_IDS == {1: api.DEFAULT_CODER, 2: api.LONG_CODER}  # archive ids unchanged
    with pytest.raises(ValueError, match="default \\(imodels/ilogs-lm\\)"):
        api._paths("nope")


def test_hub_pins():
    """released coders pin a repo and weights sha256; a pinned revision is a full commit id"""
    for name, (repo, rev, sha) in api.HUB.items():
        assert name in api.CODER_IDS.values() and repo.startswith("imodels/") and len(sha) == 64
        assert rev is None or len(rev) == 40


def test_fast_vocabulary_superset():
    """compress(fast=True): the head columns contain every id that occurs, are far fewer than the vocabulary when the archive is
    large enough to pay for listing ids, and the size estimate that picks them tracks the real record"""
    import numpy as np
    from ilogs.archive import gb
    rng = np.random.default_rng(0)
    n = 155_739
    ids = np.unique(np.minimum((rng.pareto(0.6, 200_000) * 300).astype(np.int64), n - 1))
    present = np.zeros(n, dtype=bool); present[ids] = True
    before = present.copy()
    cols = []
    for tokens in (2_000, 250_000, 100_000_000):
        m = gb.vocab_superset(present, tokens, 0.3)
        assert m[present].all() and (present == before).all()
        rec, est = len(gb._vocab_enc(m)[0]), gb._record_bytes_est(m)
        assert rec < 2 * est + 100 and est < 3 * rec + 100
        blob, fl = gb._vocab_enc(m)
        assert (gb._vocab_dec(blob, fl, n) == m).all()
        cols.append(int(m.sum()))
    assert cols[0] >= cols[1] >= cols[2] and cols[1] < 0.8 * n
    assert gb.vocab_superset(np.zeros(n, dtype=bool), 10, 0.3).shape == (n,)


def test_fast_options_only_zip_side():
    from ilogs.versions import VERSIONS, fast_options
    for name in (api.DEFAULT_CODER, api.LONG_CODER):
        a = VERSIONS[name]["archive"]
        o = fast_options(a)
        assert {k for k in o if o[k] != a.get(k)} <= {"m_far", "m_near", "vtime", "vfull_max_tokens", "vmask_min_tokens", "size_tiers"}
        assert all(t["segment"] <= VERSIONS[name]["coder"]["segment"] for _, t in o["size_tiers"])
