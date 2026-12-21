"""Lossless JSON-lines minification, the first step of every ilogs v1 coder (research/compress/ilogs_research/versions.py).

minify_exact(raw) re-serializes each line of a JSONL input with compact separators (json.dumps(..., separators=(",", ":"),
ensure_ascii=False)) when that is exactly undone by unminify (re-serializing with the json.dumps defaults, ", " and ": ",
ensure_ascii=False). It returns (bytes to code, True) in that case and (raw, False) otherwise: any line that is not JSON, any
other spacing, key order kept but escapes or number formats that json.dumps would change, a missing final newline. The flag is
the one bit a container must store so unzip knows whether to call unminify.
"""
import json


def minify(raw):
    return b"".join(json.dumps(json.loads(l), separators=(",", ":"), ensure_ascii=False).encode() + b"\n" for l in raw.splitlines())


def unminify(raw):
    return b"".join(json.dumps(json.loads(l), ensure_ascii=False).encode() + b"\n" for l in raw.splitlines())


def minify_exact(raw):
    """(coded bytes, minified?): the minified input if unminify restores raw exactly, else raw unchanged."""
    try:
        coded = minify(raw)
        if coded != raw and unminify(coded) == raw:
            return coded, True
    except (ValueError, UnicodeDecodeError):
        pass
    return raw, False
