"""Lossless minification of agent-log text (report 02 Sec. 2), applied before tokenization (research/compress/ilogs_research/finetune/prepare.py).

A line that parses as JSON (object or array) loses the whitespace outside its string literals; strings, numbers, escapes
and key order stay byte for byte, so json.loads gives the same value before and after. A whole document that parses as
one JSON value (a pretty-printed .json file) is minified the same way. Everything else (markdown transcripts, plain
command output, logs) is left as is. No information is lost: the JSON values are identical, and the original layout of a
json.dumps line is recoverable from the separators (report 01 Sec. 1.5). Strings that themselves hold JSON (tool
arguments, nested trajectories) are not touched, since changing them would change a value.

    python data/agent_logs/minify.py --check FILE ...     # minify, verify json values are equal, print the saving
"""
import json, re, sys

_TOK = re.compile(r'"(?:[^"\\]|\\.)*"|[^\s"]+', re.S)  # string literals, or runs of non-space outside strings


def _compact(s):
    """Valid JSON text -> the same text without insignificant whitespace (tokens joined; strings kept verbatim)."""
    return "".join(_TOK.findall(s))


def _is_json(s):
    s = s.strip()
    if not s or s[0] not in "{[":
        return False
    try:
        json.loads(s)
        return True
    except ValueError:
        return False


def minify(text):
    """Text -> (minified text, number of JSON lines or documents minified)."""
    st = text.lstrip()
    if st[:1] in "{[" and "\n" in text.strip() and _is_json(text):  # one multi-line JSON document
        return _compact(text) + ("\n" if text.endswith("\n") else ""), 1
    out, n = [], 0
    for line in text.split("\n"):
        if line[:1] in "{[" or line.lstrip()[:1] in "{[":
            if _is_json(line):
                c = _compact(line)
                if c != line:
                    n += 1
                out.append(c)
                continue
        out.append(line)
    return "\n".join(out), n


def check(text):
    """Minify and verify every changed JSON line or document still parses to the same value."""
    m, n = minify(text)
    if _is_json(text) and "\n" in text.strip():
        assert json.loads(m) == json.loads(text)
    else:
        a, b = text.split("\n"), m.split("\n")
        assert len(a) == len(b)
        for x, y in zip(a, b):
            if x != y:
                assert json.loads(x) == json.loads(y), x[:200]
    return m, n


if __name__ == "__main__":
    for f in sys.argv[2:] if sys.argv[1:2] == ["--check"] else sys.argv[1:]:
        t = open(f, encoding="utf-8", errors="replace").read()
        m, n = check(t)
        print(f"{f}: {len(t.encode()):,} -> {len(m.encode()):,} bytes ({len(m.encode()) / max(1, len(t.encode())) - 1:+.1%}), {n} JSON lines minified")
