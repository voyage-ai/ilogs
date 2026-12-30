"""An index that stays on a disk and is damaged after it was opened: every call says so or gives the right answer, and under
a limit of the addresses of a process (ulimit -v) that leaves no room for the table of its pages it is not opened at all.
python tests/test_limit.py"""

import json, os, resource, shutil, subprocess, sys, tempfile

H = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [H + "/..", H + "/../ilogs_search/builders"]
N = 20000


def main():
    from add import build

    w = tempfile.mkdtemp(prefix="ilogs_limit_")
    try:
        texts = [json.dumps({"role": "user", "content": f"word{i} " + "common text " * 20}) for i in range(N)]
        with open(w + "/a.jsonl", "w") as f:
            f.writelines(json.dumps({"text": x, "source": "x"}) + "\n" for x in texts)
        build([w + "/a.jsonl"], w + "/seg", 1, 0, (), several=True)
        for how in ("free", "limit"):
            shutil.copytree(w + "/seg", w + "/" + how)
            subprocess.run([sys.executable, __file__, w, how], check=True)
    finally:
        shutil.rmtree(w)
    print("ok")


def one(w, how):
    from search import Search

    texts = [json.loads(x)["text"].encode() for x in open(w + "/a.jsonl")]
    if how == "limit":
        now = int(open("/proc/self/statm").read().split()[0]) * 4096
        resource.setrlimit(resource.RLIMIT_AS, (now + (6 << 30),) * 2)
        assert Search(w + "/limit", threads=1).raw("word15 ", count=True)["events"] == 1  # in memory it can be opened
        try:
            Search(w + "/limit", ram=False, threads=1)
        except RuntimeError as e:
            assert "ulimit -v" in str(e), e
            return
        raise AssertionError("opened, and its pages are not compared")
    S = Search(w + "/free", ram=False, threads=1)
    with open(w + "/free/text.bin", "r+b") as f:
        b = bytearray(f.read())
        for i in range(4096 + 7, len(b), 4096):
            b[i] ^= 1
        f.seek(0)
        f.write(b)
    said, at = 0, 0
    calls = [lambda i=i: S.ix.doc_text(i) == texts[i] for i in range(0, N, 7)]
    calls += [lambda i=i: S.raw(f"word{i} ", count=True)["events"] == 1 for i in range(0, N, 97)]
    size = 1000
    whole = open(w + "/seg/text.bin", "rb").read()
    calls += [
        lambda a=a: S.ix.text_slice(0, a, size) == whole[a : a + size] for a in range(0, len(whole) - 2 * size, 50021)
    ]
    for at, call in enumerate(calls):
        try:
            assert call(), f"call {at}: a wrong answer without an error"
        except RuntimeError as e:
            assert "text.bin is damaged" in str(e), e
            said += 1
    assert said > len(calls) / 2, (said, len(calls))


main() if len(sys.argv) < 3 else one(*sys.argv[1:])
