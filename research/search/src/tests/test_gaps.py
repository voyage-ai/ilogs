"""An answer that lacks something says so: expressions that take too many steps (pcre.hpp; the limits are set so low
here that any search meets them) through Search, a server (serve.py) and the tools for agents. An event that cannot be
decided is counted, the same number on every run and with any number of threads; a search that takes too much as a
whole is an error, not a smaller answer.   test_gaps.py INDEX"""

import json, os, socket, subprocess, sys, time, warnings

HERE = os.path.dirname(os.path.abspath(__file__))
index = os.path.abspath(sys.argv[1])
if len(sys.argv) < 3:
    left = []
    for limit in ("STEPS=300", "MOST=1"):
        name, number = limit.split("=")
        # exact.hpp alone: the few steps of the first attempt of PCRE2 are not among those limited here
        env = dict(os.environ, ILOGS_RX_EXACT="2", **{f"ILOGS_REGEX_{name}": number})
        left.append(subprocess.run([sys.executable, __file__, index, name], env=env).returncode)
    print("ok" if not any(left) else "FAILED")
    sys.exit(any(left))

import common  # noqa: F401 (paths)
from search import Search
import audit_cli, audit_mcp, serve
from audit import Audit

SLOW = r"(\w+)(\w+)-\1\2_\2"  # far more than the steps allowed here on most events
PLAIN = r"\w+"
S = Search(index, ram=False)
checked = 0


def check(what, good):
    global checked
    checked += 1
    if not good:
        print("FAILED:", what)
        sys.exit(1)


def error_of(f):
    try:
        f()
    except Exception as e:
        return str(e)
    return ""


def cluster():
    """a server on this machine with the index as its only piece"""
    token = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"token_{os.getpid()}")
    with open(os.open(token, os.O_CREAT | os.O_WRONLY, 0o600), "wb") as f:
        f.write(os.urandom(32))
    listen = socket.create_server(("127.0.0.1", 0))
    plan = {
        "ram": False,
        "token": token,
        "machines": [listen.getsockname()],
        "pieces": [{"index": index, "new_dir": None, "events": S.ix.ndocs(), "on": [0]}],
    }
    pid = os.fork()
    if not pid:
        try:
            serve.run(plan, 0, workers=2, listening=listen)
        finally:
            os._exit(1)
    listen.close()
    C = serve.Cluster(plan, seconds=60)
    while C.raw(regex=PLAIN, limit=0, count=True, allow_missing=True)["missing"]:  # it still loads
        time.sleep(0.05)
    return C, pid, token


def told(call):
    """(answer, warnings) of a call that may warn"""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        return call(), " ".join(str(x.message) for x in w)


def steps():
    """some events stay undecided: every way to ask says how many"""
    raw = S.raw(regex=SLOW, limit=0, count=True)
    lost = raw["regex_gave_up"]
    check("Search.raw", lost > 0)
    for threads in (1, 2, 7, 16):
        a = S.raw(regex=SLOW, limit=0, count=True, threads=threads)
        check(f"the same with {threads} threads", (a["events"], a["regex_gave_up"]) == (raw["events"], lost))
    check("Search.search", S.search(regex=SLOW, limit=5, count=True)["regex_gave_up"] == lost)
    check("Search.count warns", "too much work" in told(lambda: S.count(regex=SLOW))[1])
    check("Search.all_events warns", "too much work" in told(lambda: S.all_events(regex=SLOW))[1])
    C, pid, token = cluster()
    try:
        a = C.raw(regex=SLOW, limit=0, count=True)
        check("Cluster.raw", (a["events"], a["regex_gave_up"], a["missing"]) == (raw["events"], lost, {}))
        check("Cluster.raw without a gap", C.raw(regex=PLAIN, limit=0, count=True)["regex_gave_up"] == 0)
    finally:
        os.kill(pid, 9)
        os.waitpid(pid, 0)
        os.remove(token)
    A = Audit(index, ram=False)
    q = {"regex": SLOW}
    calls = (
        ("find", dict(query=q)),
        ("group", dict(query=q, by="role")),
        ("near", dict(a=q, b="the", own=False)),
        ("read", dict(events="e1..e40", focus=q)),
        ("contrast", dict(a=q, b="the")),
    )
    for name, arguments in calls:
        a = getattr(A, name)(**arguments)
        check(f"audit {name}", a.get("regex_gave_up", 0) > 0 and "too much work" in a["incomplete"])
        text, failed = audit_mcp.call_tool(A, name, arguments)
        check(f"mcp {name}", not failed and "incomplete" in text and "too much work" in text)
        text = audit_cli.run_calls(A, [[name] + [f"{k}={json.dumps(v)}" for k, v in arguments.items()]], False)[0]
        check(f"cli {name}", "incomplete" in text and "too much work" in text)
    check("audit without a gap", "incomplete" not in A.find({"regex": PLAIN}))
    check("script", "too much work" in told(lambda: A.events(q))[1])


def most():
    """the search as a whole takes too much: an error everywhere"""
    check("Search.raw", "too much work" in error_of(lambda: S.raw(regex=SLOW, limit=0, count=True)))
    check("Search.search", "too much work" in error_of(lambda: S.search(regex=SLOW, limit=5, count=True)))
    C, pid, token = cluster()
    try:
        check("Cluster.raw", "too much work" in error_of(lambda: C.raw(regex=SLOW, limit=0, count=True)))
        check("the server goes on", C.raw(regex=PLAIN, limit=0, count=True)["events"] > 0)
    finally:
        os.kill(pid, 9)
        os.waitpid(pid, 0)
        os.remove(token)
    A = Audit(index, ram=False)
    text, failed = audit_mcp.call_tool(A, "find", {"query": {"regex": SLOW}})
    check("mcp", failed and "too much work" in text)
    text, failures = audit_cli.run_calls(A, [["find", json.dumps({"regex": SLOW})]], False)
    check("cli", failures and "too much work" in text)
    check("other searches go on", S.raw(regex=PLAIN, limit=0, count=True)["events"] > 0)


steps() if sys.argv[2] == "STEPS" else most()
print(checked, "checks")
