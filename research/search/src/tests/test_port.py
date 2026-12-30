"""The port of a server that is started (serve._listen): taken by somebody else it is tried again, a connection of our own
does not keep it, and nobody who asks where no server listens gets connected to himself, as the system makes of a socket
that has as its own port the one that it asks. python tests/test_port.py WORKDIR"""

import errno, io, contextlib, json, os, shutil, signal, socket, struct, subprocess, sys, threading, time

H = os.path.dirname(os.path.abspath(__file__)) + "/.."
sys.path[:0] = [H, H + "/ilogs_search/builders"]
import serve
from add import build

W = os.path.abspath(sys.argv[1])
shutil.rmtree(W, ignore_errors=True)
os.makedirs(W, mode=0o700)
other = socket.create_server(("127.0.0.1", 0))


def taken(dial):
    """(a connection, its port): the port is one that the system gave it"""
    c = dial(other.getsockname())
    other.accept()[0].close()
    return c, c.getsockname()


# somebody else's connection has the port
c, at = taken(socket.create_connection)
with contextlib.redirect_stderr(io.StringIO()) as said:
    try:
        serve._listen(at, 1)
        raise AssertionError("a port that is taken")
    except OSError as e:
        assert e.errno == errno.EADDRINUSE and f"port {at[1]} of 127.0.0.1 is still taken after 1 s" in str(e), e
    assert said.getvalue().count("\n") == 1 and f"port {at[1]} of 127.0.0.1 is taken, trying again" in said.getvalue()
    c.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))  # its end leaves nothing (no TIME_WAIT)
    threading.Timer(1, c.close).start()
    t = time.monotonic()
    serve._listen(at, 60).close()
    assert 0.7 < time.monotonic() - t < 30
try:
    serve._listen(("192.0.2.1", 5), 60)  # an address of no machine: no use to try again
    raise AssertionError("an address of another machine")
except OSError as e:
    assert e.errno == errno.EADDRNOTAVAIL, e

# a connection of our own does not keep the port, neither open nor just closed
for closed in (False, True):
    c, at = taken(lambda x: serve._dial(x, 1))
    if closed:
        c.close()
    serve._listen(at, 0).close()
s = serve._listen(at, 0)
try:
    serve._listen(at, 0)
    raise AssertionError("two servers with one port")
except OSError as e:
    assert e.errno == errno.EADDRINUSE
s.close()


class Itself(socket.socket):
    """gets the port that it asks as its own"""

    def connect(self, x):
        self.bind(tuple(x))
        super().connect(x)


real, socket.socket = socket.socket, Itself
try:
    serve._dial(at, 1)
    raise AssertionError("connected to itself")
except ConnectionRefusedError:
    pass
finally:
    socket.socket = real

# the same for a server that asks another one, which is not there yet
with open(f"{W}/self.c", "w") as f:
    f.write("""#define _GNU_SOURCE
#include <dlfcn.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/socket.h>
int connect(int fd, const struct sockaddr* to, socklen_t n) {
    int (*real)(int, const struct sockaddr*, socklen_t) = (int (*)(int, const struct sockaddr*, socklen_t))dlsym(RTLD_NEXT, "connect");
    const char* p = getenv("ITSELF");
    if (p && to->sa_family == AF_INET && ntohs(((const struct sockaddr_in*)to)->sin_port) == atoi(p) && !bind(fd, to, n))
        fprintf(stderr, "asks itself\\n");
    return real(fd, to, n);
}
""")
subprocess.run(["gcc", "-shared", "-fPIC", "-O1", "-o", f"{W}/self.so", f"{W}/self.c", "-ldl"], check=True)
events = []
for i, words in enumerate((["one", "two one"], ["one more"])):
    with open(f"{W}/{i}.jsonl", "w") as f:
        f.writelines(json.dumps({"text": x, "metadata": {"source": "a", "session": "s"}}) + "\n" for x in words)
    build([f"{W}/{i}.jsonl"], f"{W}/seg{i}", 1, 0, (), several=True)
    events.append(len(words))
with open(os.open(f"{W}/token", os.O_CREAT | os.O_WRONLY, 0o600), "wb") as f:
    f.write(os.urandom(32))
v = [socket.create_server(("127.0.0.1", 0)) for _ in range(2)]
ports = [s.getsockname() for s in v]
for s in v:
    s.close()
plan = dict(token=f"{W}/token", machines=ports, ram=True,
            pieces=[dict(index=f"{W}/seg{i}", new_dir=None, events=n, on=[i]) for i, n in enumerate(events)])  # fmt: skip
json.dump(plan, open(f"{W}/plan.json", "w"))


def start(m, **env):
    return subprocess.Popen([sys.executable, H + "/serve.py", f"{W}/plan.json", str(m)], env={**os.environ, **env},
                            stderr=open(f"{W}/said{m}", "w"), start_new_session=True)  # fmt: skip


def wait(f, what):
    t = time.monotonic()
    while True:
        try:
            if (x := f()) is not None:
                return x
        except ConnectionError:
            pass
        assert time.monotonic() < t + 100, what
        time.sleep(0.05)


run = [start(1, LD_PRELOAD=f"{W}/self.so", ITSELF=str(ports[0][1]))]
try:
    c = serve.Cluster(plan, seconds=5)
    ask = lambda: c.raw("one", count=True, allow_missing=True)
    a = wait(lambda: x if set((x := ask())["missing"]) == {0} else None, "server 1 answers for its piece")
    for _ in range(3):
        a = ask()
        assert a["missing"] == {0: "no connection"} and a["events"] == 1, a
        time.sleep(0.6)  # (it tries to connect again after 0.5 s)
    assert "asks itself" in open(f"{W}/said1").read(), "the test does nothing"
    run.append(start(0))
    a = wait(lambda: x if not (x := ask())["missing"] else None, "server 0 has got its port")
    assert a["events"] == 3, a
finally:
    for p in run:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
shutil.rmtree(W)
print("ok")
