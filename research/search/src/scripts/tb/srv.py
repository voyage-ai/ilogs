"""srv.py NODE ram|cold SEGMENT_DIR..: answers searches over the segments of this node, 1 thread. The address goes to out/addr_MODE_NODE.
Only a client that knows the token (a file that only this user can read) gets answers."""
import hmac, json, os, socket, struct, sys, time
H = os.path.dirname(os.path.abspath(__file__)); node, mode, dirs = sys.argv[1], sys.argv[2], sys.argv[3:]; code = os.path.dirname(os.path.dirname(dirs[0])) + "/" + os.path.basename(os.path.dirname(dirs[0])) + "/code"; code = os.environ.get("CODE", code)
os.environ.setdefault("ILOGS_BUILD", "build"); sys.path[:0] = [code + "/ilogs_search/build", code + "/scripts"]
import ilogs_search
from bench_query import evict
t = time.time(); one = [ilogs_search.Index(d, mode == "ram") for d in dirs]; ix = one[0].with_segments(one[0].num_shards, dirs[1:], mode == "ram") if len(dirs) > 1 else one[0]; files = [f for d in dirs for f in __import__("glob").glob(d + "/*")]
token = open(H + "/token", "rb").read(); s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind((socket.gethostbyname(socket.gethostname()), 0)); s.listen(4)
json.dump(dict(host=s.getsockname()[0], port=s.getsockname()[1], load_s=time.time() - t, segments=len(dirs)), open(f"{H}/out/addr_{mode}_{node}.tmp", "w")); os.replace(f"{H}/out/addr_{mode}_{node}.tmp", f"{H}/out/addr_{mode}_{node}"); print("serving", node, mode, len(dirs), "segments, loaded in", round(time.time() - t), "s", flush=True)
def read(c, n):
    b = b""
    while len(b) < n:
        x = c.recv(n - len(b))
        if not x: raise ConnectionError
        b += x
    return b
while True:
    c, _ = s.accept(); c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); c.settimeout(10)
    try:
        if not hmac.compare_digest(read(c, len(token)), token): c.close(); continue
        c.settimeout(None)
        while True:
            op, n = struct.unpack("<BI", read(c, 5)); q = read(c, n)
            if op == 99: os._exit(0)
            if op == 0: c.sendall(struct.pack("<QQI", 0, 0, 0)); continue       # the network alone
            if op & 4: evict(files); c.sendall(b"."); read(c, 1)          # files dropped from memory; then wait for the start
            i = ix if not op & 8 else one[0]                              # the first segment alone
            a = time.perf_counter_ns()
            if op & 3 == 1: n, top = i.count_il(q), []
            else: e = i.events(q, 1000000, 10); n, top = int(e[1]), [int(x) for x in e[2]][:10]
            b = time.perf_counter_ns() - a; c.sendall(struct.pack("<QQI", n, b, len(top)) + struct.pack(f"<{len(top)}Q", *top))
    except (ConnectionError, socket.timeout): c.close()
