"""Each builder in turn cannot write more than some bytes of a file, as on a full disk: the build must fail, or make the
same files.  python test_full.py CODE FOLDER [all | BUILDER..]    ("all": with a limit just below the size of every file)"""

import concurrent.futures, hashlib, json, os, random, shutil, subprocess, sys

code, work = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
builders = next(d for d in (code + "/ilogs_search/builders", code + "/ilogs_search") if os.path.exists(d + "/add.py"))
os.environ["ILOGS_LARGE"] = "0"  # also q3.bin, q8.bin and typos.bin, for which segments are else too small
shutil.rmtree(work, ignore_errors=True)
os.makedirs(work)
shim = work + "/shim.so"
subprocess.run(
    ["gcc", "-shared", "-fPIC", "-O1", "-o", shim, os.path.dirname(os.path.abspath(__file__)) + "/shim.c", "-ldl"],
    check=True,
)
r, words = random.Random(1), ["w%x" % (i * 7919) for i in range(3000)]
with open(work + "/a.jsonl", "w") as f:
    for i in range(int(os.environ.get("EVENTS", 30000))):
        body = {"role": r.choice(["user", "assistant"]), "content": " ".join(r.choices(words, k=20))}
        f.write(
            json.dumps(
                {
                    "type": "user",
                    "uuid": "%032x" % r.getrandbits(128),
                    "sessionId": "s%d" % (i // 100),
                    "timestamp": f"2026-01-01T00:{i // 60 % 60:02}:{i % 60:02}Z",
                    "message": body,
                }
            )
            + "\n"
        )
one = "import sys; sys.path.insert(0, sys.argv[1]); import add; add.build([sys.argv[2]], sys.argv[3], threads=1, several=True)"


def build(name, limit):
    out = f"{work}/{name}_{limit}"
    env = {**os.environ, "LD_PRELOAD": shim} | ({"SHIM_LIMIT": f"{name}:{limit}"} if limit is not None else {})
    try:
        p = subprocess.run(
            [sys.executable, "-c", one, builders, work + "/a.jsonl", out],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        code, err = p.returncode, p.stderr
    except subprocess.TimeoutExpired:
        code, err = "HANGS", ""
    files = {}
    for x in os.listdir(out) if os.path.isdir(out) else []:
        with open(f"{out}/{x}", "rb") as f:
            files[x] = os.path.getsize(f"{out}/{x}"), hashlib.md5(f.read()).hexdigest()
    shutil.rmtree(out, ignore_errors=True)
    shutil.rmtree(out + ".prep", ignore_errors=True)
    return code, files, err


code0, good, err = build("none", None)
assert code0 == 0, err
_, again, _ = build("none", None)
vary = {x for x in good if again.get(x) != good[x]} | {"sums.bin", "parts.txt"}
print("differ from build to build:", sorted(vary))
print("sizes:", {x: s for x, (s, _) in sorted(good.items(), key=lambda x: -x[1][0])})
names = [x for x in sys.argv[3:] if x != "all"] or [
    "ilogs_" + x for x in "build2 anchor ztext patterns words shapes grams route qtab open typos check peaks".split()
] + ["helper.py"]
sizes = sorted({s for s, _ in good.values()})
limits = sorted(
    {0, 100, 4096}
    | {s - 1 for s in sizes if s and (sys.argv[3:] or s > 1e8)}
    | ({30000, 300000, 2000000} if not sys.argv[3:] else set())
)
bad = 0


def job(x):
    return x, build(*x)


with concurrent.futures.ThreadPoolExecutor(int(os.environ.get("JOBS", 16))) as pool:
    for (name, limit), (c, files, err) in pool.map(job, [(n, l) for n in names for l in limits]):
        wrong = sorted(x for x in good if x not in vary and files.get(x) != good[x])
        size = sorted(x for x in vary if x in good and x in files and files[x][0] != good[x][0] and x != "sums.bin")
        if c == "HANGS" or (c == 0 and (wrong or size)):
            bad += 1
            print(
                f"{name} up to {limit}: ended with {c}; damaged or missing: {wrong + size}",
                err.strip()[-150:].replace("\n", " | "),
                flush=True,
            )
print(f"{len(names) * len(limits)} builds, {bad} damaged without an error, or hanging")
sys.exit(bool(bad))
