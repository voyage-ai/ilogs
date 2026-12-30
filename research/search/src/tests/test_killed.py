"""A worker process of a Python step is killed (as by the system, when memory ends): the build must end with an error.
python test_killed.py CODE FOLDER"""

import os, shutil, signal, subprocess, sys, time
import json

code, work = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
builders = next(d for d in (code + "/ilogs_search/builders", code + "/ilogs_search") if os.path.exists(d + "/add.py"))
bad = 0
for module, function in (
    ("prepare", "one"),
    ("fields", "look" if os.path.exists(code + "/ilogs_search/builders/add.py") else "read"),
):
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    for k in range(4):
        with open(f"{work}/{k}.jsonl", "w") as f:
            for i in range(3000):
                f.write(
                    json.dumps(
                        {
                            "type": "user",
                            "timestamp": "2026-01-01T00:00:00Z",
                            "message": {"role": "user", "content": f"n {k} {i} " + "x" * 300},
                        }
                    )
                    + "\n"
                )
    # the helper process loads the module with one of its functions replaced: the first call kills its process
    with open(work + "/sitecustomize.py", "w") as f:
        f.write(f"""
import os, signal, sys, importlib.abc, importlib.util
MARK = {work + "/mark"!r}
class Find(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != {module!r}: return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        run = spec.loader.exec_module
        def exec_module(m):
            run(m)
            old = getattr(m, {function!r})
            def new(*a, **k):
                try: os.close(os.open(MARK, os.O_CREAT | os.O_EXCL))
                except FileExistsError: return old(*a, **k)
                os.kill(os.getpid(), signal.SIGKILL)
            new.__name__ = new.__qualname__ = {function!r}; new.__module__ = name
            setattr(m, {function!r}, new)
        spec.loader.exec_module = exec_module
        return spec
sys.meta_path.insert(0, Find())
""")
    one = "import sys, glob; sys.path.insert(0, sys.argv[1]); import add; add.build(sorted(glob.glob(sys.argv[2] + '/*.jsonl')), sys.argv[2] + '/new', threads=4)"
    env = {**os.environ, "PYTHONPATH": work + ":" + os.environ.get("PYTHONPATH", "")}
    p = subprocess.Popen(
        [sys.executable, "-c", one, builders, work], env=env, stderr=subprocess.PIPE, text=True, start_new_session=True
    )
    try:
        err = p.communicate(timeout=40)[1]
        print(f"{module}: ended with {p.returncode}, killed {os.path.exists(work + '/mark')}:", err.strip()[-200:])
        bad += p.returncode == 0 or not os.path.exists(work + "/mark")
    except subprocess.TimeoutExpired:
        bad += 1
        print(f"{module}: HANGS (40 s), killed {os.path.exists(work + '/mark')}")
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
sys.exit(bool(bad))
