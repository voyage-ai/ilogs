"""ilogs/mac/cpu_team.py: a pass split over one process per CPU socket gives the one-team integers, also when a worker
raises, dies or never starts. The two "sockets" here are halves of this process's CPUs, so any Linux machine runs it."""
import os
import sys
import types

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux only")
MODEL = "/data20/chandan.singh/models/ilogs-lm/model.safetensors"


def _halves(monkeypatch):
    from ilogs.mac import cpu_kern, cpu_team
    cpus = cpu_kern.pin_cpus(1) and sorted(os.sched_getaffinity(0))
    if not cpus or len(cpus) < 2:
        pytest.skip("needs two CPUs")
    h = min(len(cpus) // 2, 4)
    monkeypatch.setattr(cpu_team, "groups", lambda n: [cpus[:h], cpus[h:2 * h]])
    monkeypatch.setattr(cpu_team, "MIN_TOKENS", dict(zip=(0, 0, 0), unzip=(0, 0, 0)))
    return cpu_team


def _engine():
    kern = types.SimpleNamespace(pinned=None, kern_pin=lambda *a: 0, kern_numa_set=lambda *a: None)
    return types.SimpleNamespace(_th=None, _threads=lambda: None, _fz=types.SimpleNamespace(kern=kern), warm=lambda: True, localize=lambda home: None)


def test_split_covers_every_segment():
    from ilogs.mac import cpu_team
    lens = [5, 0, 9, 2048, 17, 2048, 1, 300]
    parts = cpu_team.split(lens, [20, 36])
    assert sorted(i for p in parts for i in p) == list(range(len(lens)))
    assert {i for i in (3, 5)} & set(parts[0]) and {i for i in (3, 5)} & set(parts[1])


@pytest.mark.parametrize("fail", [None, "raise", "die", "hang"])
def test_worker_failures_cost_only_time(fail, monkeypatch, capfd):
    T = _halves(monkeypatch)
    if fail == "hang":
        monkeypatch.setattr(T, "START_S", 0.5)
        me, enter = os.getpid(), T._enter
        monkeypatch.setattr(T, "_enter", lambda e, c: enter(e, c) if os.getpid() == me else __import__("time").sleep(60))
    me, aff = os.getpid(), os.sched_getaffinity(0)

    def fn(teams, idx):
        assert teams == 2
        if os.getpid() != me and fail == "raise":
            raise ValueError("x")
        if os.getpid() != me and fail == "die":
            os._exit(3)
        return [(i * i, os.getpid()) for i in idx]
    r = T.run(_engine(), [3, 4, 5, 6, 7], fn, "unzip")
    assert [a for a, _ in r] == [0, 1, 4, 9, 16]
    assert len({p for _, p in r}) == (2 if fail is None else 1)
    assert os.sched_getaffinity(0) == aff
    assert ("redoing its share" in capfd.readouterr().err) == (fail is not None)
    with pytest.raises(ChildProcessError):                  # every worker reaped
        os.waitpid(-1, os.WNOHANG)


def test_parent_error_reaches_the_caller(monkeypatch):
    T = _halves(monkeypatch)

    def fn(teams, idx):
        raise KeyError("both")
    with pytest.raises(KeyError):
        T.run(_engine(), [3, 4], fn, "zip")


def test_two_teams_equal_one(monkeypatch):
    if not os.path.exists(MODEL):
        pytest.skip("model files not here")
    from ilogs.mac import coder as MC, cpu, iv2
    T = _halves(monkeypatch)
    e = cpu.IV2CPU(iv2.load_model(MODEL, "cpu"))
    if not e.warm():
        pytest.skip("no C kernels here")
    rng = np.random.default_rng(0)
    segs = [rng.integers(0, e.m.V, n).tolist() for n in (40, 7, 33, 0, 21)]
    one = MC.teacher_bounds(e, segs, 0, 4, 8)
    for _ in range(2):                                      # the second pass finds the weights already placed
        two = T.run(e, [len(s) for s in segs], lambda k, ix: MC.teacher_bounds(e, [segs[i] for i in ix], 0, 4, 8), "zip")
        assert all(np.array_equal(a, b) for x, y in zip(one, two) for a, b in zip(x, y))
