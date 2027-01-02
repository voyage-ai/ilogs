"""Processes for the parts of a step in Python, as multiprocessing.Pool. That one waits for ever when the system kills one
of its processes, which it does when there is no more memory: the part that it had is lost, and nobody is told"""

import concurrent.futures
import multiprocessing
from concurrent.futures.process import BrokenProcessPool

KILLED = "a process of this step was killed, perhaps as there was no more memory"


class Pool:
    """Forked by the thread that first gives it work, which has to live as long as they do (in_child of helper.py)"""

    def __init__(self, procs):
        context = multiprocessing.get_context("fork")
        self.pool = concurrent.futures.ProcessPoolExecutor(max(1, procs), mp_context=context)

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.pool.shutdown(cancel_futures=True)  # after an error nobody wants the rest

    def start(self, f, *x):
        """f(*x) in one of them; returns its Future"""
        return self.pool.submit(f, *x)

    def later(self, f, tasks):
        """starts f(*task) for every task, one at a time per process; returns a function that waits for the results"""
        try:
            started = [self.pool.submit(f, *x) for x in tasks]
        except BrokenProcessPool:
            raise RuntimeError(KILLED) from None

        def results():
            try:
                return [x.result() for x in started]
            except BrokenProcessPool:
                raise RuntimeError(KILLED) from None

        return results

    def starmap(self, f, tasks):
        return self.later(f, tasks)()

    def map(self, f, tasks):
        return self.starmap(f, zip(tasks))
