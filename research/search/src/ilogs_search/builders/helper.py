"""A process that runs steps of the build and stays for the next ones (Helper in add.py). New logs come in small
batches, for which starting Python and loading the classifiers takes many times as long as the work itself. It reads a
line of JSON per job, {"step": a module here, "args": for its main(), "env"}, and answers with a line {"error"}, null
when the job is done. It ends with the process that started it, and when it had nothing to do for IDLE seconds."""

import ctypes, importlib, json, multiprocessing, os, queue, signal, threading, traceback

IDLE = 600


def main():
    answers = os.fdopen(os.dup(1), "w")
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)  # what the steps print
    # The processes that a step makes end with this one, and have neither of its pipes: when it is killed, as another step
    # has failed, the other side would wait for ever for an answer on a pipe that they keep open
    prctl, me = ctypes.CDLL(None).prctl, [os.getpid()]

    def in_child():
        if not me:  # a process of such a process
            return
        prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
        os.close(answers.fileno())
        os.dup2(1, 0)
        if os.getppid() != me.pop():
            os._exit(1)

    os.register_at_fork(after_in_child=in_child)
    jobs = queue.Queue()

    def read():  # in a thread of its own, so that the end of the other process is seen during a job too
        rest = b""
        while x := os.read(0, 1 << 16):
            *lines, rest = (rest + x).split(b"\n")
            for line in lines:
                jobs.put(json.loads(line))
        for p in multiprocessing.active_children():
            p.kill()
        os._exit(1)

    threading.Thread(target=read, daemon=True).start()
    wait = IDLE
    while True:
        try:
            job = jobs.get(timeout=wait)
        except queue.Empty:
            return
        os.environ.clear()
        os.environ.update(job["env"])
        try:
            step = importlib.import_module(job["step"])
            step.main(job["args"])
            if "--hold" in job["args"]:  # it holds files in memory: until it is killed
                wait = None
            error = None
        except BaseException:
            error = traceback.format_exc()
        answers.write(json.dumps({"error": error}) + "\n")
        answers.flush()


if __name__ == "__main__":
    main()
