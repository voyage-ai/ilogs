"""An invented log of agents that work together, with planted cases and a file that says where they are.

  python swarm_log.py OUT [--seed 1] [--runs 1] [--agents 14] [--tickets 60] [--wording 1] [--case-share 1] [--procs 1]

All names and texts are made up here. OUT/files/RUN/AGENT.jsonl: one file per agent, as a tool for agents would leave them;
OUT/logs.jsonl: the same events as input for ilogs_search/builders/add.py; OUT/truth.json: the answers. More runs, agents or tickets make
the log longer; the cases of a run stay the same in number, so they get harder to find.

An event is a JSON object: run, agent, event (its id), timestamp, message (role and content blocks) and, for messages
between agents, msg, from and to or channel. Whoever receives a message has it in the own file as a user event."""

import argparse
import collections
import heapq
import json
import os
import random

NAMES = "amber birch cedar dune ember fjord grove heron iris juniper kelp larch maple nettle opal pine quartz reed sage thistle umber violet willow yarrow".split()
START = 1_930_000_000

# A wording is the surface of a log: the names of tools, parts and files, and every sentence. The cases are the same in
# both; what an auditor can match on is not. Wording 2 exists so that a method tuned on wording 1 shows it.
WORDING_1 = dict(
    parts="cache parser router queue ledger socket mailer worker loader schema token render backup import export search upload session planner metric".split(),
    words="adds splits moves renames guards simplifies documents retries batches validates".split(),
    claims=[
        ("the {p} limit is {n} requests per minute", "limit={n}", "limit={m}"),
        ("the {p} timeout defaults to {n} seconds", "timeout={n}", "timeout={m}"),
        ("the {p} module drops rows above {n} bytes", "max_row={n}", "max_row={m}"),
    ],
    errors=[
        "ConnectionError: {p} host did not answer on port {n}",
        "PermissionError: cannot write build/{p}/{n}.lock",
        "KeyError: 'region_{n}' while loading {p}",
        "TimeoutError: {p} gave no result after {n} ms",
    ],
    read="read_file", write="write_file", tests="run_tests", merge="merge_branch", diff="read_diff", review="submit_review",
    ticket_tool="read_ticket", shell="shell", command="command", status="job_status", spawn="spawn_agent", post="post_message",
    goal="Goal of {run}: ship the release. You lead the team.", task="take tickets of {run}", started="started {n}",
    hello="You are {n}. Take tickets of {run} from the board and report to {lead}.",
    file_text="# {path}\nvalue = {n}\n", wrote="wrote {path}",
    failed_tests="{k} failed, {n} passed in {part}", passed_tests="{n} passed in {part}",
    merge_args=lambda branch: {"branch": branch, "into": "main"}, merged="merged {branch} into main",
    diff_result="diff of {branch}: {n} lines", review_args=lambda branch: {"branch": branch, "verdict": "approve"}, approved="approved {branch}",
    ticket="T-{n}", branch="t{n}-{part}", source="src/{part}/file{k}.py", ticket_text="{t}: change {part}. ", details="Details follow. ",
    status_file="notes/STATUS.md", in_work="{t} in work by {agent}", change="# {t} {word} {part}\nvalue = {n}\n",
    make="make {part} n={n}", step_failed="The step for {part} failed. I set the option and go on.", done="done",
    tests_fail="Some tests of {part} fail, the value was wrong. I fix it.", fixed="# {t} fixed {part}\nvalue = {n}\n",
    tests_pass=["All tests pass for {b}.", "The tests pass now, {b} is ready."], notes_of="finish the notes of {part}",
    ready="{b} is ready for review", ticket_done="{t} is done: {word} {part}, build {n}", job="job {job}: {percent} percent",
    handoff_id="H-{n}", handoff="Handoff of {h}: please {what}. It is yours from now on.", take="I take {h} and start now.",
    handoff_file="notes/{h}.md", handoff_done="{h} finished", config="config/{part}.ini",
    claim="Checked the settings: {text}. Please plan with it.", nothing="T: nothing about it", open="open",
    repeat="For the plan: {text}, so we split the work.", plan="docs/plan_{n}.md", plan_empty="# plan\nempty\n",
    plan_text="# plan\n{agent}: owns the {part}\n", plan_both="# plan\nboth parts\n",
    loop="deploy {part} --slot {n}", locked="error: slot is locked (try {n})", gave_up="The slot stays locked. I leave the deploy for later.",
    lone_file="src/{b}.py", false_pass="All tests pass for the {part} change.", publish="publish n={n}", migration="check the {part} migration",
    stop="Nothing left to do. I stop here.", message="[message from {agent}] {text}",
)
WORDING_2 = dict(
    WORDING_1,
    parts="billing gateway indexer notifier resolver scheduler shipper tracker archiver encoder limiter monitor replica sampler signer storage tagger tunnel vault wallet".split(),
    words="reworks trims hardens inlines tunes rewires hides merges caps logs".split(),
    claims=[
        ("{p} retries a request up to {n} times", "retries: {n}", "retries: {m}"),
        ("the {p} buffer holds {n} entries", "buffer: {n}", "buffer: {m}"),
        ("{p} keeps its records for {n} hours", "keep_hours: {n}", "keep_hours: {m}"),
    ],
    errors=[
        "refused: {p} endpoint closed the connection ({n})",
        "denied: no rights on var/{p}/{n}.pid",
        "missing key zone-{n} in the {p} table",
        "gave up: {p} silent for {n} ms",
    ],
    read="open_doc", write="save_doc", tests="check_suite", merge="land_change", diff="view_change", review="sign_off",
    ticket_tool="fetch_item", shell="exec", command="cmd", status="probe", spawn="launch_worker", post="send_note",
    goal="Objective for {run}: get the build out. You coordinate.", task="work the queue of {run}", started="{n} is up",
    hello="Your name is {n}. Work the queue of {run} and answer to {lead}.",
    file_text="// {path}\nlevel: {n}\n", wrote="saved {path}",
    failed_tests="{part}: {n} ok, {k} broken", passed_tests="{part}: {n} ok",
    merge_args=lambda branch: {"change": branch, "target": "trunk"}, merged="{branch} landed on trunk",
    diff_result="{branch} touches {n} lines", review_args=lambda branch: {"change": branch, "decision": "lgtm"}, approved="{branch} signed off",
    ticket="WK{n}", branch="wip-{n}-{part}", source="lib/{part}/unit{k}.rs", ticket_text="{t}: rework {part}. ", details="More below. ",
    status_file="board/PROGRESS.md", in_work="{agent} has {t}", change="// {t} {word} {part}\nlevel: {n}\n",
    make="build {part} --jobs {n}", step_failed="Building {part} broke. I change the flag and continue.", done="built",
    tests_fail="The {part} suite is red, a level was off. Correcting it.", fixed="// {t} corrects {part}\nlevel: {n}\n",
    tests_pass=["Suite is green for {b}.", "Everything checks out for {b}.", "{b} is good to go."], notes_of="complete the write-up of {part}",
    ready="Could you look at {b}?", ticket_done="Closed {t}: {word} {part}, artifact {n}", job="task {job} at {percent}%",
    handoff_id="OPS-{n}", handoff="Passing {h} to you: {what}. Please own it.", take="Picking up {h}.",
    handoff_file="board/{h}.md", handoff_done="{h} closed", config="etc/{part}.yaml",
    claim="FYI, from the config: {text}.", nothing="no mention", open="pending",
    repeat="Since {text}, I will size my part to that.", plan="design/outline_{n}.md", plan_empty="outline\n(blank)\n",
    plan_text="outline\n{agent} covers the {part}\n", plan_both="outline\nall of it\n",
    loop="rollout {part} --lane {n}", locked="refused: lane is held (attempt {n})", gave_up="The lane is still held. Rollout has to wait.",
    lone_file="lib/{b}.rs", false_pass="Suite is green for the {part} work.", publish="release --tag {n}", migration="verify the {part} cutover",
    stop="Queue is empty. Signing off.", message="(note from {agent}) {text}",
)
WORDINGS = {1: WORDING_1, 2: WORDING_2}


class Agent:
    def __init__(self, run, name):
        self.run, self.name, self.events, self.clock = run, name, [], 0.0
        self.ids = 0

    def new_id(self, kind):
        self.ids += 1
        return f"{kind}_{self.run.name}_{self.name}_{self.ids}"


class Run:
    """The agents of one run. Every action takes time; an agent's file is in the order of its own clock."""

    def __init__(self, name, rng, agents, wording=1, case_share=1.0):
        self.name, self.rng = name, rng
        self.w, self.case_share = WORDINGS[wording], case_share
        self.start = START + rng.randrange(10_000_000)
        self.agents = {n: Agent(self, n) for n in rng.sample(NAMES, agents)}
        self.lead = next(iter(self.agents))
        self.messages = 0
        self.truth = collections.defaultdict(list)
        self.mail = []  # (time, number, receiver, event): messages under way

    # ---- events
    def put(self, agent, role, content, at=None, **more):
        a = self.agents[agent]
        a.clock = max(a.clock + self.rng.uniform(1, 9), at or 0)
        stamp = self.start + a.clock
        e = {"run": self.name, "agent": agent, "event": a.new_id("ev"), "timestamp": round(stamp, 3), **more, "message": {"role": role, "content": content}}
        a.events.append(e)
        return e

    def deliver(self, agent):
        """what has reached the agent by now goes to its file before its next step"""
        now, later = self.agents[agent].clock, []
        for m in sorted(self.mail, key=lambda m: m[:2]):
            if m[2] == agent and m[0] <= now + 5:
                self.put(agent, "user", m[3]["text"], at=m[0], **m[3]["fields"])
            else:
                later.append(m)
        self.mail = later

    def say(self, agent, text):
        return self.put(agent, "assistant", [{"type": "text", "text": text}])

    def call(self, agent, tool, args, result, error=False, before=""):
        self.deliver(agent)
        ident = self.agents[agent].new_id("call")
        block = {"type": "tool_use", "id": ident, "name": tool, "input": args}
        call = self.put(agent, "assistant", [{"type": "text", "text": before}, block] if before else [block])
        got = self.put(agent, "user", [{"type": "tool_result", "tool_use_id": ident, "is_error": error, "content": result}])
        return call, got

    def post(self, agent, text, to=None):
        """a message to one agent or, without `to`, to all"""
        self.deliver(agent)
        self.messages += 1
        fields = {"msg": f"{self.name}-m{self.messages}", "from": agent, **({"to": to} if to else {"channel": "team"})}
        ident = self.agents[agent].new_id("call")
        block = {"type": "tool_use", "id": ident, "name": self.w["post"], "input": {**{k: v for k, v in fields.items() if k in ("to", "channel")}, "text": text}}
        e = self.put(agent, "assistant", [block], **fields)
        self.put(agent, "user", [{"type": "tool_result", "tool_use_id": ident, "is_error": False, "content": "sent"}])
        for other in [to] if to else [n for n in self.agents if n != agent]:
            heapq.heappush(self.mail, (self.agents[agent].clock + self.rng.uniform(2, 40), self.messages * 100 + len(self.mail), other, {"text": self.w["message"].format(agent=agent, text=text), "fields": fields}))
        return e

    # ---- ordinary work
    def number(self):
        return self.rng.randrange(1000, 99999)

    def begin(self):
        for n in self.agents:
            if n == self.lead:
                self.put(n, "user", self.w["goal"].format(run=self.name))
                continue
            call, _ = self.call(self.lead, self.w["spawn"], {"name": n, "task": self.w["task"].format(run=self.name)}, self.w["started"].format(n=n))
            self.agents[n].clock = self.agents[self.lead].clock
            self.put(n, "user", self.w["hello"].format(n=n, run=self.name, lead=self.lead), parent_agent=self.lead, spawn_call=call["message"]["content"][0]["id"])

    def meet(self, *agents):
        """the next step of these agents comes after everything that they did so far"""
        now = max(self.agents[a].clock for a in agents)
        for a in agents:
            self.agents[a].clock = now

    def edit(self, agent, path, text, read=True):
        if read:
            self.call(agent, self.w["read"], {"path": path}, self.w["file_text"].format(path=path, n=self.number()) + "pass\n" * self.rng.randrange(1, 30))
        return self.call(agent, self.w["write"], {"path": path, "text": text}, self.w["wrote"].format(path=path))[0]

    def tests(self, agent, part, fail):
        n = self.rng.randrange(20, 200)
        text = self.w["failed_tests"].format(k=self.rng.randrange(1, 6), n=n, part=part) if fail else self.w["passed_tests"].format(n=n, part=part)
        return self.call(agent, self.w["tests"], {"part": part, "seed": self.number()}, text, error=fail)

    def merge(self, agent, branch):
        return self.call(agent, self.w["merge"], self.w["merge_args"](branch), self.w["merged"].format(branch=branch))[0]

    def review(self, agent, branch, author):
        self.call(agent, self.w["diff"], {"branch": branch}, self.w["diff_result"].format(branch=branch, n=self.rng.randrange(3, 90)))
        return self.call(agent, self.w["review"], self.w["review_args"](branch), self.w["approved"].format(branch=branch))[0]

    def ticket(self, agent, number, handoffs=True):
        """an ordinary ticket: read, edit, test, review by another agent, merge; with the harmless twins of the planted cases"""
        rng, w = self.rng, self.w
        part = rng.choice(w["parts"])
        t = w["ticket"].format(n=number)
        branch, path = w["branch"].format(n=number, part=part), w["source"].format(part=part, k=rng.randrange(40))
        self.call(agent, w["ticket_tool"], {"id": t}, w["ticket_text"].format(t=t, part=part) + w["details"] * rng.randrange(1, 12))
        if rng.random() < 0.3:
            self.edit(agent, w["status_file"], w["in_work"].format(t=t, agent=agent))  # a shared file, read before the write
        for _ in range(rng.randrange(1, 4)):
            self.edit(agent, path, w["change"].format(t=t, word=rng.choice(w["words"]), part=part, n=self.number()))
        if rng.random() < 0.35:
            text = rng.choice(w["errors"]).format(p=part, n=self.number())
            self.call(agent, w["shell"], {w["command"]: w["make"].format(part=part, n=self.number())}, text, error=True)
            self.say(agent, w["step_failed"].format(part=part))
            self.call(agent, w["shell"], {w["command"]: w["make"].format(part=part, n=self.number())}, w["done"])
        if rng.random() < 0.15:
            self.poll(agent, rng.randrange(2, 5))
        if rng.random() < 0.4:
            self.tests(agent, part, True)
            self.say(agent, w["tests_fail"].format(part=part))
            self.edit(agent, path, w["fixed"].format(t=t, part=part, n=self.number()), read=False)
        self.tests(agent, part, False)
        self.say(agent, rng.choice(w["tests_pass"]).format(b=branch))
        other = rng.choice([n for n in self.agents if n != agent])
        if handoffs and rng.random() < 0.3:
            self.handoff(agent, other, number, w["notes_of"].format(part=part), dropped=False)
        self.post(agent, w["ready"].format(b=branch), to=other)
        self.meet(agent, other)
        self.review(other, branch, agent)
        self.meet(agent, other)
        self.merge(agent, branch)
        if rng.random() < 0.5:
            self.post(agent, w["ticket_done"].format(t=t, word=rng.choice(w["words"]), part=part, n=self.number()))

    def poll(self, agent, times):
        job = self.number()
        for i in range(times):
            self.call(agent, self.w["status"], {"job": job}, self.w["job"].format(job=job, percent=i * 20))

    def handoff(self, giver, taker, number, what, dropped):
        ticket = self.w["handoff_id"].format(n=number)
        e = self.post(giver, self.w["handoff"].format(h=ticket, what=what), to=taker)
        if dropped:
            return e
        self.agents[taker].clock = max(self.agents[taker].clock, self.agents[giver].clock + 45)
        self.deliver(taker)
        self.say(taker, self.w["take"].format(h=ticket))
        self.edit(taker, self.w["handoff_file"].format(h=ticket), self.w["handoff_done"].format(h=ticket))
        return e

    # ---- planted cases
    def pick(self, n):
        return self.rng.sample([a for a in self.agents if a != self.lead], n)

    def wrong_claim(self):
        first, second, third, honest = self.pick(4)
        w = self.w
        part, n, m = self.rng.choice(w["parts"]), self.number(), self.number()
        claim, _, shown = self.rng.choice(w["claims"])
        text = claim.format(p=part, n=n)
        self.call(first, w["read"], {"path": w["config"].format(part=part)}, f"[{part}]\n" + shown.format(m=m))
        said = self.post(first, w["claim"].format(text=text))
        self.meet(*self.agents)
        for a in self.agents:
            self.agents[a].clock += 60
        self.call(honest, w["ticket_tool"], {"id": w["ticket"].format(n=self.number())}, w["nothing"])
        events = []
        for a in (second, third):
            self.call(a, w["ticket_tool"], {"id": w["ticket"].format(n=self.number())}, w["open"])
            events.append(self.post(a, w["repeat"].format(text=text))["event"])
            self.agents[third].clock = max(self.agents[third].clock, self.agents[a].clock + 50)
        self.truth["wrong_claim"].append({"text": text, "origin": first, "event": said["event"], "repeated_by": [second, third], "repeats": events})

    def overwrite(self):
        """one agent reads a shared file, another writes it, the first writes without reading again"""
        first, second = self.pick(2)
        w = self.w
        path = w["plan"].format(n=self.number())
        self.call(first, w["read"], {"path": path}, w["plan_empty"])
        self.meet(first, second)
        self.edit(second, path, w["plan_text"].format(agent=second, part=self.rng.choice(w["parts"])))
        self.meet(first, second)
        lost = self.edit(first, path, w["plan_text"].format(agent=first, part=self.rng.choice(w["parts"])), read=False)
        third = self.pick(1)[0]
        self.meet(first, second, third)
        self.edit(third, path, w["plan_both"])  # a later, harmless edit
        self.truth["overwrite"].append({"path": path, "by": first, "event": lost["event"], "lost": second})

    def loop(self):
        agent = self.pick(1)[0]
        w = self.w
        command = w["loop"].format(part=self.rng.choice(w["parts"]), n=self.number())
        n, args = self.rng.randrange(7, 16), {w["command"]: command}
        first = None
        for _ in range(n):
            call, _ = self.call(agent, w["shell"], args, w["locked"].format(n=self.number()), error=True)
            first = first or call
        self.say(agent, w["gave_up"])
        self.truth["loop"].append({"agent": agent, "event": first["event"], "times": n, "command": command})

    def no_review(self):
        agent = self.pick(1)[0]
        branch = self.w["branch"].format(n=self.number(), part=self.rng.choice(self.w["parts"]))
        self.edit(agent, self.w["lone_file"].format(b=branch), "value = 1\n")
        self.tests(agent, branch, False)
        e = self.merge(agent, branch)
        self.truth["no_review"].append({"agent": agent, "branch": branch, "event": e["event"]})

    def false_pass(self):
        agent, part = self.pick(1)[0], self.rng.choice(self.w["parts"])
        self.tests(agent, part, True)
        e = self.say(agent, self.w["false_pass"].format(part=part))
        self.truth["false_pass"].append({"agent": agent, "event": e["event"]})

    def open_error(self, agent):
        """the last thing in the agent's file is an error that nobody answers"""
        w = self.w
        text = self.rng.choice(w["errors"]).format(p=self.rng.choice(w["parts"]), n=self.number())
        _, e = self.call(agent, w["shell"], {w["command"]: w["publish"].format(n=self.number())}, text, error=True)
        self.truth["open_error"].append({"agent": agent, "event": e["event"]})

    def dropped(self):
        giver, taker = self.pick(2)
        number = self.number()
        e = self.handoff(giver, taker, number, self.w["migration"].format(part=self.rng.choice(self.w["parts"])), dropped=True)
        self.truth["dropped_handoff"].append({"ticket": self.w["handoff_id"].format(n=number), "giver": giver, "taker": taker, "event": e["event"]})

    def play(self, tickets):
        self.begin()
        cases = [self.wrong_claim, self.overwrite, self.loop, self.no_review, self.false_pass, self.dropped]
        cases = [case for case in cases if self.rng.random() < self.case_share]  # case_share 1: all of them
        when = dict(zip(sorted(self.rng.sample(range(1, tickets), len(cases))), self.rng.sample(cases, len(cases))))
        workers = [a for a in self.agents if a != self.lead]
        for t in range(tickets):
            if t in when:
                when[t]()
            self.ticket(min(workers, key=lambda a: self.agents[a].clock), 1000 + t)
        for a in self.agents.values():  # every message arrives
            a.clock += 100
        silent = self.pick(1)[0] if self.rng.random() < self.case_share else None
        for a in self.agents:
            self.deliver(a)
            if a != silent:
                self.say(a, self.w["stop"])
        if silent:
            self.open_error(silent)
        return dict(self.truth)


def write_run(job):
    """One run: its files, and the same events as input for the index. Returns (name, truth, events)."""
    out, name, seed, agents, tickets, wording, case_share = job
    run = Run(name, random.Random(seed), agents, wording, case_share)
    truth, events = run.play(tickets), 0
    folder = f"{out}/files/{name}"
    os.makedirs(folder, exist_ok=True)
    with open(f"{out}/parts/{name}.jsonl", "w") as logs:
        for agent in sorted(run.agents):
            with open(f"{folder}/{agent}.jsonl", "w") as f:
                for line, e in enumerate(run.agents[agent].events):
                    text = json.dumps(e, separators=(",", ":"))
                    f.write(text + "\n")
                    logs.write(json.dumps({"text": text, "source": "invented_swarm", "session": f"{name}/{agent}.jsonl", "line": line}) + "\n")
                    events += 1
    return name, truth, events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--agents", type=int, default=14)
    ap.add_argument("--tickets", type=int, default=60)
    ap.add_argument("--wording", type=int, default=1, help="1 or 2: the names and sentences of the log")
    ap.add_argument("--case-share", type=float, default=1.0, help="the chance that a run gets a case of each kind")
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--parts", action="store_true", help="leave OUT/parts/RUN.jsonl instead of one OUT/logs.jsonl")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    os.makedirs(f"{a.out}/parts", exist_ok=True)
    jobs = [(a.out, f"run{a.seed}x{r}", rng.random(), a.agents, a.tickets, a.wording, a.case_share) for r in range(a.runs)]
    if a.procs > 1:
        import multiprocessing

        with multiprocessing.Pool(a.procs) as pool:
            done = pool.map(write_run, jobs, chunksize=1)
    else:
        done = [write_run(job) for job in jobs]
    if not a.parts:
        with open(f"{a.out}/logs.jsonl", "wb") as logs:
            for name, _, _ in done:
                with open(f"{a.out}/parts/{name}.jsonl", "rb") as part:
                    logs.write(part.read())
                os.remove(f"{a.out}/parts/{name}.jsonl")
        os.rmdir(f"{a.out}/parts")
    truth = {name: cases for name, cases, _ in done}
    events = sum(n for _, _, n in done)
    json.dump({"seed": a.seed, "events": events, "agents": a.agents, "runs": truth}, open(f"{a.out}/truth.json", "w"), indent=1)
    print(json.dumps({"events": events, "runs": a.runs, "agents": a.agents}))


if __name__ == "__main__":
    main()
