"""Queries over an index of agent logs.

    s = Search("/path/to/index")
    s.search("connection refused")                                         # newest 10 events with this text
    s.search(["docker", "build"], where=["tool", "Eq", "Bash"], limit=20)   # both strings, in calls of Bash
    s.search(any=["error", "failed"], none=["retry"], ignore_case=True)
    s.search(regex=r"File \\"[^\\"]+\\", line \\d+", count=True)                # with the exact number of events
    s.count("TimeoutError", by="tool", where=["time", "Gte", 1782864000])   # events per tool
    s.count("TimeoutError", by="time", step=86400)                          # events per day
    s.search("curl", where=["cyber", "Gte", 0.9])                           # scores are probabilities from 0 to 1
    # strings at most 2 typos away (a byte added, dropped or replaced)
    s.search(fuzzy="recieve_message", typos=2)
    # best matches for words (BM25), whatever the case
    s.rank("flaky database tests", where=["role", "Eq", "assistant"])
    # events with the rarest words and word pairs of one event, or those several examples share
    s.like(123456); s.like([123456, 777, 4242])
    # new logs while searches go on; the segments added so far into one
    s.add("today.jsonl"); s.merge()
    # with many segments: counts of frequent strings from one table instead of every segment
    s.tabulate()
    # left out of every search and count from now on
    s.delete([123456]); s.delete(where=["session", "Eq", "abc"])
    # one list from several searches
    s.fuse(("search", "connection refused", {}), ("rank", "database down", {}))
    # highest score of a classifier first, with any other condition
    s.search(rank="phishing", where=["tool", "Eq", "Bash"])
    # each hit also with 200 bytes around the match ("snippet") and the place of the match in them ("match")
    s.search("connection refused", snippet=200)
    # all events of a query as an ascending array of their numbers; the oldest 5
    s.all_events("connection refused"); s.oldest("connection refused", limit=5)
    # many searches at the same time
    s.many([dict(text="error"), dict(regex="time.?out", limit=5)])

Filters: [field, op, value] with fields source, session, role, tool, error (ok, error), model, time (seconds since
1970), bytes; ops Eq, NotEq, In, NotIn, Lt, Lte, Gt, Gte; ["And", [...]], ["Or", [...]], ["Not", f]. A filter on a
classifier compares the score that is shown (from 0.0003 to 0.9997): every event that has a score is above 0. Text is
found as typed and as the JSON of the events stores it (a quote as \\", a line break as \\n); typed=False: only the bytes
as given.
"""

import bisect, collections, contextlib, copy, fcntl, functools, glob, json, math, os, re, subprocess, sys, threading
import time, warnings, zlib

from rxparse import GREP, MAX, NEVER, _can, forms, literals, program, read_as, readable, spell, typed_regex  # noqa: F401
from rxparse import ONE_BYTE, ONE_BYTE_NEWEST

# the words of a ranking query: two letters or more, in lower case, each once
words = lambda q: list(dict.fromkeys(x.lower() for x in re.findall(r"\w\w+", q)))
SCORES = (
    "prompt_injection",
    "jailbreak",
    "phishing",
    "cyber",
    "toxicity",
    "psych_safety",
    "high_stakes_advice",
    "pii",
    "sexual_minors",
)


def _where(f):  # probabilities to the bytes of scores.bin (scores.py)
    if f is None:
        return None
    if f[0] in ("And", "Or"):
        return [f[0], [_where(x) for x in f[1]]]
    if f[0] == "Not":
        return ["Not", _where(f[1])]
    if f[0] in SCORES:
        p = min(max(f[2], 1e-6), 1 - 1e-6)
        c = (math.log(p / (1 - p)) + 8) * 255 / 16  # below 0 or above 255: all events are on one side of it
        return [f[0], f[1], math.ceil(c - 1e-9) if f[1] in ("Gte", "Lt") else math.floor(c + 1e-9)]
    return f


@functools.cache  # once: servers ask for it in every search, and each time sys.path became longer
def _module(build=None):
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ilogs_search")
    sys.path.insert(0, os.path.join(here, build or os.environ.get("ILOGS_BUILD", "build")))
    sys.path.append(here + "/builders")
    import ilogs_search

    return ilogs_search


def _merge(program, out, threads, files):
    here = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "ilogs_search", os.environ.get("ILOGS_BIN", "build")
    )
    command = [f"{here}/{program[0]}", *program[1:], out, str(threads), *files]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    subprocess.run([f"{here}/ilogs_check", "write", out, str(threads)], check=True)


def merge_routes(out, files, threads=16):
    """The bits of segments that follow each other (their route.bin, or files made by this) as one file"""
    _merge(["ilogs_route", "merge"], out, threads, files)


def merge_ranks(out, files, threads=16):
    """The same for what rankings by words know of them (their ranks.bin)"""
    _merge(["ilogs_ranks"], out, threads, files)


# files of many segments: the file of one, how many are put together at a time, by what
GROUPS = {"routes": ("route.bin", 64, merge_routes), "ranks": ("ranks.bin", 8, merge_ranks)}


def _remove(f):
    for x in (f, f + ".sums"):
        if os.path.exists(x):
            os.remove(x)


def _same(a, b):
    """Are these the same segments, by the numbers and checksums of their events (Index.contents)?"""
    return len(a) == len(b) and all(n == m and (x == y or not x or not y) for (n, x), (m, y) in zip(a, b))


class Catalog:
    """Which segments a query has to ask, from their bits alone: for the machine that receives the queries, while others
    hold the segments. files: of merge_routes, or route.bin of segments, in the order of the segments"""

    def __init__(self, files, ram=True, build=None):
        self.c = _module(build).Catalogs(files, ram)

    def route(self, text=(), any=(), none=(), regex=None, where=None, ignore_case=False, rank="", fuzzy="", typos=1,
              typed=True, **_):  # fmt: skip
        """(the segments to ask, the highest value of `rank` that each can give, seconds). The newest segment is first,
        so a search for the newest events can end with the first segments that have enough; with rank the segment with
        the highest value, so it can end when the k-th best event has a higher value than the next segment can give
        (or the same, and is newer). A segment that is left out has no match; one that is named may have none"""
        enc = lambda x: x.encode() if isinstance(x, str) else x
        spelled = (lambda x: [enc(y) for y in forms(x)]) if typed else (lambda x: [enc(x)])
        text = [text] if isinstance(text, (str, bytes)) else text
        every = [spelled(x) for x in text] + ([[y for x in any for y in spelled(x)]] if any else [])
        prog = b""
        if regex is not None:
            regex = read_as(regex.decode("utf-8", "surrogateescape") if isinstance(regex, bytes) else regex)[0]
            regex = typed_regex(regex) if typed else regex
            prog = program(regex.encode("utf-8", "surrogateescape"), ignore_case, ONE_BYTE)
        return self.c.route(every, regex is not None, ignore_case, False, _where(where), rank, enc(fuzzy), typos, prog)


class NoIndex(RuntimeError):
    """The folder has no index, or not all of it: "no matches" would be a wrong answer"""


def _no_index(folder):
    """why nothing can be opened there, as an error to raise"""
    names = (
        os.listdir(folder) if os.path.isdir(folder) else [os.path.basename(folder)] if os.path.exists(folder) else None
    )
    if names is None:
        return NoIndex(f"no index in {folder}: there is no such folder")
    logs = sum(x.endswith((".jsonl", ".parquet")) for x in names)
    hint = "; these are logs: build an index of them with ilogs_search/builders/add.py" if logs else ""
    return NoIndex(f"no index in {folder}{hint}")


class Changed(RuntimeError):
    """Another Search has added, deleted or merged since this one opened the index: what it wrote would be lost"""


class Search:
    def __init__(self, index, ram=True, threads=16, build=None, new_dir=None):
        """new_dir: where the segments of add() go, by default next to the index"""
        self.ram = ram
        if not os.path.exists(index + "/hdr.bin") and not glob.glob(glob.escape(index) + "/shard_*"):
            raise _no_index(index)
        self.ix = _module(build).Index(index, ram)
        self.threads = threads
        self.new = []  # (folder, prepared parts) of every added segment
        self.new_dir = new_dir or index.rstrip("/") + ".new"
        self.groups = {k: [] for k in GROUPS}  # [file, segments]: those of the first of them, many in one file
        self.dead = set()
        self.writing = threading.RLock()  # held for the short time in which a new segment or a deletion takes effect
        self.merging = (
            threading.Lock()
        )  # merge and tabulate, which take long: one at a time, while add and delete go on
        self.table = None  # file of the table of counts (tabulate)
        self.known = None  # the state that this Search opened or wrote last
        base = self.ix
        for left in reversed(range(10)):
            self.ix, self.new, self.dead, self.groups, self.table = base, [], set(), {k: [] for k in GROUPS}, None
            try:
                self._open_state(index)
                # What was opened is whole if the state still names it, as nothing is deleted before that. Otherwise a
                # merge of another Search may have taken files meanwhile, also some that are only used if they are there
                if self._still_named():
                    break
            except Exception:
                if not left or self._on_disk() == self.known:
                    raise
            if not left:
                raise Changed(f"other Searches change {self.new_dir} all the time while this one opens it")
        old = sum(not x for _, x in self.ix.contents)
        if old:
            warnings.warn(
                f"{old} of {self.ix.num_shards} segments have no checksums, as their sums.bin is gone: damage on the "
                "disk would go unseen (ilogs_check write SEGMENT adds them)"
            )

    def _open_state(self, index):
        """what state.json names, on top of the index"""
        p = os.path.join(self.new_dir, "state.json")
        self.known = self._on_disk()
        if self.known is None and (lost := self._finished()):
            raise NoIndex(
                f"{p} is gone, but not the segments that were added to {index}: {', '.join(lost[:3])}"
                f"{', ..' * (len(lost) > 3)}. Their events would be missing from every answer. Put the file back, or "
                "remove these folders (and new_*.prep) and add the logs again"
            )
        if self.known is not None:
            x = self._read_state(p, self.known)
            self.new, self.dead = [(d, y) for d, y in x["segments"]], set(x["deleted"])
            if gone := [d for d, _ in self.new if not os.path.exists(d + "/hdr.bin")]:
                raise NoIndex(
                    f"{len(gone)} of the {len(self.new)} added segments of {index} are gone, so events would be missing "
                    f"from every answer: {p} names {', '.join(gone[:3])}{', ..' * (len(gone) > 3)}. Put them back"
                )
            self.ix = self.ix.with_segments(self.ix.num_shards, [d for d, _ in self.new], self.ram)
            if self.dead and not _same(x.get("contents", self.ix.contents), self.ix.contents):
                raise ValueError(
                    f"{p} was written for other segments than {index} has now: the events deleted in it, which are "
                    "numbers, would be others. Put the segments back, or remove the file and the "
                    "folders new_* next to it and add and delete again"
                )
            for k in GROUPS:
                self.groups[k] = x.get(k, [])
                if not self._use("with_" + k, [f for f, _ in self.groups[k]]):
                    self.groups[k] = []
            if self.dead:
                self.ix = self.ix.without(sorted(self.dead))
            self.table, of = x.get("table"), x.get("table_of")  # of: no older version writes it
            if self.table and of and any(a != b for a, b in zip(of, self.ix.copy_marks) if a and b):
                warnings.warn(
                    f"{self.table} was made for other segments. Searches do without it and take longer, until "
                    "tabulate(new=True)"
                )
                self.table = None
            if self.table and not self._use("with_tables", [self.table]):
                self.table = None

    def _finished(self):
        """The segments in new_dir that are whole. One without state.json that has its lock is no loss: the very first
        add() is still at work or was cut off (place() of add.py), and the next one removes it"""
        folders = glob.glob(glob.escape(self.new_dir) + "/new_*/sums.bin")  # their last file
        v = sorted(os.path.dirname(f) for f in folders)
        return [d for d in v if re.fullmatch(r"new_\d+", os.path.basename(d)) and not os.path.exists(d + ".lock")]

    def _still_named(self):
        """are all files that this Search has opened still those of the state on disk?"""
        state = self._on_disk()
        if state == self.known:
            return True
        if state is None or self.known is None:  # without a state it has opened nothing that can go
            return self.known is None
        now, then = (self._read_state(self.new_dir + "/state.json", x) for x in (state, self.known))
        names = lambda x: {f for k in ("segments", *GROUPS) for f, _ in x.get(k, [])} | {x.get("table")}
        return names(then) - {None} <= names(now)

    def __len__(self):
        """the number of events, without the deleted ones"""
        return self.ix.ndocs() - len(self.dead)

    def __bool__(self):  # not whether it has events
        return True

    @staticmethod
    def _read_state(p, state):
        try:
            x = json.loads(state.decode())
            own = x.pop("sum", None)
            if own is None or own == zlib.crc32(json.dumps(x).encode()):  # None: of an older version
                x["segments"], x["deleted"]
                return x
        except (ValueError, KeyError, TypeError, AttributeError):
            pass
        raise ValueError(f"{p} is damaged: it names the added segments and the deleted events")

    def _use(self, how, files):
        """Gives the index files that only save time. False: they are damaged or gone, and searches do without them"""
        try:
            self.ix = getattr(self.ix, how)(files, self.ram)
            return True
        except RuntimeError as e:
            if self._on_disk() != self.known:  # it went with a merge (__init__)
                raise
            warnings.warn(f"{e}. Searches do without it and take longer, until tabulate(new=True) or merge()")
            return False

    def _on_disk(self):
        """state.json as it is now, None: there is none"""
        try:
            with open(os.path.join(self.new_dir, "state.json"), "rb") as f:
                return f.read()
        except FileNotFoundError:
            return None

    def _unchanged(self):
        """An error if another Search, here or in another process, has changed the index since this one opened it"""
        with self.writing:  # another thread of this Search may be writing it
            changed = self._on_disk() != self.known
        if changed:
            raise Changed(
                f"another Search has changed this index ({self.new_dir}/state.json) since this one opened it, so nothing "
                "was changed now: open it again and repeat the call"
            )

    @contextlib.contextmanager
    def _or_changed(self):
        """For what reads the added segments for long: another Search can merge them meanwhile and remove their files. The
        error is Changed then, not that of a program that has not found them"""
        self._unchanged()
        try:
            yield
        except Exception:
            with self.writing:  # not while an add() of this Search writes the state
                self._unchanged()
            raise

    @contextlib.contextmanager
    def _alone(self):
        """No other Search can write the state meanwhile, and none has since this one opened the index"""
        os.makedirs(self.new_dir, exist_ok=True)
        with open(os.path.join(self.new_dir, "state.lock"), "a") as lock:
            with contextlib.suppress(OSError):  # a file system without locks
                fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                self._unchanged()
                yield
            finally:  # not only by closing it: a process that was forked meanwhile has it open too
                with contextlib.suppress(OSError):
                    fcntl.flock(lock, fcntl.LOCK_UN)

    @contextlib.contextmanager
    def _change(self):
        """For what ends with _state(): one change at a time, and after an error everything is as it was. Otherwise the
        next change would write down a half of this one, with segments that are not there or other numbers of events"""
        with self.writing:
            before = self.ix, self.new, self.dead, dict(self.groups), self.table
            try:
                yield
            except BaseException:
                self.ix, self.new, self.dead, self.groups, self.table = before
                raise

    def _state(self, ix):
        """makes ix the index of the searches from now on, and writes down the added segments and deleted events, which
        the next Search on this index opens again"""
        x = {"segments": self.new, "deleted": sorted(self.dead), "table": self.table, **self.groups}
        x["contents"] = ix.contents
        if self.table and ix.tables:  # the segments of the table, the first ones: it is not used for others
            # (contents has only the text: a log that was added again with another source has the same)
            x["table_of"] = ix.copy_marks[: ix.tables[0][2]]
        x["sum"] = zlib.crc32(json.dumps(x).encode())
        p, state = os.path.join(self.new_dir, "state.json"), json.dumps(x).encode()
        # The segments are on the disk already (add.finish). An error, as of a full disk, comes before the old state is
        # replaced; after a power loss there is the old one or the new one
        with self._alone():
            with open(p + ".tmp", "wb") as f:
                f.write(state)
                f.flush()
                os.fsync(f.fileno())
            os.replace(p + ".tmp", p)
            self.known = state
            folder = os.open(self.new_dir, os.O_RDONLY)
            try:
                os.fsync(folder)
            finally:
                os.close(folder)
        self.ix = ix

    def add(self, files, threads=16):
        """New log files as a new segment, searchable when this returns; searches go on meanwhile. Returns the seconds
        of each step. If another Search has changed the index since this one opened it, this raises Changed and changes
        nothing"""
        self._unchanged()  # before the work; _state looks again
        from add import build, place

        with place(self.new_dir) as out:
            return self._add(files, threads, out, build)

    def _add(self, files, threads, out, build):
        parts, took = build(files, out, threads, self.ix.mean, self.ix.scored, several=True, again=True)
        with self.writing:
            with self._change():
                self.new = self.new + [(out, parts)]
                ix, old = self._together(self.ix.with_segments(self.ix.num_shards, [out], self.ram))
                self._state(ix)
            for f in old:  # only now, as the state on disk named them until here
                _remove(f)
        return took

    def _together(self, ix, many=None):
        """What a search knows of the segments before it asks them: the bits of every 64 added segments go into one
        file, and every 64 such files into one; the words, 8 at a time. A search then reads one place for all of them.
        many: other numbers than these, for tests. Returns the index with these files and those that are not used any
        more"""
        gone = []
        for kind, (name, at_once, put) in GROUPS.items():
            was, size = self.groups[kind], many or at_once
            new = [[d + "/" + name, 1] for d, _ in self.new[sum(n for _, n in was) :]]
            if len(new) < size or not all(os.path.exists(f) for f, _ in new):
                continue
            made, files = [f for f, _ in was], was + new[:size]
            while len(files) >= size and len({n for _, n in files[-size:]}) == 1:
                out = os.path.join(self.new_dir, f"{kind}_{time.time_ns()}.bin")
                try:
                    put(out, [f for f, _ in files[-size:]])
                except subprocess.CalledProcessError:  # as files of an older version. They only save time
                    break
                made.append(out)
                files[-size:] = [[out, sum(n for _, n in files[-size:])]]
            if len(files) == len(was) + size:  # none was made
                continue
            ix = getattr(ix, "with_" + kind)([files[-1][0]], self.ram)
            self.groups[kind] = files
            gone += sorted(set(made) - {f for f, _ in files})
        return ix, gone

    def merge(self, threads=16, last=0, drop=False):
        """The segments added so far as one, or only the newest `last` of them (small ones often, large ones seldom).
        Events keep their numbers, and deleted ones stay deleted, but their text stays in the files. drop: the text of
        the deleted events among them goes too, and the events after such an event get lower numbers (numbers noted
        before, as in an audit, then mean other events). A table of counts (tabulate) that has one of these segments is
        not used any more. If another Search has changed the index since this one opened it, this raises Changed and
        changes nothing"""
        with self.merging, self._or_changed():
            return self._merge(threads, last, drop)

    def _merge(self, threads, last, drop):
        from add import build, discard, finish, place, sweep

        with self.writing:
            old, ix = self.new[-last:], self.ix
            at = len(self.new) - len(old)  # their place in self.new; add() only appends to it meanwhile
            before = [p for _, x in old for p in x]
            first = ix.ndocs() - sum(os.path.getsize(p + ".doff") // 8 for p in before)  # their first event
            gone = sorted(d for d in self.dead if d >= first) if drop else []
        if len(old) < 2 and not gone:
            return
        with place(self.new_dir) as out:
            parts, took, new = [], {"all": 0}, []
            if len(gone) < ix.ndocs() - first:
                less = [d - first for d in gone]
                parts, took = build(before, out, threads, ix.mean, ix.scored, several=True, gone=less, again=True)
                finish({os.path.dirname(p) for p in set(parts) - set(before)}, threads)
                new = [out]
            with self._change():
                later = self.new[at + len(old) :]  # added since the merge began
                keep = self.ix.num_shards - len(later) - len(old)
                self.new = self.new[:at] + [(d, parts) for d in new] + later
                # deleted since the merge began: still there, with lower numbers behind the events that are gone
                self.dead = {d - bisect.bisect(gone, d) for d in self.dead.difference(gone)}
                useless = []  # files with segments that do not stay
                for k, v in self.groups.items():
                    kept = 0
                    while kept < len(v) and sum(n for _, n in v[: kept + 1]) <= at:
                        kept += 1
                    self.groups[k] = v[:kept]
                    useless += [f for f, _ in v[kept:]]
                dirs = new + [d for d, _ in later]
                ix = self.ix
                if self.table and not any(first + n <= keep for _, first, n in ix.tables):
                    # The table has a segment that does not stay. It must not be found again: another segment can look the
                    # same to it (segment_mark), as a log that is added again with another name of the same length
                    useless.append(self.table)
                    self.table, ix = None, ix.with_tables([], self.ram)
                self._state(ix.with_segments(keep, dirs, self.ram).without(sorted(self.dead)))
            # Running searches keep their open files; every segment holds its own text (text.bin). The merge is done: what
            # cannot be deleted now is no error. First what has the text of deleted events
            ix = None  # closes the files that no search uses any more
            home, left = os.path.realpath(self.new_dir), []
            ours = lambda d: os.path.dirname(os.path.realpath(d)) == home
            unused = set(before) - set(parts)  # written again without the deleted events
            # a state.json written by hand can name segments of other folders, which may belong to something else
            others = sorted({d for d in [d for d, _ in old] + [os.path.dirname(p) for p in unused] if not ours(d)})
            # what state.json names stays (discard sees to the folders): on a file system without locks another Search may
            # have written it at the same moment
            named = (self._on_disk() or b"").decode()
            unused = [p for p in unused if ours(os.path.dirname(p)) and "/".join(p.split("/")[-2:]) + '"' not in named]
            for p in unused:
                for x in (".text", ".meta", ".doff", ".moff", ".fields", ".scores"):
                    try:
                        if os.path.exists(p + x):
                            os.remove(p + x)
                    except OSError:
                        left.append(p + x)
            parted = {os.path.dirname(p) for p in unused}  # also those of segments merged before
            parted = [d[: -len(".prep")] for d in parted if re.fullmatch(r"new_\d+\.prep", os.path.basename(d))]
            left += discard(dict.fromkeys([d for d, _ in old if ours(d)] + parted))
            if drop:  # those of earlier merges can have the text as well
                left = sorted({x for x in left if os.path.lexists(x)}.union(sweep(self.new_dir)[0]))
            for f in useless:
                with contextlib.suppress(OSError):
                    _remove(f)
            if drop and left:
                warnings.warn(
                    "the merge is done, but the text of the deleted events is still on the disk, as a search has these "
                    "files open or they cannot be deleted. The next add() or merge() on this machine tries again: "
                    + ", ".join(left)
                )
            if others:
                text = ", with the text of the deleted events" if drop else ""
                warnings.warn(
                    f"the merge is done, but the segments that it replaced are still on the disk{text}: they are outside "
                    f"of {self.new_dir} and are not deleted by merge(): " + ", ".join(others)
                )
        return took

    def tabulate(self, threads=16, new=False):
        """Writes a table with the numbers of events of all frequent strings over all segments, per class of events and
        per day. Exact counts then take one look at it instead of work in every segment (python/totals.hpp says for which
        queries). Segments that are added later are counted on their own until the next call, which reads only them;
        the strings stay those of the first segment, or are chosen again with new=True. The segments are read one by
        one, so the memory it takes is that of the largest of them"""
        from add import BIN, H, finish, run

        with self.merging, self._or_changed():
            return self._tabulate(threads, new, run, finish, os.path.join(H, BIN, "ilogs_totals"))

    def _tabulate(self, threads, new, run, finish, program):
        os.makedirs(self.new_dir, exist_ok=True)
        dirs, have = self.ix.dirs, self.ix.tables
        done = have[0][2] if have and have[0][1] == 0 and not new else 0
        if done == len(dirs):
            return
        out = os.path.join(self.new_dir, f"totals_{time.time_ns()}.bin")
        old = self.table
        from_, k = old if done else None, done
        try:  # one segment after the other: the program holds the lists of all that it is given in memory
            for k in range(done, len(dirs)):
                to = out if k + 1 == len(dirs) else f"{out}.{k}"
                run(program, to, threads, *(["--add", from_] if from_ else []), dirs[k])
                if from_ not in (old, None):
                    _remove(from_)
                from_ = to
        except BaseException:
            for x in {from_, f"{out}.{k}"} - {old, None}:
                _remove(x)
            raise
        finish([out], threads)
        with self._change():
            self.table = out
            self._state(self.ix.with_tables([out], self.ram))
        if old:
            _remove(old)  # searches that still read it keep the open file

    def delete(self, events=(), **query):
        """Leaves events out of all searches and counts from now on: event ids, or everything that a search finds. Their
        text stays in the files. Returns how many are new. If another Search has changed the index since this one opened
        it, this raises Changed and changes nothing"""
        with self._change():
            ids = set(events)
            if query:
                ids |= set(self.raw(limit=self.ix.ndocs(), **{"typed": True, **query})["top"])
            n = len(self.dead)
            self.dead = self.dead | ids
            self._state(self.ix.without(sorted(self.dead)))
            return len(self.dead) - n

    def fuse(self, *parts, limit=10):
        """Several searches as one list: events that are high in many of them first (reciprocal rank fusion). A part:
        ("search" | "rank" | "like", its argument, {options}, weight)"""
        self, sc = self._still(), collections.Counter()
        for kind, arg, opt, *w in parts:
            f = {
                "search": lambda a, **k: self.raw(a, **{"typed": True, **k}),
                "like": self.like_raw,
                "rank": lambda a, **k: self.rank_raw(words(a), **k),
            }[kind]
            for n, d in enumerate(f(arg, limit=max(100, limit), **opt)["top"]):
                sc[d] += (w[0] if w else 1) / (60 + n + 1)
        o = sorted(sc.items(), key=lambda x: (-x[1], -x[0]))[:limit]
        return {"hits": self._hits({"top": [d for d, _ in o], "scores": [x for _, x in o]})}

    def raw(
        self,
        text=(),
        any=(),
        none=(),
        regex=None,
        where=None,
        limit=10,
        count=False,
        by="",
        step=1,
        ignore_case=False,
        threads=None,
        rank="",
        fuzzy="",
        typos=1,
        typed=False,
        least=0,
        share=None,
    ):
        """typed: strings and expressions as a person types them, also found where the JSON of an event has them
        escaped; otherwise exactly the stored bytes. "regex_as_text": True in the answer says that no engine accepts
        the expression (it does not parse, not even as grep reads it), so it was searched as plain text. "regex_as_grep":
        a sentence in the answer when it was read as grep does without -E, as in foo(bar. least: with
        rank, events with a lower value may be left out. share: only these segments, for some time (serve.py).
        ignore_case: for text, any, none and the expression; (?i) in an expression only for itself"""
        r = self.ix.ask(
            False,
            text,
            any,
            none,
            regex,
            where,
            limit,
            count,
            by,
            step,
            ignore_case,
            threads or self.threads,
            rank,
            fuzzy,
            typos,
            typed,
            _where,
            None,
            least,
            share,
        )  # front.hpp and py.cpp; None: something that they leave to the lines below
        return (
            self._raw(
                text,
                any,
                none,
                regex,
                where,
                limit,
                count,
                by,
                step,
                ignore_case,
                threads,
                rank,
                fuzzy,
                typos,
                typed,
                least=least,
                share=share,
            )[0]
            if r is None
            else r
        )

    def _raw(
        self,
        text,
        any,
        none,
        regex,
        where,
        limit,
        count,
        by,
        step,
        ignore_case,
        threads,
        rank,
        fuzzy,
        typos,
        typed,
        every=None,
        least=0,
        share=None,
    ):
        """raw() for all arguments, and what a snippet of its events shows. every: all events in ascending order
        (0) or the oldest so many, as {"ids", "regex_gave_up"}"""
        if step < 1:
            raise ValueError("step: at least 1")
        if fuzzy and ignore_case:
            raise ValueError("strings with typos are compared as they are: ignore_case does not go with them")
        enc = lambda x: x.encode() if isinstance(x, str) else x
        text = [text] if isinstance(text, (str, bytes)) else list(text)
        none = [none] if isinstance(none, (str, bytes)) else list(none)
        if typed:
            cl = [forms(x) for x in text] + ([[y for x in any for y in forms(x)]] if any else [])
            none = [y for x in none for y in forms(x)]
        else:
            cl = [[enc(x)] for x in text] + ([[enc(x) for x in any]] if any else [])
        cl = [[x for x in y if b"\xff" not in x and b"\xfa" not in x] or [NEVER] for y in cl]
        none = [x for x in map(enc, none) if _can(x)] if none else []
        implied = False
        prog = b""
        how = "regex"
        if regex is not None:
            regex, how = read_as(regex.decode("utf-8", "surrogateescape") if isinstance(regex, bytes) else regex)
            regex = typed_regex(regex) if typed else regex
            prog = (
                b""
                if os.environ.get("ILOGS_RX") == "4"
                else program(
                    regex.encode("utf-8", "surrogateescape"),
                    ignore_case,
                    ONE_BYTE if count or by or rank or every is not None else ONE_BYTE_NEWEST,
                )
            )
            if prog:
                implied = not cl  # the index finds the pieces itself
            else:
                c, plain, ic = literals(regex, self.ix, ignore_case)
                if ic and not ignore_case and (cl or none):
                    c, plain = [], False  # (?i) in the expression, but not for the strings next to it
                elif ic:
                    ignore_case = True
                if [] in c:
                    c = [[NEVER]]  # a piece that occurs nowhere
                if plain and c:
                    cl += c
                    regex = None  # nothing but a choice of strings
                else:
                    implied = not cl
                    cl += c
        find = dict(
            regex=enc(regex) if regex is not None else b"",
            prog=prog,
            icase=ignore_case,
            any=cl[0] if cl and regex is None and not fuzzy else [],
            fuzzy=enc(fuzzy) if regex is None else b"",
            typos=typos,
        )
        q = (cl, [enc(x) for x in none], enc(regex) if regex is not None else None, ignore_case, implied, _where(where))
        if every is None:
            r = self.ix.query(*q, limit, count, by, step, threads or self.threads, rank, enc(fuzzy), typos, prog, least,
                              share)  # fmt: skip
        else:
            ids, gave_up = self.ix.query_events(*q, threads or self.threads, enc(fuzzy), typos, prog, every)
            r = {"ids": ids, "regex_gave_up": gave_up}
        if how == "text":
            r["regex_as_text"] = True  # no engine accepts the expression: it was searched as plain text
        elif how == "grep":
            r["regex_as_grep"] = GREP
        return r, find

    def search(
        self,
        text=(),
        typed=True,
        any=(),
        none=(),
        regex=None,
        where=None,
        limit=10,
        count=False,
        by="",
        step=1,
        ignore_case=False,
        threads=None,
        rank="",
        fuzzy="",
        typos=1,
        snippet=None,
    ):
        """{"events": their number (None when not counted), "hits": [{"id", "source", "session", "line", "text"}],
        newest first}. "regex_as_text": True: the expression does not parse and was searched as plain text;
        "regex_as_grep": it was read as grep does without -E (see raw).
        With "regex_gave_up" the answer may lack so many events, which an expression with back references or atomic
        groups could not decide within a fixed number of steps (the same events on every run). An expression that takes
        too much work on these logs as a whole raises RuntimeError. A hit is a dict that reads "text" when it is first
        asked for (events have up to many MB). snippet: about so many bytes around the match as "snippet", and "match":
        from where to where it is in them (None: no condition on the text, or an expression that matches everywhere).
        The match of the expression, or else of the string with typos, or else of the first string; for an expression
        the first one to end, without parts that do not decide (such as .* at its end)"""
        a = (
            True,
            text,
            any,
            none,
            regex,
            where,
            limit,
            count,
            by,
            step,
            ignore_case,
            threads or self.threads,
            rank,
            fuzzy,
            typos,
            typed,
            _where,
            snippet,
        )
        r = self.ix.ask(*a)
        return self._shown(a) if r is None else r

    def _still(self):
        """This Search with the index of now, for a call that asks it more than once: merge(drop=True) in another thread
        gives events other numbers"""
        return copy.copy(self)

    def _shown(self, a):
        """search() by way of _raw()"""
        self = self._still()
        (_, *q, threads, rank, fuzzy, typos, typed, _, snippet) = a
        r, find = self._raw(*q, threads, rank, fuzzy, typos, typed)
        sc = r["scores"]
        shown = {
            "events": r["events"] if r["events"] >= 0 else None,
            "hits": self.ix.hits(
                r["top"],
                [round(1 / (1 + math.exp(8 - c * 16 / 255)), 4) for c in sc] if rank in SCORES else sc,
                width=snippet or 0,
                **find,
            ),
            "plan": r["plan"],
        }
        if r["regex_gave_up"]:
            shown["regex_gave_up"] = r["regex_gave_up"]
        if r.get("regex_as_text"):
            shown["regex_as_text"] = True
        if r.get("regex_as_grep"):
            shown["regex_as_grep"] = GREP
        return shown

    def many(self, queries, threads=None, raw=False):
        """search() (raw: raw()) for a list of queries, dicts of its arguments, at the same time on `threads` threads
        (each query on one): the answers in the same order"""
        one = (
            lambda text=(), typed=not raw, any=(), none=(), regex=None, where=None, limit=10, count=False, by="", step=1, ignore_case=False, rank="", fuzzy="", typos=1, snippet=None: (
                not raw,
                text,
                any,
                none,
                regex,
                where,
                limit,
                count,
                by,
                step,
                ignore_case,
                1,
                rank,
                fuzzy,
                typos,
                typed,
                _where,
                snippet,
            )
        )
        q = [one(**x) for x in queries]
        return [
            r if r is not None else self._raw(*a[1:-2])[0] if raw else self._shown(a)
            for r, a in zip(self.ix.asks(q, threads or self.threads), q)
        ]

    def count(self, text=(), by="", typed=True, **kw):
        """Exact number of matching events, or their numbers per value of a field. A warning says when an expression
        could not be decided on some events (see search), and when it does not parse and was searched as plain text"""
        r = self.raw(text, limit=0, count=True, by=by, typed=typed, **kw)
        self._warn(r, "which are not counted")
        return (
            dict(sorted(r["groups"].items(), key=lambda x: -x[1] if isinstance(x[0], str) else x[0]))
            if by
            else r["events"]
        )

    @staticmethod
    def _warn(r, missing):
        """warnings for answers that are a bare number or array and so cannot say it themselves"""
        if r["regex_gave_up"]:
            warnings.warn(
                f"the regular expression takes too much work on {r['regex_gave_up']} events, {missing}",
                RuntimeWarning,
                stacklevel=3,
            )
        if r.get("regex_as_text"):
            warnings.warn(
                "no engine accepts the regular expression: it was searched as plain text", RuntimeWarning, stacklevel=3
            )
        if r.get("regex_as_grep"):
            warnings.warn(GREP, RuntimeWarning, stacklevel=3)

    def all_events(
        self,
        text=(),
        typed=True,
        any=(),
        none=(),
        regex=None,
        where=None,
        ignore_case=False,
        threads=None,
        fuzzy="",
        typos=1,
    ):
        """The numbers of all events of a query as one ascending numpy array, by the plan of a count. For tools that
        work on whole sets of events (audits); search() is tuned for the newest few"""
        r = self._raw(text, any, none, regex, where, 0, True, "", 1, ignore_case, threads, "", fuzzy, typos, typed, 0)[
            0
        ]
        self._warn(r, "which are left out")
        return r["ids"]

    def oldest(
        self,
        text=(),
        limit=10,
        typed=True,
        any=(),
        none=(),
        regex=None,
        where=None,
        ignore_case=False,
        threads=None,
        fuzzy="",
        typos=1,
    ):
        """The numbers of the oldest `limit` events of a query, oldest first, as a numpy array. Each segment is
        searched whole, the oldest first, until there are enough"""
        if limit < 1:
            raise ValueError("limit: at least 1")
        r = self._raw(
            text, any, none, regex, where, 0, True, "", 1, ignore_case, threads, "", fuzzy, typos, typed, limit
        )[0]
        self._warn(r, "which are left out")
        return r["ids"]

    def rank_raw(
        self,
        words,
        weights=None,
        exact=None,
        text=(),
        none=(),
        where=None,
        limit=10,
        threads=None,
        idf=(),
        floor=-1,
        share=None,
    ):
        """words: whole words in any case, or with exact[i] a string as typed. idf: of each word, when these logs are
        a part of more (see "df" and "n" of the answer); floor: only higher scores count"""
        enc = lambda x: x.encode() if isinstance(x, str) else x
        text = [text] if isinstance(text, (str, bytes)) else list(text)
        none = [none] if isinstance(none, (str, bytes)) else list(none)
        w = [enc(x) for x in ([words] if isinstance(words, (str, bytes)) else words)]
        return self.ix.words(
            w,
            list(weights or [1.0] * len(w)),
            list(exact or [False] * len(w)),
            [[x if _can(x) else NEVER] for x in map(enc, text)],
            [x for x in map(enc, none) if _can(x)],
            _where(where),
            limit,
            threads or self.threads,
            list(idf),
            floor,
            share,
        )

    def _hits(self, r):
        return self.ix.hits(r["top"], [round(c, 3) for c in r["scores"]], first=True)

    def rank(self, query, **kw):
        """Best events for the words of a query (BM25, whole words in any case)"""
        self = self._still()
        return {"hits": self._hits(self.rank_raw(words(query), **kw))}

    def terms(self, events, most=25, sample=50):
        """(string, is a pair, weight): the words and pairs of neighboring words that say most about one or several
        events: in many of them, frequent there, rare in
        the logs, and in at least one other event. Of every event the first 200,000 bytes are read. Pairs with more than 20,000 matches are left out: their events are
        not stored and take long to look up"""
        return self.ix.terms(
            [events] if isinstance(events, int) else list(dict.fromkeys(events))[:sample], most
        )  # terms.hpp

    def df(self, word):
        """events with this word, in any case"""
        return self.rank_raw([word], limit=0)["df"][0]

    def like_raw(self, events, limit=10, most=25, **kw):
        w = self.terms(events, most)
        ev = {events} if isinstance(events, int) else set(events)
        if not w:
            return {"top": [], "scores": [], "plan": "nothing rare enough", "terms": []}
        r = self.rank_raw(
            [x for x, _, _ in w], [z for _, _, z in w], [two for _, two, _ in w], limit=limit + len(ev), **kw
        )
        keep = [i for i, d in enumerate(r["top"]) if d not in ev][:limit]
        return {
            "top": [r["top"][i] for i in keep],
            "scores": [r["scores"][i] for i in keep],
            "plan": r["plan"],
            "terms": [x for x, _, _ in w],
        }

    def like(self, events, **kw):
        """Best matches for the words and pairs of words of one event, or for those that several examples share (of
        more than 50 examples the first 50 are read; terms() says what is left out)"""
        self = self._still()
        return {"hits": self._hits(self.like_raw(events, **kw))}
