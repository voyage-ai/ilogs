"""What log lines say, read by form: ilogs_logs.Reader (logs.cpp) does most of the reading, and this module tells it how.

told() is what one event says, from the functions of fields.py, agents.py and forks.py. The form of an event is its JSON
with only the keys that these functions ask for, and with the values that they compare (HOW). All else is a value that
they can only pass on, or ask whether it is empty. So told() runs once per form, on marks instead of these values, and
the marks in its answer show the Reader where the values go in every other event of the form. A mark that is looked into
raises Touched: the answer then depends on the value, and Python reads the events of this form one by one, as it does
with those that logs.cpp finds odd and with logs whose forms do not repeat.

Python's "".join and re look into a string without asking it. So in the functions, join with agents._joined, and ask with
`in` before a pattern is searched. If that is forgotten, events can say something wrong. tests/test_forms.py puts odd
values at every place of every format to find it; and in every build Python reads the first events of every form and a
share of the others as well, and all of them if one differs (fields.settled).
"""

import ast, functools, marshal, os, re, sys, zlib

import orjson

import agents, fields, forks

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), os.environ.get("ILOGS_BIN", "build")))
import ilogs_logs  # noqa: E402

STRING, NUMBER, WHOLE, TIME = 1, 2, 4, 8  # compared as a string or a number; the arguments of a call; a time
SHORT = 80  # characters: a longer string is none of the words that the functions compare with
HOW = {
    **dict.fromkeys(("role type name toolName tool_name function_name custom_name tool model status from event kind recipient").split(), STRING),
    **dict.fromkeys(("exit_code", "exitCode", "depth"), NUMBER),
    **dict.fromkeys(agents.ARGUMENTS, WHOLE),
    **dict.fromkeys(fields.TIMES, TIME),
}  # fmt: skip
FREE = 1000  # events: the most that reading by form may cost before it has saved anything, see COST in logs.cpp
COLUMNS = ("source", "session", "role", "error", "model", "tool")
VALUE, SECONDS, RAW, CONTENT = 1, 2, 3, 4  # what a mark stands for, see Mold in logs.cpp


@functools.cache
def keys():
    """every key that the functions can ask for: all strings in their code that could be one"""
    texts = set()
    for m in (agents, fields, forks):
        for x in ast.walk(ast.parse(open(m.__file__).read())):
            if (
                isinstance(x, ast.Constant)
                and isinstance(x.value, str)
                and re.fullmatch(r"[@A-Za-z_][\w.-]{0,40}", x.value)
            ):
                texts.add(x.value)
    return {k: HOW.get(k, 0) for k in texts}


def told(d, raw, meta):
    """what an event says: d: its JSON or None, raw: its text, meta: the metadata of its line"""
    role, tools, error, model, seconds, calls, results, key, mark = "", [], "", "", 0, [], [], 0, 0
    if d is not None:
        role, tools, error, model, seconds = fields.fields(d)
        calls, results = agents.calls(d, seconds, raw), agents.results(d, error)
    facts = agents.swarm(d or {}, meta)
    if d is not None:
        key, mark = forks.key(d, raw, facts and facts.ident, seconds, forks.made(d, calls, results))
    if calls:
        calls = [
            (agents.call_hash(c.name, c.arguments), _number(c.ident), c.outcome, zlib.crc32(_known(c.name)))
            for c in calls
        ]
    if results:
        results = [(_number(ident), bool(failed)) for ident, failed in results]
    names = fields.named(meta.get("source")), fields.named(meta.get("session")), role, error, model
    if not facts:
        return names, tools, seconds, calls, results, (), (), (), 0, 0, key, mark
    return (
        names, tools, seconds, calls, results,
        [(agents.FIELDS.index(k), v) for k, v in facts.event.items()],
        [(agents.FIELDS.index(k), v) for k, v in facts.session.items()],
        [(a, c, True) for a, c in facts.spawned] + [(a, c, False) for a, c in facts.maybe],
        _number(facts.ident), _number(facts.parent), key, mark,
    )  # fmt: skip


def _number(ident):
    return agents.number(ident.encode()) if ident else 0


class Touched(Exception):
    pass


def _touched(*_, **__):
    raise Touched


def _known(name):
    return name.encode() if type(name) is str else _touched()


def _closed(kind, free):
    """a class like `kind` whose objects raise Touched whenever they are looked into"""
    names = [k for k in dir(kind) if k not in free and callable(getattr(kind, k))]
    empty = {
        "__eq__": lambda _, x: _touched() if x != "" else False,
        "__ne__": lambda _, x: _touched() if x != "" else True,
    }
    return type("Closed", (kind,), {**dict.fromkeys(names, _touched), **empty, "__bool__": lambda _: True})


OBJECT = {*dir(object)} - {
    "__str__",
    "__repr__",
    "__hash__",
    "__eq__",
    "__ne__",
    "__lt__",
    "__le__",
    "__gt__",
    "__ge__",
}
Closed = {kind: _closed(kind, OBJECT) for kind in (str, int, float)}


def _sign(what, leaf=0):
    return chr(0xE000 + what) + chr(0xE100 + leaf)


class Mark(Closed[str]):
    """a string, small: one that can be a name"""

    def __new__(cls, leaf, small):
        self = str.__new__(cls, _sign(VALUE, leaf))
        self.leaf, self.small = leaf, small
        return self

    __len__ = lambda self: 1 if self.small else fields.LONG + 1  # all that is asked  # noqa: E731
    __format__ = lambda self, _: "".join((self,))  # noqa: E731
    encode = lambda self, *_: "".join((self,)).encode()  # noqa: E731


class Count(Closed[int]):
    __str__ = lambda self: Mark(self.leaf, True)  # noqa: E731


class Seconds(Closed[int]):
    __format__ = lambda self, _: _sign(SECONDS, self.leaf)  # noqa: E731


def _of(kind, leaf):
    self = kind(1)
    self.leaf = leaf
    return self


class Whole:
    """a value of any type: who asks for its type looks into it"""

    __class__ = property(_touched)
    __bool__ = __eq__ = __len__ = __iter__ = __getitem__ = __contains__ = __str__ = _touched

    def __init__(self, leaf):
        self.leaf = leaf


class Time(Whole):
    __bool__ = lambda _: True  # noqa: E731
    seconds = 0


class Keys(dict):
    """an object of the event with the keys that logs.cpp looks at: only these can be asked for"""

    def __init__(self, known, some):
        super().__init__(known)
        self.some = some

    __bool__ = lambda self: self.some  # noqa: E731
    __len__ = __eq__ = __ne__ = _touched
    get = lambda self, k, other=None: dict.get(self, k, other) if k in keys() else _touched()  # noqa: E731
    __getitem__ = lambda self, k: dict.__getitem__(self, k) if k in keys() else _touched()  # noqa: E731
    __contains__ = lambda self, k: dict.__contains__(self, k) if k in keys() else _touched()  # noqa: E731


def _joined(texts):
    texts = list(texts)
    if len(texts) == 1:
        return texts[0]
    return _touched() if any(type(x) is Mark for x in texts) else "".join(texts)


class Raw:
    __bytes__ = lambda self: _sign(RAW).encode()  # noqa: E731


class Marked:
    """a copy of the JSON of an event with marks, in the order in which logs.cpp numbers the values"""

    def __init__(self):
        self.values, self.kinds = [], ""

    def leaf(self, kind, x):
        self.values.append(x)
        self.kinds += kind
        return len(self.values) - 1

    def time(self, x):
        t, seconds = Time(self.leaf("t", x)), fields.when(x)
        if seconds:
            t.seconds = _of(Seconds, t.leaf)
        return t

    def of(self, x, how=0):
        if how & WHOLE:
            return x if x is None else Whole(self.leaf("w", x))
        if isinstance(x, dict):
            return Keys({k: self.of(v, HOW.get(k, 0)) for k, v in x.items() if k in keys()}, bool(x))
        if isinstance(x, list):
            return [self.of(v, how) for v in x]
        if not x or x is True:
            return x
        if how & TIME:
            return self.time(x)
        if isinstance(x, str):
            small = len(x) <= fields.LONG
            return x if how & STRING and len(x) <= SHORT else Mark(self.leaf("s" if small else "S", x), small)
        if how & NUMBER:
            return x
        return _of(Count, self.leaf("n", x)) if type(x) is int else _of(Closed[float], self.leaf("f", x))


def _answer(d, meta):
    """told() of an event with marks: strings and what is hashed (as bytes) hold them, a hash of arguments is (name,
    value), a time -1 - value"""

    def call_hash(name, args):
        return (_known(name).decode(), args.leaf) if type(args) in (Whole, Mark) else real[1](name, args)

    def named(x):
        """JSON of a number is its text; orjson would write that of the mark"""
        plain = x is None or type(x) in (str, bool, int, float, Mark)
        return Mark(x.leaf, True) if type(x) is Count else real[5](x) if plain else _touched()

    when = lambda x: x.seconds if type(x) is Time else real[3](x)  # noqa: E731
    real = agents.number, agents.call_hash, forks.undated, fields.when, agents._joined, fields.named
    agents.number, agents.call_hash, fields.when, agents._joined, fields.named = bytes, call_hash, when, _joined, named
    forks.undated = lambda _: _sign(CONTENT).encode()
    try:
        a = told(d, Raw(), meta)
    finally:
        agents.number, agents.call_hash, forks.undated, fields.when, agents._joined, fields.named = real
    return (*a[:2], -1 - a[2].leaf if a[2] else 0, *a[3:])


def _filled(x, values, raw):
    """an answer with the values of one event"""
    if isinstance(x, bytes):
        x = re.sub(_sign(CONTENT).encode(), lambda _: forks.undated(orjson.loads(raw)), x)
        x = re.sub(_sign(RAW).encode(), lambda _: raw, x)
        x = re.sub(
            b"(\xee\x80[\x81\x82])(...)", lambda m: _value(m[1].decode(), m[2].decode(), values).encode(), x, flags=re.S
        )
        return agents.number(x)
    if isinstance(x, str):
        return re.sub("([\ue001\ue002])(.)", lambda m: _value(m[1], m[2], values), "".join((x,)), flags=re.S)
    return type(x)(_filled(y, values, raw) for y in x) if isinstance(x, (tuple, list)) else x


def _value(what, leaf, values):
    x = values[ord(leaf) - 0xE100]
    return str(fields.when(x) if what == "\ue002" else x)


def _plain(x):
    """an answer without marks that are more than strings"""
    if isinstance(x, str):
        return "".join((x,))
    return tuple(map(_plain, x)) if isinstance(x, (tuple, list)) else x


def learn(raw, line, kinds):
    """for logs.cpp: (what the event says, the answer for its form as bytes, b"": none). kinds: of the values that logs.cpp
    has found, None: the event is odd"""
    meta = orjson.loads(line)["metadata"]
    try:
        d = orjson.loads(raw) if raw[:1] == b"{" else None
    except orjson.JSONDecodeError:
        d = None
    real = told(d, raw, meta)
    if kinds is None or re.search("[\ue000-\uf8ff]", raw.decode() + line.decode()):
        return real, b""
    marked = Marked()
    try:
        m = marked.of(meta)
        a = _answer(None if d is None else marked.of(d), m)
    except (Touched, TypeError, AttributeError):
        return real, b""
    hashes = [(agents.call_hash(c[0][0], marked.values[c[0][1]]), *c[1:]) if type(c[0]) is tuple else c for c in a[3]]
    seconds = fields.when(marked.values[-1 - a[2]]) if a[2] else 0
    same = _filled((*a[:2], seconds, hashes, *a[4:]), marked.values, raw) == real
    return real, marshal.dumps(_plain(a)) if same and marked.kinds == kinds else b""


shared = None  # memory of all processes of a step: how often each form came, and the answers (Together in logs.cpp)


@functools.cache
def reader():
    r = ilogs_logs.Reader(
        keys(), len(agents.FIELDS), fields.LONG, FREE, learn, lambda name, x: agents.call_hash(name, orjson.loads(x))
    )
    if shared is not None:
        r.share(shared)
    return r


def shown(form):
    """the keys of a form, without any value of the log"""
    names, out, i = sorted(keys()), "", 0
    while i < len(form):
        c = form[i : i + 1]
        i += 1
        if c == b":":
            out += (" " if out[-1:] not in "{[" else "") + names[form[i] + 256 * form[i + 1]]
            i += 2
        elif c == b"=":  # a string with its length
            i += 2 + form[i] + 256 * form[i + 1]
        elif c == b"#":
            i = form.index(b";", i) + 1
        elif c in (b"{", b"}", b"[", b"]"):
            out += c.decode()
    return out if len(out) <= 300 else out[:300] + ".."


def read(text, start, end, meta, meta_at, by_python=False):
    """what the events say, as ilogs_logs.Reader.read"""
    return reader().read(text, start, end, meta, meta_at, by_python)
