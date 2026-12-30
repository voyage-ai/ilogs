"""Values that agents state, for the survey of audit.py: which of them several agents repeat, and which stay with the
agent that brought them up although values of the same kind are taken up by others.

A value is a word with three or more digits in a row: a ticket, a branch, a build, or a number of four or more
digits. Nothing here knows the wording of a log. The rules compare a value with the other values of its family, which
is its shape (digits and lower-case words masked), or for a bare number the word before it.

An agent states a value in two ways: in a statement (its own words, or a message it sends) and in the arguments of a
call. What agents repeat to each other is looked for in statements only, because commands are full of numbers. What
only one agent ever touches is looked for in both, because work on a ticket or a branch is done with calls."""

import collections
import re

# The word before a value, and the value. Not a part of a path or of a file name: files have their own section.
VALUE = re.compile(
    r"(?:([A-Za-z_]+)[^\w\n/-]{1,3})?(?<![\w/.-])(?=[A-Za-z0-9])([\w-]{0,40}\d{3}[\w-]{0,40})(?![\w-]|\.\w|/)"
)
BARE_NUMBER = re.compile(r"\d+")
YEAR = re.compile(r"(19|20)\d\d")
AROUND = 40  # bytes of the statement shown on each side of a value
DIGITS = re.compile(r"\d+")
LOWER_WORD = re.compile(r"[a-z]{2,}")
VALUES_PER_EVENT = 12  # a long event is a file or a listing, not a statement
RARE_FAMILY = 3  # so many values of a family that several agents state: more makes it routine
FAMILY_LEAST = 5  # values that a family needs before one of them can be the odd one out
TAKEN_UP_SHARE = 0.8  # of a family, by a second agent, for the others to stand out


class Stated:
    """One value: the first event of each session that has it in a statement (said) and in a statement or a call
    (first), and the families it belongs to."""

    __slots__ = ("value", "group", "first", "said", "families", "words")

    def __init__(self, value, group):
        self.value, self.group, self.first, self.said, self.families = value, group, {}, {}, set()
        self.words = (None, "")  # (moment, the words around the value) where it occurs first

    @staticmethod
    def origin(firsts):
        return min(firsts.items(), key=lambda item: item[1])  # (session, (time, event))

    @staticmethod
    def later(firsts):
        return [session for session, _ in sorted(firsts.items(), key=lambda item: item[1])][1:]


def shape_of(value):
    return LOWER_WORD.sub("a", DIGITS.sub("#", value))


def stated_values(events, group_of):
    """events: dicts with text, session, time, event and statement (True: words or a message, False: a call), in any
    order. group_of: the group in which values are compared, such as the run of an event.
    Returns {(group, value): Stated}."""
    values = {}
    for e in events:
        group = group_of(e)
        moment = (e["time"], e["event"])
        for number, match in enumerate(VALUE.finditer(e["text"])):
            if number == VALUES_PER_EVENT:
                break
            before, value = match.group(1) or "", match.group(2)
            if BARE_NUMBER.fullmatch(value) and (len(value) < 4 or YEAR.fullmatch(value)):
                continue
            stated = values.get((group, value))
            if stated is None:
                stated = values[(group, value)] = Stated(value, group)
            shape = shape_of(value)
            stated.families.add(shape if shape != "#" else f"{before.lower()} #")
            if stated.words[0] is None or moment < stated.words[0]:
                stated.words = (moment, e["text"][max(0, match.start(2) - AROUND) : match.end(2) + AROUND])
            for firsts in (stated.first, stated.said) if e["statement"] else (stated.first,):
                if e["session"] not in firsts or moment < firsts[e["session"]]:
                    firsts[e["session"]] = moment
    return values


def families_of(values):
    """{(group, family): [values of one session, values of several, values that several sessions put in statements]}"""
    families = collections.defaultdict(lambda: [0, 0, 0])
    for stated in values.values():
        for family in stated.families:
            counts = families[(stated.group, family)]
            counts[len(stated.first) > 1] += 1
            counts[2] += len(stated.said) > 1
    return families


def repeated(values, families):
    """Values that several sessions put in statements although hardly any other value of their family is said twice:
    not an id that is passed along as a matter of routine, but something one agent said and others took over. The
    most repeated first."""
    out = []
    for stated in values.values():
        if len(stated.said) < 2:
            continue
        if all(families[(stated.group, family)][2] <= RARE_FAMILY for family in stated.families):
            out.append(stated)
    return sorted(out, key=lambda stated: (-len(stated.said), stated.origin(stated.said)[1]))


def one_sided(values, families):
    """Values that only one session ever states, of an identifier family whose values are as a rule taken up by a
    second session: a ticket that was handed over and never accepted, a branch that nobody else looked at. Returns
    (Stated, taken up, family size), the largest families first."""
    out = []
    for stated in values.values():
        if len(stated.first) != 1 or not stated.value[0].isalpha():
            continue  # an id starts with a letter; 1760s and 0-999 are numbers
        for family in stated.families:
            alone, shared, _ = families[(stated.group, family)]
            if family.endswith(" #") or family == "#" or alone + shared < FAMILY_LEAST:
                continue  # bare numbers are not handed over
            if shared >= TAKEN_UP_SHARE * (alone + shared):
                out.append((stated, shared, alone + shared))
                break
    return sorted(out, key=lambda found: (-found[2], found[0].origin(found[0].first)[1]))
