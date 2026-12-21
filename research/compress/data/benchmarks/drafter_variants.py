"""Drafter policies evaluated with data/benchmarks/sim_drafter.py."""
from ilogs.cpu.induction_lookup import Drafter


class LockingGate(Drafter):
    """The v2 policy: a closed gate never probes or decays, so it can lock shut."""

    PROBE, DECAY = 0, 0


class Resync(Drafter):
    """After a mismatch, keep following the same earlier occurrence, skipping
    the token that differed (a substituted field of equal token length)."""

    ORDERS = (4, 3, 2)

    def __init__(self, max_draft, orders=None):
        if orders:
            self.ORDERS = orders
        super().__init__(max_draft)
        self.source = None  # index in tokens the last draft was copied from
        self.round_start = 0
        self.hits["resync"] = self.tries["resync"] = 0

    def _gate(self, key):
        h, t = self.hits[key], self.tries[key]
        return 5 * (2 * h + 1) > 2 * (2 * t + 2)

    def draft(self, limit):
        coded_last_round = len(self.tokens) - self.round_start
        pointer = None if self.source is None else self.source + coded_last_round
        self.round_start = len(self.tokens)
        self.source, self.last_order = None, None
        limit = min(limit, self.max_draft)
        if limit < 1:
            return []
        tokens = self.tokens
        for order in self.ORDERS:
            if len(tokens) < order:
                continue
            start = self.tables[order].get(tuple(tokens[len(tokens) - order:]))
            if start is None:
                continue
            if not self._gate(order):
                break
            self.last_order, self.source = order, start
            return tokens[start:start + limit]
        if pointer is not None and pointer < len(tokens) and self._gate("resync"):
            self.last_order, self.source = "resync", pointer
            return tokens[pointer:pointer + limit]
        return []




class Probe(Drafter):  # prototype of the v3 policy now in ilogs.cpu.induction_lookup
    """Gate that cannot lock shut: when closed, still draft on every
    PROBE-th opportunity, and halve the counts every DECAY tries so the
    estimate follows recent data. Optionally widen the draft after a fully
    accepted round (long = max_draft when the previous draft was all right)."""

    PROBE, DECAY = 8, 64

    def __init__(self, max_draft, short=None):
        super().__init__(max_draft)
        self.short = short or max_draft
        self.skipped = {o: 0 for o in self.ORDERS}
        self.all_right = False
        self.round_start, self.last_len = 0, 0

    def draft(self, limit):
        if self.last_len:
            self.all_right = len(self.tokens) - self.round_start > self.last_len
        self.round_start, self.last_len = len(self.tokens), 0
        self.last_order = None
        size = self.max_draft if self.all_right else self.short
        limit = min(limit, size)
        if limit < 1:
            return []
        tokens = self.tokens
        for order in self.ORDERS:
            if len(tokens) < order:
                continue
            start = self.tables[order].get(tuple(tokens[len(tokens) - order:]))
            if start is None:
                continue
            h, t = self.hits[order], self.tries[order]
            if 5 * (2 * h + 1) <= 2 * (2 * t + 2):
                self.skipped[order] += 1
                if self.skipped[order] % self.PROBE:
                    return []
            self.last_order = order
            out = tokens[start:start + limit]
            self.last_len = len(out)
            return out
        return []

    def record(self, first_guess_right):
        super().record(first_guess_right)
        o = self.last_order
        if o is not None and self.tries[o] >= self.DECAY:
            self.tries[o] //= 2
            self.hits[o] //= 2


VARIANTS = {
    "v2 locking gate": lambda: LockingGate(15),
    "v3 probe (default)": lambda: Drafter(15),
    "resync": lambda: Resync(15),
    "probe 15/31": lambda: Probe(31, short=15),
    "probe 7/15": lambda: Probe(15, short=7),
}
