"""State formulae (propositional) and bounded history formulae X, U<=k, R<=k.

Each history formula offers two evaluators that must agree:
  * holds(model, states): direct semantics on a history s_0 .. s_k (Def. 8);
  * a monitor (init/step/accept) used by the dynamic-programming engine.
"""
from dataclasses import dataclass


class StateFormula:
    def eval(self, model, s) -> bool:
        raise NotImplementedError


@dataclass(frozen=True)
class Prop(StateFormula):
    name: str

    def eval(self, model, s):
        return self.name in model.labels[s]


@dataclass(frozen=True)
class Const(StateFormula):
    value: bool

    def eval(self, model, s):
        return self.value


TRUE, FALSE = Const(True), Const(False)


@dataclass(frozen=True)
class Not(StateFormula):
    f: StateFormula

    def eval(self, model, s):
        return not self.f.eval(model, s)


@dataclass(frozen=True)
class And(StateFormula):
    l: StateFormula
    r: StateFormula

    def eval(self, model, s):
        return self.l.eval(model, s) and self.r.eval(model, s)


@dataclass(frozen=True)
class Or(StateFormula):
    l: StateFormula
    r: StateFormula

    def eval(self, model, s):
        return self.l.eval(model, s) or self.r.eval(model, s)


OPEN, SAT, FAIL = 0, 1, 2


@dataclass(frozen=True)
class Next:
    f: StateFormula

    def holds(self, model, states):
        return len(states) > 1 and self.f.eval(model, states[1])

    def init(self, model, s0):
        return OPEN

    def step(self, model, status, i, s):
        if status != OPEN or i != 1:
            return status
        return SAT if self.f.eval(model, s) else FAIL

    def accept(self, status):
        return status == SAT


@dataclass(frozen=True)
class Until:
    """phi1 U<=k phi2: exists 0 < i <= k with phi2 at i and phi1 at all j < i."""
    phi1: StateFormula
    phi2: StateFormula
    k: int

    def holds(self, model, states):
        last = min(self.k, len(states) - 1)
        return any(self.phi2.eval(model, states[i]) and
                   all(self.phi1.eval(model, states[j]) for j in range(i))
                   for i in range(1, last + 1))

    def init(self, model, s0):
        return OPEN if self.phi1.eval(model, s0) else FAIL

    def step(self, model, status, i, s):
        if status != OPEN or i > self.k:
            return status
        if self.phi2.eval(model, s):
            return SAT
        return OPEN if self.phi1.eval(model, s) else FAIL

    def accept(self, status):
        return status == SAT


@dataclass(frozen=True)
class Release:
    """phi1 R<=k phi2: for all 0 < i <= k, phi2 at i or phi1 at some j < i."""
    phi1: StateFormula
    phi2: StateFormula
    k: int

    def holds(self, model, states):
        last = min(self.k, len(states) - 1)
        return all(self.phi2.eval(model, states[i]) or
                   any(self.phi1.eval(model, states[j]) for j in range(i))
                   for i in range(1, last + 1))

    def init(self, model, s0):
        return SAT if self.phi1.eval(model, s0) else OPEN

    def step(self, model, status, i, s):
        if status != OPEN or i > self.k:
            return status
        if not self.phi2.eval(model, s):
            return FAIL
        return SAT if self.phi1.eval(model, s) else OPEN

    def accept(self, status):
        return status != FAIL


def eventually(f, k):
    """<>_{<=k} f = true U<=k f."""
    return Until(TRUE, f, k)


def always(f, k):
    """[]_{<=k} f = false R<=k f."""
    return Release(FALSE, f, k)
