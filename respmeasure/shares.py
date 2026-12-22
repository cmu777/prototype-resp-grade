"""Outcome shares (Def. 13) mu^X_psi(pi', J) = X(Hist_{pi'|J} & L_psi) / X(Hist_{pi'|J}).

`tally` returns (#sat, #viol, P(sat), P(viol)) over the histories of length
|pi'| in which the agents of J follow pi'. Two engines compute it:
  * 'enum': enumerates the histories one by one, as Algorithm 2 does;
  * 'dp':   forward dynamic programming over (state, monitor status) pairs,
            polynomial in |S|, |pi'| and the number of joint actions.
"""
from collections import defaultdict
from math import log2
from typing import Dict, Iterable, NamedTuple, Optional

from .plans import Plan, restrict

MEASURES = ('#', 'P', 'H')


class Tally(NamedTuple):
    n_sat: int
    n_viol: int
    p_sat: float
    p_viol: float


def _weight(profile, s, a):
    return 1.0 if profile is None else profile.joint(s, a)


def _tally_enum(model, s0, steps, psi, profile) -> Tally:
    k = len(steps)
    acc = [0, 0, 0.0, 0.0]
    states = [s0]

    def rec(j, prob):
        s = states[-1]
        if j == k:
            if psi.holds(model, states):
                acc[0] += 1
                acc[2] += prob
            else:
                acc[1] += 1
                acc[3] += prob
            return
        for a in model.joint_actions(steps[j]):
            w = prob * _weight(profile, s, a)
            for s2, q in model.successors(s, a):
                states.append(s2)
                rec(j + 1, w * q)
                states.pop()

    rec(0, 1.0)
    return Tally(*acc)


def _tally_dp(model, s0, steps, psi, profile) -> Tally:
    layer = {(s0, psi.init(model, s0)): (1, 1.0)}
    for j, fixed in enumerate(steps):
        nxt = defaultdict(lambda: [0, 0.0])
        acts = model.joint_actions(fixed)
        for (s, st), (c, p) in layer.items():
            for a in acts:
                w = p * _weight(profile, s, a)
                for s2, q in model.successors(s, a):
                    e = nxt[(s2, psi.step(model, st, j + 1, s2))]
                    e[0] += c
                    e[1] += w * q
        layer = nxt
    acc = [0, 0, 0.0, 0.0]
    for (_, st), (c, p) in layer.items():
        if psi.accept(st):
            acc[0] += c
            acc[2] += p
        else:
            acc[1] += c
            acc[3] += p
    return Tally(*acc)


ENGINES = {'enum': _tally_enum, 'dp': _tally_dp}


def tally(model, s0, plan: Plan, J: Iterable[int], psi, profile=None,
          engine: str = 'dp', cache: Optional[Dict] = None) -> Tally:
    steps = restrict(plan, J)
    key = (steps, engine)
    if cache is not None and key in cache:
        return cache[key]
    t = ENGINES[engine](model, s0, steps, psi, profile)
    if cache is not None:
        cache[key] = t
    return t


def ratios(t: Tally, neg: bool = False) -> Dict[str, float]:
    """mu^X for X = counting (#), probability (P) and entropy H_k (H)."""
    good, bad = (t.n_viol, t.n_sat) if neg else (t.n_sat, t.n_viol)
    pgood, pbad = (t.p_viol, t.p_sat) if neg else (t.p_sat, t.p_viol)
    total = good + bad
    ptotal = pgood + pbad
    return {'#': good / total,
            'P': pgood / ptotal if ptotal > 0 else 0.0,
            # H_k(A)/H_k(B): the common factor 1/k cancels
            'H': log2(1 + good) / log2(1 + total)}


def share(model, s0, plan, J, psi, profile=None, neg=False, engine='dp'):
    return ratios(tally(model, s0, plan, J, psi, profile, engine), neg)
