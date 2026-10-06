"""Degrees of CAR, CPR and CCR (Defs. "CAR/CPR/CCR degrees", Algorithm 2).

Each function returns {'#': ..., 'P': ..., 'H': ...}.
"""
from .plans import deviations
from .qualitative import coalitions_with
from .shares import MEASURES, ratios, tally


def _car_within(model, s0, i, J, plan, psi, profile, engine, cache):
    """d_J: (a - b) / (1 - b), b = share of i's least favourable deviation."""
    a = ratios(tally(model, s0, plan, J, psi, profile, engine, cache))
    b = dict(a)
    for p in deviations(plan, i, model.actions):
        r = ratios(tally(model, s0, p, J, psi, profile, engine, cache))
        for m in MEASURES:
            b[m] = min(b[m], r[m])
        if all(b[m] == 0.0 for m in MEASURES):
            break  # shares are non-negative: the minimum is reached
    return {m: (a[m] - b[m]) / (1 - b[m]) if b[m] < 1 else 0.0 for m in MEASURES}


def degree_car(model, s0, i, Gamma, plan, psi, profile=None, engine='dp'):
    return _car_within(model, s0, i, {i}, plan, psi, profile, engine, {})


def degree_cpr(model, s0, i, Gamma, plan, psi, profile=None, engine='dp'):
    cache = {}
    a = ratios(tally(model, s0, plan, Gamma, psi, profile, engine, cache), neg=True)
    b = dict(a)
    for p in deviations(plan, i, model.actions):
        r = ratios(tally(model, s0, p, Gamma, psi, profile, engine, cache), neg=True)
        for m in MEASURES:
            b[m] = max(b[m], r[m])
        if all(b[m] == 1.0 for m in MEASURES):
            break  # shares are at most 1: the maximum is reached
    return {m: b[m] - a[m] for m in MEASURES}


def degree_ccr(model, s0, i, Gamma, plan, psi, profile=None, engine='dp'):
    cache = {}
    Js = list(coalitions_with(i, Gamma))
    total = {m: 0.0 for m in MEASURES}
    for J in Js:
        d = _car_within(model, s0, i, J, plan, psi, profile, engine, cache)
        for m in MEASURES:
            total[m] += d[m]
    return {m: total[m] / len(Js) for m in MEASURES}
