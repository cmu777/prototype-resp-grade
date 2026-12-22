"""Qualitative CAR, CPR and CCR (Defs. 10-12, Algorithm 1)."""
from itertools import combinations

from .plans import compatible
from .shares import tally


def _guarantees(model, s0, plan, J, psi, engine):
    return tally(model, s0, plan, J, psi, None, engine).n_viol == 0


def _surely_violates(model, s0, plan, J, psi, engine):
    return tally(model, s0, plan, J, psi, None, engine).n_sat == 0


def coalitions_with(i, Gamma):
    rest = sorted(set(Gamma) - {i})
    for r in range(len(rest) + 1):
        for c in combinations(rest, r):
            yield frozenset(c) | {i}


def avoid(model, s0, plan, K, Gamma, psi, engine='dp', fast=True):
    """Avoid(K): some plan for Gamma agreeing with pi on K surely violates psi.

    If Gamma = Ag and delta is deterministic, every plan has a single history, so
    this holds iff some history consistent with pi|_K violates psi: one DP pass.
    Otherwise, the plans of Plan_pi^<K> are enumerated one at a time.
    """
    if fast and set(Gamma) == set(range(model.n)) and model.is_deterministic():
        return tally(model, s0, plan, K, psi, None, engine).n_viol > 0
    return any(_surely_violates(model, s0, p, Gamma, psi, engine)
               for p in compatible(plan, K, Gamma, model.actions))


def car(model, s0, i, Gamma, plan, psi, engine='dp', fast=True):
    return (_guarantees(model, s0, plan, {i}, psi, engine) and
            avoid(model, s0, plan, set(), Gamma, psi, engine, fast))


def cpr(model, s0, i, Gamma, plan, psi, engine='dp', fast=True):
    return (_guarantees(model, s0, plan, Gamma, psi, engine) and
            avoid(model, s0, plan, set(Gamma) - {i}, Gamma, psi, engine, fast))


def ccr(model, s0, i, Gamma, plan, psi, engine='dp', fast=True):
    # Sure(pi, J, psi) for some J subset of Gamma implies Sure(pi, Gamma, psi)
    return any(_guarantees(model, s0, plan, J, psi, engine) and
               avoid(model, s0, plan, J - {i}, Gamma, psi, engine, fast)
               for J in coalitions_with(i, Gamma))
