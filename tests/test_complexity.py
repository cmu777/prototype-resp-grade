"""Checks behind the complexity theorem: the 3-SAT reduction and the
polynomial-time case Gamma = Ag with deterministic transitions."""
import random
from itertools import product

from respmeasure import Prop, eventually, plan_from_words, car, cpr, ccr
from respmeasure.examples import cpd, random_model, sat_model
from tests.test_properties import random_history_formula, random_plan


def satisfiable(n, clauses):
    return any(all(any((l > 0) == bool(bits[abs(l) - 1]) for l in c) for c in clauses)
               for bits in product((0, 1), repeat=n))


def random_cnf(rng, n, m):
    return [[rng.choice((1, -1)) * v for v in rng.sample(range(1, n + 1), min(3, n))]
            for _ in range(m)]


def test_sat_reduction():
    rng = random.Random(2)
    seen = {True: 0, False: 0}
    for _ in range(60):
        n, m = rng.randint(1, 4), rng.randint(1, 8)
        clauses = random_cnf(rng, n, m)
        G, s0 = sat_model(n, clauses)
        pi = plan_from_words(2, {0: 'B' * n})
        psi = eventually(Prop('fail'), n)
        expected = satisfiable(n, clauses)
        seen[expected] += 1
        for check in (car, cpr, ccr):
            assert check(G, s0, 0, {0}, pi, psi) == expected
    assert seen[True] and seen[False]


def test_fast_avoid_matches_enumeration():
    rng = random.Random(4)
    for G, s0 in [cpd(2), cpd(3)] + [random_model(6, branching=1, seed=s) for s in range(4)]:
        acts = G.actions
        for _ in range(40):
            k = rng.randint(1, 3)
            psi = (random_history_formula(rng, k) if acts == ('C', 'D')
                   else eventually(Prop('p'), k))
            pi = plan_from_words(G.n, {a: ''.join(rng.choice(acts) for _ in range(k))
                                       for a in range(G.n)})
            Ag = set(range(G.n))
            for check in (car, cpr, ccr):
                assert check(G, s0, 0, Ag, pi, psi, fast=True) == \
                    check(G, s0, 0, Ag, pi, psi, fast=False)
