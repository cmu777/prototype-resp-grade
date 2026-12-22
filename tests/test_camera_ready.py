"""Checks for the statements added in the camera-ready and full versions:
NP-hardness of degree thresholds, the preemption example, the CCR characterisation
of Theorem 1(2), the swing/Banzhaf reading of d_J, the additive reading of degrees
and the comparison with adversarial Shapley values."""
import random
from itertools import combinations, product
from math import factorial

import pytest

from respmeasure import (Prop, Profile, always, eventually, plan_from_words,
                         car, cpr, ccr, degree_car, degree_cpr, degree_ccr)
from respmeasure.examples import corridor, random_model
from respmeasure.model import Model
from respmeasure.qualitative import coalitions_with
from respmeasure.shares import ratios, tally
from tests.test_complexity import random_cnf, satisfiable


def threshold_model(n_vars, clauses):
    """Hardness gadget for degree thresholds. Agent 0 sets x_1..x_n; agent 1 picks a
    clause at step 0 (action a_r picks clause r mod m). Playing neither T nor F leads
    to 'bad' (labelled fail), except at step 0, where it leads to 'good' instead if
    agent 1's action is in the second half. So the plan B^n has share exactly 1/2."""
    m = len(clauses)
    N = max(4, m + m % 2)
    acts = ('T', 'F') + tuple(f'b{r}' for r in range(N - 2))
    idx = {a: r for r, a in enumerate(acts)}
    states = ['s0', 'bad', 'good'] + [f'{c}|{v}|{j}' for c in range(m) for v in (0, 1)
                                      for j in range(1, n_vars + 1)]

    def sat(c, var, val):
        return (var if val == 'T' else -var) in clauses[c]

    delta = {}
    for s in states:
        for a in product(acts, repeat=2):
            if s in ('bad', 'good') or s.endswith(f'|{n_vars}'):
                t = s
            elif s == 's0':
                r = idx[a[1]]
                if a[0] in ('T', 'F'):
                    t = f'{r % m}|{int(sat(r % m, 1, a[0]))}|1'
                else:
                    t = 'bad' if r < N // 2 else 'good'
            else:
                c, v, j = map(int, s.split('|'))
                t = (f'{c}|{int(v or sat(c, j + 1, a[0]))}|{j + 1}'
                     if a[0] in ('T', 'F') else 'bad')
            delta[(s, a)] = [(t, 1.0)]
    labels = {s: frozenset({'fail'}) if s == 'bad' or s.endswith(f'|0|{n_vars}')
              else frozenset() for s in states}
    return Model(2, states, acts, delta, labels), 's0'


def test_threshold_hardness():
    rng = random.Random(7)
    seen = {True: 0, False: 0}
    eps = 1e-9
    for t in range(40):
        n = rng.randint(1, 3)
        clauses = random_cnf(rng, n, rng.randint(1, 6))
        G, s0 = threshold_model(n, clauses)
        psi = eventually(Prop('fail'), n)
        prof = Profile.uniform(G)
        yes = satisfiable(n, clauses)
        seen[yes] += 1
        pi = {'one': plan_from_words(2, {0: ['b0'] * n}),
              'all': plan_from_words(2, {0: ['b0'] * n, 1: [G.actions[-1]] * n})}
        one = [f(G, s0, 0, {0}, pi['one'], psi, prof)
               for f in (degree_car, degree_cpr, degree_ccr)]
        for d in one:
            for m in '#P':
                assert (d[m] >= .5 - eps) == yes
        for m in '#P':
            assert (degree_car(G, s0, 0, {0, 1}, pi['all'], psi, prof)[m] >= .5 - eps) == yes
            assert (degree_ccr(G, s0, 0, {0, 1}, pi['all'], psi, prof)[m] >= .25 - eps) == yes
            assert degree_cpr(G, s0, 0, {0, 1}, pi['all'], psi, prof)[m] in (0.0, 1.0)
    assert seen[True] and seen[False]


def test_ccr_iff_some_dj_is_one():
    """Gamma = Ag, deterministic delta: CCR iff d_J = 1 for some J (no extra condition)."""
    from respmeasure.degrees import _car_within
    rng = random.Random(11)
    seen = {True: 0, False: 0}
    for t in range(150):
        G, s0 = random_model(5, branching=1, seed=t) if t % 2 else corridor(3)
        k = rng.randint(1, 3)
        psi = rng.choice([eventually, always])(Prop('p' if t % 2 else 'pass1'), k)
        pi = plan_from_words(G.n, {a: ''.join(rng.choice(G.actions) for _ in range(k))
                                   for a in range(G.n)})
        Ag = set(range(G.n))
        ds = [_car_within(G, s0, 0, J, pi, psi, None, 'dp', {}) for J in coalitions_with(0, Ag)]
        q = ccr(G, s0, 0, Ag, pi, psi)
        seen[q] += 1
        assert q == any(abs(d['#'] - 1) < 1e-12 for d in ds)
    assert seen[True] and seen[False]


def suzy_billy():
    """Agent 0 = Suzy, agent 1 = Billy; T = throw, W = wait; two steps."""
    acts = ('T', 'W')
    delta = {(s, a): [('broken' if s == 'broken' or 'T' in a else 'intact', 1.0)]
             for s in ('intact', 'broken') for a in product(acts, repeat=2)}
    return Model(2, ['intact', 'broken'], acts, delta,
                 {'intact': frozenset(), 'broken': frozenset({'broken'})}), 'intact'


def test_preemption():
    G, s0 = suzy_billy()
    Ag = {0, 1}
    pi = plan_from_words(2, {0: 'TW', 1: 'WT'})
    early = eventually(Prop('broken'), 1)      # broken after the first step
    late = eventually(Prop('broken'), 2)
    for i in Ag:
        assert car(G, s0, i, Ag, pi, late) and not cpr(G, s0, i, Ag, pi, late)
        assert ccr(G, s0, i, Ag, pi, late)
        assert set(degree_car(G, s0, i, Ag, pi, late).values()) == {1.0}
        assert set(degree_cpr(G, s0, i, Ag, pi, late).values()) == {0.0}
        assert set(degree_ccr(G, s0, i, Ag, pi, late).values()) == {0.5}
    for f in (degree_car, degree_cpr, degree_ccr):
        assert set(f(G, s0, 0, Ag, pi, early).values()) == {1.0}
        assert set(f(G, s0, 1, Ag, pi, early).values()) == {0.0}


@pytest.mark.parametrize('t', [1, 2, 3, 5])
def test_example_dcar_ccr(t):
    """CCR degree of A1 for always<=t collision is (1 + 2^-t)/2 under counting."""
    G, s0 = corridor(2)
    pi = plan_from_words(2, {0: 'C' * t, 1: 'C' * t})
    d = degree_ccr(G, s0, 0, {0, 1}, pi, always(Prop('collision'), t))
    assert abs(d['#'] - (1 + 2 ** -t) / 2) < 1e-12
    for op in (always, eventually):
        c = degree_cpr(G, s0, 0, {0, 1}, pi, op(Prop('collision'), t))
        assert set(c.values()) == {1.0}


def shapley(G, s0, i, pi, psi, k):
    """Adversarial Shapley value for deterministic delta: v(C) = 1 iff C's part of
    the plan guarantees psi (the other agents minimise)."""
    Ag, n = range(G.n), G.n

    def v(C):
        return float(ratios(tally(G, s0, pi, set(C), psi, None, 'dp', {}))['#'] == 1.0)
    rest = [a for a in Ag if a != i]
    return sum(factorial(r) * factorial(n - r - 1) / factorial(n) * (v(C + (i,)) - v(C))
               for r in range(n) for C in combinations(rest, r))


def test_shapley_column():
    from respmeasure import Next, Or
    G, s0 = corridor(2)
    col, idle, pass2 = Prop('collision'), Prop('idle'), Prop('pass2')
    t = 4
    go = plan_from_words(2, {0: 'C' * t, 1: 'C' * t})
    alt = plan_from_words(2, {0: 'CDCD', 1: 'CDCD'})
    assert shapley(G, s0, 0, plan_from_words(2, {0: 'D', 1: 'C'}), Next(Or(idle, pass2)), 1) == 1
    assert shapley(G, s0, 0, go, always(col, t), t) == .5
    assert shapley(G, s0, 0, go, eventually(col, t), t) == .5
    assert shapley(G, s0, 0, alt, always(Or(idle, col), t), t) == .5
