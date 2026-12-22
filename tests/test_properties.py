"""Engine agreement, monitor vs. direct semantics, and Theorem 1 on random instances."""
import random
from itertools import product

import pytest

from respmeasure import (And, Not, Or, Prop, Profile, Next, Until, Release, TRUE, FALSE,
                         plan_from_words, car, cpr, ccr, degree_car, degree_cpr, degree_ccr)
from respmeasure.examples import cpd, noisy_cpd, random_model
from respmeasure.formula import OPEN
from respmeasure.shares import tally

ATOMS = [Prop('coop1'), Prop('coop2'), Prop('reward'), Prop('fine'), TRUE, FALSE]


def random_state_formula(rng, depth=2):
    if depth == 0 or rng.random() < .4:
        return rng.choice(ATOMS)
    op = rng.choice(['not', 'and', 'or'])
    if op == 'not':
        return Not(random_state_formula(rng, depth - 1))
    ctor = And if op == 'and' else Or
    return ctor(random_state_formula(rng, depth - 1), random_state_formula(rng, depth - 1))


def random_history_formula(rng, k):
    kind = rng.choice(['next', 'until', 'release'])
    if kind == 'next':
        return Next(random_state_formula(rng))
    ctor = Until if kind == 'until' else Release
    return ctor(random_state_formula(rng), random_state_formula(rng), rng.randint(1, k + 1))


def random_plan(rng, n, k, coalition):
    return plan_from_words(n, {i: ''.join(rng.choice('CD') for _ in range(k)) for i in coalition})


def test_monitor_matches_semantics():
    rng = random.Random(3)
    G, _ = cpd(2)
    for _ in range(500):
        k = rng.randint(1, 4)
        psi = random_history_formula(rng, k)
        states = [rng.choice(G.states) for _ in range(k + 1)]
        st = psi.init(G, states[0])
        for i, s in enumerate(states[1:], start=1):
            st = psi.step(G, st, i, s)
        assert psi.accept(st) == psi.holds(G, states)


@pytest.mark.parametrize('make', [lambda: cpd(2), lambda: noisy_cpd(2, .2)])
def test_engines_agree(make):
    rng = random.Random(5)
    G, s0 = make()
    prof = Profile.constant([{'C': .7, 'D': .3}, {'C': .4, 'D': .6}])
    for _ in range(60):
        k = rng.randint(1, 3)
        psi = random_history_formula(rng, k)
        pi = random_plan(rng, 2, k, [0, 1])
        J = rng.choice([set(), {0}, {1}, {0, 1}])
        a = tally(G, s0, pi, J, psi, prof, 'enum')
        b = tally(G, s0, pi, J, psi, prof, 'dp')
        assert a.n_sat == b.n_sat and a.n_viol == b.n_viol
        assert abs(a.p_sat - b.p_sat) < 1e-12 and abs(a.p_viol - b.p_viol) < 1e-12


def test_random_models_engines_agree():
    rng = random.Random(9)
    for seed in range(5):
        G, s0 = random_model(5, seed=seed)
        prof = Profile.uniform(G)
        for _ in range(20):
            k = rng.randint(1, 3)
            psi = Until(TRUE, Prop('p'), k) if rng.random() < .5 else Release(FALSE, Prop('p'), k)
            pi = plan_from_words(2, {i: ''.join(rng.choice('ab') for _ in range(k)) for i in (0, 1)})
            for f in (degree_car, degree_cpr, degree_ccr):
                d1 = f(G, s0, 0, {0, 1}, pi, psi, prof, 'enum')
                d2 = f(G, s0, 0, {0, 1}, pi, psi, prof, 'dp')
                assert all(abs(d1[m] - d2[m]) < 1e-12 for m in d1)


def test_theorem1():
    """Range, CAR/CCR => degree 1 (converse for Gamma = Ag, deterministic), CPR <=> 1."""
    rng = random.Random(11)
    for make, det in [(lambda: cpd(2), True), (lambda: noisy_cpd(2, .2), False)]:
        G, s0 = make()
        prof = Profile.constant([{'C': .6, 'D': .4}] * 2)
        for _ in range(150):
            k = rng.randint(1, 3)
            psi = random_history_formula(rng, k)
            Gamma = rng.choice([{0}, {0, 1}])
            pi = random_plan(rng, 2, k, sorted(Gamma))
            dc = degree_car(G, s0, 0, Gamma, pi, psi, prof)
            dp_ = degree_cpr(G, s0, 0, Gamma, pi, psi, prof)
            dcc = degree_ccr(G, s0, 0, Gamma, pi, psi, prof)
            for d in (dc, dp_, dcc):
                assert all(-1e-12 <= v <= 1 + 1e-12 for v in d.values())
            q_car, q_cpr, q_ccr = (car(G, s0, 0, Gamma, pi, psi), cpr(G, s0, 0, Gamma, pi, psi),
                                   ccr(G, s0, 0, Gamma, pi, psi))
            for m in ('#', 'P', 'H'):
                if q_car:
                    assert dc[m] == 1
                if q_ccr:
                    assert dcc[m] >= 2 ** (1 - len(Gamma)) - 1e-12
                assert q_cpr == (dp_[m] == 1)
                if det and Gamma == {0, 1}:
                    assert q_car == (dc[m] == 1)


def test_no_influence_gives_zero():
    """Outcome depending only on A2: all degrees of A1 vanish (Theorem 1(4))."""
    G, s0 = cpd(2)
    prof = Profile.constant([{'C': .75, 'D': .25}] * 2)
    for t in range(1, 5):
        psi = Until(TRUE, Prop('coop2'), t)
        pi = plan_from_words(2, {0: 'D' * t, 1: 'C' * t})
        for f in (degree_car, degree_cpr, degree_ccr):
            d = f(G, s0, 0, {0, 1}, pi, psi, prof)
            assert all(v == 0 for v in d.values())
