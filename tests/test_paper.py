"""The prototype reproduces Examples 2-4 and 7-9 of the paper."""
from math import isclose, log2

import pytest

from respmeasure import (Or, Prop, Profile, Next, always, eventually, plan_from_words,
                         car, cpr, ccr, degree_car, degree_cpr, degree_ccr)
from respmeasure.examples import cpd

ENGINES = ['enum', 'dp']
G, S0 = cpd(2)
AG = {0, 1}
QUARTER = Profile.constant([{'C': .75, 'D': .25}] * 2)
UNIFORM = Profile.uniform(G)


def close(d, expected):
    return all(isclose(d[m], expected[m], abs_tol=1e-12) for m in expected)


@pytest.mark.parametrize('engine', ENGINES)
def test_example2_car(engine):
    psi = Next(Or(Prop('fine'), Prop('payoff2')))
    assert car(G, S0, 0, AG, plan_from_words(2, {0: 'D', 1: 'D'}), psi, engine)


@pytest.mark.parametrize('engine', ENGINES)
def test_example3_cpr(engine):
    psi = Next(Prop('reward'))
    assert cpr(G, S0, 0, AG, plan_from_words(2, {0: 'C', 1: 'C'}), psi, engine)


@pytest.mark.parametrize('engine', ENGINES)
def test_example4_ccr(engine):
    psi = eventually(Prop('fine'), 2)
    assert ccr(G, S0, 0, AG, plan_from_words(2, {0: 'CD', 1: 'DD'}), psi, engine)


@pytest.mark.parametrize('engine', ENGINES)
def test_example7a(engine):
    psi = Next(Or(Prop('fine'), Prop('payoff2')))
    d = degree_car(G, S0, 0, AG, plan_from_words(2, {0: 'D', 1: 'C'}), psi, QUARTER, engine)
    assert close(d, {'#': 1, 'P': 1, 'H': 1})


@pytest.mark.parametrize('engine', ENGINES)
@pytest.mark.parametrize('t', range(1, 7))
def test_example7b(engine, t):
    pi = plan_from_words(2, {0: 'C' * t, 1: 'C' * t})
    d = degree_car(G, S0, 0, AG, pi, always(Prop('reward'), t), QUARTER, engine)
    assert close(d, {'#': 2 ** -t, 'P': .75 ** t, 'H': 1 / log2(1 + 2 ** t)})
    d = degree_car(G, S0, 0, AG, pi, eventually(Prop('reward'), t), QUARTER, engine)
    assert close(d, {'#': 1 - 2 ** -t, 'P': 1 - 4 ** -t, 'H': t / log2(1 + 2 ** t)})


@pytest.mark.parametrize('engine', ENGINES)
@pytest.mark.parametrize('t', range(1, 7))
def test_example8(engine, t):
    psi = eventually(Prop('reward'), t)
    d = degree_cpr(G, S0, 0, {0}, plan_from_words(2, {0: 'C' * t}), psi, UNIFORM, engine)
    assert close(d, {'#': 1 - 2 ** -t, 'P': 1 - 2 ** -t, 'H': 1 - 1 / log2(1 + 2 ** t)})
    d = degree_cpr(G, S0, 0, AG, plan_from_words(2, {0: 'C' * t, 1: 'C' * t}), psi, UNIFORM, engine)
    assert close(d, {'#': 1, 'P': 1, 'H': 1})
    d = degree_cpr(G, S0, 0, {0}, plan_from_words(2, {0: 'D' * t}), psi, UNIFORM, engine)
    assert close(d, {'#': 0, 'P': 0, 'H': 0})


@pytest.mark.parametrize('engine', ENGINES)
@pytest.mark.parametrize('t', range(1, 6))
def test_example9(engine, t):
    word = ''.join('C' if j % 2 == 0 else 'D' for j in range(t))
    psi = always(Or(Prop('fine'), Prop('reward')), t)
    d = degree_ccr(G, S0, 0, AG, plan_from_words(2, {0: word, 1: word}), psi, UNIFORM, engine)
    assert close(d, {'#': .5, 'P': .5, 'H': .5})
    assert ccr(G, S0, 0, AG, plan_from_words(2, {0: word, 1: word}), psi, engine)
