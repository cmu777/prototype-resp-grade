"""Benchmark models: the warehouse corridor of Example 1 (n robots; C = Go,
D = Wait), a noisy variant with stochastic transitions, random stochastic
models, and the 3-SAT hardness instance."""
import random
from itertools import product

from .model import Model


def _cpd_labels(n, word):
    """Labels of the running example. Action 'C' is Go and 'D' is Wait in the
    warehouse-corridor reading; each label has its corridor name and its original
    Prisoners'-Dilemma name (collision/reward, idle/fine, pass_i/payoff_i, go_i/coop_i)."""
    labels = {f'coop{i + 1}' for i in range(n) if word[i] == 'C'}
    labels |= {f'go{i + 1}' for i in range(n) if word[i] == 'C'}
    if all(c == 'C' for c in word):
        labels |= {'reward', 'collision'}
    if all(c == 'D' for c in word):
        labels |= {'fine', 'idle'}
    if word.count('C') == 1:
        labels |= {f'payoff{word.index("C") + 1}', f'pass{word.index("C") + 1}'}
    return frozenset(labels)


def cpd(n=2):
    """Each joint action leads to the state named after it; s0 = all defect."""
    acts = ('C', 'D')
    words = [''.join(w) for w in product(acts, repeat=n)]
    delta = {(s, a): [(''.join(a), 1.0)] for s in words for a in product(acts, repeat=n)}
    return Model(n, words, acts, delta, {w: _cpd_labels(n, w) for w in words}), 'D' * n


def noisy_cpd(n=2, eps=0.1):
    """As cpd, but each agent's action is flipped with probability eps."""
    acts = ('C', 'D')
    flip = {'C': 'D', 'D': 'C'}
    words = [''.join(w) for w in product(acts, repeat=n)]
    delta = {}
    for s in words:
        for a in product(acts, repeat=n):
            dist = {}
            for outcome in product((False, True), repeat=n):
                p = 1.0
                for f in outcome:
                    p *= eps if f else 1 - eps
                w = ''.join(flip[x] if f else x for x, f in zip(a, outcome))
                dist[w] = dist.get(w, 0.0) + p
            delta[(s, a)] = sorted(dist.items())
    return Model(n, words, acts, delta, {w: _cpd_labels(n, w) for w in words}), 'D' * n


def random_model(n_states, n=2, actions=('a', 'b'), branching=2, p_label=0.3, seed=0):
    """Random model: each (state, joint action) has `branching` random successors."""
    rng = random.Random(seed)
    states = [f's{j}' for j in range(n_states)]
    delta = {}
    for s in states:
        for a in product(actions, repeat=n):
            succ = rng.sample(states, min(branching, n_states))
            w = [rng.random() + 0.1 for _ in succ]
            delta[(s, a)] = [(t, x / sum(w)) for t, x in zip(succ, w)]
    labels = {s: frozenset({'p'} if rng.random() < p_label else ()) for s in states}
    return Model(n, states, tuple(actions), delta, labels), 's0'


def sat_model(n_vars, clauses):
    """Hardness instance (Theorem "Complexity"): agent 0 sets x_1..x_n, one per step;
    agent 1 (the environment, outside Gamma = {0}) picks a clause at step 0.

    `clauses` is a list of clauses, each a list of non-zero ints (DIMACS literals).
    State (c, sat, j): clause c, whether it is satisfied by x_1..x_j. Proposition
    'fail' holds at (c, 0, n) and in the sink reached by any action other than T/F
    of agent 0. With pi = B^n, CAR, CPR and CCR of agent 0 for <>_{<=n} fail hold
    iff the formula is satisfiable.
    """
    m = len(clauses)
    cids = [f'c{c}' for c in range(m)]
    acts = ('T', 'F', 'B') + tuple(cids)
    states = ['s0', 'bad'] + [f'{c}|{v}|{j}' for c in range(m) for v in (0, 1)
                              for j in range(1, n_vars + 1)]

    def satisfies(c, var, val):
        return (var in clauses[c] and val == 'T') or (-var in clauses[c] and val == 'F')

    delta = {}
    for s in states:
        for a in product(acts, repeat=2):
            if s == 'bad' or a[0] not in ('T', 'F'):
                delta[(s, a)] = [('bad', 1.0)]
                continue
            if s == 's0':
                c = int(a[1][1:]) if a[1] in cids else 0
                v, j = 0, 0
            else:
                cs, vs, js = s.split('|')
                c, v, j = int(cs), int(vs), int(js)
            if j == n_vars:
                delta[(s, a)] = [(s, 1.0)]
                continue
            v2 = int(v or satisfies(c, j + 1, a[0]))
            delta[(s, a)] = [(f'{c}|{v2}|{j + 1}', 1.0)]
    labels = {s: frozenset() for s in states}
    labels['bad'] = frozenset({'fail'})
    for c in range(m):
        labels[f'{c}|0|{n_vars}'] = frozenset({'fail'})
    return Model(2, states, acts, delta, labels), 's0'


# The running example of the paper is called the warehouse corridor.
corridor, noisy_corridor = cpd, noisy_cpd
