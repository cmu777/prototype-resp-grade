"""Joint plans (Def. 5), restriction to sub-coalitions and compatible plans (Def. 6).

A plan of length k is a tuple of k steps; each step is a tuple with one entry
per agent of Ag, holding that agent's action or None if the agent is not part
of the plan's coalition.
"""
from itertools import product
from typing import FrozenSet, Iterable, Iterator, Optional, Sequence, Tuple

Plan = Tuple[Tuple[Optional[str], ...], ...]


def plan_from_words(n: int, words: dict) -> Plan:
    """Build a plan from {agent: action word}, e.g. {0: 'CCD', 1: 'DDD'}."""
    k = len(next(iter(words.values())))
    return tuple(tuple(words[i][j] if i in words else None for i in range(n))
                 for j in range(k))


def coalition(plan: Plan) -> FrozenSet[int]:
    return frozenset(i for i, a in enumerate(plan[0]) if a is not None)


def restrict(plan: Plan, J: Iterable[int]) -> Plan:
    """pi|_J: keep the actions of the agents in J only."""
    J = set(J)
    return tuple(tuple(a if i in J else None for i, a in enumerate(step))
                 for step in plan)


def all_plans(n: int, actions: Sequence[str], J: Iterable[int], k: int) -> Iterator[Plan]:
    """Plan_G^<J>: all plans of length k for coalition J."""
    J = sorted(J)
    for word in product(product(actions, repeat=len(J)), repeat=k):
        yield tuple(tuple(step[J.index(i)] if i in J else None for i in range(n))
                    for step in word)


def deviations(plan: Plan, i: int, actions: Sequence[str]) -> Iterator[Plan]:
    """Plan_pi^<Gamma minus {i}>: plans agreeing with pi except on agent i's actions."""
    k = len(plan)
    for word in product(actions, repeat=k):
        yield tuple(tuple(word[j] if a == i else step[a] for a in range(len(step)))
                    for j, step in enumerate(plan))


def compatible(plan: Plan, K: Iterable[int], Gamma: Iterable[int],
               actions: Sequence[str]) -> Iterator[Plan]:
    """Plan_pi^<K> for K subset of Gamma: plans for Gamma agreeing with pi on K."""
    K, free = set(K), sorted(set(Gamma) - set(K))
    k = len(plan)
    for word in product(product(actions, repeat=len(free)), repeat=k):
        yield tuple(tuple(word[j][free.index(a)] if a in free else
                          (step[a] if a in K else None)
                          for a in range(len(step)))
                    for j, step in enumerate(plan))
