"""Multi-agent stochastic transition systems (Def. 1) and reference profiles (Def. 5)."""
from dataclasses import dataclass, field
from itertools import product
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

JointAction = Tuple[str, ...]


@dataclass
class Model:
    """G = (Ag, S, Act, delta, Ap, L) with agents 0..n-1 sharing one action set."""
    n: int
    states: List[str]
    actions: Tuple[str, ...]
    delta: Dict[Tuple[str, JointAction], List[Tuple[str, float]]]
    labels: Dict[str, FrozenSet[str]]
    _cache: Dict = field(default_factory=dict, repr=False)

    def joint_actions(self, fixed: Tuple[Optional[str], ...]) -> List[JointAction]:
        """Joint actions agreeing with `fixed` (None = unconstrained agent)."""
        if fixed not in self._cache:
            choices = [(a,) if a is not None else self.actions for a in fixed]
            self._cache[fixed] = list(product(*choices))
        return self._cache[fixed]

    def successors(self, s: str, a: JointAction) -> List[Tuple[str, float]]:
        return self.delta[(s, a)]

    def is_deterministic(self) -> bool:
        return all(len(v) == 1 for v in self.delta.values())


@dataclass
class Profile:
    """Reference profile sigma-bar: prob(i, s, a) of agent i taking a in s."""
    prob: Callable[[int, str, str], float]

    @staticmethod
    def constant(dists: Sequence[Dict[str, float]]) -> "Profile":
        """State-independent profile, one action distribution per agent."""
        return Profile(lambda i, s, a: dists[i][a])

    @staticmethod
    def uniform(model: Model) -> "Profile":
        p = 1.0 / len(model.actions)
        return Profile(lambda i, s, a: p)

    def joint(self, s: str, a: JointAction) -> float:
        w = 1.0
        for i, ai in enumerate(a):
            w *= self.prob(i, s, ai)
        return w
