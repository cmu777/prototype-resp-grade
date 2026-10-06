# respmeasure: prototype for quantitative causal responsibility

A Python 3.9+ prototype of the AAMAS'27 submission *Graded Causal Responsibility over Multi-Agent Plans*.

## Requirements

Python 3.9+ with no dependencies for the package itself; `pytest` to run the
tests and `matplotlib` to draw the plots (`experiments/make_report.py`).
The running example (Example 1, the warehouse corridor) is `examples.corridor`
(alias of `examples.cpd`), with actions `C` = Go and `D` = Wait.

It implements:

| Paper | Code |
|---|---|
| Model (Def. 1), reference profile | `respmeasure/model.py` (`Model`, `Profile`) |
| Bounded history formulae X, U<=k, R<=k; <>, [] | `respmeasure/formula.py` |
| Joint plans, restriction, compatible plans (Defs. 5-6) | `respmeasure/plans.py` |
| Outcome shares mu^Y (counting, probability, H_k) | `respmeasure/shares.py` |
| Qualitative CAR / CPR / CCR (Alg. 1) | `respmeasure/qualitative.py` |
| Degrees of CAR / CPR / CCR (Alg. 2) | `respmeasure/degrees.py` |
| warehouse corridor (Example 1; `corridor`, with C = Go and D = Wait), noisy corridor, random models, 3-SAT hardness instance (`sat_model`) | `respmeasure/examples.py` |

Shares are computed by one of two engines with identical results:

- `enum` enumerates the histories consistent with a plan one by one, exactly
  as Algorithm 2 does (polynomial space, exponential time in the horizon);
- `dp` runs a forward dynamic program over (state, formula-monitor status)
  pairs, which is polynomial in |S|, the horizon and the number of joint
  actions. Both engines still enumerate the alternative plans of agent i.

For Gamma = Ag and deterministic transitions, `qualitative.avoid` decides
Avoid(K) with a single DP pass (Theorem "Complexity"(2)); pass `fast=False`
to enumerate the plans as Algorithm 1 does.

## Usage

```python
from respmeasure import Prop, Profile, always, plan_from_words, degree_car
from respmeasure.examples import corridor

G, s0 = corridor(2)
pi = plan_from_words(2, {0: 'CCC', 1: 'CCC'})
degree_car(G, s0, 0, {0, 1}, pi, always(Prop('collision'), 3),
           Profile.constant([{'C': .75, 'D': .25}] * 2))
# {'#': 0.125, 'P': 0.421875, 'H': 0.3154...}   (Example 7(b), t = 3)
```

## Tests

`python3 -m pytest -q tests` checks Examples 2-4 and 7-9 of the paper, the
formula monitors against the direct semantics, agreement of the two engines,
Theorem 2 on random instances, the 3-SAT reduction behind NP-hardness, and the
polynomial Avoid check against enumeration.

## Experiments

```
python3 experiments/run_scaling.py --limit 30   # writes results/scaling.csv
python3 experiments/make_report.py              # results/*.png, results/summary.md
```

- E1: corridor (2 robots), horizon k = 1..30 (CAR/CPR/CCR degrees; qualitative CAR by Algorithm 1 and by the polynomial check).
- E2: n robots, n = 2..10, k = 3 (CPR with Gamma = {A1}).
- E3: noisy corridor (each action flips with probability 0.1), horizon k = 1..30.
- E4: one share over all histories in random stochastic models (branching 3), |S| = 8..131072, k = 6.

Each configuration runs in its own process with a hard time limit; a series
stops at its first timeout.
