# respmeasure: prototype for graded causal responsibility

A Python 3.9+ prototype for the paper *Graded Causal Responsibility over Multi-Agent Plans*
by Chunyan Mu and Nir Oren (AAMAS 2027). Numbers of definitions, examples, theorems and
algorithms below refer to the paper; they are the same in its full version.

## Requirements

Python 3.9+ with no dependencies for the package itself; `pytest` to run the
tests and `matplotlib` to draw the plots (`experiments/make_report.py`).
The running example (Example 1, the warehouse corridor) is `examples.corridor`
(alias of `examples.cpd`), with actions `C` = Go and `D` = Wait.

It implements:

| Paper | Code |
|---|---|
| Model (Def. 1), reference profile (Def. 5) | `respmeasure/model.py` (`Model`, `Profile`) |
| Bounded history formulae X, U<=k, R<=k; <>, [] (Defs. 8-9) | `respmeasure/formula.py` |
| Joint plans, restriction, compatible plans (Defs. 6-7) | `respmeasure/plans.py` |
| Outcome shares mu^X for X = C (counting), P (probability), H (entropy) (Def. 13) | `respmeasure/shares.py` |
| Qualitative CAR / CPR / CCR (Defs. 10-12, Alg. 1) | `respmeasure/qualitative.py` |
| Degrees of CAR / CPR / CCR (Defs. 14-16, Alg. 2) | `respmeasure/degrees.py` |
| Warehouse corridor (Example 1; `corridor`, with C = Go and D = Wait), noisy corridor, random models, 3-SAT hardness instance (`sat_model`) | `respmeasure/examples.py` |

In the code, the measures C, P and H are the keys `'#'`, `'P'` and `'H'` of the returned dictionaries.

Shares are computed by one of two engines with identical results:

- `enum` enumerates the histories consistent with a plan one by one, exactly
  as Algorithm 2 does (polynomial space, exponential time in the horizon);
- `dp` runs a forward dynamic program over (state, formula-monitor status)
  pairs, which is polynomial in |S|, the horizon and the number of joint
  actions. Both engines still enumerate the alternative plans of agent i.

For Gamma = Ag and deterministic transitions, `qualitative.avoid` decides
Avoid(K) with a single DP pass (Theorem 2(2)); pass `fast=False`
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

Run `python3 -m pytest -q tests` from this folder.

| File | Checks |
|---|---|
| `tests/test_paper.py` | Examples 2-4 and 7-9 |
| `tests/test_properties.py` | formula monitors against the direct semantics, agreement of the two engines, Theorem 1 on random instances |
| `tests/test_complexity.py` | the 3-SAT reduction of Theorem 2(2), and the polynomial Avoid check against enumeration |
| `tests/test_camera_ready.py` | the reduction for degree thresholds of Theorem 2(3), the CCR characterisation of Theorem 1(2), Example 10 (preemption), and the Shapley values of Table 1 |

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
