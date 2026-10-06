# Scaling results

Largest parameter solved within the time limit, and its runtime.

| experiment | task | enum: max x (s) | dp: max x (s) | first timeout (enum / dp) |
|---|---|---|---|---|
| E1-horizon | CAR check | 10 (9.35) | 10 (10.13) | 11 / 11 |
| E1-horizon | CAR check (P) | 12 (22.50) | 30 (0.00) | 13 / none |
| E1-horizon | CAR degree | 22 (17.12) | 30 (0.00) | 23 / none |
| E1-horizon | CCR degree | 11 (9.80) | 18 (23.85) | 12 / 19 |
| E1-horizon | CPR degree | 11 (9.71) | 18 (25.63) | 12 / 19 |
| E2-agents | CAR degree | 8 (7.40) | 10 (1.17) | 9 / none |
| E2-agents | CCR degree | 7 (4.67) | 10 (13.04) | 8 / none |
| E2-agents | CPR degree | 8 (26.81) | 10 (6.97) | 9 / none |
| E3-stochastic | CAR degree | 6 (21.77) | 16 (20.34) | 7 / 17 |
| E3-stochastic | CPR degree | 8 (24.64) | 17 (24.11) | 9 / 18 |
| E4-states | share | 131072 (4.68) | 131072 (2.15) | none / none |

## Reading the results

Time limit: 30 s per configuration; `x` is the horizon k (E1, E3), the number
of agents n (E2) or the number of states |S| (E4). Plots: `E*.png`.

- **Histories vs. alternatives.** The `enum` engine pays for both the
  |Act|^(n k) histories of a share and the |Act|^k alternative plans of agent
  i; the `dp` engine computes each share in time polynomial in |S|, k and the
  number of joint actions, so only the enumeration of alternatives remains
  exponential (about x2 per horizon step in E1, against x4 for `enum`).
- **Early exit.** CAR degrees stop as soon as an alternative with share 0 is
  found (shares are non-negative), so the CAR degree of E1 stays below 1 ms up
  to k = 30 with `dp`; the worst case, as for CPR and CCR in E1, is 2^k shares.
- **Qualitative CAR (Algorithm 1)** enumerates all |Act|^(|Gamma| k) plans of
  Gamma and is the most expensive task (x4 per step); both engines time out at
  k = 11, since every share there involves a fully fixed plan.
- **Agents (E2).** Joint actions and states both grow as 2^n, so `dp` grows
  about x4 per agent; CCR additionally sums over 2^(n-1) coalitions.
- **States (E4).** For a single share, `enum` costs the same at every |S|
  (12^6 histories), while `dp` is linear in the number of reachable states.
- **Measures under noise (E3).** With noisy transitions every state sequence
  stays possible under every plan, so the counting and entropy shares, which
  only depend on which histories are possible, are the same for all plans and
  the corresponding degrees are 0; only the probabilistic degree varies
  (`degree-values.png`, right).

