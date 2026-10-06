"""Plots and a Markdown summary from results/scaling.csv."""
import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.path.join(ROOT, 'results')

XLABEL = {'E1-horizon': 'horizon $k$', 'E2-agents': 'number of agents $n$',
          'E3-stochastic': 'horizon $k$', 'E4-states': 'number of states $|S|$'}
TITLE = {'E1-horizon': 'E1: corridor, horizon', 'E2-agents': 'E2: n robots, k = 3',
         'E3-stochastic': 'E3: noisy corridor (eps = 0.1), horizon',
         'E4-states': 'E4: one share, random models, k = 6'}
COLORS = {'share': 'tab:red', 'CAR degree': 'tab:blue', 'CPR degree': 'tab:orange', 'CCR degree': 'tab:green',
          'CAR check': 'tab:purple', 'CAR check (P)': 'tab:brown'}


def load():
    rows = defaultdict(list)
    with open(os.path.join(RES, 'scaling.csv')) as fh:
        for r in csv.DictReader(fh):
            rows[(r['experiment'], r['task'], r['engine'])].append(r)
    return rows


def runtime_plots(rows):
    for exp in TITLE:
        fig, ax = plt.subplots(figsize=(5, 3.2))
        for (e, task, engine), rs in sorted(rows.items()):
            if e != exp:
                continue
            pts = [(float(r['x']), float(r['seconds'])) for r in rs if r['seconds'] != 'timeout']
            if not pts:
                continue
            xs, ys = zip(*pts)
            ax.plot(xs, [max(y, 1e-5) for y in ys], marker='o' if engine == 'dp' else 'x',
                    linestyle='-' if engine == 'dp' else '--', color=COLORS[task],
                    label=f'{task} ({engine})', markersize=3)
        ax.set_yscale('log')
        if exp == 'E4-states':
            ax.set_xscale('log')
        ax.set_xlabel(XLABEL[exp])
        ax.set_ylabel('seconds')
        ax.set_title(TITLE[exp], fontsize=10)
        ax.legend(fontsize=6, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(RES, f'{exp}.png'), dpi=150)
        plt.close(fig)


def value_plot(rows):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for ax, (exp, task, title) in zip(axes, [
            ('E1-horizon', 'CAR degree', 'CAR, always<=k collision (Ex. 7b)'),
            ('E3-stochastic', 'CPR degree', 'CPR, eventually<=k collision, noisy corridor')]):
        rs = [r for r in rows[(exp, task, 'dp')] if r['seconds'] != 'timeout']
        xs = [int(r['x']) for r in rs]
        for col, lab in [('deg_count', '#'), ('deg_prob', 'P'), ('deg_entropy', 'H')]:
            ax.plot(xs, [float(r[col]) for r in rs], marker='.', label=lab)
        ax.set_xlabel('horizon $k$')
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, 'degree-values.png'), dpi=150)
    plt.close(fig)


NOTES = '''## Reading the results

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
'''


def summary(rows):
    lines = ['# Scaling results', '',
             'Largest parameter solved within the time limit, and its runtime.', '',
             '| experiment | task | enum: max x (s) | dp: max x (s) | first timeout (enum / dp) |',
             '|---|---|---|---|---|']
    keys = sorted({(e, t) for e, t, _ in rows})
    for e, t in keys:
        cells, touts = [], []
        for engine in ('enum', 'dp'):
            rs = rows.get((e, t, engine), [])
            ok = [r for r in rs if r['seconds'] != 'timeout']
            to = [r['x'] for r in rs if r['seconds'] == 'timeout']
            cells.append(f"{ok[-1]['x']} ({float(ok[-1]['seconds']):.2f})" if ok else '-')
            touts.append(to[0] if to else 'none')
        lines.append(f'| {e} | {t} | {cells[0]} | {cells[1]} | {touts[0]} / {touts[1]} |')
    lines += ['', NOTES]
    with open(os.path.join(RES, 'summary.md'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    rows = load()
    runtime_plots(rows)
    value_plot(rows)
    summary(rows)
