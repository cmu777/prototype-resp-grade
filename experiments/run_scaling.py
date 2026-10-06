"""Scaling experiments for the responsibility-degree algorithms.

Each configuration runs in a fresh subprocess with a hard time limit; a series
(experiment, task, engine) stops at the first configuration that times out.
Results go to results/scaling.csv; run make_report.py afterwards for plots.

    python3 experiments/run_scaling.py [--limit SECONDS] [--quick]
"""
import argparse
import csv
import multiprocessing as mp
import os
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)

from respmeasure import (Or, Prop, Profile, always, eventually, plan_from_words,  # noqa: E402
                         car, degree_car, degree_cpr, degree_ccr)
from respmeasure.examples import cpd, noisy_cpd, random_model  # noqa: E402
from respmeasure.shares import ratios, tally  # noqa: E402

QUARTER = [{'C': .75, 'D': .25}]


def alternating(k):
    return ''.join('C' if j % 2 == 0 else 'D' for j in range(k))


def build(exp, task, x):
    """Return (callable, description) for one configuration."""
    if exp == 'E1-horizon':                     # 2-agent CPD, horizon k = x
        G, s0 = cpd(2)
        k, ag = x, {0, 1}
        allc = plan_from_words(2, {0: 'C' * k, 1: 'C' * k})
        if task == 'CAR degree':
            prof = Profile.constant(QUARTER * 2)
            return lambda e: degree_car(G, s0, 0, ag, allc, always(Prop('reward'), k), prof, e)
        if task == 'CPR degree':
            pi = plan_from_words(2, {0: 'C' * k})
            return lambda e: degree_cpr(G, s0, 0, {0}, pi, eventually(Prop('reward'), k),
                                        Profile.uniform(G), e)
        if task == 'CCR degree':
            w = alternating(k)
            pi = plan_from_words(2, {0: w, 1: w})
            psi = always(Or(Prop('fine'), Prop('reward')), k)
            return lambda e: degree_ccr(G, s0, 0, ag, pi, psi, Profile.uniform(G), e)
        if task == 'CAR check':
            # CAR holds, so Algorithm 1 must search the plans of Gamma for an avoiding one
            return lambda e: car(G, s0, 0, ag, allc, eventually(Prop('coop1'), k), e, fast=False)
        if task == 'CAR check (P)':
            # Gamma = Ag and deterministic delta: Avoid is a single DP pass
            return lambda e: car(G, s0, 0, ag, allc, eventually(Prop('coop1'), k), e, fast=True)
    if exp == 'E2-agents':                      # n-agent CPD (n = x), horizon 3
        n, k = x, 3
        G, s0 = cpd(n)
        ag = set(range(n))
        allc = plan_from_words(n, {i: 'C' * k for i in range(n)})
        prof = Profile.uniform(G)
        if task == 'CAR degree':
            return lambda e: degree_car(G, s0, 0, ag, allc, always(Prop('reward'), k), prof, e)
        if task == 'CPR degree':
            # Gamma = {A1}: the other n-1 agents are unconstrained
            pi = plan_from_words(n, {0: 'C' * k})
            return lambda e: degree_cpr(G, s0, 0, {0}, pi, eventually(Prop('reward'), k), prof, e)
        if task == 'CCR degree':
            w = alternating(k)
            pi = plan_from_words(n, {i: w for i in range(n)})
            psi = always(Or(Prop('fine'), Prop('reward')), k)
            return lambda e: degree_ccr(G, s0, 0, ag, pi, psi, prof, e)
    if exp == 'E3-stochastic':                  # noisy CPD (eps = 0.1), horizon k = x
        G, s0 = noisy_cpd(2, 0.1)
        k = x
        allc = plan_from_words(2, {0: 'C' * k, 1: 'C' * k})
        prof = Profile.constant(QUARTER * 2)
        if task == 'CAR degree':
            return lambda e: degree_car(G, s0, 0, {0, 1}, allc, eventually(Prop('reward'), k), prof, e)
        if task == 'CPR degree':
            return lambda e: degree_cpr(G, s0, 0, {0, 1}, allc, eventually(Prop('reward'), k), prof, e)
    if exp == 'E4-states':                      # random models, |S| = x, horizon 6
        G, s0 = random_model(x, branching=3, seed=x)
        k = 6
        pi = plan_from_words(2, {0: 'ababab', 1: 'aabbab'})
        prof = Profile.uniform(G)
        # the core subroutine: one share over all histories (no agent constrained)
        return lambda e: ratios(tally(G, s0, pi, set(), eventually(Prop('p'), k), prof, e))
    raise ValueError((exp, task))


def worker(exp, task, x, engine, q):
    f = build(exp, task, x)
    t0 = time.perf_counter()
    r = f(engine)
    q.put((time.perf_counter() - t0, r))


def run_one(exp, task, x, engine, limit):
    q = mp.Queue()
    p = mp.Process(target=worker, args=(exp, task, x, engine, q))
    p.start()
    p.join(limit)
    if p.is_alive():
        p.terminate()
        p.join()
        return None
    return q.get() if not q.empty() else None


SERIES = [
    ('E1-horizon', ['CAR degree', 'CPR degree', 'CCR degree', 'CAR check', 'CAR check (P)'], range(1, 31)),
    ('E2-agents', ['CAR degree', 'CPR degree', 'CCR degree'], range(2, 11)),
    ('E3-stochastic', ['CAR degree', 'CPR degree'], range(1, 31)),
    ('E4-states', ['share'], [8, 32, 128, 512, 2048, 8192, 32768, 131072]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=float, default=30.0)
    ap.add_argument('--quick', action='store_true', help='small sweep for smoke testing')
    ap.add_argument('--only', nargs='*', help='rerun only these experiments, keeping other rows')
    args = ap.parse_args()
    out = os.path.join(ROOT, 'results', 'scaling.csv')
    kept = []
    if args.only and os.path.exists(out):
        with open(out) as fh:
            kept = [r for r in csv.reader(fh)][1:]
            kept = [r for r in kept if r[0] not in args.only]
    with open(out, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['experiment', 'task', 'engine', 'x', 'seconds', 'deg_count', 'deg_prob', 'deg_entropy'])
        w.writerows(kept)
        for exp, tasks, xs in SERIES:
            if args.only and exp not in args.only:
                continue
            xs = list(xs)[:3] if args.quick else xs
            for task in tasks:
                for engine in ('enum', 'dp'):
                    for x in xs:
                        res = run_one(exp, task, x, engine, args.limit)
                        if res is None:
                            w.writerow([exp, task, engine, x, 'timeout', '', '', ''])
                            fh.flush()
                            print(f'{exp:14} {task:11} {engine:4} x={x:<6} timeout', flush=True)
                            break
                        secs, r = res
                        vals = ([''] * 3 if isinstance(r, bool) else
                                [f"{r['#']:.6g}", f"{r['P']:.6g}", f"{r['H']:.6g}"])
                        w.writerow([exp, task, engine, x, f'{secs:.6f}'] + vals)
                        fh.flush()
                        print(f'{exp:14} {task:11} {engine:4} x={x:<6} {secs:9.4f}s {r if isinstance(r, bool) else ""}',
                              flush=True)


if __name__ == '__main__':
    main()
