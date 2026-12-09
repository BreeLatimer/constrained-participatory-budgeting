"""Correctness checks (run: python3 -I tests/test_correctness.py).

1. Exact solvers vs brute force on small random instances with budget and category caps.
2. Every method returns feasible selections whose objectives match a plain recount.
3. NSGA-II never beats the true optimum and is deterministic for a fixed seed.
"""
import itertools
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np

from methods import (exact_max_served, exact_max_votes, greedy_voters_served,
                     greedy_votes_per_cost, is_feasible, objectives)
from nsga2 import run_nsga2
from pb_loader import Instance


def random_instance(seed, n=13, n_voters=60):
    """Small random election: integer costs, 1-2 categories per project, approval ballots."""
    rng = np.random.default_rng(seed)
    costs = rng.integers(5, 40, n).astype(float)
    cats = [tuple(rng.choice(["a", "b", "c"], size=rng.integers(0, 3), replace=False)) for _ in range(n)]
    ballots = {}
    for _ in range(n_voters):
        k = rng.integers(1, 5)
        b = tuple(sorted(rng.choice(n, size=k, replace=False).tolist()))
        ballots[b] = ballots.get(b, 0) + 1
    inst = Instance(name=f"rand{seed}", budget=float(costs.sum() * 0.35), ids=[str(i) for i in range(n)],
                    costs=costs, file_votes=np.zeros(n), categories=cats, ballots=list(ballots.items()),
                    n_voters=n_voters)
    inst.file_votes = inst.votes_per_project()
    return inst


def brute_force(inst, cap):
    """Best votes and best voters served over all 2^n selections that are feasible."""
    best_v, best_s = -1, -1
    for bits in itertools.product([0, 1], repeat=inst.n):
        x = np.array(bits, dtype=bool)
        if not is_feasible(inst, x, cap):
            continue
        v, s = objectives(inst, x)
        best_v, best_s = max(best_v, v), max(best_s, s)
    return best_v, best_s


def main():
    problems = 0
    for seed in range(6):
        inst = random_instance(seed)
        cap = [0.2, 0.3, 1.0][seed % 3]
        bv, bs = brute_force(inst, cap)

        xv, opt_v, _ = exact_max_votes(inst, cap, time_limit=20)
        xs, opt_s, _ = exact_max_served(inst, cap, time_limit=20)
        ok = (objectives(inst, xv)[0] == bv and objectives(inst, xs)[1] == bs
              and opt_v and opt_s and is_feasible(inst, xv, cap) and is_feasible(inst, xs, cap))

        for name, x in (("greedy", greedy_votes_per_cost(inst, cap)[0]),
                        ("greedy_served", greedy_voters_served(inst, cap)[0])):
            v, s = objectives(inst, x)
            ok &= is_feasible(inst, x, cap) and v <= bv and s <= bs

        front, _ = run_nsga2(inst, cap, pop_size=40, n_gen=40, seed=3)
        front2, _ = run_nsga2(inst, cap, pop_size=40, n_gen=40, seed=3)
        same = [(f[0], f[1]) for f in front] == [(f[0], f[1]) for f in front2]
        for f in front:
            v, s = objectives(inst, f[2])
            ok &= is_feasible(inst, f[2], cap) and (v, s) == (f[0], f[1]) and v <= bv and s <= bs
        ok &= same
        print(f"instance {seed} cap {cap}: brute force votes={bv:.0f} served={bs}; "
              f"exact={objectives(inst, xv)[0]:.0f}/{objectives(inst, xs)[1]}; "
              f"nsga2 best votes={front[0][0]:.0f}; deterministic={same}; {'OK' if ok else 'FAIL'}")
        problems += not ok
    print("ALL CHECKS PASSED" if problems == 0 else f"{problems} FAILURES")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
