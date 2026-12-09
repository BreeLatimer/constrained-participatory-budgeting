"""Smoke test: NSGA-II on Warsaw 2026 (cap 40%), compared with greedy and exact."""
import sys
sys.path.insert(0, "src")
import numpy as np
from pb_loader import load_pb
from methods import greedy_votes_per_cost, is_feasible, objectives
from nsga2 import run_nsga2

inst = load_pb("data/Poland_Warszawa_2026.pb")
CAP = 0.40
gx, _ = greedy_votes_per_cost(inst, CAP)
print("greedy      votes=%.0f served=%d" % objectives(inst, gx))
for seed in (0, 1, 2):
    front, t = run_nsga2(inst, CAP, pop_size=100, n_gen=100, seed=seed)
    bad = [i for i, f in enumerate(front) if not is_feasible(inst, f[2], CAP)]
    # recompute objectives independently to check the vectorized evaluation
    chk = max(abs(objectives(inst, f[2])[0] - f[0]) + abs(objectives(inst, f[2])[1] - f[1]) for f in front)
    print(f"seed {seed}: {len(front)} front points, best votes={front[0][0]:.0f}, "
          f"best served={max(f[1] for f in front):.0f}, infeasible={len(bad)}, "
          f"eval mismatch={chk:.1e}, {t:.1f} s")
