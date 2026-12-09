"""Check the neighbourhood measure and the min_group NSGA-II variant on Warsaw 2026 (cap 40%)."""
import sys
sys.path.insert(0, "src")
import numpy as np
from pb_loader import load_pb
from methods import greedy_votes_per_cost, group_shares, objectives
from nsga2 import run_nsga2

inst = load_pb("data/Poland_Warszawa_2026.pb")
CAP = 0.40
x, _ = greedy_votes_per_cost(inst, CAP)
gs = group_shares(inst, x)
print("greedy: votes=%.0f  lowest neighbourhood share=%.3f (%s), highest=%.3f"
      % (objectives(inst, x)[0], gs.min(), inst.group_names[gs.argmin()], gs.max()))
for seed in (0, 1):
    front, t = run_nsga2(inst, CAP, seed=seed, second="min_group")
    chk = max(abs(group_shares(inst, f[2]).min() - f[1]) for f in front)
    print(f"nsga2 min_group seed {seed}: {len(front)} points, best votes={front[0][0]:.0f} "
          f"(share {front[0][1]:.3f}), best share={max(f[1] for f in front):.3f}, "
          f"eval mismatch={chk:.1e}, {t:.1f} s")
