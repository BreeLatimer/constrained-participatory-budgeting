"""Quick sanity run: greedy and exact on Warsaw at budget 100% with a 40% category cap."""
import sys
sys.path.insert(0, "src")
from pb_loader import load_pb
from methods import (exact_max_served, exact_max_votes, greedy_voters_served,
                     greedy_votes_per_cost, is_feasible, objectives)

inst = load_pb("data/Poland_Warszawa_2026.pb")
CAP = 0.40
for name, (x, t) in {
    "greedy votes/cost": greedy_votes_per_cost(inst, CAP),
    "greedy votes/cost, threshold 3000": greedy_votes_per_cost(inst, CAP, min_votes=3000),
    "greedy voters served": greedy_voters_served(inst, CAP),
}.items():
    v, s = objectives(inst, x)
    print(f"{name:36s} votes={v:9.0f} served={s:6d} projects={x.sum():2d} feasible={is_feasible(inst, x, CAP)} {t*1000:7.1f} ms")

x, opt, t = exact_max_votes(inst, CAP)
v, s = objectives(inst, x)
print(f"{'exact max votes':36s} votes={v:9.0f} served={s:6d} projects={x.sum():2d} feasible={is_feasible(inst, x, CAP)} optimal={opt} {t:.2f} s")

x, opt, t = exact_max_served(inst, CAP)
v, s = objectives(inst, x)
print(f"{'exact max voters served':36s} votes={v:9.0f} served={s:6d} projects={x.sum():2d} feasible={is_feasible(inst, x, CAP)} optimal={opt} {t:.2f} s")
