"""Secondary experiment: fairness across neighbourhoods (Warsaw 2026 and 2023 only).

Fairness measure: the lowest, over neighbourhoods, of the share of that
neighbourhood's voters who approved at least one funded project (higher is better).

For each instance (budget x1.0, caps 0.4 and 1.0) it records:
  - the measure for greedy, greedy-for-voters-served and the exact max-votes solution
  - NSGA-II with objectives (total votes, lowest neighbourhood share), 10 seeds:
    the max-votes point and the max-fairness point of each final front
Usage: python3 src/fairness_runner.py results/fairness.csv
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from methods import (exact_max_votes, greedy_voters_served, greedy_votes_per_cost,
                     group_shares, is_feasible, objectives)
from nsga2 import run_nsga2
from pb_loader import load_pb

out = sys.argv[1]
FILES = {"Warszawa2026": "data/Poland_Warszawa_2026.pb", "Warszawa2023": "data/Poland_Warszawa_2023.pb"}
fields = ["instance", "cap_share", "method", "seed", "votes", "min_group_share", "worst_group",
          "feasible", "seconds", "front_json"]
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader()
    for name, path in FILES.items():
        inst = load_pb(path)
        for cs in (0.4, 1.0):
            def log(method, seed, x, secs, front=None):
                gs = group_shares(inst, x)
                w.writerow(dict(instance=name, cap_share=cs, method=method, seed=seed,
                                votes=objectives(inst, x)[0], min_group_share=round(gs.min(), 5),
                                worst_group=inst.group_names[gs.argmin()],
                                feasible=is_feasible(inst, x, cs), seconds=round(secs, 3),
                                front_json=json.dumps(front) if front else ""))
                fh.flush()

            x, t = greedy_votes_per_cost(inst, cs); log("greedy_vpc", 0, x, t)
            x, t = greedy_voters_served(inst, cs); log("greedy_served", 0, x, t)
            x, _, t = exact_max_votes(inst, cs); log("exact_votes", 0, x, t)
            for seed in range(10):
                front, t = run_nsga2(inst, cs, seed=seed, second="min_group")
                pts = [[round(f[0]), round(f[1], 5)] for f in front]
                log("nsga2_maxvotes_point", seed, front[0][2], t, pts)
                best_fair = max(front, key=lambda f: f[1])
                log("nsga2_maxfair_point", seed, best_fair[2], t)
            print("done", name, cs, flush=True)
