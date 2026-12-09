"""Re-run NSGA-II with the larger setting found in the sweep (pop 200, gen 200) for the
main comparison at budget x1.0, all four instances and the three category caps, 10 seeds.

Usage: python3 src/tuned_runner.py results/tuned.csv
Greedy and exact results for the same settings are already in results/runs.csv.
"""
import csv
import dataclasses
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from methods import is_feasible, objectives
from nsga2 import run_nsga2
from pb_loader import load_pb
from runner import INSTANCES

out = sys.argv[1]
fields = ["instance", "cap_share", "seed", "votes", "best_served", "front_size", "feasible", "seconds"]
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader()
    for name, path in INSTANCES.items():
        inst = load_pb(path)
        for cs in (0.3, 0.4, 1.0):
            for seed in range(10):
                front, t = run_nsga2(inst, cs, pop_size=200, n_gen=200, seed=seed)
                w.writerow(dict(instance=name, cap_share=cs, seed=seed, votes=front[0][0],
                                best_served=max(f[1] for f in front), front_size=len(front),
                                feasible=all(is_feasible(inst, f[2], cs) for f in front), seconds=round(t, 3)))
                fh.flush()
        print("done", name, flush=True)
