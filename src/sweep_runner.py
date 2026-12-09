"""NSGA-II parameter sweep.

Usage: python3 src/sweep_runner.py results/sweep.csv

Instances: Warszawa2026, Warszawa2023, Budapest2024 at budget x1.0 and category cap 0.4.
Configurations (10 seeds each):
    population size x generations   {50, 100, 200} x {50, 100, 200, 400}     (pc 0.9, pm 1/n)
    crossover probability pc        {0.5, 0.7, 0.9, 1.0}                      (pop 100, gen 100, pm 1/n)
    mutation rate pm                {0.5, 1, 2, 4} / n                        (pop 100, gen 100, pc 0.9)
The baseline used in the main experiment is pop 100, gen 100, pc 0.9, pm 1/n.
Each row stores the best votes on the final front, the best voters served on it, and
the gap of the best votes to the proven optimum (exact solver).
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from methods import exact_max_votes, objectives
from nsga2 import run_nsga2
from pb_loader import load_pb

out = sys.argv[1]
FILES = {"Warszawa2026": "data/Poland_Warszawa_2026.pb", "Warszawa2023": "data/Poland_Warszawa_2023.pb",
         "Budapest2024": "data/Hungary_Budapest_2024.pb"}
CAP, SEEDS = 0.4, 10

configs = {}
for pop in (50, 100, 200):
    for gen in (50, 100, 200, 400):
        configs[(pop, gen, 0.9, 1.0)] = "pop_x_gen"
for pc in (0.5, 0.7, 1.0):
    configs[(100, 100, pc, 1.0)] = "crossover"
for pm in (0.5, 2.0, 4.0):
    configs[(100, 100, 0.9, pm)] = "mutation"

fields = ["instance", "pop", "gen", "pc", "pm_times_inv_n", "factor", "seed", "best_votes", "best_served",
          "front_size", "opt_votes", "gap_pct", "seconds"]
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader()
    for name, path in FILES.items():
        inst = load_pb(path)
        opt_x, proved, _ = exact_max_votes(inst, CAP)
        opt = objectives(inst, opt_x)[0]
        for (pop, gen, pc, pmm), factor in configs.items():
            for seed in range(SEEDS):
                front, t = run_nsga2(inst, CAP, pop_size=pop, n_gen=gen, pc=pc, pm=pmm / inst.n, seed=seed)
                w.writerow(dict(instance=name, pop=pop, gen=gen, pc=pc, pm_times_inv_n=pmm, factor=factor,
                                seed=seed, best_votes=front[0][0], best_served=max(f[1] for f in front),
                                front_size=len(front), opt_votes=opt,
                                gap_pct=100 * (opt - front[0][0]) / opt, seconds=round(t, 3)))
                fh.flush()
        print("done", name, flush=True)
