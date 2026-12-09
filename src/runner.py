"""Experiment runner: every method on every instance and setting, results to CSV.

Usage:  python3 src/runner.py --out results/runs.csv [--seeds 10]

Grid (all values are the defaults recorded in the report):
    instances      the four Pabulib files in data/
    budget_share   0.5, 1.0, 1.5  (multiplier on each instance's real budget)
    cap_share      0.3, 0.4, 1.0  (max share of the budget per category; 1.0 = no cap)
    methods        greedy_vpc, greedy_vpc_threshold (Warsaw's real rule only), greedy_served,
                   exact_votes, exact_served (time-limited), nsga2 (one run per seed)
NSGA-II parameters are fixed everywhere: pop 100, 100 generations, pc 0.9, pm 1/n.

One CSV row per (instance, budget_share, cap_share, method, seed). Rows already in
the file are skipped, so an interrupted run can simply be started again.
"""
import argparse
import csv
import dataclasses
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from methods import (exact_max_served, exact_max_votes, greedy_voters_served,
                     greedy_votes_per_cost, is_feasible, objectives)
from nsga2 import run_nsga2
from pb_loader import load_pb

INSTANCES = {
    "Warszawa2026": "data/Poland_Warszawa_2026.pb",
    "PragaPoludnie2022": "data/Poland_Warszawa_2022_Praga-Poludnie.pb",
    "Warszawa2023": "data/Poland_Warszawa_2023.pb",
    "Budapest2024": "data/Hungary_Budapest_2024.pb",
}
BUDGET_SHARES = [0.5, 1.0, 1.5]
CAP_SHARES = [0.3, 0.4, 1.0]
FIELDS = ["instance", "n_projects", "n_voters", "budget_share", "cap_share", "method", "seed",
          "votes", "served", "n_funded", "feasible", "optimal", "seconds", "front_json"]


def done_keys(path):
    """Set of (instance, budget_share, cap_share, method, seed) already in the CSV."""
    if not os.path.exists(path):
        return set()
    with open(path, newline="") as fh:
        return {(r["instance"], float(r["budget_share"]), float(r["cap_share"]), r["method"], int(r["seed"]))
                for r in csv.DictReader(fh)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/runs.csv")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--exact-served-limit", type=float, default=20.0)
    ap.add_argument("--instances", nargs="*", default=list(INSTANCES))
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    seen = done_keys(args.out)
    new_file = not os.path.exists(args.out)
    fh = open(args.out, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=FIELDS)
    if new_file:
        w.writeheader()

    for name in args.instances:
        base = load_pb(INSTANCES[name])
        for bs in BUDGET_SHARES:
            inst = dataclasses.replace(base, budget=base.budget * bs)
            for cs in CAP_SHARES:
                def log(method, seed, x, secs, optimal="", front=None):
                    v, s = objectives(inst, x)
                    w.writerow(dict(instance=name, n_projects=inst.n, n_voters=inst.n_voters,
                                    budget_share=bs, cap_share=cs, method=method, seed=seed,
                                    votes=v, served=s, n_funded=int(x.sum()),
                                    feasible=is_feasible(inst, x, cs), optimal=optimal,
                                    seconds=round(secs, 4),
                                    front_json=json.dumps(front) if front else ""))
                    fh.flush()

                def todo(method, seed=0):
                    return (name, bs, cs, method, seed) not in seen

                if todo("greedy_vpc"):
                    x, t = greedy_votes_per_cost(inst, cs)
                    log("greedy_vpc", 0, x, t)
                thr = float(base.meta.get("min_project_score_threshold", 0) or 0)
                if thr > 0 and todo("greedy_vpc_threshold"):
                    # Warsaw 2026 records a minimum score (3000 votes) below which a project is never funded.
                    x, t = greedy_votes_per_cost(inst, cs, min_votes=thr)
                    log("greedy_vpc_threshold", 0, x, t)
                if todo("greedy_served"):
                    x, t = greedy_voters_served(inst, cs)
                    log("greedy_served", 0, x, t)
                if todo("exact_votes"):
                    x, opt, t = exact_max_votes(inst, cs)
                    log("exact_votes", 0, x, t, optimal=opt)
                if todo("exact_served"):
                    x, opt, t = exact_max_served(inst, cs, time_limit=args.exact_served_limit)
                    if x is not None:
                        log("exact_served", 0, x, t, optimal=opt)
                for seed in range(args.seeds):
                    if not todo("nsga2", seed):
                        continue
                    front, t = run_nsga2(inst, cs, pop_size=100, n_gen=100, seed=seed)
                    best = front[0]  # front is sorted by votes, so this is the max-votes point
                    pts = [[round(f[0]), round(f[1])] for f in front]
                    log("nsga2", seed, best[2], t, front=pts)
                print(f"done {name} budget x{bs} cap {cs}", flush=True)
    fh.close()


if __name__ == "__main__":
    main()
