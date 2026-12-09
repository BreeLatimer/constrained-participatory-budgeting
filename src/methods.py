"""Greedy baselines and the exact reference solver for constrained participatory budgeting.

Problem: pick a set S of projects so that
    sum of cost(S) <= budget,
    for every category c: sum of cost of projects in S with category c <= cap_share * budget,
and the two objectives are
    votes(S)  = sum over projects in S of their approval votes,
    served(S) = number of voters who approved at least one project in S.

A project with several categories counts its full cost toward each of them; a
project with no category counts toward no cap.
"""
import time

import numpy as np
from ortools.sat.python import cp_model

from pb_loader import Instance


# ---------------------------------------------------------------- evaluation
def objectives(inst: Instance, x):
    """Return (votes, voters_served) for a 0/1 selection vector x."""
    x = np.asarray(x, dtype=bool)
    votes = float(inst.votes_per_project()[x].sum())
    chosen = set(np.flatnonzero(x).tolist())
    served = sum(c for ballot, c in inst.ballots if chosen.intersection(ballot))
    return votes, served


def group_shares(inst: Instance, x):
    """Share of each neighbourhood's voters who approved at least one funded project.

    Needs an instance with neighbourhood data (inst.gballots). Returns a numpy array
    with one value per neighbourhood, in inst.group_names order.
    """
    chosen = set(np.flatnonzero(np.asarray(x, dtype=bool)).tolist())
    served = np.zeros(len(inst.group_names))
    size = np.zeros(len(inst.group_names))
    for ballot, g, c in inst.gballots:
        size[g] += c
        if chosen.intersection(ballot):
            served[g] += c
    return served / size


def category_costs(inst: Instance, x):
    """Money spent per category for selection x (multi-category projects count in each)."""
    spent = {}
    for j in np.flatnonzero(np.asarray(x, dtype=bool)):
        for c in inst.categories[j]:
            spent[c] = spent.get(c, 0.0) + inst.costs[j]
    return spent


def is_feasible(inst: Instance, x, cap_share):
    """True if x respects the budget and every category cap."""
    x = np.asarray(x, dtype=bool)
    if inst.costs[x].sum() > inst.budget + 1e-9:
        return False
    return all(v <= cap_share * inst.budget + 1e-9 for v in category_costs(inst, x).values())


def _fits(inst, spent_total, spent_cat, j, cap_share):
    """Would adding project j keep the budget and all its category caps satisfied?"""
    if spent_total + inst.costs[j] > inst.budget:
        return False
    return all(spent_cat.get(c, 0.0) + inst.costs[j] <= cap_share * inst.budget for c in inst.categories[j])


# -------------------------------------------------------------------- greedy
def greedy_votes_per_cost(inst: Instance, cap_share=1.0, min_votes=0):
    """Classical rule used by cities: rank by votes per cost, add while it fits.

    Components: ranking key (votes / cost), feasibility test (budget + category
    caps), skip-and-continue when a project does not fit. `min_votes` mimics
    Warsaw's minimum-score threshold (projects below it are never funded).
    """
    t0 = time.perf_counter()
    votes = inst.votes_per_project()
    order = np.argsort(-(votes / inst.costs), kind="stable")
    x = np.zeros(inst.n, dtype=bool)
    spent, spent_cat = 0.0, {}
    for j in order:
        if votes[j] < min_votes or not _fits(inst, spent, spent_cat, j, cap_share):
            continue
        x[j] = True
        spent += inst.costs[j]
        for c in inst.categories[j]:
            spent_cat[c] = spent_cat.get(c, 0.0) + inst.costs[j]
    return x, time.perf_counter() - t0


def greedy_voters_served(inst: Instance, cap_share=1.0):
    """Greedy for the second objective: repeatedly add the project that brings the
    most not-yet-served voters per unit cost (the classic max-coverage greedy)."""
    t0 = time.perf_counter()
    n = inst.n
    # voters_of[j] = indices of distinct ballots that contain project j
    voters_of = [[] for _ in range(n)]
    for b, (ballot, _) in enumerate(inst.ballots):
        for j in ballot:
            voters_of[j].append(b)
    weight = np.array([c for _, c in inst.ballots], dtype=float)
    covered = np.zeros(len(inst.ballots), dtype=bool)
    x = np.zeros(n, dtype=bool)
    spent, spent_cat = 0.0, {}
    while True:
        best, best_ratio = -1, 0.0
        for j in range(n):
            if x[j] or not _fits(inst, spent, spent_cat, j, cap_share):
                continue
            gain = weight[[b for b in voters_of[j] if not covered[b]]].sum()
            ratio = gain / inst.costs[j]
            if ratio > best_ratio:
                best, best_ratio = j, ratio
        if best < 0:
            break
        x[best] = True
        spent += inst.costs[best]
        for c in inst.categories[best]:
            spent_cat[c] = spent_cat.get(c, 0.0) + inst.costs[best]
        covered[voters_of[best]] = True
    return x, time.perf_counter() - t0


# --------------------------------------------------------------- exact solver
def _base_model(inst: Instance, cap_share):
    """CP-SAT model with one boolean per project and the budget and cap constraints."""
    m = cp_model.CpModel()
    x = [m.NewBoolVar(f"x{j}") for j in range(inst.n)]
    cost = [int(round(c)) for c in inst.costs]
    m.Add(sum(cost[j] * x[j] for j in range(inst.n)) <= int(inst.budget))
    cap = int(cap_share * inst.budget)
    for c in inst.category_names():
        members = [j for j in range(inst.n) if c in inst.categories[j]]
        m.Add(sum(cost[j] * x[j] for j in members) <= cap)
    return m, x


def _solve(m, time_limit, workers=2):
    """Run CP-SAT and return (solver, status)."""
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = time_limit
    s.parameters.num_workers = workers
    return s, s.Solve(m)


def exact_max_votes(inst: Instance, cap_share=1.0, time_limit=60):
    """Optimal selection for objective 1 (total votes). Returns (x, optimal?, seconds)."""
    t0 = time.perf_counter()
    m, x = _base_model(inst, cap_share)
    v = inst.votes_per_project().astype(int)
    m.Maximize(sum(int(v[j]) * x[j] for j in range(inst.n)))
    s, st = _solve(m, time_limit)
    sel = np.array([s.Value(x[j]) for j in range(inst.n)], dtype=bool)
    return sel, st == cp_model.OPTIMAL, time.perf_counter() - t0


def exact_max_served(inst: Instance, cap_share=1.0, min_votes=None, time_limit=120):
    """Optimal selection for objective 2 (voters served), optionally requiring
    total votes >= min_votes (this gives points on the trade-off curve).

    One boolean per distinct ballot says whether that ballot is served; it can be
    1 only if at least one of its projects is chosen. Identical ballots are merged,
    so the model has one boolean per distinct ballot, weighted by how many voters
    cast it.
    """
    t0 = time.perf_counter()
    m, x = _base_model(inst, cap_share)
    y = []
    for b, (ballot, _) in enumerate(inst.ballots):
        yb = m.NewBoolVar(f"y{b}")
        m.Add(sum(x[j] for j in ballot) >= 1).OnlyEnforceIf(yb)
        y.append(yb)
    if min_votes is not None:
        v = inst.votes_per_project().astype(int)
        m.Add(sum(int(v[j]) * x[j] for j in range(inst.n)) >= int(min_votes))
    m.Maximize(sum(c * y[b] for b, (_, c) in enumerate(inst.ballots)))
    s, st = _solve(m, time_limit)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None, False, time.perf_counter() - t0
    sel = np.array([s.Value(x[j]) for j in range(inst.n)], dtype=bool)
    return sel, st == cp_model.OPTIMAL, time.perf_counter() - t0
