"""NSGA-II for constrained participatory budgeting (library: pymoo).

Encoding      binary string of length n; bit j = 1 means project j is funded.
Objectives    maximize total votes and maximize voters served (pymoo minimizes, so
              the two objectives are negated inside the problem).
Constraints   total cost <= budget and per-category cost <= cap_share * budget.
              Handled by REPAIR: every new solution that breaks a constraint loses
              projects, lowest votes-per-cost first (only from the violated
              categories when a category cap is the problem), until it is feasible.
              All individuals are therefore always feasible.
Initialization  each bit is set with a random density in [0.05, 0.5], then repaired.
Crossover     two-point crossover with probability pc.
Mutation      bit flip, per-bit probability pm (default 1/n).
Selection     binary tournament on (rank, crowding distance), as in standard NSGA-II.
Replacement   (mu + lambda) survival: parents and offspring are merged, sorted into
              non-dominated fronts, and the best `pop_size` are kept (this is the
              elitism of NSGA-II); ties inside the last front are broken by crowding distance.
"""
import time

import numpy as np
import scipy.sparse as sp
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.core.repair import Repair
from pymoo.core.sampling import Sampling
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.optimize import minimize

from pb_loader import Instance


class _Model:
    """Precomputed arrays shared by evaluation and repair."""

    def __init__(self, inst: Instance, cap_share: float):
        self.n = inst.n
        self.costs = inst.costs.astype(float)
        self.budget = float(inst.budget)
        self.votes = inst.votes_per_project()
        self.ratio = self.votes / self.costs  # repair removes the lowest ratio first
        cats = inst.category_names()
        # membership matrix: n projects x K categories (multi-category projects count in each)
        self.M = np.zeros((self.n, max(len(cats), 1)))
        for j, cs in enumerate(inst.categories):
            for c in cs:
                self.M[j, cats.index(c)] = 1.0
        self.cap = cap_share * self.budget
        # ballots as a sparse 0/1 matrix (distinct ballots x projects) with voter weights
        rows, cols = [], []
        for b, (ballot, _) in enumerate(inst.ballots):
            rows += [b] * len(ballot)
            cols += list(ballot)
        self.B = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                               shape=(len(inst.ballots), self.n))
        self.w = np.array([c for _, c in inst.ballots], dtype=float)
        # optional neighbourhood structure: ballots kept apart per neighbourhood
        self.has_groups = bool(inst.gballots)
        if self.has_groups:
            r, c_, v = [], [], []
            for b, (ballot, g, cnt) in enumerate(inst.gballots):
                r += [b] * len(ballot)
                c_ += list(ballot)
            self.GB = sp.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c_)),
                                    shape=(len(inst.gballots), self.n))
            ng = len(inst.group_names)
            self.GW = sp.csr_matrix(([cnt for _, _, cnt in inst.gballots],
                                     (list(range(len(inst.gballots))), [g for _, g, _ in inst.gballots])),
                                    shape=(len(inst.gballots), ng), dtype=float)
            self.gsize = np.asarray(self.GW.sum(axis=0)).ravel()

    def objectives(self, X):
        """(votes, served) for each row of the 0/1 matrix X (pop x n)."""
        Xf = X.astype(np.float32)
        votes = X @ self.votes
        covered = (self.B @ Xf.T) > 0  # (ballots x pop)
        served = self.w @ covered
        return votes, served

    def min_group_share(self, X):
        """Lowest neighbourhood share of served voters, for each row of X (pop x n)."""
        covered = ((self.GB @ X.astype(np.float32).T) > 0).astype(float)  # (ballots x pop)
        served_g = self.GW.T @ covered                                    # (groups x pop)
        return (served_g / self.gsize[:, None]).min(axis=0)

    def repair_one(self, x):
        """Remove projects (lowest votes per cost first) until x is feasible."""
        x = x.astype(bool).copy()
        while True:
            sel = np.flatnonzero(x)
            if sel.size == 0:
                return x
            over_total = self.costs[sel].sum() > self.budget
            spent = (self.costs * x) @ self.M
            bad_cats = spent > self.cap + 1e-9
            if not over_total and not bad_cats.any():
                return x
            cand = sel
            if bad_cats.any():
                in_bad = (self.M[sel][:, bad_cats].sum(axis=1) > 0)
                cand = sel[in_bad]
            drop = cand[np.argmin(self.ratio[cand])]
            x[drop] = False


class _Problem(Problem):
    """Two maximization objectives, written as minimization of the negatives."""

    def __init__(self, model, second="served"):
        super().__init__(n_var=model.n, n_obj=2, xl=0, xu=1, vtype=bool)
        self.model = model
        self.second = second  # "served" or "min_group"

    def _evaluate(self, X, out, *args, **kwargs):
        Xb = X.astype(bool)
        if self.second == "min_group":
            out["F"] = np.column_stack([-(Xb @ self.model.votes), -self.model.min_group_share(Xb)])
        else:
            v, s = self.model.objectives(Xb)
            out["F"] = np.column_stack([-v, -s])


class _RepairOp(Repair):
    """pymoo operator that repairs every row of X."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def _do(self, problem, X, **kwargs):
        return np.array([self.model.repair_one(x) for x in X])


class _Sampling(Sampling):
    """Random feasible initial population."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def _do(self, problem, n_samples, **kwargs):
        rng = np.random.default_rng(kwargs.get("seed_value", None))
        out = []
        for _ in range(n_samples):
            p = rng.uniform(0.05, 0.5)
            out.append(self.model.repair_one(rng.random(self.model.n) < p))
        return np.array(out)


def run_nsga2(inst: Instance, cap_share=1.0, pop_size=100, n_gen=100, pc=0.9, pm=None, seed=0,
              second="served"):
    """Run NSGA-II once. Returns (front, seconds), where front is a list of
    (votes, second objective, selection-vector) for the final non-dominated solutions.
    The second objective is voters served (default) or, with second="min_group", the
    lowest neighbourhood share of served voters (needs neighbourhood data)."""
    t0 = time.perf_counter()
    model = _Model(inst, cap_share)
    pm = 1.0 / model.n if pm is None else pm
    np.random.seed(seed)  # pymoo's samplers/operators draw from numpy's global RNG
    algo = NSGA2(
        pop_size=pop_size,
        sampling=_Sampling(model),
        crossover=TwoPointCrossover(prob=pc),
        mutation=BitflipMutation(prob=1.0, prob_var=pm),
        repair=_RepairOp(model),
        eliminate_duplicates=True,
    )
    res = minimize(_Problem(model, second), algo, ("n_gen", n_gen), seed=seed, verbose=False)
    X = np.atleast_2d(res.X).astype(bool)
    F = np.atleast_2d(res.F)
    front = [(-F[i, 0], -F[i, 1], X[i]) for i in range(len(X))]
    front.sort(key=lambda t: -t[0])
    return front, time.perf_counter() - t0
