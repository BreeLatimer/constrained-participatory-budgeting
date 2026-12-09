# Constrained Participatory Budgeting: greedy vs. NSGA-II (with an exact reference)

Course project, Combinatorial Optimization, Fall 2026, University of Louisville.

A city funds citizen-proposed projects under a budget and per-category spending caps.
Voters approve projects; we compare how well methods choose the funded set.

* **Objective 1:** total approval votes of the funded projects (maximize).
* **Objective 2:** number of voters who approved at least one funded project (maximize).
  On the two Warsaw instances that record neighbourhoods we also report the *lowest
  neighbourhood share* of served voters.
* **Constraints:** total cost <= budget; for every category, cost of funded projects in that
  category <= `cap_share` x budget (a project with several categories counts toward each).

## Methods

| Method | Role | File |
|---|---|---|
| Greedy by votes per cost | classical method (the rule many cities use) | `src/methods.py` |
| Greedy for voters served (max-coverage greedy) | classical variant for objective 2 | `src/methods.py` |
| NSGA-II (library: pymoo) | meta-heuristic (genetic algorithm), both objectives | `src/nsga2.py` |
| CP-SAT exact solver (OR-Tools) | reference optimum, not one of the compared methods | `src/methods.py` |

NSGA-II design: binary string (one bit per project); random feasible initial population
(random density 5-50%, then repaired); two-point crossover; bit-flip mutation; repair
operator that removes the lowest votes-per-cost projects until the budget and every cap hold,
so all individuals are feasible; (mu + lambda) survival by non-dominated rank and crowding distance.

## Data

Four real instances from Pabulib (http://pabulib.org), placed in `data/` (not included in
this repository if redistribution is not allowed; download them from Pabulib):

| File | Instance | Projects | Voters |
|---|---|---|---|
| `Poland_Warszawa_2026.pb` | Warszawa 2026 | 83 | 61,668 |
| `Poland_Warszawa_2022_Praga-Poludnie.pb` | Warszawa Praga-Południe 2022 | 96 | 10,424 |
| `Poland_Warszawa_2023.pb` | Warszawa 2023 | 138 | 78,904 |
| `Hungary_Budapest_2024.pb` | Budapest 2024 | 175 | 28,943 |

Known limitation: the Budapest file has online votes only (about 10% of real votes were cast
on paper), so we optimize on the data as given and do not reproduce the official outcome.

## Install and run

```
pip install -r requirements.txt          # Python 3.13; see results/environment.txt
python3 tests/test_correctness.py        # brute-force checks, about 1 minute
python3 src/pb_loader.py data/Poland_Warszawa_2026.pb     # loads and checks one file
python3 src/runner.py --out results/runs.csv --seeds 10   # main grid, about 50 minutes
python3 src/analysis.py results/runs.csv results/         # tables and figures
python3 src/fairness_runner.py results/fairness.csv       # neighbourhood fairness (Warsaw only)
python3 src/sweep_runner.py results/sweep.csv             # NSGA-II parameter sweep, about 40 minutes
python3 src/sweep_analysis.py results/sweep.csv results/
python3 src/tuned_runner.py results/tuned.csv             # NSGA-II with pop 200, gen 200
```

Scripts run from the project folder. `runner.py` resumes from rows already in its CSV.

## Parameters (for reproducibility)

* Main grid: budget share {0.5, 1.0, 1.5} of each instance's real budget; category cap
  {0.3, 0.4, 1.0} of the budget (1.0 = no cap); 10 seeds (0-9).
* NSGA-II baseline: population 100, 100 generations, crossover probability 0.9, mutation
  1/n per bit. Sweep: population {50, 100, 200} x generations {50, 100, 200, 400};
  crossover {0.5, 0.7, 0.9, 1.0}; mutation {0.5, 1, 2, 4}/n. "Tuned" run: population 200, 200 generations.
* Exact solver: CP-SAT, 2 workers, 60 s limit for votes (all solved to proven optimality),
  20 s limit for voters served (often not proven optimal; the CSV records whether it was).
* Warsaw 2026 greedy variant `greedy_vpc_threshold` skips projects with fewer than 3000 votes
  (the city's recorded rule).
* Machine: see `results/environment.txt`.

## Files

* `src/pb_loader.py` reads `.pb` files into an `Instance`; `src/methods.py` greedy and exact methods;
  `src/nsga2.py` NSGA-II; `src/runner.py`, `fairness_runner.py`, `sweep_runner.py`,
  `tuned_runner.py` experiments; `src/analysis.py`, `sweep_analysis.py` summaries.
* `results/runs.csv` one row per run of the main grid (`front_json` holds each NSGA-II final front);
  `summary_votes.csv`, `summary_served.csv`, `runtime.csv`; `fairness.csv`; `sweep.csv`,
  `sweep_summary.csv`; `tuned.csv`; figures `fig_gap.png`, `fig_runtime.png`, `fig_sweep.png`.
* `tests/` correctness checks and a tiny synthetic example file.

## Reference

Faliszewski et al., Participatory Budgeting: Data, Tools and Analysis (Pabulib), and Deb et al., "A fast
and elitist multiobjective genetic algorithm: NSGA-II", IEEE Trans. Evol. Comput., 2002. Verify
full citations before using them in the report.
