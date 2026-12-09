"""Summarize results/runs.csv into tables and figures for the report.

Usage: python3 src/analysis.py results/runs.csv results/

Writes:
  summary_votes.csv   per setting: optimum votes, greedy gap %, NSGA-II gap % (mean, std, best),
                      share of seeds in which NSGA-II beats or ties greedy
  summary_served.csv  per setting: best voters served by each method (exact value marked optimal or not)
  runtime.csv         mean seconds per method and instance
  fig_gap.png, fig_runtime.png
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

runs_path, out = sys.argv[1], sys.argv[2].rstrip("/")
df = pd.read_csv(runs_path)
key = ["instance", "budget_share", "cap_share"]

# ---- votes: gap to the proven optimum --------------------------------------
opt = df[df.method == "exact_votes"].set_index(key)[["votes", "optimal"]].rename(
    columns={"votes": "opt_votes", "optimal": "opt_proved"})
rows = []
for k, g in df.groupby(key):
    if k not in opt.index:
        continue
    o = opt.loc[k]
    gv = g[g.method == "greedy_vpc"].votes
    ns = g[g.method == "nsga2"].votes
    if gv.empty or ns.empty:
        continue
    gap = lambda v: 100 * (o.opt_votes - v) / o.opt_votes
    rows.append(dict(instance=k[0], budget_share=k[1], cap_share=k[2], opt_votes=o.opt_votes,
                     opt_proved=bool(o.opt_proved), greedy_gap_pct=gap(gv.iloc[0]),
                     nsga2_gap_mean_pct=gap(ns).mean(), nsga2_gap_std_pct=gap(ns).std(ddof=1),
                     nsga2_gap_best_pct=gap(ns).min(), n_seeds=len(ns),
                     nsga2_beats_or_ties_greedy=float((ns >= gv.iloc[0]).mean())))
sv = pd.DataFrame(rows)
sv.to_csv(f"{out}/summary_votes.csv", index=False)

# ---- voters served: best value found by each method -------------------------
rows = []
for k, g in df.groupby(key):
    best = lambda m, col="served": g[g.method == m][col].max() if (g.method == m).any() else np.nan
    ns = g[g.method == "nsga2"]
    # best served on any NSGA-II front, per seed
    ns_best = [max(p[1] for p in json.loads(f)) for f in ns.front_json.dropna() if f]
    ex = g[g.method == "exact_served"]
    rows.append(dict(instance=k[0], budget_share=k[1], cap_share=k[2],
                     greedy_vpc=best("greedy_vpc"), greedy_served=best("greedy_served"),
                     exact_served=ex.served.iloc[0] if len(ex) else np.nan,
                     exact_served_proved=bool(ex.optimal.iloc[0]) if len(ex) else np.nan,
                     nsga2_best_served_mean=np.mean(ns_best) if ns_best else np.nan,
                     nsga2_best_served_max=np.max(ns_best) if ns_best else np.nan,
                     n_voters=g.n_voters.iloc[0]))
pd.DataFrame(rows).to_csv(f"{out}/summary_served.csv", index=False)

# ---- runtime -----------------------------------------------------------------
rt = df.groupby(["instance", "n_projects", "n_voters", "method"]).seconds.mean().unstack("method").reset_index()
rt.to_csv(f"{out}/runtime.csv", index=False)

# ---- figures -------------------------------------------------------------------
if len(sv):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels = [f"{r.instance}\nB×{r.budget_share:g} cap {r.cap_share:g}" for r in sv.itertuples()]
    x = np.arange(len(sv))
    ax.bar(x - 0.2, sv.greedy_gap_pct, 0.4, label="greedy (votes per cost)")
    ax.bar(x + 0.2, sv.nsga2_gap_mean_pct, 0.4, yerr=sv.nsga2_gap_std_pct, label="NSGA-II (mean ± std, 10 seeds)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=90, fontsize=6)
    ax.set_ylabel("votes below the proven optimum (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{out}/fig_gap.png", dpi=200)

    fig, ax = plt.subplots(figsize=(6, 4))
    for m in ("greedy_vpc", "exact_votes", "nsga2"):
        if m in rt:
            ax.plot(rt.n_projects, rt[m], "o-", label=m)
    ax.set_yscale("log")
    ax.set_xlabel("projects in the instance")
    ax.set_ylabel("mean seconds per run")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{out}/fig_runtime.png", dpi=200)

print(sv.round(3).to_string())
