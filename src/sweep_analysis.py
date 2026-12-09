"""Summarize results/sweep.csv: mean gap to the optimum and runtime for each NSGA-II setting.

Usage: python3 src/sweep_analysis.py results/sweep.csv results/
Writes sweep_summary.csv and fig_sweep.png (population x generations, per instance).
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

path, out = sys.argv[1], sys.argv[2].rstrip("/")
d = pd.read_csv(path)
cols = ["instance", "factor", "pop", "gen", "pc", "pm_times_inv_n"]
s = (d.groupby(cols)
       .agg(gap_mean=("gap_pct", "mean"), gap_std=("gap_pct", "std"), gap_best=("gap_pct", "min"),
            served_mean=("best_served", "mean"), seconds=("seconds", "mean"), runs=("seed", "count"))
       .reset_index())
s.to_csv(f"{out}/sweep_summary.csv", index=False)

pd.set_option("display.width", 220)
base = s[(s["pop"] == 100) & (s.gen == 100) & (s.pc == 0.9) & (s.pm_times_inv_n == 1.0)]
print("BASELINE (pop 100, gen 100, pc 0.9, pm 1/n)")
print(base[["instance", "gap_mean", "gap_std", "seconds"]].round(3).to_string(index=False))
for f in ("pop_x_gen", "crossover", "mutation"):
    print(f"\n{f}")
    print(s[s.factor == f].round(3).drop(columns=["factor"]).to_string(index=False))

fig, axes = plt.subplots(1, s.instance.nunique(), figsize=(11, 3.6), sharey=False)
for ax, (name, g) in zip(axes, s[s.factor == "pop_x_gen"].groupby("instance")):
    for pop, gg in g.groupby("pop"):
        ax.plot(gg.gen, gg.gap_mean, "o-", label=f"pop {pop}")
    ax.set_title(name, fontsize=10)
    ax.set_xlabel("generations")
    ax.set_xscale("log")
axes[0].set_ylabel("votes below the optimum (%), mean of 10 seeds")
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"{out}/fig_sweep.png", dpi=200)
