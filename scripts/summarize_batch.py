#!/usr/bin/env python3
"""Tables I and II, the convergence figure, and the cost table for a finished batch.

    python scripts/summarize_batch.py runs/batch --out results
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from claimopt.evaluate import convergence, cost_table, domain_table, load_runs, metric_table  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("batch")
ap.add_argument("--out", default="results")
ap.add_argument("--price-in", type=float, default=4.0, help="$ per million input tokens")
ap.add_argument("--price-out", type=float, default=20.0, help="$ per million output tokens")
args = ap.parse_args()

runs = load_runs(args.batch)
if not runs:
    sys.exit(f"no finished runs in {args.batch}")
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

lines = ["| Domain | Patents | Initial | Final | Mean improvement | SD of final |",
         "|---|---|---|---|---|---|"]
lines += [f"| {r['domain']} | {r['patents']} | {r['initial']:.3f} | {r['final']:.3f} | "
          f"{r['improvement_pct']:+.1f}% | {r['final_sd']:.3f} |" for r in domain_table(runs)]
lines += ["", "| Metric | Initial | Final | Change | SD of final |", "|---|---|---|---|---|"]
lines += [f"| {r['metric']} | {r['initial']:.2f} | {r['final']:.2f} | {r['change_pct']:+.1f}% | "
          f"{r['final_sd']:.2f} |" for r in metric_table(runs)]
costs = cost_table(runs, args.price_in, args.price_out)
lines += ["", "| Cost measure | Value |", "|---|---|"]
lines += [f"| {k.replace('_', ' ')} | {v:.2f} |" for k, v in costs.items()]
(out / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
(out / "costs.json").write_text(json.dumps(costs, indent=2), encoding="utf-8")
print("\n".join(lines))

iterations = max(len(r["trace"]["steps"]) for r in runs) - 1
curves = convergence(runs, iterations)
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(6.4, 3.8))
colors = {"utility": "#0b0b0b", "breadth": "#2a78d6", "novelty": "#eb6834",
          "detectability": "#1baf7a", "fidelity": "#4a3aa7", "abstraction": "#e87ba4",
          "complexity": "#eda100"}
for key, values in curves.items():
    ax.plot(range(len(values)), values, color=colors[key], linewidth=2.6 if key == "utility" else 1.8,
            label=key)
ax.set_xlabel("iteration")
ax.set_ylabel("mean score over patents")
ax.set_ylim(0, 1)
ax.grid(axis="y", color="#e1e0d9", linewidth=0.6)
ax.legend(ncols=4, fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.tight_layout()
fig.savefig(out / "convergence.png", dpi=200)
print(f"\nwrote {out / 'tables.md'} and {out / 'convergence.png'}")
