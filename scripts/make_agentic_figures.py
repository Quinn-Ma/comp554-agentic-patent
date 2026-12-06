#!/usr/bin/env python3
"""Column-width figures (3.45 in, 8 pt labels) for the final agentic-patent report.

Reads results/offline/scores.jsonl and results/timing.json of this repository.
Usage: python scripts/make_agentic_figures.py [output directory]   (default: report/figures/)
"""
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

PROJECT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT / "report" / "figures"
BLUE, ORANGE, AQUA, VIOLET, MAGENTA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7", "#e87ba4", "#555555"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.2, "lines.markersize": 3,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "legend.fontsize": 7, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
OUT.mkdir(parents=True, exist_ok=True)
rows = [json.loads(l) for l in (PROJECT / "results/offline/scores.jsonl").read_text(encoding="utf-8").splitlines()]
timing = json.loads((PROJECT / "results/timing.json").read_text(encoding="utf-8"))

# Fig. 1: the pipeline. Shaded boxes call the language model; white boxes are local code.
fig, ax = plt.subplots(figsize=(3.45, 2.55))
ax.set_xlim(0, 100)
ax.set_ylim(0, 74)
ax.axis("off")
MODEL, LOCAL = "#dce9f8", "white"


def box(x, y, w, h, text, fill, size=6.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5",
                                linewidth=0.7, edgecolor="#222222", facecolor=fill))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, linespacing=1.1)


def arrow(x1, y1, x2, y2, text=None, dx=0, dy=1.2, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=6,
                                 linewidth=0.7, color="#222222", connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, text, ha="center", va="bottom",
                fontsize=6, color=GRAY, style="italic")


box(1, 62, 22, 9, "Invention\ndisclosure", LOCAL)
box(32, 62, 30, 9, "DKG constructor\n(model or extractive)", MODEL)
box(71, 62, 27, 9, "Disclosure\nKnowledge Graph", LOCAL)
box(32, 45, 30, 9, "First draft\n(model)", MODEL)
box(1, 26, 26, 11, "Scoring Agent\nsix metrics, U", LOCAL)
box(37, 26, 26, 11, "Orchestrator\npriority vector", LOCAL)
box(73, 26, 25, 11, "Prompt\ncompiler", LOCAL)
box(37, 4, 26, 10, "Refinement\n(model)", MODEL)
box(73, 4, 25, 10, "Compliance Agent\n(every 10 iter.)", MODEL, size=6.2)
arrow(23, 66.5, 32, 66.5)
arrow(62, 66.5, 71, 66.5)
arrow(84.5, 62, 62.5, 52, rad=-0.15)
arrow(32, 49.5, 14, 37.5, "claim", dx=-8, dy=2.5, rad=0.15)
arrow(27, 31.5, 37, 31.5, "S, \u0394S")
arrow(63, 31.5, 73, 31.5, "OPV")
arrow(80, 26, 58, 14, "directives", dx=6, dy=-1, rad=0.1)
arrow(37, 9, 14, 26, "revised claim", dx=4, dy=3, rad=-0.2)
arrow(85.5, 14, 85.5, 26, "constraints", dx=8, dy=-2)
ax.text(1, 6.5, "loop until \u0394U < \u03b5\ntwice, or 20\niterations", fontsize=6, color=GRAY, va="center")
fig.savefig(OUT / "a1_pipeline.png")
plt.close(fig)

# Fig. 2: distribution of the utility and the six metrics over the as-filed claims.
keys = [("utility", "U"), ("breadth", "B"), ("novelty", "N"), ("detectability", "D"),
        ("fidelity", "F"), ("abstraction", "A"), ("complexity", "K")]
fig, ax = plt.subplots(figsize=(3.45, 1.95))
data = [[r["scores"][k] for r in rows] for k, _ in keys]
parts = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=True,
                   flierprops=dict(marker=".", markersize=1.5, markerfacecolor=GRAY, markeredgecolor="none", alpha=0.4),
                   medianprops=dict(color="#111111", linewidth=1.0),
                   whiskerprops=dict(linewidth=0.6), capprops=dict(linewidth=0.6))
for patch, (k, _) in zip(parts["boxes"], keys):
    patch.set_facecolor("#cfd8e6" if k == "utility" else ("#f6d5c6" if k in ("abstraction", "complexity") else "#dcecdf"))
    patch.set_linewidth(0.6)
ax.set_xticks(range(1, len(keys) + 1))
ax.set_xticklabels([f"{s}" for _, s in keys])
ax.set_ylabel("Score")
ax.set_ylim(-0.02, 1.02)
ax.text(6.5, 1.02, "lower is better", fontsize=6.5, color=GRAY, ha="center", va="bottom")
fig.savefig(OUT / "a2_metrics.png")
plt.close(fig)

# Fig. 3: scoring time against claim length (24 evaluation patents, median of 20 runs).
t_rows = timing["rows"]
fig, ax = plt.subplots(figsize=(3.45, 1.8))
ax.scatter([r["claim_words"] for r in t_rows], [r["ms_score"] for r in t_rows], s=9, color=BLUE,
           label="score one claim", zorder=3)
ax.scatter([r["claim_words"] for r in t_rows], [r["ms_plan_compile"] for r in t_rows], s=9,
           color=ORANGE, marker="s", label="priority vector + prompt", zorder=3)
ax.set_yscale("log")
ax.set_yticks([0.1, 1, 10, 100])
ax.set_yticklabels(["0.1", "1", "10", "100"])
ax.minorticks_off()
ax.set_xlabel("Words in the claim")
ax.set_ylabel("Time (ms)")
ax.set_ylim(0.05, 100)
ax.legend(loc="center right")
fig.savefig(OUT / "a3_time.png")
plt.close(fig)

# Fig. 4: what one refinement prompt is made of, per patent.
SYSTEM = 515     # len(prompts.REFINE_SYSTEM)
order = sorted(t_rows, key=lambda r: r["chars_refine_prompt"])
parts = {"system prompt": [SYSTEM] * len(order),
         "current claim": [r["claim_chars"] for r in order],
         "directives": [r["chars_refine_prompt"] - SYSTEM - r["claim_chars"] - r["chars_graph_text"] for r in order],
         "disclosure graph": [r["chars_graph_text"] for r in order]}
fig, ax = plt.subplots(figsize=(3.45, 1.75))
bottom = [0] * len(order)
for (name, values), color in zip(parts.items(), ("#999999", ORANGE, AQUA, BLUE)):
    ax.bar(range(len(order)), [v / 1000 for v in values], bottom=[b / 1000 for b in bottom],
           width=0.75, color=color, label=name, linewidth=0)
    bottom = [b + v for b, v in zip(bottom, values)]
ax.set_xticks([])
ax.set_xlabel("Evaluation patents, by prompt size")
ax.set_ylabel("Characters (thousands)")
ax.legend(loc="upper left", ncols=2, handlelength=1.2, columnspacing=1.0)
ax.set_ylim(0, 15)
fig.savefig(OUT / "a4_prompt.png")
plt.close(fig)
print("agentic figures written to", OUT)
share = statistics.median(r["chars_graph_text"] / r["chars_refine_prompt"] for r in t_rows)
print(f"median graph share of the refinement prompt: {share:.3f}")
