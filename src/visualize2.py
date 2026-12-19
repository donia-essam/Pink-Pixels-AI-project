import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import visualize
from visualize import (_terrain_image, _mark_start_goal, _style_axes,
                       _legend_handles, draw_result)

visualize.CAPTIONS.update({
    "Greedy-Manhattan": "Follows only the heuristic h(n): very few expansions,\nbut the path is not optimal.",
    "Greedy-Euclidean": "Follows only the heuristic h(n): very few expansions,\nbut the path is not optimal.",
    "A*-Manhattan": "Orders nodes by g(n)+h(n): optimal path,\nand fewer expansions than UCS.",
    "A*-Euclidean": "Orders nodes by g(n)+h(n): optimal path,\nbut the weaker heuristic prunes less.",
})

FAMILY_COLORS = {"Uninformed": "#4c78a8", "Informed": "#f58518", "Local": "#54a24b"}
LOCAL_COLORS = {"Hill Climbing": "#2e7d32", "Simulated Annealing": "#e08a00",
                "Genetic Algorithm": "#7b3fa0"}


def save_informed_all(problem, results, filename="phase2_informed.png"):
    fig, axes = plt.subplots(2, 2, figsize=(13, 15))
    overlay = None
    for ax, res in zip(axes.ravel(), results):
        overlay = draw_result(problem, res, ax)
    fig.suptitle("Heuristic search: Greedy Best-First and A* with two heuristics",
                 fontsize=15, fontweight="bold", y=0.96)
    fig.subplots_adjust(hspace=0.17, wspace=0.08, bottom=0.115, top=0.925)
    cax = fig.add_axes([0.3, 0.085, 0.4, 0.012])
    cbar = fig.colorbar(overlay, cax=cax, orientation="horizontal", ticks=[])
    cbar.set_label("Expansion order:  light blue = expanded early  \u2192  "
                   "dark blue = expanded late", fontsize=10)
    fig.legend(handles=_legend_handles(), loc="lower center", ncol=8,
               fontsize=9, frameon=False)
    fig.savefig(filename, dpi=130, bbox_inches="tight")
    plt.close(fig)


def save_informed_individual(problem, result, filename):
    fig, ax = plt.subplots(figsize=(7, 8.4))
    overlay = draw_result(problem, result, ax)
    cbar = fig.colorbar(overlay, ax=ax, orientation="horizontal",
                        fraction=0.04, pad=0.13, ticks=[])
    cbar.set_label("Expansion order:  light = early  \u2192  dark = late", fontsize=9)
    fig.legend(handles=_legend_handles(), loc="lower center", ncol=4,
               fontsize=8.5, frameon=False)
    fig.subplots_adjust(bottom=0.2)
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_convergence(local_results, optimum, filename="convergence.png"):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    for ax, (name, runs) in zip(axes, local_results.items()):
        color = LOCAL_COLORS[name]
        length = min(len(r.history) for r in runs)
        data = np.array([r.history[:length] for r in runs], dtype=float)
        x = np.arange(length)
        for row in data:
            ax.plot(x, row, color=color, alpha=0.22, linewidth=1)
        ax.fill_between(x, data.min(axis=0), data.max(axis=0), color=color, alpha=0.12)
        ax.plot(x, data.mean(axis=0), color=color, linewidth=2.8, label="Mean of 10 runs")
        ax.axhline(optimum, color="red", linestyle="--", linewidth=1.8,
                   label=f"Optimal cost = {optimum:g} (UCS / A*)")
        ax.set_title(name, fontsize=13, fontweight="bold")
        ax.set_xlabel("Generation" if name == "Genetic Algorithm" else "Iteration",
                      fontsize=11)
        ax.set_ylabel("Best fitness so far (lower is better)", fontsize=10)
        ax.set_ylim(0, max(data.max() * 1.05, optimum * 2))
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper right", fontsize=9)
    fig.suptitle("Convergence of the local search methods (10 seeds each; thin lines = single runs, band = min to max)",
                 fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(filename, dpi=140, bbox_inches="tight")
    plt.close(fig)


def save_local_paths(problem, local_results, filename="local_best_paths.png"):
    fig, axes = plt.subplots(1, 3, figsize=(18, 7.4))
    for ax, (name, runs) in zip(axes, local_results.items()):
        best = min(runs, key=lambda r: r.fitness)
        ax.imshow(_terrain_image(problem), interpolation="nearest")
        rows = [p[0] for p in best.path]
        cols = [p[1] for p in best.path]
        color = LOCAL_COLORS[name]
        ax.plot(cols, rows, color=color, linewidth=2.6, zorder=5,
                path_effects=[pe.Stroke(linewidth=5, foreground="white"), pe.Normal()])
        if not best.reached:
            ax.scatter([cols[-1]], [rows[-1]], marker="X", s=150, c="red",
                       edgecolors="black", zorder=8)
        _mark_start_goal(ax, problem)
        _style_axes(ax, problem)
        status = (f"reached goal, cost {best.cost}" if best.reached
                  else "did not reach the goal (stuck at X)")
        ax.set_title(f"{name}\nbest of 10 runs: {status}",
                     fontsize=11, fontweight="bold")
        reached_count = sum(r.reached for r in runs)
        ax.set_xlabel(f"{reached_count} of {len(runs)} runs reached the goal", fontsize=10)
    fig.legend(handles=[h for h in _legend_handles()
                        if h.get_label() not in ("Expanded state", "Final path")],
               loc="lower center", ncol=6, fontsize=9, frameon=False)
    fig.subplots_adjust(bottom=0.12)
    fig.savefig(filename, dpi=140, bbox_inches="tight")
    plt.close(fig)


def save_summary(rows, optimum, filename="summary_all_algorithms.png"):
    names = [r["name"] for r in rows]
    colors = [FAMILY_COLORS[r["family"]] for r in rows]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.2))

    ax = axes[0]
    cost = [r["cost_avg"] for r in rows]
    bars = ax.bar(x, [c if np.isfinite(c) else 0 for c in cost], color=colors,
                  edgecolor="black", linewidth=0.6)
    for i, r in enumerate(rows):
        if r["family"] == "Local" and np.isfinite(r["cost_best"]):
            ax.errorbar(i, r["cost_avg"], yerr=[[r["cost_avg"] - r["cost_best"]],
                                                [r["cost_worst"] - r["cost_avg"]]],
                        color="black", capsize=4, linewidth=1.4)
        label = f"{r['cost_avg']:.0f}" if np.isfinite(r["cost_avg"]) else "n/a"
        ax.annotate(label, (i, r["cost_avg"] if np.isfinite(r["cost_avg"]) else 0),
                    ha="center", va="bottom", fontsize=9, fontweight="bold",
                    xytext=(0, 4), textcoords="offset points")
    ax.axhline(optimum, color="red", linestyle="--", linewidth=1.6)
    ax.text(len(rows) - 0.5, optimum, f" optimal = {optimum:g}", color="red",
            va="bottom", ha="right", fontsize=9)
    ax.set_title("Solution cost (lower is better)\nlocal search: mean of runs that reached the goal, bars = best to worst",
                 fontsize=10.5, fontweight="bold")

    ax = axes[1]
    times = [r["time_ms"] for r in rows]
    ax.bar(x, times, color=colors, edgecolor="black", linewidth=0.6)
    ax.set_yscale("log")
    ax.set_ylim(top=max(times) * 6)
    for i, t in enumerate(times):
        ax.annotate(f"{t:,.0f}" if t >= 100 else f"{t:,.1f}", (i, t), ha="center",
                    va="bottom", fontsize=9, fontweight="bold",
                    xytext=(0, 4), textcoords="offset points")
    ax.set_title("Running time, ms (log scale)", fontsize=10.5, fontweight="bold")

    ax = axes[2]
    memory = [r["memory"] for r in rows]
    ax.bar(x, memory, color=colors, edgecolor="black", linewidth=0.6)
    ax.set_yscale("log")
    ax.set_ylim(top=max(memory) * 6)
    for i, m in enumerate(memory):
        ax.annotate(f"{m:,.0f}", (i, m), ha="center", va="bottom", fontsize=9,
                    fontweight="bold", xytext=(0, 4), textcoords="offset points")
    ax.set_title("Memory: max frontier size, or candidate solutions kept (log scale)",
                 fontsize=10.5, fontweight="bold")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=40, ha="right", fontsize=9.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(0, max(r["cost_worst"] if np.isfinite(r["cost_worst"]) else 0
                            for r in rows) * 1.15)
    fig.legend(handles=[Patch(facecolor=c, edgecolor="black", label=f)
                        for f, c in FAMILY_COLORS.items()],
               loc="upper center", ncol=3, fontsize=11, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    fig.savefig(filename, dpi=140, bbox_inches="tight")
    plt.close(fig)
