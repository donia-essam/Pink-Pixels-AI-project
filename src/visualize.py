"""
visualize.py
------------
Figures for the Robot Path Planning project (NumPy + Matplotlib only).

How to read the figures
  * Background colours   : terrain (grass / sand / mud) and walls.
  * Blue overlay         : states the algorithm EXPANDED. Light blue = expanded
                           early, dark blue = expanded late (see the colour bar).
                           Cells with no blue were never expanded.
  * Red line             : the final path returned by the algorithm.
  * S / G                : start and goal cells.

Figures produced
  map.png                 the environment only
  result_<ALGO>.png       one figure per algorithm
  all_algorithms.png      the four algorithms side by side
  path_comparison.png     the four final paths drawn on one map
  metrics_comparison.png  bar charts of the measured metrics
"""

import matplotlib
matplotlib.use("Agg")                      # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.patheffects as pe

from problem import GRASS, SAND, MUD, WALL

TERRAIN_RGB = {GRASS: (0.80, 0.93, 0.74), SAND: (0.98, 0.88, 0.58),
               MUD: (0.58, 0.40, 0.27), WALL: (0.16, 0.16, 0.20)}

ALGO_COLORS = {"BFS": "#1f77b4", "DFS": "#ff7f0e",
               "UCS": "#d62728", "IDS": "#2ca02c"}

# One-line explanation shown under each figure.
CAPTIONS = {
    "BFS": "Expands level by level (FIFO queue): fewest steps,\nbut it ignores terrain cost.",
    "DFS": "Dives deep first (stack): expands few nodes,\nbut the path is long and winding.",
    "UCS": "Expands the cheapest node first (priority queue):\nthe only one that minimizes total cost.",
    "IDS": "Repeats depth-limited DFS with growing limits: same path\nas BFS, but huge repeated work (last iteration shown).",
}


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _terrain_image(problem):
    img = np.zeros((problem.rows, problem.cols, 3))
    for r in range(problem.rows):
        for c in range(problem.cols):
            img[r, c] = TERRAIN_RGB[problem.grid[r][c]]
    return img


def _outlined(artist_kwargs=None):
    return [pe.Stroke(linewidth=5, foreground="white"), pe.Normal()]


def _mark_start_goal(ax, problem):
    for (r, c), label, color in ((problem.start, "S", "#2ecc71"),
                                 (problem.goal, "G", "#e91e8c")):
        ax.scatter([c], [r], s=170, c=color, edgecolors="black",
                   linewidths=1.2, zorder=6)
        ax.text(c, r, label, ha="center", va="center", fontsize=8,
                fontweight="bold", color="black", zorder=7)


def _style_axes(ax, problem):
    ax.set_xlim(-0.5, problem.cols - 0.5)
    ax.set_ylim(problem.rows - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)


def draw_result(problem, result, ax, show_caption=True):
    """Draw one algorithm: terrain, expanded states, final path.
    Returns the image handle of the blue overlay (used for the colour bar)."""
    ax.imshow(_terrain_image(problem), interpolation="nearest")

    # Blue overlay: colour = order in which the state was expanded.
    n = max(len(result.explored), 1)
    order = np.full((problem.rows, problem.cols), np.nan)
    for i, (r, c) in enumerate(result.explored):
        order[r, c] = i
    overlay = ax.imshow(np.ma.masked_invalid(order), cmap="Blues",
                        norm=Normalize(vmin=-0.35 * n, vmax=n),
                        alpha=0.75, interpolation="nearest")

    # Final path (white outline makes the red line visible on any terrain).
    if result.found:
        rows = [p[0] for p in result.path]
        cols = [p[1] for p in result.path]
        ax.plot(cols, rows, color="red", linewidth=2.2, zorder=5,
                path_effects=_outlined())
    _mark_start_goal(ax, problem)
    _style_axes(ax, problem)

    total = problem.num_states()
    ax.set_title(
        f"{result.name}\n"
        f"cost = {result.cost}   |   steps = {len(result.actions)}   |   "
        f"expanded = {result.expanded:,}",
        fontsize=11, fontweight="bold", pad=8)
    if show_caption:
        extra = ""
        if result.name != "IDS":
            extra = f"  ({100 * result.expanded / total:.0f}% of the {total:,} states)"
        ax.set_xlabel(CAPTIONS[result.name] + extra, fontsize=9, labelpad=6)
    return overlay


def _legend_handles():
    return [Patch(facecolor=TERRAIN_RGB[GRASS], edgecolor="gray", label="Grass (cost 1)"),
            Patch(facecolor=TERRAIN_RGB[SAND], edgecolor="gray", label="Sand (cost 3)"),
            Patch(facecolor=TERRAIN_RGB[MUD], edgecolor="gray", label="Mud (cost 5)"),
            Patch(facecolor=TERRAIN_RGB[WALL], edgecolor="gray", label="Wall (blocked)"),
            Patch(facecolor="#6baed6", edgecolor="gray", label="Expanded state"),
            Line2D([0], [0], color="red", lw=2.5, label="Final path"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#2ecc71",
                   markeredgecolor="black", markersize=11, label="S = start"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#e91e8c",
                   markeredgecolor="black", markersize=11, label="G = goal")]


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------
def save_map(problem, filename="map.png"):
    fig, ax = plt.subplots(figsize=(6.5, 7.2))
    ax.imshow(_terrain_image(problem), interpolation="nearest")
    _mark_start_goal(ax, problem)
    _style_axes(ax, problem)
    ax.set_title(f"Environment: {problem.rows}x{problem.cols} grid, "
                 f"{problem.num_states():,} free cells (states)",
                 fontsize=11, fontweight="bold")
    fig.legend(handles=[h for h in _legend_handles()
                        if h.get_label() not in ("Expanded state", "Final path")],
               loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.subplots_adjust(bottom=0.14)
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_individual(problem, result, filename):
    fig, ax = plt.subplots(figsize=(7, 8.4))
    overlay = draw_result(problem, result, ax)
    cbar = fig.colorbar(overlay, ax=ax, orientation="horizontal",
                        fraction=0.04, pad=0.13, ticks=[])
    cbar.set_label("Expansion order:  light = early  →  dark = late", fontsize=9)
    fig.legend(handles=_legend_handles(), loc="lower center", ncol=4,
               fontsize=8.5, frameon=False)
    fig.subplots_adjust(bottom=0.2)
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_all(problem, results, filename="all_algorithms.png"):
    fig, axes = plt.subplots(2, 2, figsize=(13, 15))
    overlay = None
    for ax, res in zip(axes.ravel(), results):
        overlay = draw_result(problem, res, ax)
    fig.suptitle("Uninformed search on the Robot Path Planning map",
                 fontsize=15, fontweight="bold", y=0.96)
    fig.subplots_adjust(hspace=0.17, wspace=0.08, bottom=0.115, top=0.925)
    cax = fig.add_axes([0.3, 0.085, 0.4, 0.012])
    cbar = fig.colorbar(overlay, cax=cax, orientation="horizontal", ticks=[])
    cbar.set_label("Expansion order:  light blue = expanded early  →  "
                   "dark blue = expanded late", fontsize=10)
    fig.legend(handles=_legend_handles(), loc="lower center", ncol=8,
               fontsize=9, frameon=False)
    fig.savefig(filename, dpi=130, bbox_inches="tight")
    plt.close(fig)


def save_path_comparison(problem, results, filename="path_comparison.png"):
    """All final paths on ONE map. BFS and IDS find the same path, so IDS is
    drawn dashed on top of BFS; the legend gives each path's cost."""
    fig, ax = plt.subplots(figsize=(8, 9))
    ax.imshow(_terrain_image(problem), interpolation="nearest")
    style = {"BFS": dict(lw=4.5, ls="-", z=3), "DFS": dict(lw=2.2, ls="-", z=2),
             "UCS": dict(lw=3, ls="-", z=5), "IDS": dict(lw=2.5, ls=(0, (3, 3)), z=4)}
    handles = []
    for res in results:
        if not res.found:
            continue
        s = style[res.name]
        rows = [p[0] for p in res.path]
        cols = [p[1] for p in res.path]
        ax.plot(cols, rows, color=ALGO_COLORS[res.name], linewidth=s["lw"],
                linestyle=s["ls"], zorder=s["z"],
                path_effects=[pe.Stroke(linewidth=s["lw"] + 2, foreground="white"),
                              pe.Normal()])
        handles.append(Line2D([0], [0], color=ALGO_COLORS[res.name], lw=3,
                              ls="--" if res.name == "IDS" else "-",
                              label=f"{res.name}: cost {res.cost}, {len(res.actions)} steps"))
    _mark_start_goal(ax, problem)
    _style_axes(ax, problem)
    ax.set_title("Final paths of the four algorithms", fontsize=13, fontweight="bold")
    ax.set_xlabel("BFS and IDS return the same path (dashed green on top of blue).\n"
                  "UCS (red) is the cheapest; DFS (orange) is long and winding.",
                  fontsize=9.5)
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=10, frameon=False)
    fig.subplots_adjust(bottom=0.12)
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_metrics_chart(results, filename="metrics_comparison.png",
                       time_ms_override=None):
    """Bar charts of the measured metrics. Counts and time use a log scale
    because IDS is orders of magnitude larger than the others.
    `time_ms_override` ({name: ms}) lets you plot times measured elsewhere."""
    names = [r.name for r in results]
    times = [(time_ms_override or {}).get(r.name, r.time_sec * 1000) for r in results]
    metrics = [("Path cost\n(lower is better)", [r.cost for r in results], False),
               ("Nodes expanded\n(log scale)", [r.expanded for r in results], True),
               ("Nodes generated\n(log scale)", [r.generated for r in results], True),
               ("Max frontier size\n(memory)", [r.max_frontier for r in results], False),
               ("Running time, ms\n(log scale)", times, True)]
    colors = [ALGO_COLORS[n] for n in names]

    fig, axes = plt.subplots(1, len(metrics), figsize=(19, 4.6))
    for ax, (title, values, log) in zip(axes, metrics):
        bars = ax.bar(names, values, color=colors, edgecolor="black", linewidth=0.6)
        if log:
            ax.set_yscale("log")
            ax.set_ylim(top=max(values) * 6)
        else:
            ax.set_ylim(top=max(values) * 1.18)
        for b, v in zip(bars, values):
            label = f"{v:,.0f}" if float(v).is_integer() or v >= 100 else f"{v:,.1f}"
            ax.annotate(label, (b.get_x() + b.get_width() / 2, v),
                        ha="center", va="bottom", fontsize=9, fontweight="bold",
                        xytext=(0, 3), textcoords="offset points")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=10)
    fig.suptitle("Measured performance of the uninformed search algorithms",
                 fontsize=14, fontweight="bold", y=1.04)
    fig.tight_layout()
    fig.savefig(filename, dpi=140, bbox_inches="tight")
    plt.close(fig)
