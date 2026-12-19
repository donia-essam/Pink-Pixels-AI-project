import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from problem import GRASS, SAND, MUD, WALL
from visualize import _terrain_image, _style_axes, TERRAIN_RGB

OUTCOME_TEXT = {"win": "robot reached the goal", "caught": "robot was caught",
                "timeout": "no result after 250 turns"}


def save_effort_chart(rows, filename="bonus_effort.png"):
    depths = [r["depth"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    ax = axes[0]
    ax.plot(depths, [r["minimax_nodes"] for r in rows], marker="o", linewidth=2.4,
            color="#c44e52", label="Minimax")
    ax.plot(depths, [r["alphabeta_nodes"] for r in rows], marker="s", linewidth=2.4,
            color="#4c72b0", label="Alpha-beta")
    ax.set_yscale("log")
    ax.set_xlabel("Search depth (plies)", fontsize=11)
    ax.set_ylabel("Nodes visited for one decision (log scale)", fontsize=11)
    ax.set_title("Nodes visited per decision", fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=10)

    ax = axes[1]
    ax.plot(depths, [r["pruned_percent"] for r in rows], marker="o", linewidth=2.4,
            color="#55a868")
    for r in rows:
        ax.annotate(f"{r['pruned_percent']:.0f}%", (r["depth"], r["pruned_percent"]),
                    ha="center", va="bottom", fontsize=9, xytext=(0, 5),
                    textcoords="offset points")
    ax.set_ylim(0, 105)
    ax.set_xlabel("Search depth (plies)", fontsize=11)
    ax.set_ylabel("Nodes saved by alpha-beta (%)", fontsize=11)
    ax.set_title("Pruning gained by alpha-beta", fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3)

    for ax in axes:
        ax.set_xticks(depths)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(filename, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _draw_game(ax, problem, result, title):
    ax.imshow(_terrain_image(problem), interpolation="nearest")
    rr = [p[0] for p in result.robot_path]
    rc = [p[1] for p in result.robot_path]
    gr = [p[0] for p in result.guard_path]
    gc = [p[1] for p in result.guard_path]
    ax.plot(gc, gr, color="#d62728", linewidth=2, linestyle="--", zorder=4,
            path_effects=[pe.Stroke(linewidth=4, foreground="white"), pe.Normal()])
    ax.plot(rc, rr, color="#1f4fd8", linewidth=2.6, zorder=5,
            path_effects=[pe.Stroke(linewidth=5, foreground="white"), pe.Normal()])
    ax.scatter([problem.start[1]], [problem.start[0]], s=170, c="#2ecc71",
               edgecolors="black", zorder=6)
    ax.text(problem.start[1], problem.start[0], "R", ha="center", va="center",
            fontsize=8, fontweight="bold", zorder=7)
    ax.scatter([problem.goal[1]], [problem.goal[0]], s=170, c="#e91e8c",
               edgecolors="black", marker="*", zorder=6)
    ax.scatter([gc[0]], [gr[0]], s=170, c="#ff9896", edgecolors="black",
               marker="s", zorder=6)
    ax.text(gc[0], gr[0], "G", ha="center", va="center", fontsize=8,
            fontweight="bold", zorder=7)
    if result.outcome == "caught":
        ax.scatter([rc[-1]], [rr[-1]], marker="X", s=190, c="red",
                   edgecolors="black", zorder=8)
    _style_axes(ax, problem)
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.set_xlabel(f"{OUTCOME_TEXT[result.outcome]}, turns = {result.turns}, "
                  f"robot cost = {result.robot_cost}", fontsize=9)


def save_games(problem, scenarios, filename="bonus_games.png"):
    fig, axes = plt.subplots(2, 2, figsize=(13, 14))
    for ax, (title, result) in zip(axes.ravel(), scenarios):
        _draw_game(ax, problem, result, title)
    handles = [Line2D([0], [0], color="#1f4fd8", lw=3, label="Robot path (MAX)"),
               Line2D([0], [0], color="#d62728", lw=2, linestyle="--",
                      label="Guard path (MIN)"),
               Line2D([0], [0], marker="o", color="w", markerfacecolor="#2ecc71",
                      markeredgecolor="black", markersize=11, label="R = robot start"),
               Line2D([0], [0], marker="s", color="w", markerfacecolor="#ff9896",
                      markeredgecolor="black", markersize=11, label="G = guard start"),
               Line2D([0], [0], marker="*", color="w", markerfacecolor="#e91e8c",
                      markeredgecolor="black", markersize=14, label="Goal"),
               Line2D([0], [0], marker="X", color="w", markerfacecolor="red",
                      markeredgecolor="black", markersize=11, label="Capture")]
    handles += [Patch(facecolor=TERRAIN_RGB[GRASS], edgecolor="gray", label="Grass"),
                Patch(facecolor=TERRAIN_RGB[SAND], edgecolor="gray", label="Sand"),
                Patch(facecolor=TERRAIN_RGB[MUD], edgecolor="gray", label="Mud"),
                Patch(facecolor=TERRAIN_RGB[WALL], edgecolor="gray", label="Wall")]
    fig.suptitle("Robot against a guard: minimax with different search depths",
                 fontsize=14, fontweight="bold", y=0.96)
    fig.subplots_adjust(hspace=0.2, wspace=0.08, bottom=0.1, top=0.92)
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=9, frameon=False)
    fig.savefig(filename, dpi=130, bbox_inches="tight")
    plt.close(fig)
