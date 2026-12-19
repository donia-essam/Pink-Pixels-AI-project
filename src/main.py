from output_paths import result_path, figure_path
"""
main.py
-------
Runs BFS, DFS, UCS and IDS on the Robot Path Planning problem, prints the
measurements, checks that every returned path is valid, and saves the figures
and a CSV file with the results.

Usage:  python main.py
"""

import csv

from problem import GridProblem
from search_algorithms import ALGORITHMS
import visualize

SEED = 42   # fixed seed -> the same map and the same results on every run


def verify(problem, res):
    """Check the path is legal and that its cost is computed correctly."""
    if not res.found:
        return False
    state = problem.initial_state()
    total = 0
    for action in res.actions:
        assert action in problem.actions(state), "illegal move in path"
        nxt = problem.result(state, action)
        total += problem.step_cost(state, action, nxt)
        state = nxt
    return problem.is_goal(state) and total == res.cost


def main():
    problem = GridProblem(rows=50, cols=50, wall_prob=0.22,
                          sand_prob=0.15, mud_prob=0.10, seed=SEED)
    print("=== Problem model ===")
    print(problem.describe())
    print(f"Start = {problem.start}, Goal = {problem.goal}")
    print("Actions: Up, Right, Down, Left | Step cost = cost of entering "
          "the target cell (Grass 1, Sand 3, Mud 5)\n")

    results = []
    for name, algo in ALGORITHMS.items():
        res = algo(problem)
        ok = verify(problem, res)
        results.append(res)
        print(f"[{name}] found={res.found} valid={ok}")

    # ---- results table ----
    header = (f"{'Algo':<5}{'Cost':>7}{'Steps':>7}{'Generated':>11}"
              f"{'Expanded':>10}{'MaxFrontier':>13}{'Time(ms)':>10}")
    print("\n=== Results ===")
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r.name:<5}{r.cost:>7}{len(r.actions):>7}{r.generated:>11}"
              f"{r.expanded:>10}{r.max_frontier:>13}{r.time_sec * 1000:>10.2f}")

    # ---- solution paths ----
    print("\n=== Solution paths (first 12 actions shown) ===")
    for r in results:
        print(f"{r.name}: {' '.join(r.actions[:12])} ...")

    # ---- save CSV ----
    with open(result_path("results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["algorithm", "found", "path_cost", "steps", "generated",
                    "expanded", "max_frontier", "time_ms"])
        for r in results:
            w.writerow([r.name, r.found, r.cost, len(r.actions), r.generated,
                        r.expanded, r.max_frontier, round(r.time_sec * 1000, 3)])

    # ---- figures ----
    visualize.save_map(problem, figure_path("map.png"))
    for r in results:
        visualize.save_individual(problem, r, figure_path(f"result_{r.name}.png"))
    visualize.save_all(problem, results, figure_path("all_algorithms.png"))
    visualize.save_path_comparison(problem, results, figure_path("path_comparison.png"))
    visualize.save_metrics_chart(results, figure_path("metrics_comparison.png"))
    print("\nSaved: results.csv, map.png, result_<ALGO>.png, "
          "all_algorithms.png, path_comparison.png, metrics_comparison.png")


if __name__ == "__main__":
    main()
