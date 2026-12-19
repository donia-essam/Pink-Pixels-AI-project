from output_paths import result_path, figure_path
import csv
import math
import statistics

from problem import GridProblem
from search_algorithms import ALGORITHMS
from heuristics import HEURISTICS
from informed_search import run_informed
from local_search import run_local
from main import verify
import visualize
import visualize2

SEED = 42
LOCAL_SEEDS = range(10)

THEORY = {
    "BFS": ("Yes", "Fewest steps only"),
    "DFS": ("Yes", "No"),
    "UCS": ("Yes", "Yes"),
    "IDS": ("Yes", "Fewest steps only"),
    "Greedy-Manhattan": ("Yes", "No"),
    "Greedy-Euclidean": ("Yes", "No"),
    "A*-Manhattan": ("Yes", "Yes"),
    "A*-Euclidean": ("Yes", "Yes"),
    "Hill Climbing": ("No", "No"),
    "Simulated Annealing": ("No", "No"),
    "Genetic Algorithm": ("No", "No"),
}


def search_row(res, family, optimum):
    complete, optimal = THEORY[res.name]
    return {"name": res.name, "family": family, "cost_avg": res.cost,
            "cost_best": res.cost, "cost_worst": res.cost,
            "time_ms": res.time_sec * 1000, "memory": res.max_frontier,
            "success": "1/1", "complete": complete, "optimal": optimal,
            "found_optimum": "Yes" if res.cost == optimum else "No"}


def local_row(name, runs, optimum):
    complete, optimal = THEORY[name]
    costs = [r.cost for r in runs if r.reached]
    nan = float("nan")
    return {"name": name, "family": "Local",
            "cost_avg": statistics.mean(costs) if costs else nan,
            "cost_best": min(costs) if costs else nan,
            "cost_worst": max(costs) if costs else nan,
            "time_ms": statistics.mean(r.time_sec for r in runs) * 1000,
            "memory": runs[0].stored,
            "success": f"{len(costs)}/{len(runs)}", "complete": complete,
            "optimal": optimal,
            "found_optimum": "Yes" if costs and min(costs) == optimum else "No"}


def fmt(v):
    return f"{v:.1f}" if isinstance(v, float) and math.isfinite(v) else ("n/a" if isinstance(v, float) else str(v))


def main():
    problem = GridProblem(rows=50, cols=50, wall_prob=0.22, sand_prob=0.15,
                          mud_prob=0.10, seed=SEED)
    print("=== Problem model (unchanged from Phase I) ===")
    print(problem.describe())

    uninformed = [algo(problem) for algo in ALGORITHMS.values()]
    optimum = next(r.cost for r in uninformed if r.name == "UCS")
    informed = run_informed(problem, HEURISTICS)

    for res in uninformed + informed:
        assert verify(problem, res), f"invalid path from {res.name}"

    print("\n=== Heuristic search (both heuristics) ===")
    header = (f"{'Algorithm':<18}{'Cost':>6}{'Steps':>7}{'Generated':>11}"
             f"{'Expanded':>10}{'MaxFrontier':>13}{'Time(ms)':>10}")
    print(header)
    print("-" * len(header))
    for r in informed:
        print(f"{r.name:<18}{r.cost:>6}{len(r.actions):>7}{r.generated:>11}"
              f"{r.expanded:>10}{r.max_frontier:>13}{r.time_sec * 1000:>10.2f}")

    with open(result_path("results_informed.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["algorithm", "path_cost", "steps", "generated", "expanded",
                    "max_frontier", "time_ms"])
        for r in informed:
            w.writerow([r.name, r.cost, len(r.actions), r.generated, r.expanded,
                        r.max_frontier, round(r.time_sec * 1000, 3)])

    local = run_local(problem, seeds=LOCAL_SEEDS)

    print("\n=== Local search (10 seeds each) ===")
    header = (f"{'Algorithm':<22}{'Best':>8}{'Average':>9}{'Worst':>8}"
             f"{'Reached':>9}{'Evals':>8}{'Time(ms)':>10}")
    print(header)
    print("-" * len(header))
    with open(result_path("results_local_runs.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["algorithm", "seed", "fitness", "reached_goal", "path_cost",
                    "steps", "evaluations", "time_ms"])
        for name, runs in local.items():
            for r in runs:
                w.writerow([name, r.seed, r.fitness, r.reached,
                            r.cost if r.reached else "", r.steps, r.evaluations,
                            round(r.time_sec * 1000, 1)])
    with open(result_path("results_local_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["algorithm", "best_fitness", "average_fitness", "worst_fitness",
                    "runs_reaching_goal", "best_cost", "average_cost", "worst_cost",
                    "evaluations_per_run", "average_time_ms"])
        for name, runs in local.items():
            fits = [r.fitness for r in runs]
            costs = [r.cost for r in runs if r.reached]
            reached = f"{len(costs)}/{len(runs)}"
            print(f"{name:<22}{min(fits):>8.0f}{statistics.mean(fits):>9.1f}"
                  f"{max(fits):>8.0f}{reached:>9}{runs[0].evaluations:>8}"
                  f"{statistics.mean(r.time_sec for r in runs) * 1000:>10.0f}")
            w.writerow([name, min(fits), round(statistics.mean(fits), 1), max(fits),
                        reached,
                        min(costs) if costs else "",
                        round(statistics.mean(costs), 1) if costs else "",
                        max(costs) if costs else "",
                        runs[0].evaluations,
                        round(statistics.mean(r.time_sec for r in runs) * 1000, 1)])

    rows = ([search_row(r, "Uninformed", optimum) for r in uninformed]
            + [search_row(r, "Informed", optimum) for r in informed]
            + [local_row(n, runs, optimum) for n, runs in local.items()])

    print("\n=== Comparison of all algorithms ===")
    header = (f"{'Algorithm':<22}{'Cost':>8}{'Time(ms)':>11}{'Memory':>8}"
             f"{'Success':>9}{'Complete':>10}{'Optimal':>20}{'Found opt.':>12}")
    print(header)
    print("-" * len(header))
    for r in rows:
        print(f"{r['name']:<22}{fmt(r['cost_avg']):>8}{r['time_ms']:>11.1f}"
              f"{r['memory']:>8}{r['success']:>9}{r['complete']:>10}"
              f"{r['optimal']:>20}{r['found_optimum']:>12}")
    with open(result_path("comparison_all.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["algorithm", "family", "cost_average", "cost_best", "cost_worst",
                    "time_ms", "memory", "runs_reaching_goal", "complete_theory",
                    "optimal_theory", "found_optimal_cost"])
        for r in rows:
            w.writerow([r["name"], r["family"], fmt(r["cost_avg"]), fmt(r["cost_best"]),
                        fmt(r["cost_worst"]), round(r["time_ms"], 2), r["memory"],
                        r["success"], r["complete"], r["optimal"], r["found_optimum"]])

    visualize2.save_informed_all(problem, informed, figure_path("phase2_informed.png"))
    for r in informed:
        visualize2.save_informed_individual(
            problem, r, figure_path(f"result_{r.name.replace('*', 'star')}.png"))
    visualize2.save_convergence(local, optimum, figure_path("convergence.png"))
    visualize2.save_local_paths(problem, local, figure_path("local_best_paths.png"))
    visualize2.save_summary(rows, optimum, figure_path("summary_all_algorithms.png"))
    print("\nSaved: results_informed.csv, results_local_runs.csv, "
          "results_local_summary.csv, comparison_all.csv, phase2_informed.png, "
          "result_Greedy-*.png, result_Astar-*.png, convergence.png, "
          "local_best_paths.png, summary_all_algorithms.png")


if __name__ == "__main__":
    main()
