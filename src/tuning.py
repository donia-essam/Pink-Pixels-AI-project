from output_paths import result_path, figure_path
import csv
import statistics

from problem import GridProblem
from local_search import SolutionSpace, simulated_annealing, genetic_algorithm

TUNING_SEEDS = range(100, 105)


def summarize(runs):
    fits = [r.fitness for r in runs]
    return (round(statistics.mean(fits), 1), round(min(fits), 1),
            sum(r.reached for r in runs))


def main():
    problem = GridProblem(rows=50, cols=50, wall_prob=0.22, sand_prob=0.15,
                          mud_prob=0.10, seed=42)
    space = SolutionSpace(problem)
    rows = []

    for t_start in (5, 15, 30, 60):
        runs = [simulated_annealing(space, s, t_start=t_start) for s in TUNING_SEEDS]
        mean, best, reached = summarize(runs)
        rows.append(["Simulated Annealing", f"t_start={t_start}", mean, best, reached])
        print(rows[-1])

    for mutation_rate in (0.005, 0.01, 0.02, 0.05):
        runs = [genetic_algorithm(space, s, mutation_rate=mutation_rate)
                for s in TUNING_SEEDS]
        mean, best, reached = summarize(runs)
        rows.append(["Genetic Algorithm", f"mutation_rate={mutation_rate}", mean, best, reached])
        print(rows[-1])

    for population, generations in ((50, 600), (100, 300), (200, 150)):
        runs = [genetic_algorithm(space, s, population=population, generations=generations)
                for s in TUNING_SEEDS]
        mean, best, reached = summarize(runs)
        rows.append(["Genetic Algorithm", f"population={population}, generations={generations}",
                     mean, best, reached])
        print(rows[-1])

    runs = [genetic_algorithm(space, s, population=200, generations=150,
                              mutation_rate=0.01) for s in TUNING_SEEDS]
    mean, best, reached = summarize(runs)
    rows.append(["Genetic Algorithm", "chosen: population=200, generations=150, mutation_rate=0.01",
                 mean, best, reached])
    print(rows[-1])

    with open(result_path("tuning_results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["algorithm", "setting", "mean_fitness", "best_fitness", "runs_reaching_goal_of_5"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
