import math
import random
import time
from dataclasses import dataclass, field

from problem import WALL, TERRAIN_COST

MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))
MOVE_NAMES = ("Up", "Right", "Down", "Left")
GENE_WEIGHTS = (0.15, 0.35, 0.35, 0.15)
BLOCK_COST = 2
UNREACHED_BASE = 100
DISTANCE_PENALTY = 10


@dataclass
class LocalResult:
    name: str
    seed: int
    fitness: float = float("inf")
    reached: bool = False
    cost: float = float("inf")
    steps: int = 0
    path: list = field(default_factory=list)
    history: list = field(default_factory=list)
    evaluations: int = 0
    time_sec: float = 0.0
    stored: int = 0


class SolutionSpace:
    def __init__(self, problem, length=140):
        self.problem = problem
        self.length = length
        self.rows = problem.rows
        self.cols = problem.cols
        self.start = problem.start
        self.goal = problem.goal
        self.is_wall = [[cell == WALL for cell in row] for row in problem.grid]
        self.cell_cost = [[0 if cell == WALL else TERRAIN_COST[cell] for cell in row]
                          for row in problem.grid]

    def random_solution(self, rng):
        return rng.choices(range(4), weights=GENE_WEIGHTS, k=self.length)

    def evaluate(self, genes):
        r, c = self.start
        gr, gc = self.goal
        rows, cols = self.rows, self.cols
        is_wall, cell_cost = self.is_wall, self.cell_cost
        total = 0
        best_d = abs(r - gr) + abs(c - gc)
        best_cost = 0
        for g in genes:
            if best_d == 0:
                break
            dr, dc = MOVES[g]
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and not is_wall[nr][nc]:
                total += cell_cost[nr][nc]
                r, c = nr, nc
                d = abs(r - gr) + abs(c - gc)
                if d < best_d or (d == best_d and total < best_cost):
                    best_d, best_cost = d, total
            else:
                total += BLOCK_COST
        if best_d == 0:
            return best_cost
        return best_cost + UNREACHED_BASE + DISTANCE_PENALTY * best_d

    def decode(self, genes):
        r, c = self.start
        gr, gc = self.goal
        rows, cols = self.rows, self.cols
        path = [(r, c)]
        total = 0
        best_d = abs(r - gr) + abs(c - gc)
        best_cost = 0
        best_len = 1
        for g in genes:
            if best_d == 0:
                break
            dr, dc = MOVES[g]
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and not self.is_wall[nr][nc]:
                total += self.cell_cost[nr][nc]
                r, c = nr, nc
                path.append((r, c))
                d = abs(r - gr) + abs(c - gc)
                if d < best_d or (d == best_d and total < best_cost):
                    best_d, best_cost, best_len = d, total, len(path)
            else:
                total += BLOCK_COST
        return path[:best_len], best_cost, best_len - 1, best_d == 0

    def mutate_gene(self, genes, index, rng):
        genes[index] = (genes[index] + rng.randrange(1, 4)) % 4

    def neighbor(self, genes, rng):
        child = genes[:]
        self.mutate_gene(child, rng.randrange(self.length), rng)
        return child


def _finalize(space, name, seed, genes, history, evaluations, t0, stored):
    path, cost, steps, reached = space.decode(genes)
    return LocalResult(name=name, seed=seed, fitness=space.evaluate(genes),
                       reached=reached, cost=cost if reached else float("inf"),
                       steps=steps, path=path, history=history,
                       evaluations=evaluations,
                       time_sec=time.perf_counter() - t0, stored=stored)


def hill_climbing(space, seed, iterations=30000):
    t0 = time.perf_counter()
    rng = random.Random(seed)
    current = space.random_solution(rng)
    current_f = space.evaluate(current)
    history = [current_f]
    for _ in range(iterations):
        candidate = space.neighbor(current, rng)
        f = space.evaluate(candidate)
        if f <= current_f:
            current, current_f = candidate, f
        history.append(current_f)
    return _finalize(space, "Hill Climbing", seed, current, history,
                     iterations + 1, t0, stored=2)


def simulated_annealing(space, seed, iterations=30000, t_start=60.0, t_end=0.05):
    t0 = time.perf_counter()
    rng = random.Random(seed)
    alpha = (t_end / t_start) ** (1.0 / iterations)
    current = space.random_solution(rng)
    current_f = space.evaluate(current)
    best, best_f = current, current_f
    history = [best_f]
    temperature = t_start
    for _ in range(iterations):
        candidate = space.neighbor(current, rng)
        f = space.evaluate(candidate)
        delta = f - current_f
        if delta <= 0 or rng.random() < math.exp(-delta / temperature):
            current, current_f = candidate, f
            if f < best_f:
                best, best_f = candidate, f
        history.append(best_f)
        temperature *= alpha
    return _finalize(space, "Simulated Annealing", seed, best, history,
                     iterations + 1, t0, stored=3)


def genetic_algorithm(space, seed, population=200, generations=150, tournament=3,
                      crossover_rate=0.9, mutation_rate=0.01, elite=2):
    t0 = time.perf_counter()
    rng = random.Random(seed)
    pop = [space.random_solution(rng) for _ in range(population)]
    fits = [space.evaluate(ind) for ind in pop]
    evaluations = population
    best_index = min(range(population), key=fits.__getitem__)
    best, best_f = pop[best_index][:], fits[best_index]
    history = [best_f]

    def select():
        picks = rng.sample(range(population), tournament)
        return pop[min(picks, key=fits.__getitem__)]

    for _ in range(generations):
        order = sorted(range(population), key=fits.__getitem__)
        next_pop = [pop[i][:] for i in order[:elite]]
        while len(next_pop) < population:
            p1, p2 = select(), select()
            if rng.random() < crossover_rate:
                point = rng.randrange(1, space.length)
                c1, c2 = p1[:point] + p2[point:], p2[:point] + p1[point:]
            else:
                c1, c2 = p1[:], p2[:]
            for child in (c1, c2):
                for i in range(space.length):
                    if rng.random() < mutation_rate:
                        space.mutate_gene(child, i, rng)
                if len(next_pop) < population:
                    next_pop.append(child)
        pop = next_pop
        fits = [space.evaluate(ind) for ind in pop]
        evaluations += population
        gen_best = min(range(population), key=fits.__getitem__)
        if fits[gen_best] < best_f:
            best, best_f = pop[gen_best][:], fits[gen_best]
        history.append(best_f)
    return _finalize(space, "Genetic Algorithm", seed, best, history,
                     evaluations, t0, stored=2 * population)


LOCAL_ALGORITHMS = {"Hill Climbing": hill_climbing,
                    "Simulated Annealing": simulated_annealing,
                    "Genetic Algorithm": genetic_algorithm}


def run_local(problem, seeds=range(10), length=140):
    space = SolutionSpace(problem, length)
    return {name: [algo(space, seed) for seed in seeds]
            for name, algo in LOCAL_ALGORITHMS.items()}
