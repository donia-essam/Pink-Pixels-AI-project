# CSAI 301 - Robot Path Planning (Phase I and Phase II)

Team: Yasmeen Ayman Ebrahim (202402432), Sara Taha Tawfik (202400986), Donia Essam Soliman (202201889)

## Problem
A robot moves on a 50x50 grid from (0, 0) to (49, 49).
- State: robot cell (row, col). Free cells are the states: 1,965 states.
- Actions: Up, Right, Down, Left. Walls and map edges block a move.
- Step cost: cost of the cell entered. Grass 1, Sand 3, Mud 5.
- The map is generated with a fixed seed (42), so results are reproducible. Seed 42 gives an unsolvable map, so the generator moves on to seed 43.

## Files
| File | Purpose |
|---|---|
| `src/problem.py` | Problem model: states, actions, transition, step cost, map generation |
| `src/search_algorithms.py` | Phase I: BFS, DFS, UCS, IDS |
| `src/heuristics.py` | Phase II: Manhattan and Euclidean heuristics |
| `src/informed_search.py` | Phase II: Greedy Best-First Search and A* |
| `src/local_search.py` | Phase II: solution representation, fitness, Hill Climbing, Simulated Annealing, Genetic Algorithm |
| `src/tuning.py` | Phase II: parameter sweeps on separate seeds (writes `tuning_results.csv`) |
| `src/visualize.py` | Figures for the search algorithms |
| `src/visualize2.py` | Phase II figures: convergence, local search paths, summary chart |
| `src/main.py` | Runs Phase I (BFS, DFS, UCS, IDS) |
| `src/main_phase2.py` | Runs Phase II and the comparison of all algorithms |
| `src/adversarial.py` | Bonus: pursuit game (robot against guard), minimax and alpha-beta pruning |
| `src/visualize_bonus.py` | Bonus figures |
| `src/main_bonus.py` | Runs the bonus experiments |

All search and optimization algorithms are written by the team. No search or optimization library is used. Libraries used: NumPy and Matplotlib (plots), and the Python standard library (`heapq`, `collections.deque`, `random`, `csv`, `time`, `statistics`, `math`, `itertools`, `dataclasses`).

## Requirements
Python 3.8 or newer.
```
python -m pip install -r requirements.txt
```

## How to run
Phase I:
```
python src/main.py
```
Phase II (also reruns BFS, DFS, UCS and IDS for the comparison; IDS takes a few seconds to about 30 seconds depending on the computer):
```
python src/main_phase2.py
```
Optional parameter sweeps (about 1 minute):
```
python src/tuning.py
```
Bonus (minimax, about 5 seconds):
```
python src/main_bonus.py
```
On Windows, use `py` instead of `python` if `python` is not found.

Local search methods use fixed seeds (0 to 9 for the reported runs, 100 to 104 for tuning), so results are reproducible. Running times depend on the computer.

## Output

CSV files are written to `results/` and figures to `visualizations/`. Team statements are in `contributions/`.
Phase I: `results.csv`, `map.png`, `result_BFS.png`, `result_DFS.png`, `result_UCS.png`, `result_IDS.png`, `all_algorithms.png`, `path_comparison.png`, `metrics_comparison.png`.

Phase II:
- `results_informed.csv`: Greedy Best-First and A* with both heuristics.
- `results_local_runs.csv`: every local search run (seed, fitness, cost, evaluations, time).
- `results_local_summary.csv`: best, average and worst over 10 seeds.
- `comparison_all.csv`: all algorithms in one table.
- `tuning_results.csv`: parameter sweeps.
- `phase2_informed.png`, `result_Greedy-Manhattan.png`, `result_Greedy-Euclidean.png`, `result_Astar-Manhattan.png`, `result_Astar-Euclidean.png`: explored states and final path.
- `convergence.png`: convergence of Hill Climbing, Simulated Annealing and Genetic Algorithm.
- `local_best_paths.png`: best path of each local search method.
- `summary_all_algorithms.png`: cost, time and memory of all algorithms.

Bonus: `bonus_effort.csv` and `bonus_effort.png` (nodes visited by minimax and alpha-beta per depth), `bonus_games.csv`, `bonus_summary.csv` and `bonus_games.png` (games between the robot and a guard).

## Local search setup
- Solution: a list of 140 moves. A blocked move costs 2 and the robot stays in place.
- Fitness (minimize): path cost if the goal is reached; otherwise path cost + 100 + 10 x remaining Manhattan distance. The path is the part of the trajectory up to the cell closest to the goal.
- Neighbour: change one random move to another move.
- Hill Climbing: 30,000 iterations, accepts equal or better.
- Simulated Annealing: 30,000 iterations, start temperature 60, geometric cooling to 0.05.
- Genetic Algorithm: population 200, 150 generations, tournament size 3, one-point crossover 0.9, mutation rate 0.01 per move, elitism 2.

## Changes since Phase I
The problem model is unchanged. See the Phase II report, Section 1.

## Bonus: minimax
The robot (MAX) tries to reach the goal at low cost while a guard (MIN) tries to step onto the robot's cell. Both players move in turn on the same map. Minimax and alpha-beta search to a fixed depth. The evaluation function uses the exact remaining cost to the goal (Dijkstra from the goal) and the capped Manhattan distance to the guard. Alpha-beta returns the same move and value as minimax with far fewer nodes.
