from output_paths import result_path, figure_path
import csv
import statistics
import time

from problem import GridProblem
from adversarial import (PursuitGame, Stats, choose_move, minimax_agent,
                         greedy_chaser, play, nearest_free_cell)
import visualize_bonus

SEED = 42
GUARD_TARGETS = [(24, 24), (30, 30), (10, 40), (40, 10), (44, 44)]
ROBOT_DEPTHS = (2, 4, 6)
EFFORT_DEPTHS = range(1, 9)


def effort_table(problem):
    robot = nearest_free_cell(problem, (20, 20))
    guard = nearest_free_cell(problem, (28, 28))
    game = PursuitGame(problem, guard)
    state = (robot, guard, 0, 0)
    rows = []
    for depth in EFFORT_DEPTHS:
        mm_stats, ab_stats = Stats(), Stats()
        t0 = time.perf_counter()
        mm_move, mm_value = choose_move(game, state, depth, True, "minimax", mm_stats)
        mm_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        ab_move, ab_value = choose_move(game, state, depth, True, "alpha-beta", ab_stats)
        ab_time = time.perf_counter() - t0
        assert mm_move == ab_move and mm_value == ab_value
        rows.append({"depth": depth, "minimax_nodes": mm_stats.nodes,
                     "alphabeta_nodes": ab_stats.nodes,
                     "pruned_percent": 100 * (1 - ab_stats.nodes / mm_stats.nodes),
                     "minimax_ms": mm_time * 1000, "alphabeta_ms": ab_time * 1000,
                     "value": mm_value, "same_move": True})
    return rows


def run_games(problem):
    guards = {"Greedy chaser": greedy_chaser, "Minimax guard (depth 4)": minimax_agent(4, False)}
    starts = [nearest_free_cell(problem, t) for t in GUARD_TARGETS]
    records = []
    games = {}
    for guard_name, guard_agent in guards.items():
        for depth in ROBOT_DEPTHS:
            for start in starts:
                game = PursuitGame(problem, start)
                result = play(game, minimax_agent(depth, True), guard_agent)
                records.append({"guard": guard_name, "robot_depth": depth,
                                "guard_start": start, "outcome": result.outcome,
                                "robot_cost": result.robot_cost, "turns": result.turns,
                                "nodes": result.nodes,
                                "time_ms": result.time_sec * 1000})
                games[(guard_name, depth, start)] = result
    return records, games, starts


def main():
    problem = GridProblem(rows=50, cols=50, wall_prob=0.22, sand_prob=0.15,
                          mud_prob=0.10, seed=SEED)
    print("=== Minimax against alpha-beta: one decision with the robot near (20, 20) and the guard near (28, 28) ===")
    effort = effort_table(problem)
    header = (f"{'Depth':>6}{'Minimax nodes':>15}{'Alpha-beta nodes':>18}"
              f"{'Saved %':>9}{'Minimax ms':>12}{'Alpha-beta ms':>15}{'Same move':>11}")
    print(header)
    print("-" * len(header))
    for r in effort:
        print(f"{r['depth']:>6}{r['minimax_nodes']:>15,}{r['alphabeta_nodes']:>18,}"
              f"{r['pruned_percent']:>9.1f}{r['minimax_ms']:>12.1f}"
              f"{r['alphabeta_ms']:>15.1f}{str(r['same_move']):>11}")
    with open(result_path("bonus_effort.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["depth", "minimax_nodes", "alphabeta_nodes", "saved_percent",
                    "minimax_ms", "alphabeta_ms", "root_value", "same_move"])
        for r in effort:
            w.writerow([r["depth"], r["minimax_nodes"], r["alphabeta_nodes"],
                        round(r["pruned_percent"], 1), round(r["minimax_ms"], 1),
                        round(r["alphabeta_ms"], 1), r["value"], r["same_move"]])

    print("\n=== Full games: robot (MAX, alpha-beta) against a guard (MIN) ===")
    records, games, starts = run_games(problem)
    with open(result_path("bonus_games.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["guard", "robot_depth", "guard_start", "outcome", "robot_cost",
                    "turns", "nodes", "time_ms"])
        for g in records:
            w.writerow([g["guard"], g["robot_depth"], g["guard_start"], g["outcome"],
                        g["robot_cost"], g["turns"], g["nodes"], round(g["time_ms"], 1)])
    header = (f"{'Guard':<26}{'Depth':>6}{'Wins':>6}{'Caught':>8}{'Timeout':>9}"
              f"{'Avg cost of wins':>18}{'Avg nodes':>11}")
    print(header)
    print("-" * len(header))
    summary_rows = []
    for guard_name in ("Greedy chaser", "Minimax guard (depth 4)"):
        for depth in ROBOT_DEPTHS:
            subset = [g for g in records
                      if g["guard"] == guard_name and g["robot_depth"] == depth]
            wins = [g for g in subset if g["outcome"] == "win"]
            caught = sum(g["outcome"] == "caught" for g in subset)
            timeout = sum(g["outcome"] == "timeout" for g in subset)
            avg_cost = statistics.mean(g["robot_cost"] for g in wins) if wins else float("nan")
            avg_nodes = statistics.mean(g["nodes"] for g in subset)
            print(f"{guard_name:<26}{depth:>6}{len(wins):>6}{caught:>8}{timeout:>9}"
                  f"{avg_cost:>18.1f}{avg_nodes:>11,.0f}")
            summary_rows.append([guard_name, depth, len(wins), caught, timeout,
                                 round(avg_cost, 1), round(avg_nodes)])
    with open(result_path("bonus_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["guard", "robot_depth", "wins_of_5", "caught_of_5", "timeout_of_5",
                    "average_cost_of_wins", "average_nodes_per_game"])
        w.writerows(summary_rows)

    visualize_bonus.save_effort_chart(effort, figure_path("bonus_effort.png"))
    guard_name = "Minimax guard (depth 4)"
    chosen = [(starts[4], 2), (starts[4], 6), (starts[0], 4), (starts[0], 6)]
    scenarios = []
    for start, depth in chosen:
        scenarios.append((f"Robot depth {depth}, guard starts at {start}",
                          games[(guard_name, depth, start)]))
    visualize_bonus.save_games(problem, scenarios, figure_path("bonus_games.png"))
    print("\nSaved: bonus_effort.csv, bonus_games.csv, bonus_summary.csv, "
          "bonus_effort.png, bonus_games.png")


if __name__ == "__main__":
    main()
