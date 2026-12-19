import heapq
import time
from dataclasses import dataclass, field

from problem import TERRAIN_COST

WIN_VALUE = 1000
CAUGHT_VALUE = -1000
GUARD_WEIGHT = 1
GUARD_CAP = 4


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class PursuitGame:
    def __init__(self, problem, guard_start, max_turns=250):
        self.problem = problem
        self.goal = problem.goal
        self.guard_start = guard_start
        self.max_turns = max_turns
        self.to_goal = self._cost_to_goal()

    def _cost_to_goal(self):
        problem = self.problem
        dist = {problem.goal: 0}
        heap = [(0, problem.goal)]
        while heap:
            d, u = heapq.heappop(heap)
            if d > dist[u]:
                continue
            enter = TERRAIN_COST[problem.grid[u[0]][u[1]]]
            for _, w, _ in problem.successors(u):
                nd = d + enter
                if nd < dist.get(w, float("inf")):
                    dist[w] = nd
                    heapq.heappush(heap, (nd, w))
        return dist

    def initial_state(self):
        return (self.problem.start, self.guard_start, 0, 0)

    def moves(self, state, is_robot):
        robot, guard, _, _ = state
        position = robot if is_robot else guard
        target = self.goal if is_robot else robot
        options = []
        for _, nxt, cost in self.problem.successors(position):
            if is_robot:
                key = cost + self.to_goal.get(nxt, float("inf"))
            else:
                key = manhattan(nxt, target)
            options.append((key, nxt, cost))
        options.sort(key=lambda o: o[0])
        return [(nxt, cost) for _, nxt, cost in options]

    def apply(self, state, move, is_robot):
        robot, guard, cost, turn = state
        nxt, step = move
        if is_robot:
            return (nxt, guard, cost + step, turn)
        return (robot, nxt, cost, turn + 1)

    def terminal_value(self, state):
        robot, guard, cost, turn = state
        if robot == guard:
            return CAUGHT_VALUE + 10 * turn
        if robot == self.goal:
            return WIN_VALUE - cost
        return None

    def evaluate(self, state):
        robot, guard, cost, _ = state
        return (-cost - self.to_goal.get(robot, float("inf"))
                + GUARD_WEIGHT * min(manhattan(robot, guard), GUARD_CAP))


@dataclass
class Stats:
    nodes: int = 0


def minimax(game, state, depth, is_robot, stats):
    stats.nodes += 1
    value = game.terminal_value(state)
    if value is not None:
        return value
    if depth == 0:
        return game.evaluate(state)
    moves = game.moves(state, is_robot)
    if not moves:
        return game.evaluate(state)
    if is_robot:
        best = float("-inf")
        for move in moves:
            best = max(best, minimax(game, game.apply(state, move, True), depth - 1, False, stats))
        return best
    best = float("inf")
    for move in moves:
        best = min(best, minimax(game, game.apply(state, move, False), depth - 1, True, stats))
    return best


def alpha_beta(game, state, depth, alpha, beta, is_robot, stats):
    stats.nodes += 1
    value = game.terminal_value(state)
    if value is not None:
        return value
    if depth == 0:
        return game.evaluate(state)
    moves = game.moves(state, is_robot)
    if not moves:
        return game.evaluate(state)
    if is_robot:
        best = float("-inf")
        for move in moves:
            best = max(best, alpha_beta(game, game.apply(state, move, True), depth - 1,
                                        alpha, beta, False, stats))
            alpha = max(alpha, best)
            if alpha >= beta:
                break
        return best
    best = float("inf")
    for move in moves:
        best = min(best, alpha_beta(game, game.apply(state, move, False), depth - 1,
                                    alpha, beta, True, stats))
        beta = min(beta, best)
        if alpha >= beta:
            break
    return best


def choose_move(game, state, depth, is_robot, algorithm, stats):
    moves = game.moves(state, is_robot)
    if not moves:
        return None, game.evaluate(state)
    best_move = None
    best_value = float("-inf") if is_robot else float("inf")
    alpha, beta = float("-inf"), float("inf")
    for move in moves:
        child = game.apply(state, move, is_robot)
        if algorithm == "minimax":
            value = minimax(game, child, depth - 1, not is_robot, stats)
        else:
            value = alpha_beta(game, child, depth - 1, alpha, beta, not is_robot, stats)
        if is_robot and value > best_value:
            best_move, best_value = move, value
            alpha = max(alpha, value)
        elif not is_robot and value < best_value:
            best_move, best_value = move, value
            beta = min(beta, value)
    return best_move, best_value


def minimax_agent(depth, is_robot, algorithm="alpha-beta"):
    def agent(game, state, stats):
        move, _ = choose_move(game, state, depth, is_robot, algorithm, stats)
        return move
    return agent


def greedy_chaser(game, state, stats):
    moves = game.moves(state, False)
    return moves[0] if moves else None


@dataclass
class GameResult:
    outcome: str
    robot_cost: int = 0
    turns: int = 0
    robot_path: list = field(default_factory=list)
    guard_path: list = field(default_factory=list)
    nodes: int = 0
    time_sec: float = 0.0


def play(game, robot_agent, guard_agent):
    t0 = time.perf_counter()
    stats = Stats()
    state = game.initial_state()
    robot_path = [state[0]]
    guard_path = [state[1]]
    outcome = "timeout"
    while state[3] < game.max_turns:
        move = robot_agent(game, state, stats)
        if move is None:
            break
        state = game.apply(state, move, True)
        robot_path.append(state[0])
        guard_path.append(state[1])
        value = game.terminal_value(state)
        if value is not None:
            outcome = "caught" if state[0] == state[1] else "win"
            break
        move = guard_agent(game, state, stats)
        if move is not None:
            state = game.apply(state, move, False)
        else:
            state = (state[0], state[1], state[2], state[3] + 1)
        guard_path.append(state[1])
        robot_path.append(state[0])
        value = game.terminal_value(state)
        if value is not None:
            outcome = "caught" if state[0] == state[1] else "win"
            break
    return GameResult(outcome, state[2], state[3], robot_path, guard_path,
                      stats.nodes, time.perf_counter() - t0)


def nearest_free_cell(problem, target):
    best = None
    for r in range(problem.rows):
        for c in range(problem.cols):
            if problem.grid[r][c] == 3:
                continue
            d = abs(r - target[0]) + abs(c - target[1])
            if best is None or d < best[0]:
                best = (d, (r, c))
    return best[1]
