import heapq
import itertools
import time

from search_algorithms import Node, Result, _finish


def greedy_best_first(problem, heuristic, name="Greedy"):
    t0 = time.perf_counter()
    res = Result(name)
    goal = problem.goal
    root = Node(problem.initial_state())
    res.generated = 1
    counter = itertools.count()
    frontier = [(heuristic(root.state, goal), next(counter), root)]
    reached = {root.state}
    explored = set()
    res.max_frontier = 1

    while frontier:
        _, _, node = heapq.heappop(frontier)
        if node.state in explored:
            continue
        explored.add(node.state)
        res.expanded += 1
        res.explored.append(node.state)
        if problem.is_goal(node.state):
            return _finish(res, node, t0)
        for action, s, c in problem.successors(node.state):
            if s not in reached:
                reached.add(s)
                child = Node(s, node, action, node.cost + c, node.depth + 1)
                heapq.heappush(frontier, (heuristic(s, goal), next(counter), child))
                res.generated += 1
                res.max_frontier = max(res.max_frontier, len(frontier))
    return _finish(res, None, t0)


def a_star(problem, heuristic, name="A*"):
    t0 = time.perf_counter()
    res = Result(name)
    goal = problem.goal
    root = Node(problem.initial_state())
    res.generated = 1
    counter = itertools.count()
    frontier = [(heuristic(root.state, goal), next(counter), root)]
    best_g = {root.state: 0}
    explored = set()
    res.max_frontier = 1

    while frontier:
        _, _, node = heapq.heappop(frontier)
        if node.state in explored:
            continue
        explored.add(node.state)
        res.expanded += 1
        res.explored.append(node.state)
        if problem.is_goal(node.state):
            return _finish(res, node, t0)
        for action, s, c in problem.successors(node.state):
            new_g = node.cost + c
            if s not in explored and new_g < best_g.get(s, float("inf")):
                best_g[s] = new_g
                child = Node(s, node, action, new_g, node.depth + 1)
                heapq.heappush(frontier, (new_g + heuristic(s, goal), next(counter), child))
                res.generated += 1
                res.max_frontier = max(res.max_frontier, len(frontier))
    return _finish(res, None, t0)


def run_informed(problem, heuristics):
    results = []
    for h_name, h in heuristics.items():
        results.append(greedy_best_first(problem, h, f"Greedy-{h_name}"))
    for h_name, h in heuristics.items():
        results.append(a_star(problem, h, f"A*-{h_name}"))
    return results
