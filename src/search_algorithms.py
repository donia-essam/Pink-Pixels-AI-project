"""
search_algorithms.py
--------------------
Uninformed search algorithms implemented from scratch (no search libraries):
BFS, DFS, UCS, IDS.

Every algorithm returns a `Result` object holding the metrics required by the
project: solution path, path cost, nodes generated, nodes expanded,
maximum frontier size and running time.
"""

import heapq
import itertools
import time
from collections import deque
from dataclasses import dataclass, field


class Node:
    """A node in the search tree."""
    __slots__ = ("state", "parent", "action", "cost", "depth")

    def __init__(self, state, parent=None, action=None, cost=0, depth=0):
        self.state = state
        self.parent = parent
        self.action = action
        self.cost = cost      # g(n): path cost from the root
        self.depth = depth    # number of steps from the root


@dataclass
class Result:
    name: str
    found: bool = False
    path: list = field(default_factory=list)       # list of states
    actions: list = field(default_factory=list)    # list of action names
    cost: float = float("inf")
    generated: int = 0
    expanded: int = 0
    max_frontier: int = 0
    time_sec: float = 0.0
    explored: list = field(default_factory=list)   # expansion order (for plots)


def _solution(node):
    """Walk parent pointers back to the root and build path + actions."""
    states, actions = [], []
    while node is not None:
        states.append(node.state)
        if node.action is not None:
            actions.append(node.action)
        node = node.parent
    return states[::-1], actions[::-1]


def _finish(res, node, t0):
    res.time_sec = time.perf_counter() - t0
    if node is not None:
        res.found = True
        res.path, res.actions = _solution(node)
        res.cost = node.cost
    return res


# ----------------------------------------------------------------------
# 1) Breadth-First Search  (FIFO queue, goal test when a node is generated)
# ----------------------------------------------------------------------
def bfs(problem):
    t0 = time.perf_counter()
    res = Result("BFS")
    root = Node(problem.initial_state())
    res.generated = 1
    if problem.is_goal(root.state):
        res.max_frontier = 1
        return _finish(res, root, t0)

    frontier = deque([root])
    reached = {root.state}                 # states already generated
    res.max_frontier = 1

    while frontier:
        node = frontier.popleft()
        res.expanded += 1
        res.explored.append(node.state)
        for action, s, c in problem.successors(node.state):
            if s not in reached:
                child = Node(s, node, action, node.cost + c, node.depth + 1)
                res.generated += 1
                if problem.is_goal(s):
                    return _finish(res, child, t0)
                reached.add(s)
                frontier.append(child)
                res.max_frontier = max(res.max_frontier, len(frontier))
    return _finish(res, None, t0)          # failure


# ----------------------------------------------------------------------
# 2) Depth-First Search  (LIFO stack, graph search with explored set)
# ----------------------------------------------------------------------
def dfs(problem):
    t0 = time.perf_counter()
    res = Result("DFS")
    root = Node(problem.initial_state())
    res.generated = 1
    frontier = [root]                      # stack
    explored = set()
    res.max_frontier = 1

    while frontier:
        node = frontier.pop()
        if node.state in explored:         # duplicate entry in the stack
            continue
        if problem.is_goal(node.state):
            res.expanded += 1
            res.explored.append(node.state)
            return _finish(res, node, t0)
        explored.add(node.state)
        res.expanded += 1
        res.explored.append(node.state)
        # reversed() so the FIRST action in the list is popped first
        for action, s, c in reversed(problem.successors(node.state)):
            if s not in explored:
                frontier.append(Node(s, node, action, node.cost + c,
                                     node.depth + 1))
                res.generated += 1
                res.max_frontier = max(res.max_frontier, len(frontier))
    return _finish(res, None, t0)


# ----------------------------------------------------------------------
# 3) Uniform-Cost Search  (priority queue ordered by g(n), goal test on pop)
# ----------------------------------------------------------------------
def ucs(problem):
    t0 = time.perf_counter()
    res = Result("UCS")
    root = Node(problem.initial_state())
    res.generated = 1
    counter = itertools.count()            # tie-breaker so Nodes are never compared
    frontier = [(0, next(counter), root)]  # min-heap of (g, id, node)
    best_g = {root.state: 0}               # cheapest known cost to each state
    explored = set()
    res.max_frontier = 1

    while frontier:
        g, _, node = heapq.heappop(frontier)
        if node.state in explored:         # stale entry (a cheaper one was used)
            continue
        if problem.is_goal(node.state):    # goal test on EXPANSION => optimal
            res.expanded += 1
            res.explored.append(node.state)
            return _finish(res, node, t0)
        explored.add(node.state)
        res.expanded += 1
        res.explored.append(node.state)
        for action, s, c in problem.successors(node.state):
            new_g = g + c
            if s not in explored and new_g < best_g.get(s, float("inf")):
                best_g[s] = new_g
                child = Node(s, node, action, new_g, node.depth + 1)
                heapq.heappush(frontier, (new_g, next(counter), child))
                res.generated += 1
                res.max_frontier = max(res.max_frontier, len(frontier))
    return _finish(res, None, t0)


# ----------------------------------------------------------------------
# 4) Iterative Deepening Search  (repeated depth-limited DFS)
# ----------------------------------------------------------------------
def _depth_limited(problem, limit, res):
    """One DFS iteration limited to depth `limit`.
    Returns (goal_node_or_None, cutoff_happened, explored_in_this_iteration).
    A state is re-expanded only if it is reached at a SHALLOWER depth than
    before; this avoids the exponential blow-up of plain tree search on grids
    while still keeping the search complete."""
    root = Node(problem.initial_state())
    res.generated += 1
    stack = [root]
    best_depth = {}
    cutoff = False
    order = []
    res.max_frontier = max(res.max_frontier, 1)

    while stack:
        node = stack.pop()
        if best_depth.get(node.state, float("inf")) <= node.depth:
            continue                        # already expanded at same/shallower depth
        best_depth[node.state] = node.depth
        res.expanded += 1
        order.append(node.state)
        if problem.is_goal(node.state):
            return node, cutoff, order
        if node.depth >= limit:
            cutoff = True                   # we could not go deeper here
            continue
        for action, s, c in reversed(problem.successors(node.state)):
            if best_depth.get(s, float("inf")) > node.depth + 1:
                stack.append(Node(s, node, action, node.cost + c,
                                  node.depth + 1))
                res.generated += 1
                res.max_frontier = max(res.max_frontier, len(stack))
    return None, cutoff, order


def ids(problem):
    t0 = time.perf_counter()
    res = Result("IDS")
    max_depth = problem.rows * problem.cols   # no simple path is longer
    for limit in range(max_depth + 1):
        node, cutoff, order = _depth_limited(problem, limit, res)
        if node is not None:
            res.explored = order              # visualise the last iteration
            return _finish(res, node, t0)
        if not cutoff:                        # whole space searched: no solution
            break
    return _finish(res, None, t0)


ALGORITHMS = {"BFS": bfs, "DFS": dfs, "UCS": ucs, "IDS": ids}
