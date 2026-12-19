"""
problem.py
----------
Formal model of the Robot Path Planning problem (CSAI 301 - Phase I).

State space   : the cell (row, col) the robot currently occupies on a grid map.
Initial state : top-left cell  (0, 0).
Goal state    : bottom-right cell (rows-1, cols-1).
Actions       : Up, Right, Down, Left (4-connected moves).
Transition    : applying an action moves the robot one cell, unless the target
                is outside the map or is a wall (then the action is illegal).
Step cost     : cost of ENTERING the target cell, depending on its terrain:
                    Grass = 1, Sand = 3, Mud = 5.
                Different costs make UCS behave differently from BFS.
"""

import random
from collections import deque

# Terrain codes
GRASS, SAND, MUD, WALL = 0, 1, 2, 3
TERRAIN_COST = {GRASS: 1, SAND: 3, MUD: 5}
TERRAIN_NAME = {GRASS: "Grass (cost 1)", SAND: "Sand (cost 3)",
                MUD: "Mud (cost 5)", WALL: "Wall (blocked)"}


class GridProblem:
    # Fixed action order -> deterministic behaviour of all algorithms.
    ACTIONS = (("Up", (-1, 0)), ("Right", (0, 1)),
               ("Down", (1, 0)), ("Left", (0, -1)))

    def __init__(self, rows=50, cols=50, wall_prob=0.22,
                 sand_prob=0.15, mud_prob=0.10, seed=42):
        self.rows, self.cols = rows, cols
        self.start = (0, 0)
        self.goal = (rows - 1, cols - 1)

        # Generate a random map with a FIXED seed (reproducible).
        # If the map happens to be unsolvable, try the next seed.
        attempt = 0
        while True:
            rng = random.Random(seed + attempt)
            self.grid = self._generate(rng, wall_prob, sand_prob, mud_prob)
            if self._is_solvable():
                break
            attempt += 1
        self.seed_used = seed + attempt

    # ------------------------------------------------------------------
    # Map generation helpers
    # ------------------------------------------------------------------
    def _generate(self, rng, wall_p, sand_p, mud_p):
        grid = [[GRASS] * self.cols for _ in range(self.rows)]
        for r in range(self.rows):
            for c in range(self.cols):
                x = rng.random()
                if x < wall_p:
                    grid[r][c] = WALL
                elif x < wall_p + sand_p:
                    grid[r][c] = SAND
                elif x < wall_p + sand_p + mud_p:
                    grid[r][c] = MUD
        # Start and goal must be free
        grid[self.start[0]][self.start[1]] = GRASS
        grid[self.goal[0]][self.goal[1]] = GRASS
        return grid

    def _is_solvable(self):
        """Simple flood fill, used ONLY to make sure the generated map has a
        solution (it is not one of the search algorithms being evaluated)."""
        seen = {self.start}
        queue = deque([self.start])
        while queue:
            s = queue.popleft()
            if s == self.goal:
                return True
            for _, ns, _ in self.successors(s):
                if ns not in seen:
                    seen.add(ns)
                    queue.append(ns)
        return False

    # ------------------------------------------------------------------
    # Formal problem definition (the interface used by the algorithms)
    # ------------------------------------------------------------------
    def initial_state(self):
        return self.start

    def is_goal(self, state):
        return state == self.goal

    def actions(self, state):
        """Legal actions in `state` (inside the map and not into a wall)."""
        r, c = state
        legal = []
        for name, (dr, dc) in self.ACTIONS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols \
                    and self.grid[nr][nc] != WALL:
                legal.append(name)
        return legal

    def result(self, state, action):
        """Transition function: state x action -> next state."""
        dr, dc = dict(self.ACTIONS)[action]
        return (state[0] + dr, state[1] + dc)

    def step_cost(self, state, action, next_state):
        """Cost of entering the next cell (depends on terrain)."""
        return TERRAIN_COST[self.grid[next_state[0]][next_state[1]]]

    def successors(self, state):
        """List of (action, next_state, cost) for every legal action."""
        out = []
        for a in self.actions(state):
            ns = self.result(state, a)
            out.append((a, ns, self.step_cost(state, a, ns)))
        return out

    # ------------------------------------------------------------------
    # Problem size
    # ------------------------------------------------------------------
    def num_states(self):
        """Number of reachable-in-principle states = number of free cells."""
        return sum(1 for r in range(self.rows) for c in range(self.cols)
                   if self.grid[r][c] != WALL)

    def describe(self):
        total = self.rows * self.cols
        free = self.num_states()
        return (f"Grid {self.rows}x{self.cols} = {total} cells, "
                f"walls = {total - free}, free cells (states) = {free}, "
                f"seed used = {self.seed_used}")
