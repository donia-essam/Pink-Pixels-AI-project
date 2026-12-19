import math


def manhattan(state, goal):
    return abs(state[0] - goal[0]) + abs(state[1] - goal[1])


def euclidean(state, goal):
    return math.hypot(state[0] - goal[0], state[1] - goal[1])


HEURISTICS = {"Manhattan": manhattan, "Euclidean": euclidean}
