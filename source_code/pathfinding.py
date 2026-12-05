
import heapq
from collections import deque

# Possible movements
directions = [
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1)
]

# Find valid neighboring cells
def get_neighbors(grid, position):

    row, col = position
    neighbors = []

    for dr, dc in directions:

        new_row = row + dr
        new_col = col + dc

        if (0 <= new_row < grid.shape[0] and
            0 <= new_col < grid.shape[1] and
            grid[new_row, new_col] != 1):

            neighbors.append((new_row, new_col))

    return neighbors


# Calculate movement cost
def get_cost(grid, position):

    if grid[position] == 2:
        return 5

    return 1


# BFS Algorithm
def bfs(grid, start, goal):

    queue = deque([[start]])
    visited = {start}
    nodes = 0

    while queue:

        path = queue.popleft()
        current = path[-1]
        nodes += 1

        if current == goal:
            cost = sum(get_cost(grid, p) for p in path[1:])
            return path, cost, nodes

        for neighbor in get_neighbors(grid, current):

            if neighbor not in visited:

                visited.add(neighbor)
                queue.append(path + [neighbor])

    return None, float("inf"), nodes


# DFS Algorithm
def dfs(grid, start, goal):

    stack = [[start]]
    visited = {start}
    nodes = 0

    while stack:

        path = stack.pop()
        current = path[-1]
        nodes += 1

        if current == goal:
            cost = sum(get_cost(grid, p) for p in path[1:])
            return path, cost, nodes

        for neighbor in get_neighbors(grid, current):

            if neighbor not in visited:

                visited.add(neighbor)
                stack.append(path + [neighbor])

    return None, float("inf"), nodes


# Manhattan Distance Heuristic
def heuristic(position, goal):

    return abs(position[0] - goal[0]) + abs(position[1] - goal[1])


# A* Algorithm
def astar(grid, start, goal):

    open_list = [(0, start)]
    came_from = {}

    g_score = {start: 0}
    nodes = 0

    while open_list:

        _, current = heapq.heappop(open_list)
        nodes += 1

        if current == goal:

            path = [current]

            while current in came_from:
                current = came_from[current]
                path.append(current)

            path.reverse()

            return path, g_score[goal], nodes

        for neighbor in get_neighbors(grid, current):

            new_cost = g_score[current] + get_cost(grid, neighbor)

            if neighbor not in g_score or new_cost < g_score[neighbor]:

                g_score[neighbor] = new_cost
                priority = new_cost + heuristic(neighbor, goal)

                heapq.heappush(open_list, (priority, neighbor))
                came_from[neighbor] = current

    return None, float("inf"), nodes
