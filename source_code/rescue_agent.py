
class RescueAgent:

    def __init__(self):

        self.visited = []
        self.blocked = []
        self.last_action = None

    # Agent observes its current position
    def observe(self, position, grid):

        if position not in self.visited:
            self.visited.append(position)

        row, col = position

        directions = [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1)
        ]

        for dr, dc in directions:

            new_row = row + dr
            new_col = col + dc

            if (0 <= new_row < grid.shape[0] and
                0 <= new_col < grid.shape[1]):

                if grid[new_row, new_col] == 1:

                    blocked_position = (new_row, new_col)

                    if blocked_position not in self.blocked:
                        self.blocked.append(blocked_position)

    # Agent selects an action
    def choose_action(self, position, grid):

        self.observe(position, grid)

        row, col = position

        for dr, dc in [(0, 1), (1, 0), (0, -1), (-1, 0)]:

            new_row = row + dr
            new_col = col + dc

            if (0 <= new_row < grid.shape[0] and
                0 <= new_col < grid.shape[1] and
                grid[new_row, new_col] != 1):

                next_position = (new_row, new_col)

                if next_position not in self.visited:

                    self.last_action = next_position
                    return next_position

        self.last_action = None
        return None
