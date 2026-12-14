# rl_env.py
# -----------------------------------------------------------------------------
# The "game" for Reinforcement Learning: a tiny 4x4 Grid-World.
# We wrote it from scratch (just plain Python) so we DON'T need a heavy library
# like gym. It defines: the cells, where the holes are, and what happens
# (next cell + reward) when the agent moves in a direction.
#
# Cells are numbered 0..15, counting left-to-right, top-to-bottom:
#
#     S  .  .  .          0   1   2   3
#     .  H  .  H          4   5   6   7
#     .  .  .  H          8   9  10  11
#     H  .  .  G         12  13  14  15
#
#     S = start (0)   G = goal (15)   H = hole (fall in = lose)
# -----------------------------------------------------------------------------

GRID_SIZE = 4                     # 4x4 board
N_STATES = GRID_SIZE * GRID_SIZE  # = 16 cells total
START_STATE = 0                   # top-left
GOAL_STATE = 15                   # bottom-right
HOLES = {5, 7, 11, 12}            # stepping here ends the game with a penalty

# The 4 moves the agent can choose. We give them numbers 0..3.
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
ACTIONS = [UP, DOWN, LEFT, RIGHT]
ACTION_NAMES = {UP: "up", DOWN: "down", LEFT: "left", RIGHT: "right"}

# Rewards tell the agent what is "good" vs "bad":
REWARD_GOAL = 10.0   # big reward for reaching the goal
REWARD_HOLE = -10.0  # big penalty for falling in a hole
REWARD_STEP = -1.0   # small penalty per move -> encourages SHORT paths


def is_terminal(state: int) -> bool:
    """A cell is 'terminal' (game over) if it's the goal or a hole."""
    return state == GOAL_STATE or state in HOLES


def step(state: int, action: int) -> tuple[int, float, bool]:
    """The core of the environment.
    Given the current cell and a move, return:
        (next_cell, reward_earned, is_game_over)
    """
    # Convert the flat cell number into (row, column).
    row, col = divmod(state, GRID_SIZE)

    # Apply the move. max()/min() keep the agent from walking off the board
    # (bumping a wall just leaves it where it was).
    if action == UP:
        row = max(row - 1, 0)
    elif action == DOWN:
        row = min(row + 1, GRID_SIZE - 1)
    elif action == LEFT:
        col = max(col - 1, 0)
    elif action == RIGHT:
        col = min(col + 1, GRID_SIZE - 1)

    # Convert (row, column) back into a flat cell number.
    next_state = row * GRID_SIZE + col

    # Decide the reward and whether the game ends.
    if next_state == GOAL_STATE:
        return next_state, REWARD_GOAL, True
    if next_state in HOLES:
        return next_state, REWARD_HOLE, True
    return next_state, REWARD_STEP, False
