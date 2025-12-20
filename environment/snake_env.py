import numpy as np
from collections import deque
from enum import IntEnum
from typing import Tuple, Dict


class Direction(IntEnum):
    """Direction enum for snake movement."""
    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3


class SnakeEnv:
    """Snake game environment for reinforcement learning."""

    # Direction vectors: (delta_row, delta_col)
    DIRECTION_VECTORS = {
        Direction.UP: (-1, 0),
        Direction.RIGHT: (0, 1),
        Direction.DOWN: (1, 0),
        Direction.LEFT: (0, -1)
    }

    def __init__(self, grid_size=20, seed=None, max_steps_base=100, steps_per_food=100):
        """
        Initialize the Snake environment.

        Args:
            grid_size: Size of the grid (grid_size x grid_size)
            seed: Random seed for reproducibility
            max_steps_base: Base number of steps before termination
            steps_per_food: Additional steps per food eaten
        """
        self.grid_size = grid_size
        self.max_steps_base = max_steps_base
        self.steps_per_food = steps_per_food

        # Initialize random state
        self.rng = np.random.RandomState(seed)

        # Game state
        self.snake = None
        self.direction = None
        self.food = None
        self.steps_without_food = 0
        self.total_steps = 0
        self.food_eaten = 0
        self.done = False
        self.cause_of_death = None

    def reset(self, seed=None) -> np.ndarray:
        """
        Reset the environment to initial state.

        Args:
            seed: Optional seed for this episode

        Returns:
            Initial feature vector
        """
        if seed is not None:
            self.rng = np.random.RandomState(seed)

        # Initialize snake at center, length 3, facing RIGHT
        center = self.grid_size // 2
        self.snake = deque([
            (center, center),      # Head
            (center, center - 1),  # Body
            (center, center - 2)   # Tail
        ])
        self.direction = Direction.RIGHT

        # Spawn initial food
        self.food = self._spawn_food()

        # Reset counters
        self.steps_without_food = 0
        self.total_steps = 0
        self.food_eaten = 0
        self.done = False
        self.cause_of_death = None

        return self._get_features()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        """
        Execute one step in the environment.

        Args:
            action: Direction to move (0=UP, 1=RIGHT, 2=DOWN, 3=LEFT)
                    Note: Reverse direction is ignored (snake continues straight)

        Returns:
            features: Feature vector
            reward: Reward for this step
            done: Whether episode is complete
            info: Additional information
        """
        if self.done:
            raise RuntimeError("Episode is done. Call reset() to start a new episode.")

        # Convert action to Direction
        new_direction = Direction(action)

        # Ignore reverse direction (snake can't go backwards)
        reverse = Direction((self.direction + 2) % 4)
        if new_direction != reverse:
            self.direction = new_direction
        # If reverse is requested, keep current direction

        # Calculate new head position
        dr, dc = self.DIRECTION_VECTORS[self.direction]
        head_row, head_col = self.snake[0]
        new_head = (head_row + dr, head_col + dc)

        # Check for collision
        if self._check_collision(new_head):
            self.done = True
            if new_head[0] < 0 or new_head[0] >= self.grid_size or \
               new_head[1] < 0 or new_head[1] >= self.grid_size:
                self.cause_of_death = "wall_collision"
            else:
                self.cause_of_death = "self_collision"

            reward = -10.0
            info = {
                'food_eaten': self.food_eaten,
                'steps_survived': self.total_steps,
                'cause_of_death': self.cause_of_death
            }
            return self._get_features(), reward, self.done, info

        # Move snake
        self.snake.appendleft(new_head)

        # Check if food eaten
        if new_head == self.food:
            self.food_eaten += 1
            self.steps_without_food = 0
            self.food = self._spawn_food()
            reward = 10.0
        else:
            # Remove tail if no food eaten
            self.snake.pop()
            reward = 0.0

        # Update step counters
        self.total_steps += 1
        self.steps_without_food += 1

        # Check if step limit exceeded
        max_steps = self.max_steps_base + len(self.snake) * self.steps_per_food
        if self.steps_without_food > max_steps:
            self.done = True
            self.cause_of_death = "timeout"

        info = {
            'food_eaten': self.food_eaten,
            'steps_survived': self.total_steps,
            'cause_of_death': self.cause_of_death if self.done else None
        }

        return self._get_features(), reward, self.done, info

    def _spawn_food(self) -> Tuple[int, int]:
        """
        Spawn food at a random empty cell.

        Returns:
            Food position (row, col)
        """
        snake_positions = set(self.snake)
        empty_cells = []

        for row in range(self.grid_size):
            for col in range(self.grid_size):
                if (row, col) not in snake_positions:
                    empty_cells.append((row, col))

        if not empty_cells:
            # Game won (grid full) - unlikely but handle it
            return self.snake[0]  # Return head position as fallback

        idx = self.rng.randint(len(empty_cells))
        return empty_cells[idx]

    def _check_collision(self, pos: Tuple[int, int]) -> bool:
        """
        Check if position causes collision.

        Args:
            pos: Position to check (row, col)

        Returns:
            True if collision, False otherwise
        """
        row, col = pos

        # Wall collision
        if row < 0 or row >= self.grid_size or col < 0 or col >= self.grid_size:
            return True

        # Self collision (check against all body parts except tail)
        # We exclude tail because it will move away before collision
        if pos in list(self.snake)[:-1]:
            return True

        return False

    def _get_features(self) -> np.ndarray:
        """
        Extract feature vector from current state.

        Returns:
            15-dimensional feature vector:
            [danger_straight, danger_left, danger_right,     # 3 binary
             food_up, food_down, food_left, food_right,      # 4 binary
             dir_up, dir_right, dir_down, dir_left,          # 4 one-hot
             dist_up, dist_right, dist_down, dist_left]      # 4 normalized [0,1]
        """
        features = np.zeros(15, dtype=np.float32)

        head_row, head_col = self.snake[0]
        food_row, food_col = self.food

        # Danger detection (relative to current direction)
        # Straight = current direction
        # Right = turn right from current direction
        # Left = turn left from current direction
        features[0] = float(self._is_danger(self.direction))
        features[1] = float(self._is_danger(Direction((self.direction - 1) % 4)))  # Left
        features[2] = float(self._is_danger(Direction((self.direction + 1) % 4)))  # Right

        # Food direction (absolute)
        features[3] = float(food_row < head_row)  # Food is up
        features[4] = float(food_row > head_row)  # Food is down
        features[5] = float(food_col < head_col)  # Food is left
        features[6] = float(food_col > head_col)  # Food is right

        # Current direction (one-hot encoding)
        features[7 + self.direction] = 1.0

        # Distance to walls (normalized by grid_size - 1)
        features[11] = head_row / (self.grid_size - 1)           # Distance from top (normalized)
        features[12] = (self.grid_size - 1 - head_col) / (self.grid_size - 1)  # Distance from right (normalized)
        features[13] = (self.grid_size - 1 - head_row) / (self.grid_size - 1)  # Distance from bottom (normalized)
        features[14] = head_col / (self.grid_size - 1)           # Distance from left (normalized)

        return features

    def _is_danger(self, direction: Direction) -> bool:
        """
        Check if moving in a direction would cause collision.

        Args:
            direction: Direction to check

        Returns:
            True if danger, False otherwise
        """
        dr, dc = self.DIRECTION_VECTORS[direction]
        head_row, head_col = self.snake[0]
        new_pos = (head_row + dr, head_col + dc)
        return self._check_collision(new_pos)

    def get_state_for_render(self) -> dict:
        """
        Get full state for visualization.

        Returns:
            Dictionary with complete game state
        """
        return {
            'grid_size': self.grid_size,
            'snake': list(self.snake),
            'direction': self.direction,
            'food': self.food,
            'score': self.food_eaten,
            'steps': self.total_steps,
            'done': self.done,
            'cause_of_death': self.cause_of_death
        }
