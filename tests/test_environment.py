"""Tests for the Snake environment."""

import pytest
import numpy as np
from collections import deque

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from environment.snake_env import SnakeEnv, Direction


class TestSnakeEnvInitialization:
    """Tests for environment initialization."""

    def test_initial_snake_position(self):
        """Snake should start at center, length 3, facing right."""
        env = SnakeEnv(grid_size=20, seed=42)
        env.reset()

        assert len(env.snake) == 3
        assert env.direction == Direction.RIGHT

        # Check center position
        center = 20 // 2
        head = env.snake[0]
        assert head == (center, center)

    def test_initial_snake_facing_right(self):
        """Snake should be horizontal facing right."""
        env = SnakeEnv(grid_size=20, seed=42)
        env.reset()

        # Snake should be horizontal
        for i, (row, col) in enumerate(env.snake):
            assert row == 10  # All on same row
            assert col == 10 - i  # Head at 10, body at 9, tail at 8

    def test_deterministic_reset_same_seed(self):
        """Same seed should produce same initial state."""
        env1 = SnakeEnv(grid_size=20, seed=42)
        env2 = SnakeEnv(grid_size=20, seed=42)

        obs1 = env1.reset()
        obs2 = env2.reset()

        np.testing.assert_array_equal(obs1, obs2)
        assert env1.food == env2.food

    def test_different_seeds_different_food(self):
        """Different seeds should produce different food positions (usually)."""
        foods = set()
        for seed in range(100):
            env = SnakeEnv(grid_size=20, seed=seed)
            env.reset()
            foods.add(env.food)

        # Should have multiple unique food positions
        assert len(foods) > 50


class TestSnakeMovement:
    """Tests for snake movement mechanics."""

    def test_move_straight(self):
        """Moving in current direction should work."""
        env = SnakeEnv(grid_size=20, seed=42)
        env.reset()

        initial_head = env.snake[0]
        env.step(Direction.RIGHT)  # Move right (current direction)

        new_head = env.snake[0]
        assert new_head == (initial_head[0], initial_head[1] + 1)

    def test_change_direction_down(self):
        """Should be able to turn to DOWN."""
        env = SnakeEnv(grid_size=20, seed=42)
        env.reset()

        # Initially facing RIGHT
        assert env.direction == Direction.RIGHT

        env.step(Direction.DOWN)  # Turn down
        assert env.direction == Direction.DOWN

    def test_change_direction_up(self):
        """Should be able to turn to UP."""
        env = SnakeEnv(grid_size=20, seed=42)
        env.reset()

        # Initially facing RIGHT
        assert env.direction == Direction.RIGHT

        env.step(Direction.UP)  # Turn up
        assert env.direction == Direction.UP

    def test_reverse_direction_ignored(self):
        """Reverse direction should be ignored."""
        env = SnakeEnv(grid_size=20, seed=42)
        env.reset()

        # Initially facing RIGHT
        assert env.direction == Direction.RIGHT

        env.step(Direction.LEFT)  # Try to go left (reverse)
        assert env.direction == Direction.RIGHT  # Should still be RIGHT

    def test_all_directions(self):
        """Test movement in all four directions."""
        env = SnakeEnv(grid_size=20, seed=42)

        # Move in each direction and verify
        directions_moves = [
            (Direction.RIGHT, (0, 1)),
            (Direction.DOWN, (1, 0)),
            (Direction.LEFT, (0, -1)),
            (Direction.UP, (-1, 0))
        ]

        for direction, (dr, dc) in directions_moves:
            env.reset()
            # Set direction directly and ensure no reverse conflict
            env.direction = direction
            # Build snake body behind current direction to avoid reverse conflict
            if direction == Direction.RIGHT:
                env.snake = deque([(10, 10), (10, 9), (10, 8)])
            elif direction == Direction.DOWN:
                env.snake = deque([(10, 10), (9, 10), (8, 10)])
            elif direction == Direction.LEFT:
                env.snake = deque([(10, 10), (10, 11), (10, 12)])
            else:  # UP
                env.snake = deque([(10, 10), (11, 10), (12, 10)])

            head_before = env.snake[0]
            env.step(int(direction))  # Move in current direction
            head_after = env.snake[0]
            assert head_after == (head_before[0] + dr, head_before[1] + dc), \
                f"Direction {direction}: expected {(head_before[0] + dr, head_before[1] + dc)}, got {head_after}"


class TestFoodCollection:
    """Tests for food collection mechanics."""

    def test_eating_food_increases_length(self):
        """Eating food should increase snake length by 1."""
        env = SnakeEnv(grid_size=20, seed=42)
        env.reset()

        initial_length = len(env.snake)

        # Manually place food in front of snake
        head = env.snake[0]
        env.food = (head[0], head[1] + 1)  # Food directly ahead

        env.step(Direction.RIGHT)  # Move into food

        assert len(env.snake) == initial_length + 1
        assert env.food_eaten == 1

    def test_eating_food_spawns_new_food(self):
        """Eating food should spawn new food."""
        env = SnakeEnv(grid_size=20, seed=42)
        env.reset()

        head = env.snake[0]
        old_food = (head[0], head[1] + 1)
        env.food = old_food

        env.step(Direction.RIGHT)

        # Food should have moved
        assert env.food != old_food

    def test_food_never_on_snake(self):
        """Food should never spawn on snake body."""
        env = SnakeEnv(grid_size=10, seed=42)

        for _ in range(50):
            env.reset()
            assert env.food not in env.snake

            # Eat some food and check again
            for _ in range(5):
                head = env.snake[0]
                env.food = (head[0], head[1] + 1)

                if env._check_collision((head[0], head[1] + 1)):
                    break

                env.step(Direction.RIGHT)
                assert env.food not in env.snake


class TestCollisions:
    """Tests for collision detection."""

    def test_wall_collision_right(self):
        """Moving into right wall should end game."""
        env = SnakeEnv(grid_size=10, seed=42)
        env.reset()

        # Move snake to right edge
        env.snake[0] = (5, 9)
        env.direction = Direction.RIGHT

        _, _, done, info = env.step(Direction.RIGHT)

        assert done
        assert info['cause_of_death'] == 'wall_collision'

    def test_wall_collision_all_sides(self):
        """Test wall collision on all sides."""
        positions_directions = [
            ((5, 9), Direction.RIGHT),   # Right wall
            ((9, 5), Direction.DOWN),    # Bottom wall
            ((5, 0), Direction.LEFT),    # Left wall
            ((0, 5), Direction.UP),      # Top wall
        ]

        for head_pos, direction in positions_directions:
            env = SnakeEnv(grid_size=10, seed=42)
            env.reset()
            env.snake[0] = head_pos
            env.direction = direction

            _, _, done, info = env.step(int(direction))
            assert done, f"Should die at {head_pos} going {direction}"
            assert info['cause_of_death'] == 'wall_collision'

    def test_self_collision(self):
        """Moving into own body should end game."""
        env = SnakeEnv(grid_size=20, seed=42)
        env.reset()

        # Create a longer snake in a position where it can hit itself
        env.snake.clear()
        env.snake.extend([
            (5, 5),  # Head
            (5, 4),
            (4, 4),
            (4, 5),
            (4, 6),
        ])
        env.direction = Direction.UP

        _, _, done, info = env.step(Direction.UP)

        assert done
        assert info['cause_of_death'] == 'self_collision'


class TestStepLimit:
    """Tests for step limit termination."""

    def test_timeout_termination(self):
        """Should terminate after max steps without food."""
        env = SnakeEnv(grid_size=20, seed=42, max_steps_base=10, steps_per_food=0)
        env.reset()

        # Move the food far away
        env.food = (0, 0)

        done = False
        steps = 0
        while not done and steps < 100:
            # Keep moving in a circle to avoid walls
            env.snake[0] = (10, 10)  # Reset position to center
            _, _, done, info = env.step(Direction.RIGHT)
            steps += 1

        assert done
        assert info['cause_of_death'] == 'timeout'


class TestFeatureExtraction:
    """Tests for feature extraction."""

    def test_feature_vector_shape(self):
        """Feature vector should have 15 dimensions."""
        env = SnakeEnv(grid_size=20, seed=42)
        obs = env.reset()

        assert obs.shape == (15,)
        assert obs.dtype == np.float32

    def test_danger_detection(self):
        """Danger features should detect immediate collisions."""
        env = SnakeEnv(grid_size=10, seed=42)
        env.reset()

        # Position snake near wall
        env.snake[0] = (0, 5)  # Top edge
        env.direction = Direction.UP

        features = env._get_features()

        # Danger straight (up into wall) should be 1
        assert features[0] == 1.0

    def test_food_direction_features(self):
        """Food direction features should be correct."""
        env = SnakeEnv(grid_size=20, seed=42)
        env.reset()

        # Place food in specific positions and check features
        test_cases = [
            ((5, 10), [1, 0, 0, 0]),   # Food above (up)
            ((15, 10), [0, 1, 0, 0]),  # Food below (down)
            ((10, 5), [0, 0, 1, 0]),   # Food left
            ((10, 15), [0, 0, 0, 1]),  # Food right
        ]

        for food_pos, expected_direction in test_cases:
            env.reset()
            env.food = food_pos
            features = env._get_features()

            food_features = features[3:7]
            np.testing.assert_array_equal(
                food_features, expected_direction,
                err_msg=f"Food at {food_pos}, head at {env.snake[0]}"
            )

    def test_direction_one_hot(self):
        """Direction should be one-hot encoded."""
        env = SnakeEnv(grid_size=20, seed=42)

        for direction in Direction:
            env.reset()
            env.direction = direction
            features = env._get_features()

            dir_features = features[7:11]
            expected = [0, 0, 0, 0]
            expected[direction] = 1

            np.testing.assert_array_equal(dir_features, expected)

    def test_wall_distance_normalization(self):
        """Wall distances should be normalized to [0, 1]."""
        env = SnakeEnv(grid_size=20, seed=42)
        env.reset()

        features = env._get_features()
        wall_features = features[11:15]

        # All should be in [0, 1]
        assert all(0 <= f <= 1 for f in wall_features)

        # At center (10, 10), distances should be around 0.5
        # (accounting for 0-indexing)
        assert 0.4 < wall_features[0] < 0.6  # Distance from top


class TestReproducibility:
    """Tests for deterministic behavior."""

    def test_full_episode_reproducibility(self):
        """Same seed should produce identical episodes."""
        def run_episode(seed):
            env = SnakeEnv(grid_size=20, seed=seed)
            env.reset()

            states = []
            # Fixed action sequence using absolute directions
            actions = [Direction.RIGHT, Direction.DOWN, Direction.DOWN,
                       Direction.RIGHT, Direction.UP, Direction.RIGHT]

            for action in actions:
                obs, reward, done, info = env.step(action)
                if done:
                    break
                states.append((tuple(env.snake), env.food, env.direction))

            return states

        states1 = run_episode(42)
        states2 = run_episode(42)

        assert states1 == states2
