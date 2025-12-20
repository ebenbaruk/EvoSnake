"""Pygame-based visualization for Snake game replay."""

import sys
from typing import Optional

try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False

import numpy as np

from agent.genome import Genome
from environment.snake_env import SnakeEnv, Direction


class SnakeRenderer:
    """Visual renderer for Snake game using Pygame."""

    # Colors
    BACKGROUND = (20, 20, 30)
    GRID_LINE = (40, 40, 50)
    SNAKE_HEAD = (100, 200, 100)
    SNAKE_BODY = (60, 150, 60)
    FOOD = (200, 80, 80)
    TEXT = (200, 200, 200)
    SCORE_BG = (30, 30, 40)

    def __init__(self, grid_size: int = 20, cell_size: int = 20, fps: int = 10):
        """Initialize the renderer.

        Args:
            grid_size: Size of the game grid
            cell_size: Size of each cell in pixels
            fps: Target frames per second
        """
        if not PYGAME_AVAILABLE:
            raise ImportError("pygame is required for visualization. Install with: pip install pygame")

        self.grid_size = grid_size
        self.cell_size = cell_size
        self.fps = fps

        # Calculate window size
        self.width = grid_size * cell_size
        self.height = grid_size * cell_size + 60  # Extra space for score

        # Initialize pygame
        pygame.init()
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("EvoSnake Replay")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 36)
        self.small_font = pygame.font.Font(None, 24)

    def render_frame(self, state: dict) -> None:
        """Render a single frame from environment state.

        Args:
            state: State dictionary from env.get_state_for_render()
        """
        self.screen.fill(self.BACKGROUND)

        # Draw grid lines
        for i in range(self.grid_size + 1):
            pygame.draw.line(
                self.screen,
                self.GRID_LINE,
                (i * self.cell_size, 0),
                (i * self.cell_size, self.grid_size * self.cell_size)
            )
            pygame.draw.line(
                self.screen,
                self.GRID_LINE,
                (0, i * self.cell_size),
                (self.grid_size * self.cell_size, i * self.cell_size)
            )

        # Draw food
        food_row, food_col = state['food']
        food_rect = pygame.Rect(
            food_col * self.cell_size + 2,
            food_row * self.cell_size + 2,
            self.cell_size - 4,
            self.cell_size - 4
        )
        pygame.draw.ellipse(self.screen, self.FOOD, food_rect)

        # Draw snake
        snake = state['snake']
        for i, (row, col) in enumerate(snake):
            color = self.SNAKE_HEAD if i == 0 else self.SNAKE_BODY
            # Gradient effect for body
            if i > 0:
                fade = max(0.4, 1 - i * 0.05)
                color = tuple(int(c * fade) for c in self.SNAKE_BODY)

            rect = pygame.Rect(
                col * self.cell_size + 1,
                row * self.cell_size + 1,
                self.cell_size - 2,
                self.cell_size - 2
            )
            pygame.draw.rect(self.screen, color, rect)

            # Draw direction indicator on head
            if i == 0:
                direction = state['direction']
                center_x = col * self.cell_size + self.cell_size // 2
                center_y = row * self.cell_size + self.cell_size // 2

                # Draw eyes based on direction
                eye_offset = self.cell_size // 4
                eye_size = 3

                if direction == Direction.UP:
                    eye1 = (center_x - eye_offset, center_y - eye_offset)
                    eye2 = (center_x + eye_offset, center_y - eye_offset)
                elif direction == Direction.DOWN:
                    eye1 = (center_x - eye_offset, center_y + eye_offset)
                    eye2 = (center_x + eye_offset, center_y + eye_offset)
                elif direction == Direction.LEFT:
                    eye1 = (center_x - eye_offset, center_y - eye_offset)
                    eye2 = (center_x - eye_offset, center_y + eye_offset)
                else:  # RIGHT
                    eye1 = (center_x + eye_offset, center_y - eye_offset)
                    eye2 = (center_x + eye_offset, center_y + eye_offset)

                pygame.draw.circle(self.screen, (255, 255, 255), eye1, eye_size)
                pygame.draw.circle(self.screen, (255, 255, 255), eye2, eye_size)

        # Draw score panel
        panel_y = self.grid_size * self.cell_size
        pygame.draw.rect(
            self.screen,
            self.SCORE_BG,
            (0, panel_y, self.width, 60)
        )

        # Score text
        score_text = self.font.render(f"Score: {state['score']}", True, self.TEXT)
        self.screen.blit(score_text, (10, panel_y + 15))

        # Steps text
        steps_text = self.small_font.render(f"Steps: {state['steps']}", True, self.TEXT)
        self.screen.blit(steps_text, (self.width - 120, panel_y + 20))

        # Game over indicator
        if state['done']:
            death_text = self.small_font.render(f"Death: {state['cause_of_death']}", True, (200, 100, 100))
            self.screen.blit(death_text, (self.width // 2 - 60, panel_y + 20))

        pygame.display.flip()

    def replay_episode(self, genome: Genome, env_config: dict, seed: int = None) -> dict:
        """Play a full episode with the given genome.

        Args:
            genome: The genome to use for the agent
            env_config: Environment configuration
            seed: Random seed for the episode

        Returns:
            Episode results dictionary
        """
        # Create environment and MLP
        env = SnakeEnv(
            grid_size=env_config.get('grid_size', self.grid_size),
            seed=seed,
            max_steps_base=env_config.get('max_steps_base', 100),
            steps_per_food=env_config.get('steps_per_food', 100)
        )
        mlp = genome.to_mlp()

        # Reset
        obs = env.reset(seed=seed)

        # Run episode
        done = False
        while not done:
            # Handle pygame events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return {'quit': True}
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_q or event.key == pygame.K_ESCAPE:
                        return {'quit': True}

            # Get action and step
            action = mlp.get_action(obs, int(env.direction))
            obs, reward, done, info = env.step(action)

            # Render
            state = env.get_state_for_render()
            self.render_frame(state)
            self.clock.tick(self.fps)

        # Show final frame for a moment
        pygame.time.wait(1000)

        return {
            'food_eaten': info['food_eaten'],
            'steps_survived': info['steps_survived'],
            'cause_of_death': info['cause_of_death'],
            'quit': False
        }

    def replay_with_controls(self, genome: Genome, env_config: dict, seed: int = None) -> None:
        """Interactive replay with play/pause and speed controls.

        Args:
            genome: The genome to use for the agent
            env_config: Environment configuration
            seed: Initial random seed
        """
        current_seed = seed if seed is not None else 42
        paused = False
        current_fps = self.fps

        while True:
            # Create environment and MLP
            env = SnakeEnv(
                grid_size=env_config.get('grid_size', self.grid_size),
                seed=current_seed,
                max_steps_base=env_config.get('max_steps_base', 100),
                steps_per_food=env_config.get('steps_per_food', 100)
            )
            mlp = genome.to_mlp()
            obs = env.reset(seed=current_seed)
            done = False

            while not done:
                # Handle events
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        return
                    if event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_q or event.key == pygame.K_ESCAPE:
                            return
                        if event.key == pygame.K_SPACE:
                            paused = not paused
                        if event.key == pygame.K_UP:
                            current_fps = min(60, current_fps + 5)
                        if event.key == pygame.K_DOWN:
                            current_fps = max(1, current_fps - 5)
                        if event.key == pygame.K_r:
                            # Restart with same seed
                            break

                if paused:
                    # Show paused indicator
                    state = env.get_state_for_render()
                    self.render_frame(state)
                    pause_text = self.font.render("PAUSED", True, (255, 255, 0))
                    self.screen.blit(pause_text, (self.width // 2 - 50, self.height // 2))
                    fps_text = self.small_font.render(f"FPS: {current_fps}", True, self.TEXT)
                    self.screen.blit(fps_text, (10, 10))
                    pygame.display.flip()
                    self.clock.tick(10)
                    continue

                # Get action and step
                action = mlp.get_action(obs, int(env.direction))
                obs, reward, done, info = env.step(action)

                # Render with FPS indicator
                state = env.get_state_for_render()
                self.render_frame(state)
                fps_text = self.small_font.render(f"FPS: {current_fps}", True, self.TEXT)
                self.screen.blit(fps_text, (10, 10))
                pygame.display.flip()
                self.clock.tick(current_fps)

            # Episode ended, wait for input
            waiting = True
            while waiting:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        return
                    if event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_q or event.key == pygame.K_ESCAPE:
                            return
                        if event.key == pygame.K_r:
                            waiting = False  # Restart
                        if event.key == pygame.K_n:
                            current_seed += 1  # New seed
                            waiting = False

                # Show restart prompt
                state = env.get_state_for_render()
                self.render_frame(state)
                prompt_text = self.small_font.render("R=Restart, N=New seed, Q=Quit", True, (255, 255, 0))
                self.screen.blit(prompt_text, (self.width // 2 - 120, 10))
                pygame.display.flip()
                self.clock.tick(10)

    def export_gif(self, genome: Genome, env_config: dict, output_path: str, seed: int = None) -> None:
        """Export replay as animated GIF.

        Args:
            genome: The genome to use
            env_config: Environment configuration
            output_path: Path to save the GIF
            seed: Random seed for the episode
        """
        try:
            import imageio
        except ImportError:
            raise ImportError("imageio is required for GIF export. Install with: pip install imageio")

        # Create environment and MLP
        env = SnakeEnv(
            grid_size=env_config.get('grid_size', self.grid_size),
            seed=seed,
            max_steps_base=env_config.get('max_steps_base', 100),
            steps_per_food=env_config.get('steps_per_food', 100)
        )
        mlp = genome.to_mlp()
        obs = env.reset(seed=seed)

        frames = []
        done = False

        while not done:
            # Render frame
            state = env.get_state_for_render()
            self.render_frame(state)

            # Capture frame
            frame_data = pygame.surfarray.array3d(self.screen)
            frame_data = np.transpose(frame_data, (1, 0, 2))  # Pygame uses (width, height)
            frames.append(frame_data)

            # Get action and step
            action = mlp.get_action(obs, int(env.direction))
            obs, reward, done, info = env.step(action)

        # Add a few frames at the end
        for _ in range(10):
            frames.append(frames[-1])

        # Save GIF
        imageio.mimsave(output_path, frames, fps=self.fps)
        print(f"GIF saved: {output_path} ({len(frames)} frames)")

    def close(self) -> None:
        """Clean up pygame resources."""
        pygame.quit()
