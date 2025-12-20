"""Genetic Algorithm trainer for EvoSnake."""

import json
import csv
from pathlib import Path
from typing import Callable, Optional
import numpy as np

from agent.genome import Genome
from ga.population import Population
from ga.selection import select_parents
from ga.crossover import uniform_crossover
from ga.mutation import gaussian_mutate


class GATrainer:
    """Main training loop for genetic algorithm."""

    def __init__(self, config: dict):
        """Initialize trainer from configuration.

        Args:
            config: Dictionary with all training parameters
        """
        self.config = config

        # Extract config sections
        exp_config = config.get('experiment', {})
        env_config = config.get('environment', {})
        agent_config = config.get('agent', {})
        ga_config = config.get('ga', {})
        fitness_config = config.get('fitness', {})
        log_config = config.get('logging', {})

        # Experiment settings
        self.seed = exp_config.get('seed', 42)
        self.output_dir = Path(exp_config.get('output_dir', 'experiments/default'))

        # Environment settings
        self.env_config = env_config

        # Agent settings
        self.layer_sizes = agent_config.get('layer_sizes', [15, 16, 16, 4])

        # GA settings
        self.population_size = ga_config.get('population_size', 100)
        self.generations = ga_config.get('generations', 200)
        self.tournament_size = ga_config.get('tournament_size', 5)
        self.crossover_rate = ga_config.get('crossover_rate', 0.8)
        self.mutation_rate = ga_config.get('mutation_rate', 0.1)
        self.mutation_sigma = ga_config.get('mutation_sigma', 0.3)
        self.elitism_count = ga_config.get('elitism_count', 2)
        self.episodes_per_eval = ga_config.get('episodes_per_eval', 3)
        self.early_stopping_patience = ga_config.get('early_stopping_patience', 50)

        # Fitness settings
        self.fitness_config = {
            'food_weight': fitness_config.get('food_weight', 100),
            'survival_weight': fitness_config.get('survival_weight', 0.1),
            'efficiency_weight': fitness_config.get('efficiency_weight', 0.05)
        }

        # Logging settings
        self.log_interval = log_config.get('log_interval', 1)
        self.checkpoint_interval = log_config.get('checkpoint_interval', 10)
        self.save_population = log_config.get('save_population', False)

        # Initialize random state
        self.rng = np.random.RandomState(self.seed)

        # Initialize population
        self.population = Population(
            self.population_size,
            self.layer_sizes,
            seed=self.seed
        )

        # Training state
        self.generation = 0
        self.best_fitness_ever = float('-inf')
        self.best_genome_ever = None
        self.generations_without_improvement = 0
        self.metrics_history = []

    def train(self, callback: Optional[Callable] = None) -> dict:
        """Run full training loop.

        Args:
            callback: Optional callback function called after each generation
                      with signature callback(generation, stats)

        Returns:
            Dictionary with training results
        """
        # Setup output directories
        self._setup_directories()

        # Open metrics CSV
        metrics_file = open(self.output_dir / 'metrics.csv', 'w', newline='')
        metrics_writer = csv.DictWriter(metrics_file, fieldnames=[
            'generation', 'best_fitness', 'avg_fitness', 'std_fitness',
            'best_food', 'avg_food', 'best_steps', 'avg_steps', 'diversity'
        ])
        metrics_writer.writeheader()

        print(f"Starting training: {self.generations} generations, "
              f"population size {self.population_size}")
        print(f"Output directory: {self.output_dir}")
        print("-" * 60)

        try:
            for gen in range(self.generations):
                self.generation = gen

                # Evaluate population
                base_seed = self.seed + gen * self.population_size * self.episodes_per_eval
                self.population.evaluate(
                    self.env_config,
                    self.episodes_per_eval,
                    self.fitness_config,
                    base_seed
                )

                # Get statistics
                stats = self.population.get_statistics()
                stats['diversity'] = self.population.get_diversity()
                stats['generation'] = gen

                # Check for improvement
                if stats['best_fitness'] > self.best_fitness_ever:
                    self.best_fitness_ever = stats['best_fitness']
                    self.best_genome_ever = self.population.get_best(1)[0][0].copy()
                    self.generations_without_improvement = 0
                else:
                    self.generations_without_improvement += 1

                # Log metrics
                if gen % self.log_interval == 0:
                    self._log_generation(gen, stats)
                    metrics_writer.writerow({
                        'generation': gen,
                        'best_fitness': stats['best_fitness'],
                        'avg_fitness': stats['avg_fitness'],
                        'std_fitness': stats['std_fitness'],
                        'best_food': stats['best_food'],
                        'avg_food': stats['avg_food'],
                        'best_steps': stats['best_steps'],
                        'avg_steps': stats['avg_steps'],
                        'diversity': stats['diversity']
                    })
                    metrics_file.flush()

                self.metrics_history.append(stats)

                # Checkpoint
                if gen % self.checkpoint_interval == 0:
                    self._save_checkpoint(gen)

                # Callback
                if callback:
                    callback(gen, stats)

                # Early stopping
                if self._check_early_stopping():
                    print(f"\nEarly stopping at generation {gen} "
                          f"(no improvement for {self.early_stopping_patience} generations)")
                    break

                # Evolve next generation (skip on last generation)
                if gen < self.generations - 1:
                    self._evolve_generation()

        finally:
            metrics_file.close()

        # Save final best genome
        self._save_best_genome()

        print("-" * 60)
        print(f"Training complete!")
        print(f"Best fitness: {self.best_fitness_ever:.2f}")
        if self.best_genome_ever:
            # Evaluate best genome to get food count
            from ga.population import evaluate_genome
            result = evaluate_genome(
                self.best_genome_ever, self.env_config, self.seed, self.fitness_config
            )
            print(f"Best food: {result['food_eaten']}")

        return {
            'best_fitness': self.best_fitness_ever,
            'best_genome': self.best_genome_ever,
            'generations_trained': self.generation + 1,
            'metrics_history': self.metrics_history
        }

    def _evolve_generation(self) -> None:
        """Perform one generation of evolution."""
        new_genomes = []

        # Elitism: keep best genomes unchanged
        elites = self.population.get_best(self.elitism_count)
        for genome, _ in elites:
            new_genomes.append(genome.copy())

        # Fill rest of population
        while len(new_genomes) < self.population_size:
            # Select parents
            parents = select_parents(
                self.population.genomes,
                self.population.fitnesses,
                num_parents=2,
                tournament_size=self.tournament_size,
                rng=self.rng
            )

            # Crossover
            if self.rng.random() < self.crossover_rate:
                child1, child2 = uniform_crossover(parents[0], parents[1], self.rng)
            else:
                child1, child2 = parents[0].copy(), parents[1].copy()

            # Mutation
            child1 = gaussian_mutate(child1, self.mutation_rate, self.mutation_sigma, self.rng)
            child2 = gaussian_mutate(child2, self.mutation_rate, self.mutation_sigma, self.rng)

            new_genomes.append(child1)
            if len(new_genomes) < self.population_size:
                new_genomes.append(child2)

        # Replace population
        self.population.replace(new_genomes)

    def _log_generation(self, gen: int, stats: dict) -> None:
        """Log generation statistics."""
        print(f"Gen {gen:4d} | "
              f"Best: {stats['best_fitness']:8.2f} | "
              f"Avg: {stats['avg_fitness']:8.2f} | "
              f"Food: {stats['best_food']:5.1f} | "
              f"Div: {stats['diversity']:6.2f}")

    def _save_checkpoint(self, gen: int) -> None:
        """Save checkpoint for generation."""
        checkpoint_dir = self.output_dir / 'checkpoints'

        # Save best genome of this generation
        best_genome, best_fitness = self.population.get_best(1)[0]
        checkpoint_data = {
            'generation': gen,
            'fitness': best_fitness,
            'genome': best_genome.to_dict(),
            'env_config': self.env_config,
            'config': self.config
        }

        with open(checkpoint_dir / f'gen_{gen:04d}.json', 'w') as f:
            json.dump(checkpoint_data, f, indent=2)

    def _save_best_genome(self) -> None:
        """Save the best genome found during training."""
        if self.best_genome_ever is None:
            return

        checkpoint_dir = self.output_dir / 'checkpoints'
        best_data = {
            'generation': self.generation,
            'fitness': self.best_fitness_ever,
            'genome': self.best_genome_ever.to_dict(),
            'env_config': self.env_config,
            'config': self.config
        }

        with open(checkpoint_dir / 'best.json', 'w') as f:
            json.dump(best_data, f, indent=2)

    def _check_early_stopping(self) -> bool:
        """Check if training should stop early."""
        return self.generations_without_improvement >= self.early_stopping_patience

    def _setup_directories(self) -> None:
        """Create output directory structure."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / 'checkpoints').mkdir(exist_ok=True)
        (self.output_dir / 'plots').mkdir(exist_ok=True)
        (self.output_dir / 'replays').mkdir(exist_ok=True)

    def load_checkpoint(self, path: str) -> None:
        """Load and resume from checkpoint.

        Args:
            path: Path to checkpoint JSON file
        """
        with open(path, 'r') as f:
            data = json.load(f)

        self.generation = data['generation']
        self.best_genome_ever = Genome.from_dict(data['genome'])
        self.best_fitness_ever = data['fitness']

        print(f"Loaded checkpoint from generation {self.generation}")
        print(f"Best fitness: {self.best_fitness_ever:.2f}")
