"""Population management and fitness evaluation for genetic algorithm."""

from typing import List, Tuple, Dict, Callable
import numpy as np

from agent.genome import Genome
from environment.snake_env import SnakeEnv, Direction


def evaluate_genome(genome: Genome, env_config: dict, seed: int = None,
                    fitness_config: dict = None) -> dict:
    """Evaluate a single genome on one episode.

    Args:
        genome: The genome to evaluate
        env_config: Environment configuration
        seed: Random seed for this episode
        fitness_config: Fitness function weights

    Returns:
        Dictionary with evaluation results
    """
    if fitness_config is None:
        fitness_config = {
            'food_weight': 100,
            'survival_weight': 0.1,
            'efficiency_weight': 0.05
        }

    # Create environment
    env = SnakeEnv(
        grid_size=env_config.get('grid_size', 20),
        seed=seed,
        max_steps_base=env_config.get('max_steps_base', 100),
        steps_per_food=env_config.get('steps_per_food', 100)
    )

    # Create MLP from genome
    mlp = genome.to_mlp()

    # Reset environment
    obs = env.reset(seed=seed)

    # Run episode
    done = False
    steps_to_food_total = 0
    steps_since_last_food = 0

    while not done:
        # Get action from MLP
        action = mlp.get_action(obs, int(env.direction))

        # Step environment
        obs, reward, done, info = env.step(action)

        steps_since_last_food += 1
        if reward > 0:  # Food eaten
            steps_to_food_total += steps_since_last_food
            steps_since_last_food = 0

    # Calculate fitness
    food_eaten = info['food_eaten']
    steps_survived = info['steps_survived']

    fitness = (
        food_eaten * fitness_config['food_weight'] +
        steps_survived * fitness_config['survival_weight'] -
        steps_to_food_total * fitness_config['efficiency_weight']
    )

    return {
        'fitness': fitness,
        'food_eaten': food_eaten,
        'steps_survived': steps_survived,
        'steps_to_food': steps_to_food_total,
        'cause_of_death': info['cause_of_death']
    }


class Population:
    """Manages a population of genomes for evolutionary training."""

    def __init__(self, size: int, layer_sizes: List[int], seed: int = None):
        """Initialize a random population.

        Args:
            size: Number of genomes in population
            layer_sizes: Network architecture for each genome
            seed: Random seed for initialization
        """
        self.size = size
        self.layer_sizes = layer_sizes
        self.rng = np.random.RandomState(seed)

        # Initialize random population
        self.genomes: List[Genome] = []
        for _ in range(size):
            genome = Genome.random(layer_sizes, self.rng)
            self.genomes.append(genome)

        # Fitness scores (updated after evaluation)
        self.fitnesses: List[float] = [0.0] * size
        self.eval_results: List[dict] = [{}] * size

    def evaluate(self, env_config: dict, episodes_per_genome: int,
                 fitness_config: dict, base_seed: int = None) -> List[float]:
        """Evaluate all genomes across multiple episodes.

        Args:
            env_config: Environment configuration
            episodes_per_genome: Number of episodes to evaluate each genome
            fitness_config: Fitness function weights
            base_seed: Base seed for episode generation

        Returns:
            List of fitness scores for each genome
        """
        self.fitnesses = []
        self.eval_results = []

        for i, genome in enumerate(self.genomes):
            episode_results = []

            for ep in range(episodes_per_genome):
                # Generate deterministic seed for this episode
                if base_seed is not None:
                    ep_seed = base_seed + i * episodes_per_genome + ep
                else:
                    ep_seed = self.rng.randint(0, 2**31)

                result = evaluate_genome(genome, env_config, ep_seed, fitness_config)
                episode_results.append(result)

            # Average fitness across episodes
            avg_fitness = np.mean([r['fitness'] for r in episode_results])
            avg_food = np.mean([r['food_eaten'] for r in episode_results])
            avg_steps = np.mean([r['steps_survived'] for r in episode_results])

            self.fitnesses.append(avg_fitness)
            self.eval_results.append({
                'fitness': avg_fitness,
                'food_eaten': avg_food,
                'steps_survived': avg_steps,
                'episode_results': episode_results
            })

        return self.fitnesses

    def get_best(self, n: int = 1) -> List[Tuple[Genome, float]]:
        """Get top n genomes by fitness.

        Args:
            n: Number of top genomes to return

        Returns:
            List of (genome, fitness) tuples
        """
        indices = np.argsort(self.fitnesses)[::-1][:n]
        return [(self.genomes[i], self.fitnesses[i]) for i in indices]

    def get_statistics(self) -> dict:
        """Get population statistics.

        Returns:
            Dictionary with best, avg, std fitness and food stats
        """
        if not self.fitnesses:
            return {}

        best_idx = np.argmax(self.fitnesses)
        return {
            'best_fitness': max(self.fitnesses),
            'avg_fitness': np.mean(self.fitnesses),
            'std_fitness': np.std(self.fitnesses),
            'best_food': self.eval_results[best_idx].get('food_eaten', 0),
            'avg_food': np.mean([r.get('food_eaten', 0) for r in self.eval_results]),
            'best_steps': self.eval_results[best_idx].get('steps_survived', 0),
            'avg_steps': np.mean([r.get('steps_survived', 0) for r in self.eval_results])
        }

    def replace(self, new_genomes: List[Genome]) -> None:
        """Replace population with new genomes.

        Args:
            new_genomes: List of new genomes
        """
        self.genomes = new_genomes[:self.size]
        self.fitnesses = [0.0] * len(self.genomes)
        self.eval_results = [{}] * len(self.genomes)

    def get_diversity(self) -> float:
        """Calculate population diversity as average pairwise distance.

        Returns:
            Diversity metric (higher = more diverse)
        """
        if len(self.genomes) < 2:
            return 0.0

        # Sample subset for efficiency
        sample_size = min(20, len(self.genomes))
        indices = self.rng.choice(len(self.genomes), sample_size, replace=False)

        total_dist = 0.0
        count = 0

        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                w1 = self.genomes[indices[i]].weights
                w2 = self.genomes[indices[j]].weights
                if w1 is not None and w2 is not None:
                    total_dist += np.linalg.norm(w1 - w2)
                    count += 1

        return total_dist / count if count > 0 else 0.0
