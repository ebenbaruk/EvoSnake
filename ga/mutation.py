"""Mutation operators for genetic algorithm."""

import numpy as np
from agent.genome import Genome


def gaussian_mutate(genome: Genome, mutation_rate: float, sigma: float,
                    rng: np.random.RandomState) -> Genome:
    """Apply Gaussian noise mutation to genome.

    For each weight:
    - With probability mutation_rate, add N(0, sigma) noise

    Args:
        genome: The genome to mutate
        mutation_rate: Probability of mutating each weight (0.0 to 1.0)
        sigma: Standard deviation of Gaussian noise
        rng: Random state for reproducibility

    Returns:
        New mutated genome (does not modify original)

    Raises:
        ValueError: If mutation_rate is not in valid range
    """
    if not 0.0 <= mutation_rate <= 1.0:
        raise ValueError(f"Mutation rate must be between 0.0 and 1.0, got {mutation_rate}")

    if sigma < 0:
        raise ValueError(f"Sigma must be non-negative, got {sigma}")

    if genome.weights is None:
        raise ValueError("Genome must have initialized weights")

    # Handle edge case: zero mutation rate means no mutation
    if mutation_rate == 0.0:
        return genome.copy()

    # Create mutation mask (which weights to mutate)
    mutation_mask = rng.random(genome.weights.shape) < mutation_rate

    # Generate Gaussian noise for all positions (only applied where mask is True)
    noise = rng.normal(0, sigma, genome.weights.shape)

    # Apply mutation only where mask is True
    mutated_weights = np.where(mutation_mask, genome.weights + noise, genome.weights)

    # Create new genome with mutated weights
    return Genome(mutated_weights, genome.layer_sizes.copy())
