"""Crossover operators for genetic algorithm."""

from typing import Tuple
import numpy as np
from agent.genome import Genome


def uniform_crossover(parent1: Genome, parent2: Genome,
                      rng: np.random.RandomState) -> Tuple[Genome, Genome]:
    """Uniform crossover: each gene randomly from either parent.

    For each weight position:
    - 50% chance: child1 gets parent1's gene, child2 gets parent2's gene
    - 50% chance: child1 gets parent2's gene, child2 gets parent1's gene

    Args:
        parent1: First parent genome
        parent2: Second parent genome
        rng: Random state for reproducibility

    Returns:
        Tuple of (child1, child2) - two new child genomes

    Raises:
        ValueError: If parent genomes have different shapes
    """
    if parent1.weights is None or parent2.weights is None:
        raise ValueError("Parent genomes must have initialized weights")

    if parent1.weights.shape != parent2.weights.shape:
        raise ValueError(
            f"Parent genomes must have same shape. "
            f"Got {parent1.weights.shape} and {parent2.weights.shape}"
        )

    # Create random mask for crossover (True = take from parent1, False = take from parent2)
    mask = rng.random(parent1.weights.shape) < 0.5

    # Create child weights using the mask
    child1_weights = np.where(mask, parent1.weights, parent2.weights)
    child2_weights = np.where(mask, parent2.weights, parent1.weights)

    # Create new genome objects with correct interface
    child1 = Genome(child1_weights.copy(), parent1.layer_sizes.copy())
    child2 = Genome(child2_weights.copy(), parent2.layer_sizes.copy())

    return child1, child2
