"""Tournament selection for genetic algorithm."""

from typing import List
import numpy as np
from agent.genome import Genome


def tournament_select(population: List[Genome], fitnesses: List[float],
                      tournament_size: int, rng: np.random.RandomState) -> Genome:
    """Select one genome via tournament selection.

    Args:
        population: List of genomes to select from
        fitnesses: Fitness scores corresponding to each genome
        tournament_size: Number of individuals to compete in tournament
        rng: Random state for reproducibility

    Returns:
        The genome with highest fitness from the tournament

    Raises:
        ValueError: If population is empty or tournament_size is invalid
    """
    if not population:
        raise ValueError("Cannot select from empty population")

    if tournament_size < 1:
        raise ValueError("Tournament size must be at least 1")

    if len(population) != len(fitnesses):
        raise ValueError("Population and fitnesses must have same length")

    # Ensure tournament size doesn't exceed population size
    actual_tournament_size = min(tournament_size, len(population))

    # Randomly select tournament_size individuals
    indices = rng.choice(len(population), size=actual_tournament_size, replace=False)

    # Find the one with highest fitness
    best_idx = indices[0]
    best_fitness = fitnesses[best_idx]

    for idx in indices[1:]:
        if fitnesses[idx] > best_fitness:
            best_fitness = fitnesses[idx]
            best_idx = idx

    return population[best_idx]


def select_parents(population: List[Genome], fitnesses: List[float],
                   num_parents: int, tournament_size: int,
                   rng: np.random.RandomState) -> List[Genome]:
    """Select multiple parents using tournament selection.

    Args:
        population: List of genomes to select from
        fitnesses: Fitness scores corresponding to each genome
        num_parents: Number of parents to select
        tournament_size: Number of individuals to compete in each tournament
        rng: Random state for reproducibility

    Returns:
        List of selected parent genomes

    Raises:
        ValueError: If inputs are invalid
    """
    if not population:
        raise ValueError("Cannot select from empty population")

    if num_parents < 0:
        raise ValueError("Number of parents must be non-negative")

    parents = []
    for _ in range(num_parents):
        parent = tournament_select(population, fitnesses, tournament_size, rng)
        parents.append(parent)

    return parents
