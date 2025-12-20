"""Tests for genetic algorithm operators."""

import pytest
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from agent.genome import Genome
from ga.selection import tournament_select, select_parents
from ga.crossover import uniform_crossover
from ga.mutation import gaussian_mutate


class TestTournamentSelection:
    """Tests for tournament selection."""

    def test_returns_valid_genome(self):
        """Selection should return a genome from population."""
        rng = np.random.RandomState(42)
        population = [Genome.random([15, 16, 4], rng) for _ in range(10)]
        fitnesses = list(range(10))

        selected = tournament_select(population, fitnesses, 3, rng)

        # Should be one of the genomes in population
        assert any(np.array_equal(selected.weights, g.weights) for g in population)

    def test_prefers_higher_fitness(self):
        """Selection should prefer higher fitness genomes."""
        rng = np.random.RandomState(42)

        # Create population with one clearly best genome
        population = [Genome.random([15, 16, 4], rng) for _ in range(10)]
        fitnesses = [0] * 9 + [100]  # Last genome is much better

        # Run many selections
        best_selected = 0
        for _ in range(1000):
            selected = tournament_select(population, fitnesses, 5, rng)
            if np.array_equal(selected.weights, population[-1].weights):
                best_selected += 1

        # Best genome should be selected frequently (tournament size 5 out of 10)
        # Probability of selecting best = 1 - (9/10)^5 = ~41% theoretical
        # But it's deterministic with fixed seed, so just check it's reasonable
        assert best_selected > 300  # Should be >30% of time

    def test_deterministic_with_seed(self):
        """Same seed should produce same selection."""
        population = [Genome.random([15, 16, 4]) for _ in range(10)]
        fitnesses = list(range(10))

        rng1 = np.random.RandomState(42)
        rng2 = np.random.RandomState(42)

        selected1 = tournament_select(population, fitnesses, 3, rng1)
        selected2 = tournament_select(population, fitnesses, 3, rng2)

        np.testing.assert_array_equal(selected1.weights, selected2.weights)

    def test_empty_population_error(self):
        """Should raise error for empty population."""
        rng = np.random.RandomState(42)
        with pytest.raises(ValueError):
            tournament_select([], [], 3, rng)

    def test_tournament_size_validation(self):
        """Should handle tournament size validation."""
        rng = np.random.RandomState(42)
        population = [Genome.random([15, 16, 4], rng) for _ in range(10)]
        fitnesses = list(range(10))

        with pytest.raises(ValueError):
            tournament_select(population, fitnesses, 0, rng)


class TestSelectParents:
    """Tests for parent selection."""

    def test_returns_correct_number(self):
        """Should return requested number of parents."""
        rng = np.random.RandomState(42)
        population = [Genome.random([15, 16, 4], rng) for _ in range(10)]
        fitnesses = list(range(10))

        parents = select_parents(population, fitnesses, 5, 3, rng)
        assert len(parents) == 5

    def test_can_select_same_parent_twice(self):
        """Parents can be selected multiple times."""
        rng = np.random.RandomState(42)
        population = [Genome.random([15, 16, 4], rng) for _ in range(10)]
        fitnesses = [0] * 9 + [100]  # Make last one best

        # Select many parents
        parents = select_parents(population, fitnesses, 20, 5, rng)

        # Best parent should appear multiple times
        best_weights = population[-1].weights
        count = sum(1 for p in parents if np.array_equal(p.weights, best_weights))
        assert count > 1


class TestUniformCrossover:
    """Tests for uniform crossover."""

    def test_children_contain_parent_genes(self):
        """Children should only contain genes from parents."""
        rng = np.random.RandomState(42)
        parent1 = Genome.random([15, 16, 4], np.random.RandomState(1))
        parent2 = Genome.random([15, 16, 4], np.random.RandomState(2))

        child1, child2 = uniform_crossover(parent1, parent2, rng)

        # Each gene in children should come from one of the parents
        for i in range(len(child1.weights)):
            assert child1.weights[i] in [parent1.weights[i], parent2.weights[i]]
            assert child2.weights[i] in [parent1.weights[i], parent2.weights[i]]

    def test_preserves_genome_length(self):
        """Children should have same length as parents."""
        rng = np.random.RandomState(42)
        parent1 = Genome.random([15, 16, 4], rng)
        parent2 = Genome.random([15, 16, 4], rng)

        child1, child2 = uniform_crossover(parent1, parent2, rng)

        assert len(child1) == len(parent1)
        assert len(child2) == len(parent2)

    def test_approximately_50_50_split(self):
        """Genes should come roughly 50/50 from each parent."""
        rng = np.random.RandomState(42)
        parent1 = Genome(np.zeros(100), [10, 10])
        parent2 = Genome(np.ones(100), [10, 10])

        child1, child2 = uniform_crossover(parent1, parent2, rng)

        # Count genes from parent1 (zeros) in child1
        from_parent1 = np.sum(child1.weights == 0)

        # Should be roughly 50 (allow variance)
        assert 30 < from_parent1 < 70

    def test_children_are_different(self):
        """Two children should be different (complements)."""
        rng = np.random.RandomState(42)
        parent1 = Genome(np.zeros(100), [10, 10])
        parent2 = Genome(np.ones(100), [10, 10])

        child1, child2 = uniform_crossover(parent1, parent2, rng)

        # Children should be complements
        assert not np.array_equal(child1.weights, child2.weights)

    def test_does_not_modify_parents(self):
        """Crossover should not modify parent genomes."""
        rng = np.random.RandomState(42)
        parent1 = Genome.random([15, 16, 4], rng)
        parent2 = Genome.random([15, 16, 4], rng)

        original1 = parent1.weights.copy()
        original2 = parent2.weights.copy()

        uniform_crossover(parent1, parent2, rng)

        np.testing.assert_array_equal(parent1.weights, original1)
        np.testing.assert_array_equal(parent2.weights, original2)


class TestGaussianMutation:
    """Tests for Gaussian mutation."""

    def test_mutation_rate_respected(self):
        """Approximately mutation_rate fraction of genes should change."""
        rng = np.random.RandomState(42)
        genome = Genome(np.zeros(1000), [10, 100])

        mutated = gaussian_mutate(genome, mutation_rate=0.1, sigma=1.0, rng=rng)

        # Count changed genes
        changed = np.sum(mutated.weights != 0)

        # Should be roughly 10% (allow variance)
        assert 50 < changed < 150

    def test_mutation_sigma(self):
        """Mutations should follow normal distribution with given sigma."""
        rng = np.random.RandomState(42)
        genome = Genome(np.zeros(10000), [100, 100])

        mutated = gaussian_mutate(genome, mutation_rate=1.0, sigma=0.5, rng=rng)

        # All genes mutated, should have std close to 0.5
        assert 0.4 < np.std(mutated.weights) < 0.6

    def test_zero_mutation_rate(self):
        """Zero mutation rate should produce identical genome."""
        rng = np.random.RandomState(42)
        genome = Genome.random([15, 16, 4], rng)

        mutated = gaussian_mutate(genome, mutation_rate=0.0, sigma=1.0, rng=rng)

        np.testing.assert_array_equal(genome.weights, mutated.weights)

    def test_does_not_modify_original(self):
        """Mutation should not modify original genome."""
        rng = np.random.RandomState(42)
        genome = Genome.random([15, 16, 4], rng)
        original = genome.weights.copy()

        gaussian_mutate(genome, mutation_rate=1.0, sigma=1.0, rng=rng)

        np.testing.assert_array_equal(genome.weights, original)

    def test_invalid_mutation_rate(self):
        """Should raise error for invalid mutation rate."""
        rng = np.random.RandomState(42)
        genome = Genome.random([15, 16, 4], rng)

        with pytest.raises(ValueError):
            gaussian_mutate(genome, mutation_rate=1.5, sigma=1.0, rng=rng)

        with pytest.raises(ValueError):
            gaussian_mutate(genome, mutation_rate=-0.1, sigma=1.0, rng=rng)

    def test_negative_sigma(self):
        """Should raise error for negative sigma."""
        rng = np.random.RandomState(42)
        genome = Genome.random([15, 16, 4], rng)

        with pytest.raises(ValueError):
            gaussian_mutate(genome, mutation_rate=0.1, sigma=-1.0, rng=rng)


class TestGAOperatorsCombined:
    """Integration tests for combined GA operations."""

    def test_full_generation_cycle(self):
        """Test a complete generation cycle."""
        rng = np.random.RandomState(42)

        # Create initial population
        population = [Genome.random([15, 16, 4], rng) for _ in range(10)]
        fitnesses = [rng.random() * 100 for _ in range(10)]

        # Selection
        parents = select_parents(population, fitnesses, 4, 3, rng)
        assert len(parents) == 4

        # Crossover
        child1, child2 = uniform_crossover(parents[0], parents[1], rng)
        child3, child4 = uniform_crossover(parents[2], parents[3], rng)

        # Mutation
        child1 = gaussian_mutate(child1, 0.1, 0.3, rng)
        child2 = gaussian_mutate(child2, 0.1, 0.3, rng)
        child3 = gaussian_mutate(child3, 0.1, 0.3, rng)
        child4 = gaussian_mutate(child4, 0.1, 0.3, rng)

        # All children should be valid
        for child in [child1, child2, child3, child4]:
            assert len(child) == len(population[0])
            assert child.layer_sizes == population[0].layer_sizes
